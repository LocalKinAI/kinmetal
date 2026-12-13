//! Drafting with the file's own drafting block (blk.N after the model's N blocks: llama.cpp's MTP for qwen4exp).
//! The block guesses the token after the next from that token and the streams the model's last block left at
//! the token before it; the model then reads the next token and the guess in one pass (`verify`), the decode
//! path's own orders run for both tokens at once (gpu.rs's `tk`: the products' threadgroups a token side by side,
//! the small orders' a token deep), so that a pass of two costs 1.3 of one, the graphics processor being kept
//! waiting more than busy by a token's 650 small orders. Where the guess was not what the model wrote, its second
//! token is taken back (`keep`): the state layers as the first token left them (copied aside between the tokens),
//! the convolutions' history it wrote over, the counts of pooled blocks. What is written is the same as without
//! drafting, bit for bit: the model's own logits, token after token, every sum in the same order as a token at a
//! time (`delta` itself a token at a time, since a kernel of its own for the pass was not), the guess only telling
//! which second token to read beside the first.
//!
//! The block keeps keys of its own, for every cell: it reads every token the model reads (a prompt's in a few
//! orders after the model's blocks, `mtp_read`; a token's before the model reads it, `token`), and each token
//! written beside its guess. Its keys at a cell are those of the token the model kept there: it never reads a
//! guess, so nothing of its own is ever taken back.
#![allow(non_snake_case)]
use crate::engine::{get, put, su, Dm, Engine, PLE_RING};
use flashnext::refmodel::{ple_rows, rows};
use flashnext::whole::turns;
use metal::{Buffer, ComputeCommandEncoderRef};

/// The tokens a pass takes at most: the next one and a guess.
pub const KMAX: usize = 2;

/// A prompt's rows the drafting block reads in one order of each kind.
const MTP_STRETCH: usize = 256;

impl<'a> Engine<'a> {
    /// Whether replies can be written two tokens a pass: the file's drafting block read and following the
    /// conversation, every expert in the arena, and the decode path's usual ways (those the pass of several
    /// tokens is written for).
    pub fn can_draft(&self) -> bool {
        self.mtp.is_some()
            && self.mtp_n + self.mtp_owe.is_some() as usize == self.toks.len()
            && self.arena.classes.iter().all(|c| c.n >= self.dm.NE * c.layers)
            && self.gpu_choose && self.datt && self.datt_all && self.fuse && self.wide_norm == "gnormw" && !self.by_host
            && !self.mtp_paused
    }

    /// A reply written a token at a time for a while: the drafting block stops following (each token's turn of it
    /// costs about a twelfth of the token), and the model's streams at each token are kept instead.
    pub fn mtp_pause(&mut self) {
        if self.mtp_paused || !self.mtp_live() || self.bt.is_none() {
            return;
        }
        self.mtp_settle();
        self.mtp_paused = true;
        self.mtp_lag.clear();
    }

    /// Guessing again (or the reply at its end): the drafting block reads the tokens written since `mtp_pause`
    /// all at once, as it reads a prompt's (`mtp_read`).
    pub fn mtp_resume(&mut self) {
        if !self.mtp_paused {
            return;
        }
        self.mtp_paused = false;
        let lag = std::mem::take(&mut self.mtp_lag);
        let (n_embd, rw) = (self.c.n_embd, self.c.n_embd * self.c.hc);
        let (pos0, n) = (self.mtp_n, lag.len() / rw);
        if n == 0 {
            return;
        }
        assert!(pos0 + n == self.toks.len() && self.mtp_owe.is_none());
        let ra = self.g.bytes(n * rw * 4);
        put(&ra, 0, &lag);
        let er = self.g.bytes(n * n_embd * 4);
        for (i, p) in (pos0..pos0 + n).enumerate() {
            let row = match self.staged.get(&p) {
                Some((_, Some(v))) => v.clone(),
                _ => rows(self.m, "token_embd.weight", self.toks[p] as usize, 1),
            };
            put(&er, i * n_embd, &row);
        }
        self.mtp_read(pos0, n, &ra, &er);
        assert!(self.mtp_live());
    }

    /// Whether the drafting block has read every token the model has (it then reads the next ones too).
    pub(crate) fn mtp_live(&self) -> bool {
        self.mtp.is_some() && self.mtp_n + self.mtp_owe.is_some() as usize == self.toks.len()
    }

    fn zk(&self, k: usize, f: impl FnOnce()) {
        self.g.tk.set(k as u32);
        f();
        self.g.tk.set(1);
    }

    /// The place of the cell at `at`: kept, staged, or (the next) one on from the furthest the cell before reached.
    fn place_at(&self, at: usize) -> [u32; 3] {
        if at < self.places.len() {
            return self.places[at];
        }
        assert!(at == self.places.len());
        match self.staged.get(&at) {
            Some(s) => s.0,
            None => [self.places.last().map_or(0, |p| p[0].max(p[1]).max(p[2]) + 1); 3],
        }
    }

    /// `embed` for token `t` of a pass: its rows where that token's rows lie.
    pub(crate) fn embed_at(&self, t: usize, tok: i64, pos: usize, row: Option<Vec<f32>>) {
        let (n, hc) = (self.c.n_embd, self.c.hc);
        let e = row.unwrap_or_else(|| rows(self.m, "token_embd.weight", tok as usize, 1));
        for s in 0..hc {
            put(&self.r, t * n * hc + s * n, &e);
        }
        let prev: Vec<Option<i64>> = (1..self.c.ple_gram).map(|s| pos.checked_sub(s).map(|q| Self::ple_tok(&self.c, self.toks[q]))).collect();
        let pe: Vec<f32> = ple_rows(&self.c, Self::ple_tok(&self.c, tok), &prev).iter().flat_map(|r| rows(self.m, "per_layer_token_embd.weight", *r, 1)).collect();
        assert!(pe.len() <= n);
        put(&self.emb, t * n, &pe);
    }

    /// The n-gram block before block `il` for the pass's `k` tokens from `pos`: what does not go from token to
    /// token for all at once, the rest (the ring of what the block has seen) token after token.
    fn e_ple_k(&self, enc: &ComputeCommandEncoderRef, il: usize, pos: usize, k: usize) {
        let (n, hc, g) = (self.c.n_embd, self.c.hc, &self.g);
        let rw = n * hc;
        let t = |s: &str| format!("blk.{il}.{s}");
        let grouped = |from: &Buffer, w: &str, to: &Buffer, at: usize| g.small(enc, self.wide_norm, &su(&[n as u32, hc as u32, 0, 2, 0, at as u32, 0, 0, 0], &[self.c.eps]), &[(from, 0), (self.fb(&t(w)), 0), (to, 0), (from, 0)], hc, true);
        self.zk(k, || {
            g.mvn(enc, &[(self.wt(&t("ple_key.weight")), 0, 0), (self.wt(&t("ple_value.weight")), rw, 0)], &self.emb, &self.pk, false, 1);
            grouped(&self.pk, "ple_norm_key.weight", &self.pk, 0);
            grouped(&self.r, "ple_norm_query.weight", &self.pq, 0);
        });
        let b = |t: usize, per: usize| (t * per * 4) as u64;
        for i in 0..k {
            let p = pos + i;
            g.small(enc, "plegate", &su(&[n as u32, hc as u32], &[]), &[(&self.pk, b(i, rw + n)), (&self.pq, b(i, rw)), (&self.pk, b(i, rw + n) + (rw * 4) as u64), (&self.pg, b(i, rw)), (&self.pgate, b(i, 8))], hc, true);
            g.small(enc, self.wide_norm, &su(&[n as u32, hc as u32, 0, 2, 0, ((p % PLE_RING) * rw) as u32, 0, 0, 0], &[self.c.eps]), &[(&self.pg, b(i, rw)), (self.fb(&t("ple_norm_conv.weight")), 0), (&self.pn, 0), (&self.pg, b(i, rw))], hc, true);
            g.small(enc, "pleconv", &su(&[rw as u32, p as u32, self.sh.ple_kernel as u32, self.c.ple_gram as u32, PLE_RING as u32], &[]), &[(&self.r, b(i, rw)), (&self.pg, b(i, rw)), (&self.pn, 0), (self.fb(&t("ple_conv1d.weight")), 0)], rw, false);
        }
    }

    /// A state layer for the pass's `k` tokens from `pos`: the products for all at once, the convolution and the
    /// delta rule token after token in one order each (the state as the first token leaves it written aside, and
    /// what the second writes over in the history kept: to go back to).
    fn e_state_k(&self, enc: &ComputeCommandEncoderRef, il: usize, pos: usize, k: usize) {
        let (c, g) = (&self.c, &self.g);
        let Dm { PROJ, PROJ_Z, PROJ_ALPHA, PROJ_BETA, .. } = self.dm;
        let (d, hk, hv) = (c.state, c.k_heads, c.v_heads);
        let (si, ch) = (self.state_of[il].unwrap(), 2 * d * hk + d * hv);
        let t = |s: &str| format!("blk.{il}.{s}");
        let so = (si * hv * d * d * 4) as u64;
        self.zk(k, || g.mvn(enc, &[(self.wt(&t("attn_qkv.weight")), 0, 0), (self.wt(&t("attn_gate.weight")), PROJ_Z, 0), (self.wt(&t("ssm_alpha.weight")), PROJ_ALPHA, 0), (self.wt(&t("ssm_beta.weight")), PROJ_BETA, 0)], &self.x, &self.proj, false, 1));
        g.small(enc, "convk", &su(&[ch as u32, pos as u32, (si * 3 * ch) as u32, 0, k as u32, PROJ as u32, (k > 1) as u32, (si * ch) as u32], &[]), &[(&self.proj, 0), (self.fb(&t("ssm_conv1d.weight")), 0), (&self.hist, 0), (&self.act, 0), (&self.hsave, 0)], ch, false);
        self.zk(k, || g.small(enc, "gnorm", &su(&[d as u32, 2 * hk as u32, 1, 0, 0, 0, 0, 0, 0], &[c.eps]), &[(&self.act, 0), (&self.act, 0), (&self.qk, 0), (&self.act, 0)], 2 * hk, true));
        // (the delta rule by `delta`'s own arithmetic, a token at a time: a kernel of its own for the pass, the same
        // sums written alike, was not the same bit for bit, as the compiler arranges them. The first token takes the
        // state from st and leaves it in st_alt, the second takes it from there back to st: st_alt keeps the state
        // as the first token left it, to go back to, with nothing copied (a copy of the state cost 0.2 ms a pass))
        let pd = su(&[d as u32, hk as u32, 0, 0, PROJ_ALPHA as u32, 0, 0, PROJ_BETA as u32], &[1.0 / (d as f32).sqrt()]);
        for i in 0..k {
            let at = |w: usize| (i * w * 4) as u64;
            let (kernel, to, from) = match (k, i) {
                (1, _) => ("delta", &self.st, &self.st),
                (_, 0) => ("deltao", &self.st_alt, &self.st),
                (_, 1) => ("deltao", &self.st, &self.st_alt),
                _ => ("delta", &self.st, &self.st),
            };
            g.small(enc, kernel, &pd, &[(to, so), (&self.qk, at(2 * d * hk)), (&self.act, at(ch)), (&self.proj, at(PROJ)), (self.fb(&t("ssm_dt.bias")), 0), (self.fb(&t("ssm_a")), 0), (&self.proj, at(PROJ)), (&self.att, at(d * hv)), (from, so)], hv * d, true);
        }
        self.zk(k, || {
            g.small(enc, "gnorm", &su(&[d as u32, hv as u32, 0, 1, 0, 0, 1, PROJ_Z as u32, 0], &[c.eps]), &[(&self.att, 0), (self.fb(&t("ssm_norm.weight")), 0), (&self.fin, 0), (&self.proj, 0)], hv, true);
            let o = self.wt(&t("ssm_out.weight"));
            g.mv(enc, o, 0, o.rows, &self.fin, &self.out, 0, false, None, 1);
        });
    }

    /// An attention layer for the pass's `k` tokens from `pos`: the products for all at once, the attention itself
    /// token after token (each token's key and value kept before the next looks; the indexer's choice on the
    /// graphics processor, its blocks pooled as tokens complete them), the last product for all.
    fn e_attn_k(&self, enc: &ComputeCommandEncoderRef, il: usize, pos: usize, k: usize) {
        let (sh, g) = (&self.sh, &self.g);
        let ai = self.attn_of[il].unwrap();
        let Dm { PROJ, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK, .. } = self.dm;
        let t = |s: &str| format!("blk.{il}.{s}");
        self.zk(k, || g.mvn(enc, &[(self.wt(&t("attn_q.weight")), 0, 0), (self.wt(&t("attn_k.weight")), PROJ_K, 0), (self.wt(&t("attn_v.weight")), PROJ_V, 0), (self.wt(&t("indexer.q_proj.weight")), PROJ_IQ, 0), (self.wt(&t("indexer.k_proj.weight")), PROJ_IK, 0)], &self.x, &self.proj, false, 1));
        let (hd, nh, nkv, qh, d) = (sh.head as u32, sh.heads as u32, sh.kv_heads as u32, sh.heads * sh.head, sh.idx_dim);
        let ratio = sh.ratios[il] as usize;
        for i in 0..k {
            let p = pos + i;
            let (pr, cs, qo) = ((i * PROJ * 4) as u64, (i * 64 * 4) as u64, (i * qh * 4) as u64);
            g.small(enc, "copyf", &su(&[PROJ_IK as u32, (p * d) as u32, d as u32], &[]), &[(&self.proj, pr), (&self.ikc[ai], 0)], d, false);
            self.e_pool(enc, il, p);
            let listed = if self.picks_blocks(il, p) {
                let qn = self.fb(&t("indexer.q_norm.weight"));
                let pc = su(&[p as u32, ratio as u32, self.top_blocks as u32, sh.idx_heads as u32, d as u32, PROJ_IQ as u32], &[self.c.eps]);
                g.small(enc, "ichoose", &pc, &[(&self.proj, pr), (qn, 0), (&self.cs, cs), (&self.ipk[ai], 0), (&self.isc, 0), (&self.dlist, 0), (&self.dcnt, 0)], 1, true);
                Some(self.top_blocks * ratio + (p + 1 - (p + 1) / ratio * ratio))
            } else {
                None
            };
            let pa = su(&[hd, nh, nkv, p as u32, self.ncap as u32, PROJ_K as u32, PROJ_V as u32], &[self.c.eps]);
            g.small(enc, "aprep", &pa, &[(&self.proj, pr), (&self.proj, pr), (self.fb(&t("attn_q_norm.weight")), 0), (self.fb(&t("attn_k_norm.weight")), 0), (&self.cs, cs), (&self.q, 0), (&self.kc[ai], 0), (&self.vc[ai], 0)], sh.heads + 2 * sh.kv_heads, true);
            let count = listed.unwrap_or(p + 1);
            let pc = std::env::var("FN_DPIECE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or_else(|| [64usize, 32].into_iter().find(|c| count.div_ceil(*c) * sh.kv_heads >= 160).unwrap_or(16));
            let pieces = count.div_ceil(pc);
            let kernel = match pc { 16 => "dattn16", 32 => "dattn32", _ => "dattn" };
            let pp = su(&[hd, nh, nkv, pc as u32, listed.is_none() as u32, count as u32, pieces as u32, 0, 0, qh as u32], &[1.0 / (hd as f32).sqrt()]);
            g.small(enc, kernel, &pp, &[(&self.q, 0), (&self.kc[ai], 0), (&self.vc[ai], 0), (&self.dlist, 0), (&self.dcnt, 0), (&self.dpo, 0), (&self.dpml, 0)], pieces, true);
            g.small(enc, "dcomb", &pp, &[(&self.dpo, 0), (&self.dpml, 0), (&self.proj, pr), (&self.gated, qo), (&self.pre, qo)], qh, false);
        }
        self.zk(k, || {
            let o = self.wt(&t("attn_output.weight"));
            g.mv(enc, o, 0, o.rows, &self.gated, &self.out, 0, false, None, 1);
        });
    }

    /// The routers' turn for the pass's `k` tokens (a threadgroup a token): token t's picks a whole set of blocks
    /// after the one before's in `sel`, its shares and places a token's after the one before's.
    fn route_k(&self, enc: &ComputeCommandEncoderRef, il: usize, k: usize) {
        let Dm { NE, NU, LOG, .. } = self.dm;
        let blocks = self.n_layer + self.mtp.is_some() as usize;
        self.g.small(enc, "route", &su(&[il as u32, NE as u32, NU as u32, crate::arena::PG as u32, 0, LOG as u32, (NU + 2) as u32, (blocks * NU) as u32], &[]), &[(&self.log, 0), (&self.sel, 0), (&self.sw, 0), (&self.smap, 0), (&self.lay, 0), (&self.offs, 0), (&self.doff, 0)], k, true);
    }

    /// The pass's `k` tokens from `pos` (their rows in place: `embed_at`, `cs`) through blocks `from..upto`, and
    /// with `head` the head for each (a token's logits after the one before's). Every expert is in the arena.
    pub(crate) fn encode_k(&self, enc: &ComputeCommandEncoderRef, from: usize, upto: usize, pos: usize, k: usize, head: bool) {
        let mut owed = false;
        for il in from..upto {
            if owed {
                owed = false;
                self.zk(k, || self.e_combine_mix(enc, &format!("blk.{il}.hc_attn")));
            } else {
                if self.has_ple(il) {
                    self.e_ple_k(enc, il, pos, k);
                }
                self.zk(k, || self.e_mix(enc, &format!("blk.{il}.hc_attn")));
            }
            if self.is_state(il) {
                self.e_state_k(enc, il, pos, k);
            } else {
                self.e_attn_k(enc, il, pos, k);
            }
            self.zk(k, || {
                self.e_combine_mix(enc, &format!("blk.{il}.hc_ffn"));
                self.e_router(enc, il);
            });
            self.route_k(enc, il, k);
            self.zk(k, || self.e_experts(enc, il));
            if il + 1 < upto && !self.has_ple(il + 1) {
                owed = true;
            } else {
                self.zk(k, || self.e_combine(enc));
            }
        }
        if head {
            self.zk(k, || self.e_head(enc));
        }
    }

    /// (A study: each kind of step of a pass of `k` tokens, all blocks' in one command buffer, best of 8: ms by
    /// kind. It writes past the conversation's end and changes the state layers: nothing is to be run after.)
    pub fn prof_k(&mut self, k: usize) -> Vec<(String, f64)> {
        let pos = self.toks.len();
        let p = self.place_at(pos)[0];
        for t in 0..k {
            put(&self.cs, t * 64, &turns([p + t as u32; 3], self.sh.n_rot, self.sh.freq, &self.sh.sections));
        }
        let n = self.n_layer;
        let e = &*self;
        let best = |f: &dyn Fn(&ComputeCommandEncoderRef)| (0..8).map(|_| { e.clear_flag(); e.g.run(|enc| f(enc)) }).fold(f64::MAX, f64::min) * 1e3;
        let mut by = Vec::new();
        by.push(("mixes".to_string(), best(&|enc| { for il in 0..n { e.zk(k, || { e.e_mix(enc, &format!("blk.{il}.hc_attn")); e.e_mix(enc, &format!("blk.{il}.hc_ffn")); }); } e.zk(k, || e.e_mix(enc, "output_hc")); })));
        by.push(("state layers".to_string(), best(&|enc| { for il in 0..n { if e.is_state(il) { e.e_state_k(enc, il, pos, k); } } })));
        by.push(("attention layers".to_string(), best(&|enc| { for il in 0..n { if !e.is_state(il) { e.e_attn_k(enc, il, pos, k); } } })));
        by.push(("combines".to_string(), best(&|enc| { for _ in 0..2 * n { e.zk(k, || e.e_combine(enc)); } })));
        by.push(("routers".to_string(), best(&|enc| { for il in 0..n { e.zk(k, || e.e_router(enc, il)); e.route_k(enc, il, k); } })));
        by.push(("experts".to_string(), best(&|enc| { for il in 0..n { e.zk(k, || e.e_experts(enc, il)); } })));
        by.push(("head's product".to_string(), best(&|enc| e.zk(k, || e.e_logits(enc)))));
        by.push(("n-gram block".to_string(), best(&|enc| e.e_ple_k(enc, 1, pos, k))));
        by.push(("an empty buffer".to_string(), best(&|_| {})));
        by
    }

    /// The turns of the blocks' first places, written for the first `want` blocks (those begun by kept cells).
    fn pcs_upto(&mut self, want: usize) {
        let ratio = self.sh.ratios.iter().copied().find(|r| *r > 0).unwrap_or(0) as usize;
        if ratio == 0 {
            return;
        }
        let want = want.min(self.places.len().div_ceil(ratio));
        if self.pcs_n < want {
            let mut rows: Vec<f32> = Vec::with_capacity((want - self.pcs_n) * 64);
            for b in self.pcs_n..want {
                rows.extend(turns(self.places[b * ratio], self.sh.n_rot, self.sh.freq, &self.sh.sections));
            }
            put(&self.pcs, self.pcs_n * 64, &rows);
            self.pcs_n = want;
        }
    }

    /// The drafting block's rows for `toks` at cells `p0..` (their rows put: tokens' in `memb`, turns in `cs`) as
    /// orders: its input from the tokens and h (row 0's from `h0` with `shift`, the rest from `h`), eh_proj into
    /// the streams, the block; its pooled keys first made for the blocks completed before p0.
    fn e_mtp(&self, enc: &ComputeCommandEncoderRef, p0: usize, k: usize, shift: bool, h0: &Buffer, h: &Buffer) {
        let il = self.mtp.unwrap();
        let (n, hc) = (self.c.n_embd, self.c.hc);
        let ai = self.attn_of[il].unwrap();
        let ratio = self.sh.ratios[il] as usize;
        let done = p0 / ratio;
        if self.gpu_pooled[ai] < done {
            let kn = self.fb(&format!("blk.{il}.indexer.k_norm.weight"));
            self.g.small(enc, "ipool", &su(&[ratio as u32, self.sh.idx_dim as u32, self.gpu_pooled[ai] as u32], &[self.c.eps]), &[(&self.ikc[ai], 0), (kn, 0), (&self.pcs, 0), (&self.ipk[ai], 0)], done - self.gpu_pooled[ai], true);
        }
        let nx = |s: &str| format!("blk.{il}.nextn.{s}");
        self.g.small(enc, "mtpin", &su(&[n as u32, hc as u32, shift as u32], &[self.c.eps]), &[(&self.memb, 0), (h0, 0), (h, 0), (self.fb(&nx("enorm.weight")), 0), (self.fb(&nx("hnorm.weight")), 0), (&self.mx, 0)], 2 * hc * k, true);
        let eh = self.wt(&nx("eh_proj.weight"));
        let ws: Vec<(&crate::gpu::Wt, usize, usize)> = (0..hc).map(|s| (eh, s * n, s * 2 * n)).collect();
        self.zk(k, || self.g.mvn(enc, &ws, &self.mx, &self.r, false, 1));
        self.encode_k(enc, il, il + 1, p0, k, false);
    }

    /// After the drafting block's pass of `k` rows from `p0`: its pooled blocks counted, its cells.
    fn mtp_done(&mut self, p0: usize, k: usize) {
        let il = self.mtp.unwrap();
        let ai = self.attn_of[il].unwrap();
        let r = self.sh.ratios[il] as usize;
        self.gpu_pooled[ai] = self.gpu_pooled[ai].max(p0 / r);
        for p in p0..p0 + k {
            if (p + 1) % r == 0 && self.gpu_pooled[ai] == p / r {
                self.gpu_pooled[ai] = p / r + 1;
            }
        }
        self.mtp_n = p0 + k;
    }

    /// The row the drafting block still owes (the second token of the last pass, kept: its h was that pass's
    /// first row), read now.
    pub fn mtp_settle(&mut self) {
        let Some(d) = self.mtp_owe.take() else { return };
        let p0 = self.mtp_n;
        assert!(p0 + 1 == self.toks.len() && self.toks[p0] == d);
        put(&self.memb, 0, &rows(self.m, "token_embd.weight", d as usize, 1));
        put(&self.cs, 0, &turns(self.places[p0], self.sh.n_rot, self.sh.freq, &self.sh.sections));
        self.pcs_upto((p0 + 1) / self.ratio0());
        self.clear_flag();
        self.run(|e, enc| e.e_mtp(enc, p0, 1, false, &e.hrows, &e.hrows));
        self.mtp_done(p0, 1);
    }

    fn ratio0(&self) -> usize {
        self.sh.ratios.iter().copied().find(|r| *r > 0).unwrap_or(1).max(1) as usize
    }

    /// Before the model reads token `tok` at the conversation's end: the drafting block reads it (with the
    /// streams the model left at the token before), so that its keys follow the conversation.
    pub(crate) fn mtp_follow(&mut self, tok: i64) {
        if !self.mtp_live() {
            return;
        }
        self.mtp_settle();
        let p0 = self.toks.len();
        let row = match self.staged.get(&p0) {
            Some((_, Some(v))) => v.clone(),
            _ => rows(self.m, "token_embd.weight", tok as usize, 1),
        };
        put(&self.memb, 0, &row);
        put(&self.cs, 0, &turns(self.place_at(p0), self.sh.n_rot, self.sh.freq, &self.sh.sections));
        self.pcs_upto((p0 + 1) / self.ratio0());
        self.clear_flag();
        self.run(|e, enc| e.e_mtp(enc, p0, 1, true, &e.hlast, &e.hlast));
        self.mtp_done(p0, 1);
    }

    /// After the model has read a token (`token`): its streams kept as the drafting block's h.
    pub(crate) fn mtp_after_token(&mut self) {
        if self.mtp.is_some() && self.mtp_n == self.toks.len() {
            let rw = self.c.n_embd * self.c.hc;
            put(&self.hlast, 0, &get(&self.r, 0, rw));
        }
    }

    /// After the model has read a prompt's `n` tokens from `pos0` (`read_lm`; `ra` their streams after the last
    /// block, `erows` their own rows): the drafting block reads them, a stretch at a time, as far as its keys
    /// (nothing after its attention's products is wanted of it here).
    pub(crate) fn mtp_read(&mut self, pos0: usize, n: usize, ra: &Buffer, erows: &Buffer) {
        if !(self.mtp.is_some() && self.mtp_n == pos0 && self.mtp_owe.is_none()) {
            return;
        }
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let il = self.mtp.unwrap();
        let cap = self.bt.as_ref().unwrap().cap.min(MTP_STRETCH);
        let mxb = self.g.bytes(cap * HC * 2 * N * 4);
        for c0 in (0..n).step_by(cap) {
            let (nt, p0) = (cap.min(n - c0), pos0 + c0);
            {
                let b = self.bt.as_ref().unwrap();
                let mut cs: Vec<f32> = Vec::with_capacity(nt * 64);
                for i in 0..nt {
                    let at = cs.len();
                    cs.extend(turns(self.places[p0 + i], self.sh.n_rot, self.sh.freq, &self.sh.sections));
                    cs.resize(at + 64, 0.0);
                }
                put(&b.cs, 0, &cs);
            }
            self.run(|e, enc| {
                let b = e.bt.as_ref().unwrap();
                let nx = |s: &str| format!("blk.{il}.nextn.{s}");
                let h0: (&Buffer, u64) = if c0 == 0 { (&e.hlast, 0) } else { (ra, ((c0 - 1) * RW * 4) as u64) };
                e.g.small(enc, "mtpin", &su(&[N as u32, HC as u32, 1], &[e.c.eps]), &[(erows, (c0 * N * 4) as u64), h0, (ra, (c0 * RW * 4) as u64), (e.fb(&nx("enorm.weight")), 0), (e.fb(&nx("hnorm.weight")), 0), (&mxb, 0)], 2 * HC * nt, true);
                e.g.mvnb(enc, &[(e.wt(&nx("eh_proj.weight")), 0, N)], (&mxb, 0, 2 * N), &b.r, nt * HC);
                e.b_mix(enc, &format!("blk.{il}.hc_attn"), nt);
                e.b_attn_a(enc, il, p0, nt);
                e.b_keep_kv(enc, il, p0, nt);
            });
        }
        self.mtp_n = pos0 + n;
        put(&self.hlast, 0, &get(ra, (n - 1) * RW, RW));
    }

    /// The drafting block's guess for the token after `x` (which the model is about to read at the conversation's
    /// end; the block reads it first, and the token it still owes before it): the likeliest by its logits.
    pub fn guess(&mut self, x: i64) -> i64 {
        let len = self.toks.len();
        let owed = self.mtp_owe.take();
        let p0 = self.mtp_n;
        let k = 1 + owed.is_some() as usize;
        assert!(p0 + k == len + 1, "the drafting block has not read the conversation ({p0} cells, {len} tokens)");
        let toks: Vec<i64> = owed.into_iter().chain([x]).collect();
        for (t, tok) in toks.iter().enumerate() {
            put(&self.memb, t * self.c.n_embd, &rows(self.m, "token_embd.weight", *tok as usize, 1));
            put(&self.cs, t * 64, &turns(self.place_at(p0 + t), self.sh.n_rot, self.sh.freq, &self.sh.sections));
        }
        self.pcs_upto((p0 + k) / self.ratio0());
        self.clear_flag();
        let rw = self.c.n_embd * self.c.hc;
        let il = self.mtp.unwrap();
        self.run(|e, enc| {
            if k == 1 {
                e.e_mtp(enc, p0, 1, true, &e.hlast, &e.hlast);
            } else {
                e.e_mtp(enc, p0, 2, false, &e.hrows, &e.hrows);
                // (the head for the last row only: its streams where a pass's first lie)
                e.g.small(enc, "copyf", &su(&[(rw * (k - 1)) as u32, 0, rw as u32], &[]), &[(&e.r, 0), (&e.r, 0)], rw, false);
            }
            e.e_mix(enc, &format!("blk.{il}.nextn.hc_head"));
            // (the guess among the vocabulary's first rows only, as ornith's head guesses: FN_GUESS_ROWS,
            // 0 = all of them; the model's own choice after it is made over all of them as always)
            let o = e.wt("output.weight");
            e.g.mv(enc, o, 0, e.guess_rows.min(o.rows), &e.x, &e.logits, 0, false, None, 1);
        });
        self.mtp_done(p0, k);
        crate::engine::argmax(self.row(0, self.guess_rows.min(self.n_vocab))) as i64
    }

    /// The model reads `x` (the next token) and `d` (the guess after it) in one pass: their logits in turn in
    /// `logits` (what follows x, then what follows d), their streams in `hrows`. `keep` then says whether d stays.
    pub fn verify(&mut self, x: i64, d: i64) {
        let pos = self.toks.len();
        assert!(pos + 2 <= self.ncap, "the conversation is as long as this was given room for");
        assert!(self.mtp_n == pos + 1 && self.mtp_owe.is_none(), "the drafting block has not read x");
        for (t, tok) in [x, d].iter().enumerate() {
            let row = self.admit(*tok);
            self.embed_at(t, *tok, pos + t, row);
            put(&self.cs, t * 64, &turns(self.places[pos + t], self.sh.n_rot, self.sh.freq, &self.sh.sections));
        }
        self.pool_before(pos);
        self.masked_tokens += (0..self.n_layer).filter(|il| !self.is_state(*il) && self.picks_blocks(*il, pos)).count();
        self.masked_tokens += (0..self.n_layer).filter(|il| !self.is_state(*il) && self.picks_blocks(*il, pos + 1)).count();
        self.clear_flag();
        let rw = self.c.n_embd * self.c.hc;
        self.run(|e, enc| {
            e.encode_k(enc, 0, e.n_layer, pos, 2, true);
            e.g.small(enc, "copyf", &su(&[0, 0, (2 * rw) as u32], &[]), &[(&e.r, 0), (&e.hrows, 0)], 2 * rw, false);
        });
        let f = {
            // SAFETY: the flag is one number, and the graphics processor is not at work
            unsafe { *(self.g.flag.contents() as *const u32) }
        };
        assert!(f == 0, "an expert of block {} was not in the arena, which was said to hold every one", f.saturating_sub(1));
        for il in 0..self.n_layer {
            self.picks[il] = self.sel_of(il).iter().map(|e| *e as usize).collect();
        }
        for (ai, g) in self.gpu_pooled.iter_mut().enumerate() {
            let il = self.attn_of.iter().position(|a| *a == Some(ai)).unwrap();
            if il >= self.n_layer {
                continue;
            }
            let r = self.sh.ratios[il] as usize;
            for p in [pos, pos + 1] {
                if r > 0 && (p + 1) % r == 0 && *g == p / r {
                    *g = p / r + 1;
                }
            }
        }
    }

    /// After `verify`: the guess kept (`second`: the model wrote it), or taken back as though only the first
    /// token had been read.
    pub fn keep(&mut self, second: bool) {
        let pos = self.toks.len() - 2;
        let (rw, d) = (self.c.n_embd * self.c.hc, self.toks[pos + 1]);
        if second {
            put(&self.hlast, 0, &get(&self.hrows, rw, rw));
            self.mtp_owe = Some(d);
            return;
        }
        std::mem::swap(&mut self.st, &mut self.st_alt);
        let (dd, hk, hv) = (self.c.state, self.c.k_heads, self.c.v_heads);
        let ch = 2 * dd * hk + dd * hv;
        let ns = self.state_of.iter().filter(|s| s.is_some()).count();
        let slot = (pos + 1) % 3;
        for si in 0..ns {
            put(&self.hist, si * 3 * ch + slot * ch, &get(&self.hsave, si * ch, ch));
        }
        self.toks.truncate(pos + 1);
        self.places.truncate(pos + 1);
        for il in 0..self.n_layer {
            if let Some(ai) = self.attn_of[il] {
                let r = self.sh.ratios[il] as usize;
                if r > 0 {
                    self.gpu_pooled[ai] = self.gpu_pooled[ai].min((pos + 1) / r);
                    let keep = self.pooled[ai].len().min((pos + 1) / r);
                    self.pooled[ai].truncate(keep);
                }
            }
        }
        self.pcs_n = self.pcs_n.min((pos + 1).div_ceil(self.ratio0()));
        put(&self.hlast, 0, &get(&self.hrows, 0, rw));
    }
}
