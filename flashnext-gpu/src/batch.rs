//! A prompt read in chunks: a chunk's tokens go through a block together. The dense products are one order for
//! the whole chunk (model.metal's mvnb: a row of weights gone through once for 16 tokens); the steps between
//! them are the decode path's own kernels, a token's row of each buffer given to them by its place (so their
//! results are the decode path's to the bit, and the recurrences run in the tokens' order); the routers are the
//! graphics processor's as in decoding, the host then bringing in the chunk's experts — in passes, where a layer
//! of a chunk wants more experts than the arena has slots of that size — and the arena is left holding what the
//! chunk's last tokens picked. The kept state (state layers, keys and values, the n-gram history, the indexer's
//! keys) is the decode path's own: writing goes on from it.
#![allow(non_snake_case)]
use crate::engine::{get, put, su, Dm, Engine, PLE_RING};
use flashnext::refmodel::{ple_rows, rows};
use flashnext::whole::turns;
use metal::{Buffer, ComputeCommandEncoderRef};


/// A chunk's rows: every buffer holds `cap` tokens' worth, a token after another.
pub struct Rows {
    pub cap: usize,
    /// the tokens whose experts there is room for at once (the buffers the experts' products use)
    pub ecap: usize,
    pub(crate) r: Buffer,
    xn: Buffer,
    /// the mixes' narrow middles (320 a token), then their four inject numbers a token
    lo: Buffer,
    gt: Buffer,
    x: Buffer,
    proj: Buffer,
    act: Buffer,
    qk: Buffer,
    att: Buffer,
    fin: Buffer,
    out: Buffer,
    q: Buffer,
    gated: Buffer,
    pre: Buffer,
    log: Buffer,
    eact: Buffer,
    sw: Buffer,
    sel: Buffer,
    offs: Buffer,
    doff: Buffer,
    emb: Buffer,
    pk: Buffer,
    pq: Buffer,
    pg: Buffer,
    pgate: Buffer,
    pub(crate) cs: Buffer,
    mask: Buffer,
    /// the shared expert's gate and up products (640 + 640 a token)
    shgu: Buffer,
    /// the routed experts by groups: the entries' vectors side by side, their gate and up products, their middles,
    /// their results; the shared expert's middle and result; an entry's token, and where a token's picks' entries are
    xg: Buffer,
    gu: Buffer,
    ea: Buffer,
    ye: Buffer,
    shx: Buffer,
    osh: Buffer,
    ent: Buffer,
    pos: Buffer,
    /// the tiles of the experts' products (gemm.metal's Tile: 32 bytes each)
    tiles: Buffer,
    /// the experts' orders' grids where the graphics processor groups the experts (`egroup`: three runs of tiles
    /// for each of the three parts), and each block's last token's picks
    grid: Buffer,
    lsel: Buffer,
    /// a stretch's attention scores: for each token and head, a number a cell (made when an attention layer first wants it)
    scb: Option<Buffer>,
    /// a stretch's tokens' lists of cells (`lmax` numbers of room a token), how many each has, and their scores
    /// over the lists (made when a prompt first grows longer than the indexer keeps whole)
    lst: Option<Buffer>,
    lcnt: Buffer,
    scl: Option<Buffer>,
    lmax: usize,
}

/// A run of tiles for the experts' products: where it begins in the tiles' buffer, how many tiles (None: as many
/// as the graphics processor wrote into the grid), their width, and which of the three runs it is.
struct Set {
    at: u64,
    n: Option<usize>,
    w: usize,
    class: usize,
}

impl<'a> Engine<'a> {
    /// Room for stretches of `cap` tokens through a block's first part, and for the experts of `ecap` tokens at
    /// once (`ecap` ≥ `cap`).
    fn rows(&mut self, cap: usize, ecap: usize) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let ecap = ecap.max(cap);
        if self.bt.as_ref().map_or(false, |b| b.cap >= cap && b.ecap >= ecap) {
            return;
        }
        let fl = |k: usize| self.g.bytes(k * 4);
        let (qh, d) = (self.sh.heads * self.sh.head, self.c.state);
        // (the old room given back before the new is made)
        self.bt = None;
        self.bt = Some(Rows {
            cap, ecap, r: fl(cap * RW), xn: fl(cap * RW), lo: fl(cap * (LOW + HC)), gt: fl(cap * RW), x: fl(cap * N), proj: fl(cap * PROJ), act: fl(cap * RW), qk: fl(cap * 2 * d * self.c.k_heads),
            att: fl(cap * d * self.c.v_heads), fin: fl(cap * d * self.c.v_heads), out: fl(ecap * N), q: fl(cap * qh), gated: fl(cap * qh), pre: fl(cap * qh), log: fl(cap * LOG), eact: fl(cap * (NU + 1) * FF),
            sw: fl(ecap * (NU + 2)), sel: self.g.bytes(cap * NU * 4), offs: self.g.bytes(cap * (2 * NU) * 8), doff: self.g.bytes(cap * NU * 8), emb: fl(cap * N), pk: fl(cap * (RW + N)), pq: fl(cap * RW), pg: fl(cap * RW),
            pgate: fl(cap * 8), cs: fl(cap * 64), mask: fl(cap * self.ncap), shgu: fl(ecap * 2 * FF),
            xg: fl(ecap * NU * N), gu: fl(ecap * NU * 2 * FF), ea: fl(ecap * NU * FF), ye: fl(ecap * NU * N), shx: fl(ecap * FF), osh: fl(ecap * N),
            ent: self.g.bytes(ecap * NU * 4), pos: self.g.bytes(ecap * NU * 4), tiles: self.g.bytes((ecap * NU + 1536) * 32), grid: self.g.bytes(256), lsel: self.g.bytes(64 * NU * 4), scb: None, lst: None, lcnt: self.g.bytes(cap * 4), scl: None, lmax: 0,
        });
    }

    /// A mix for the chunk's `nt` tokens: their streams in `r` → the one stream each in `x`, the inject numbers kept.
    pub(crate) fn b_mix(&self, enc: &ComputeCommandEncoderRef, prefix: &str, nt: usize) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, g) = (self.bt.as_ref().unwrap(), &self.g);
        g.small(enc, "gnormw", &su(&[N as u32, HC as u32, 0, 2, 0, 0, 0, 0, 0, HC as u32], &[self.c.eps]), &[(&b.r, 0), (self.fb(&format!("{prefix}_norm.weight")), 0), (&b.xn, 0), (&b.xn, 0)], HC * nt, true);
        let down = self.wt(&format!("{prefix}_down.weight"));
        match self.w.get(&format!("{prefix}_inject.weight")) {
            Some(inject) => g.mvnb(enc, &[(down, 0, LOW), (inject, b.cap * LOW, HC)], (&b.xn, 0, RW), &b.lo, nt),
            None => g.mvnb(enc, &[(down, 0, LOW)], (&b.xn, 0, RW), &b.lo, nt),
        }
        g.small(enc, "mixmid", &su(&[(nt * LOW) as u32, 0], &[HC as f32]), &[(&b.lo, 0)], nt * LOW, false);
        g.mvnb(enc, &[(self.wt(&format!("{prefix}_up.weight")), 0, RW)], (&b.lo, 0, LOW), &b.gt, nt);
        g.small(enc, "mixout", &su(&[N as u32, HC as u32, 0, nt as u32], &[]), &[(&b.xn, 0), (&b.gt, 0), (&b.x, 0)], nt * N, false);
    }

    /// Every token's streams take what is in its row of `out`, by its inject numbers.
    fn b_combine(&self, enc: &ComputeCommandEncoderRef, nt: usize) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let b = self.bt.as_ref().unwrap();
        self.g.small(enc, "combine", &su(&[N as u32, HC as u32, (b.cap * LOW) as u32, 0, nt as u32], &[]), &[(&b.r, 0), (&b.out, 0), (&b.lo, 0)], nt * RW, false);
    }

    /// A state layer for the chunk: its four products for all the tokens at once, then token after token (the
    /// convolution's history and the delta rule's state go from one to the next), then its last product for all.
    fn b_state(&self, enc: &ComputeCommandEncoderRef, il: usize, pos0: usize, nt: usize) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, c, g) = (self.bt.as_ref().unwrap(), &self.c, &self.g);
        let (d, hk, hv) = (c.state, c.k_heads, c.v_heads);
        let (si, ch, qkw, hw) = (self.state_of[il].unwrap(), RW, 2 * d * hk, d * hv);
        let t = |s: &str| format!("blk.{il}.{s}");
        g.mvnb(enc, &[(self.wt(&t("attn_qkv.weight")), 0, PROJ), (self.wt(&t("attn_gate.weight")), PROJ_Z, PROJ), (self.wt(&t("ssm_alpha.weight")), PROJ_ALPHA, PROJ), (self.wt(&t("ssm_beta.weight")), PROJ_BETA, PROJ)], (&b.x, 0, N), &b.proj, nt);
        let (kern, dt, a, norm) = (self.fb(&t("ssm_conv1d.weight")), self.fb(&t("ssm_dt.bias")), self.fb(&t("ssm_a")), self.fb(&t("ssm_norm.weight")));
        if self.scan {
            // the stretch's tokens in five orders (model.metal's convb, histb, gnormb, deltab), not four a token
            let (hb, pj) = ((si * 3 * ch) as u32, PROJ as u32);
            g.small(enc, "convb", &su(&[ch as u32, pos0 as u32, hb, 0, nt as u32, pj], &[]), &[(&b.proj, 0), (kern, 0), (&self.hist, 0), (&b.act, 0)], nt * ch, false);
            g.small(enc, "histb", &su(&[ch as u32, pos0 as u32, hb, 0, nt as u32, pj], &[]), &[(&b.proj, 0), (&self.hist, 0)], 3 * ch, false);
            g.small(enc, "gnormb", &su(&[d as u32, 2 * hk as u32, 1, 0, ch as u32, qkw as u32, 0, 0, 0, 0, 0], &[c.eps]), &[(&b.act, 0), (&b.act, 0), (&b.qk, 0), (&b.act, 0)], nt * 2 * hk, true);
            g.small(enc, "deltab", &su(&[d as u32, hk as u32, nt as u32, qkw as u32, PROJ_ALPHA as u32, 0, 0, PROJ_BETA as u32, pj, ch as u32, hw as u32], &[1.0 / (d as f32).sqrt()]),
                &[(&self.st, (si * hv * d * d * 4) as u64), (&b.qk, 0), (&b.act, 0), (&b.proj, 0), (dt, 0), (a, 0), (&b.att, 0)], hv * d, true);
            g.small(enc, "gnormb", &su(&[d as u32, hv as u32, 0, 1, hw as u32, hw as u32, 1, PROJ_Z as u32, 0, pj, 0], &[c.eps]), &[(&b.att, 0), (norm, 0), (&b.fin, 0), (&b.proj, 0)], nt * hv, true);
            g.mvnb(enc, &[(self.wt(&t("ssm_out.weight")), 0, N)], (&b.fin, 0, hw), &b.out, nt);
            return;
        }
        for i in 0..nt {
            let (pr, ac, qk, at, fi) = ((i * PROJ * 4) as u64, (i * ch * 4) as u64, (i * qkw * 4) as u64, (i * hw * 4) as u64, (i * hw * 4) as u64);
            g.small(enc, "conv", &su(&[ch as u32, (pos0 + i) as u32, (si * 3 * ch) as u32, 0], &[]), &[(&b.proj, pr), (kern, 0), (&self.hist, 0), (&b.act, ac)], ch, false);
            g.small(enc, "gnorm", &su(&[d as u32, 2 * hk as u32, 1, 0, 0, 0, 0, 0, 0], &[c.eps]), &[(&b.act, ac), (&b.act, ac), (&b.qk, qk), (&b.act, ac)], 2 * hk, true);
            g.small(enc, "delta", &su(&[d as u32, hk as u32, 0, 0, PROJ_ALPHA as u32, 0, 0, PROJ_BETA as u32], &[1.0 / (d as f32).sqrt()]),
                &[(&self.st, (si * hv * d * d * 4) as u64), (&b.qk, qk), (&b.act, ac), (&b.proj, pr), (dt, 0), (a, 0), (&b.proj, pr), (&b.att, at)], hv * d, true);
            g.small(enc, "gnorm", &su(&[d as u32, hv as u32, 0, 1, 0, 0, 1, PROJ_Z as u32, 0], &[c.eps]), &[(&b.att, at), (norm, 0), (&b.fin, fi), (&b.proj, pr)], hv, true);
        }
        g.mvnb(enc, &[(self.wt(&t("ssm_out.weight")), 0, N)], (&b.fin, 0, hw), &b.out, nt);
    }

    /// An attention layer's projections for the chunk, the indexer's raw keys kept at the tokens' cells.
    /// A stretch's keys and values kept at its cells (the first order of `b_attn_l`), nothing more: what the
    /// drafting block keeps of a prompt.
    pub(crate) fn b_keep_kv(&self, enc: &ComputeCommandEncoderRef, il: usize, pos0: usize, nt: usize) {
        let Dm { PROJ, PROJ_K, PROJ_V, .. } = self.dm;
        let (b, sh, g) = (self.bt.as_ref().unwrap(), &self.sh, &self.g);
        let ai = self.attn_of[il].unwrap();
        let (hd, nh, nkv, qh) = (sh.head as u32, sh.heads as u32, sh.kv_heads as u32, sh.heads * sh.head);
        let t = |s: &str| format!("blk.{il}.{s}");
        let (qn, kn) = (self.fb(&t("attn_q_norm.weight")), self.fb(&t("attn_k_norm.weight")));
        let p = su(&[hd, nh, nkv, pos0 as u32, 0, PROJ_K as u32, PROJ_V as u32, nt as u32, PROJ as u32, qh as u32], &[self.c.eps]);
        g.small(enc, "aprepb", &p, &[(&b.proj, 0), (&b.proj, 0), (qn, 0), (kn, 0), (&b.cs, 0), (&b.q, 0), (&self.kc[ai], 0), (&self.vc[ai], 0)], nt * (sh.heads + 2 * sh.kv_heads), true);
    }

    pub(crate) fn b_attn_a(&self, enc: &ComputeCommandEncoderRef, il: usize, pos0: usize, nt: usize) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, g) = (self.bt.as_ref().unwrap(), &self.g);
        let (ai, d) = (self.attn_of[il].unwrap(), self.sh.idx_dim);
        let t = |s: &str| format!("blk.{il}.{s}");
        g.mvnb(enc, &[(self.wt(&t("attn_q.weight")), 0, PROJ), (self.wt(&t("attn_k.weight")), PROJ_K, PROJ), (self.wt(&t("attn_v.weight")), PROJ_V, PROJ), (self.wt(&t("indexer.q_proj.weight")), PROJ_IQ, PROJ), (self.wt(&t("indexer.k_proj.weight")), PROJ_IK, PROJ)], (&b.x, 0, N), &b.proj, nt);
        for i in 0..nt {
            g.small(enc, "copyf", &su(&[PROJ_IK as u32, ((pos0 + i) * d) as u32, d as u32], &[]), &[(&b.proj, (i * PROJ * 4) as u64), (&self.ikc[ai], 0)], d, false);
        }
    }

    /// The attention itself, token after token (each token's key and value kept before the next looks), then the
    /// layer's last product for all. `masked[i]`: token i looks only at what its row of the mask lets through.
    fn b_attn_b(&self, enc: &ComputeCommandEncoderRef, il: usize, pos0: usize, nt: usize, masked: &[bool]) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, sh, g) = (self.bt.as_ref().unwrap(), &self.sh, &self.g);
        let ai = self.attn_of[il].unwrap();
        let (hd, nh, nkv, qh) = (sh.head as u32, sh.heads as u32, sh.kv_heads as u32, sh.heads * sh.head);
        let t = |s: &str| format!("blk.{il}.{s}");
        let (qn, kn) = (self.fb(&t("attn_q_norm.weight")), self.fb(&t("attn_k_norm.weight")));
        if let (true, Some(scb), true) = (self.scan, b.scb.as_ref(), masked.iter().all(|m| !*m)) {
            // the stretch's tokens in four orders (model.metal's aprepb, ascoreb, asoftb, amixb), not four a token
            let cells = pos0 + nt;
            let p = su(&[hd, nh, nkv, pos0 as u32, cells as u32, PROJ_K as u32, PROJ_V as u32, nt as u32, PROJ as u32, qh as u32], &[self.c.eps]);
            g.small(enc, "aprepb", &p, &[(&b.proj, 0), (&b.proj, 0), (qn, 0), (kn, 0), (&b.cs, 0), (&b.q, 0), (&self.kc[ai], 0), (&self.vc[ai], 0)], nt * (sh.heads + 2 * sh.kv_heads), true);
            let p = su(&[hd, nh, nkv, pos0 as u32, cells as u32, 0, 0, nt as u32, PROJ as u32, qh as u32], &[1.0 / (hd as f32).sqrt()]);
            g.grid(enc, "ascoreb", &p, &[(&b.q, 0), (&self.kc[ai], 0), (scb, 0)], cells, sh.heads, nt);
            g.small(enc, "asoftb", &p, &[(scb, 0)], nt * sh.heads, true);
            g.grid(enc, "amixb", &p, &[(scb, 0), (&self.vc[ai], 0), (&b.proj, 0), (&b.gated, 0), (&b.pre, 0)], qh, nt, 1);
            g.mvnb(enc, &[(self.wt(&t("attn_output.weight")), 0, N)], (&b.gated, 0, qh), &b.out, nt);
            return;
        }
        for i in 0..nt {
            let (pos, pr, qo) = (pos0 + i, (i * PROJ * 4) as u64, (i * qh * 4) as u64);
            let p = su(&[hd, nh, nkv, pos as u32, self.ncap as u32, PROJ_K as u32, PROJ_V as u32], &[self.c.eps]);
            g.small(enc, "aprep", &p, &[(&b.proj, pr), (&b.proj, pr), (qn, 0), (kn, 0), (&b.cs, (i * 64 * 4) as u64), (&b.q, qo), (&self.kc[ai], 0), (&self.vc[ai], 0)], sh.heads + 2 * sh.kv_heads, true);
            let p = su(&[hd, nh, nkv, pos as u32 + 1, self.ncap as u32, masked[i] as u32], &[1.0 / (hd as f32).sqrt()]);
            g.small(enc, "ascore", &p, &[(&b.q, qo), (&self.kc[ai], 0), (&self.sc, 0)], sh.heads * (pos + 1), true);
            g.small(enc, "asoft", &p, &[(&self.sc, 0), (&b.mask, (i * self.ncap * 4) as u64)], sh.heads, true);
            g.small(enc, "amix", &p, &[(&self.sc, 0), (&self.vc[ai], 0), (&b.proj, pr), (&b.gated, qo), (&b.pre, qo)], qh, true);
        }
        g.mvnb(enc, &[(self.wt(&t("attn_output.weight")), 0, N)], (&b.gated, 0, qh), &b.out, nt);
    }

    /// The attention for a stretch whose tokens look at the cells of their lists (`Rows::lst`, written by the host
    /// from the indexer's choice): every token's keys and values kept, then scores, shares and mix over the lists.
    fn b_attn_l(&self, enc: &ComputeCommandEncoderRef, il: usize, pos0: usize, nt: usize) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, sh, g) = (self.bt.as_ref().unwrap(), &self.sh, &self.g);
        let ai = self.attn_of[il].unwrap();
        let (hd, nh, nkv, qh) = (sh.head as u32, sh.heads as u32, sh.kv_heads as u32, sh.heads * sh.head);
        let t = |s: &str| format!("blk.{il}.{s}");
        let (qn, kn) = (self.fb(&t("attn_q_norm.weight")), self.fb(&t("attn_k_norm.weight")));
        let (lst, scl, maxc) = (b.lst.as_ref().unwrap(), b.scl.as_ref().unwrap(), b.lmax);
        let p = su(&[hd, nh, nkv, pos0 as u32, 0, PROJ_K as u32, PROJ_V as u32, nt as u32, PROJ as u32, qh as u32], &[self.c.eps]);
        g.small(enc, "aprepb", &p, &[(&b.proj, 0), (&b.proj, 0), (qn, 0), (kn, 0), (&b.cs, 0), (&b.q, 0), (&self.kc[ai], 0), (&self.vc[ai], 0)], nt * (sh.heads + 2 * sh.kv_heads), true);
        let p = su(&[hd, nh, nkv, pos0 as u32, maxc as u32, 0, 0, nt as u32, PROJ as u32, qh as u32], &[1.0 / (hd as f32).sqrt()]);
        if g.gemm_on && std::env::var("FN_ATT_MM").map_or(true, |v| v != "0") {
            // scores and mix as matrix products (gemm.metal's att_mm), the shares between them
            let pm = |mode: u32| su(&[hd, nh, nkv, pos0 as u32, maxc as u32, 0, 0, nt as u32, PROJ as u32, qh as u32, mode], &[1.0 / (hd as f32).sqrt()]);
            g.att_mm(enc, &pm(0), &self.kc[ai], lst, &b.lcnt, &b.q, nt * qh, scl, maxc.div_ceil(64), nt * sh.kv_heads);
            g.small(enc, "asoftz", &pm(0), &[(scl, 0), (&b.lcnt, 0)], nt * sh.heads, true);
            g.att_mm(enc, &pm(1), &self.vc[ai], lst, &b.lcnt, scl, nt * sh.heads * maxc, &b.pre, (sh.head).div_ceil(64), nt * sh.kv_heads);
            g.small(enc, "agate", &pm(1), &[(&b.pre, 0), (&b.proj, 0), (&b.gated, 0)], nt * qh, false);
        } else if std::env::var("FN_ATT_SMALL").is_ok() {
            // (the first way: a group of threads to every cell of every head of every token)
            g.grid(enc, "ascorel", &p, &[(&b.q, 0), (&self.kc[ai], 0), (scl, 0), (lst, 0), (&b.lcnt, 0)], maxc, sh.heads, nt);
            g.small(enc, "asoftl", &p, &[(scl, 0), (&b.lcnt, 0)], nt * sh.heads, true);
            g.grid(enc, "amixl", &p, &[(scl, 0), (&self.vc[ai], 0), (&b.proj, 0), (&b.gated, 0), (&b.pre, 0), (lst, 0), (&b.lcnt, 0)], qh, nt, 1);
        } else {
            g.small(enc, "asl", &p, &[(&b.q, 0), (&self.kc[ai], 0), (scl, 0), (lst, 0), (&b.lcnt, 0)], nt * sh.heads, true);
            g.small(enc, "amixt", &p, &[(scl, 0), (&self.vc[ai], 0), (&b.proj, 0), (&b.gated, 0), (&b.pre, 0), (lst, 0), (&b.lcnt, 0)], nt * qh, false);
        }
        g.mvnb(enc, &[(self.wt(&t("attn_output.weight")), 0, N)], (&b.gated, 0, qh), &b.out, nt);
    }

    /// The routers' products for the chunk and the routers' turn (picks and shares; the host finds the places).
    fn b_router(&self, enc: &ComputeCommandEncoderRef, il: usize, nt: usize) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, g) = (self.bt.as_ref().unwrap(), &self.g);
        let t = |s: &str| format!("blk.{il}.{s}");
        g.mvnb(enc, &[(self.wt(&t("ffn_gate_inp.weight")), 0, LOG), (self.wt(&t("ffn_gate_inp_shexp.weight")), NE, LOG)], (&b.x, 0, N), &b.log, nt);
        g.small(enc, "route", &su(&[0, NE as u32, NU as u32, crate::arena::PG as u32, 1, LOG as u32, (NU + 2) as u32], &[]), &[(&b.log, 0), (&b.sel, 0), (&b.sw, 0), (&self.smap, 0), (&self.lay, 0), (&b.offs, 0), (&b.doff, 0)], nt, true);
    }

    /// The experts of tokens `from..to` of the chunk (their places written by the host), token after token.
    fn b_experts(&self, enc: &ComputeCommandEncoderRef, il: usize, from: usize, to: usize) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, g) = (self.bt.as_ref().unwrap(), &self.g);
        let l = &self.arena.layers[il];
        let t = |s: &str| format!("blk.{il}.{s}");
        let (gs, us, ds) = (self.wt(&t("ffn_gate_shexp.weight")), self.wt(&t("ffn_up_shexp.weight")), self.wt(&t("ffn_down_shexp.weight")));
        for i in from..to {
            g.gateup2_at(enc, l.parts[0].kind, N, FF, NU, (&self.abuf, 0), (&self.abuf, 0), (&b.offs, (i * (2 * NU) * 8) as u64), gs, us, (&b.x, (i * N * 4) as u64), (&b.eact, (i * (NU + 1) * FF * 4) as u64), false, 1);
            g.down2_at(enc, l.parts[2].kind, FF, N, NU, (&self.abuf, 0), (&b.doff, (i * NU * 8) as u64), ds, (&b.eact, (i * (NU + 1) * FF * 4) as u64), (&b.sw, (i * (NU + 2) * 4) as u64), &b.out, i * N, false, 1);
        }
    }

    /// The experts of tokens `from..to` by groups: `groups` has, for each expert these tokens picked, where it lies
    /// in the arena and which entries (the host has laid them out by expert in `ent`, and `pos` says where each
    /// token's picks are among them). Every expert's matrices are multiplied once with all its tokens' vectors.
    /// `x`: where the tokens' vectors lie (None: the chunk's own rows), `x_from` the first of these tokens' row
    /// there (the entries in `ent` are rows of it too); `from`: their first row in the chunk's own buffers.
    #[allow(clippy::too_many_arguments)]
    fn b_experts_g(&self, enc: &ComputeCommandEncoderRef, il: usize, x: Option<&Buffer>, x_from: usize, from: usize, to: usize, groups: &[(crate::arena::Place, usize, usize)]) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, g) = (self.bt.as_ref().unwrap(), &self.g);
        let x = x.unwrap_or(&b.x);
        let (nt, n_ent) = (to - from, (to - from) * NU);
        g.small(enc, "egather", &su(&[N as u32, n_ent as u32], &[]), &[(x, 0), (&b.ent, 0), (&b.xg, 0)], n_ent * N, false);
        // Tiles of 32, and what is left of an expert's entries in a tile of 16, or of 8 for 8 or fewer: a tile's
        // product is as wide as its kind of tile whatever it holds, and a short prompt gives an expert a few
        // entries (385 tokens: 7 or 8). On the M3 Ultra, 385 / 672 / 866 / 7,495 tokens: 515 → 556, 588 → 645,
        // 620 → 687, 766 → 774 tok/s. FN_TMIX=0, or a tile size said: every tile one size.
        let mix = self.tile_wide.is_none() && std::env::var("FN_TMIX").map_or(true, |v| v != "0");
        let per = self.tile_wide.unwrap_or(if mix || nt >= 1024 { 32 } else { 16 });
        // (FN_TMIX8=0: no tiles of 8 for the last 8 or fewer)
        let eight = mix && std::env::var("FN_TMIX8").map_or(true, |v| v != "0");
        let mut by: [Vec<[u64; 4]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (pl, start, cnt) in groups {
            let mut at = 0;
            while at < *cnt {
                let n = (*cnt - at).min(per);
                let tile = [pl.gate, pl.up, pl.down, (start + at) as u64 | ((n as u64) << 32)];
                by[if !mix || n > 16 { 0 } else if eight && n <= 8 { 2 } else { 1 }].push(tile);
                at += n;
            }
        }
        let mut at = 0u64;
        let mut sets: Vec<Set> = Vec::new();
        for (class, (k, w)) in by.iter().zip([per, 16, 8]).enumerate() {
            // SAFETY: the buffer holds a tile for every entry and every expert, and the graphics processor is not at work
            unsafe { std::ptr::copy_nonoverlapping(k.as_ptr() as *const u8, (b.tiles.contents() as *mut u8).add(at as usize), k.len() * 32) };
            sets.push(Set { at, n: Some(k.len()), w, class });
            at += (k.len() * 32) as u64;
        }
        self.b_experts_rest(enc, il, Some(x), x_from, from, nt, &sets);
    }

    /// The experts of a stretch's `nt` tokens grouped by the graphics processor (model.metal's `egroup`): their
    /// vectors in `x` from row `x_from`, their picks in the stretch's `sel`. Only where every expert is in the arena.
    fn b_experts_gpu(&self, enc: &ComputeCommandEncoderRef, il: usize, x: &Buffer, x_from: usize, nt: usize) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, g) = (self.bt.as_ref().unwrap(), &self.g);
        let room = (b.ecap * 10 / 17 + 2).max(512);
        let eight = std::env::var("FN_TMIX8").map_or(true, |v| v != "0");
        let p = su(&[(nt * NU) as u32, il as u32, crate::arena::PG as u32, x_from as u32, room as u32, FF.div_ceil(64) as u32, N.div_ceil(64) as u32, eight as u32, NU as u32, NE as u32], &[]);
        g.small(enc, "egroup", &p, &[(&b.sel, 0), (&self.smap, 0), (&self.lay, 0), (&b.ent, 0), (&b.pos, 0), (&b.tiles, 0), (&b.grid, 0)], 1, true);
        let sets: Vec<Set> = [32usize, 16, 8].iter().enumerate().map(|(class, w)| Set { at: (class * room * 32) as u64, n: None, w: *w, class }).collect();
        self.b_experts_rest(enc, il, Some(x), x_from, 0, nt, &sets);
    }

    /// The experts' products once their entries and tiles are made (by the host or by `egroup`), then the expert
    /// every token goes through, and the sum (`eadd`) into `out`.
    #[allow(clippy::too_many_arguments)]
    fn b_experts_rest(&self, enc: &ComputeCommandEncoderRef, il: usize, x: Option<&Buffer>, x_from: usize, from: usize, nt: usize, sets: &[Set]) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, g) = (self.bt.as_ref().unwrap(), &self.g);
        let x = x.unwrap_or(&b.x);
        let l = &self.arena.layers[il];
        let t = |s: &str| format!("blk.{il}.{s}");
        let (gs, us, ds) = (self.wt(&t("ffn_gate_shexp.weight")), self.wt(&t("ffn_up_shexp.weight")), self.wt(&t("ffn_down_shexp.weight")));
        let n_ent = nt * NU;
        if sets.iter().any(|s| s.n.is_none()) {
            g.small(enc, "egather", &su(&[N as u32, n_ent as u32], &[]), &[(x, 0), (&b.ent, 0), (&b.xg, 0)], n_ent * N, false);
        }
        let gemm = |part: u32, rows: usize, cols: usize, xv: (&Buffer, usize), out: (&Buffer, usize, usize), s: &Set| match s.n {
            Some(n) => g.gemm_e(enc, &self.abuf, (&b.tiles, s.at), n, part, l.parts[part as usize].kind, rows, cols, xv, n_ent, out, s.w),
            None => g.gemm_e_ind(enc, &self.abuf, (&b.tiles, s.at), (&b.grid, ((part as usize * 3 + s.class) * 12) as u64), part, l.parts[part as usize].kind, rows, cols, xv, n_ent, out, s.w),
        };
        for (part, out) in [(0u32, (&b.gu, 0, 2 * FF)), (1, (&b.gu, FF, 2 * FF))] {
            for s in sets {
                gemm(part, FF, N, (&b.xg, N), out, s);
            }
        }
        g.small(enc, "shact", &su(&[n_ent as u32, FF as u32, 2 * FF as u32, FF as u32, 0], &[]), &[(&b.gu, 0), (&b.ea, 0)], n_ent * FF, false);
        for s in sets {
            gemm(2, N, FF, (&b.ea, FF), (&b.ye, 0, N), s);
        }
        // the expert every token goes through
        g.mvnb(enc, &[(gs, from * 2 * FF, 2 * FF), (us, from * 2 * FF + FF, 2 * FF)], (x, x_from * N, N), &b.shgu, nt);
        g.small(enc, "shact", &su(&[nt as u32, FF as u32, 2 * FF as u32, FF as u32, 0], &[]), &[(&b.shgu, (from * 2 * FF * 4) as u64), (&b.shx, (from * FF * 4) as u64)], nt * FF, false);
        g.mvnb(enc, &[(ds, from * N, N)], (&b.shx, from * FF, FF), &b.osh, nt);
        g.small(enc, "eadd", &su(&[N as u32, NU as u32, (NU + 2) as u32, nt as u32], &[]),
            &[(&b.ye, 0), (&b.pos, 0), (&b.sw, (from * (NU + 2) * 4) as u64), (&b.osh, (from * N * 4) as u64), (&b.out, (from * N * 4) as u64)], nt * N, false);
    }

    /// The n-gram block for the chunk: what each token's own rows give, for all the tokens at once, then its
    /// convolution over the tokens before it (the stretch's own and the ring's), then the ring as the stretch
    /// leaves it. (Token after token it was five orders a token: 7,495 tokens, 37,000 orders.) FN_PLE_ONE=1: so again.
    fn b_ple(&self, enc: &ComputeCommandEncoderRef, il: usize, pos0: usize, nt: usize) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, g) = (self.bt.as_ref().unwrap(), &self.g);
        let t = |s: &str| format!("blk.{il}.{s}");
        let (nk, nq, nc, kern) = (self.fb(&t("ple_norm_key.weight")), self.fb(&t("ple_norm_query.weight")), self.fb(&t("ple_norm_conv.weight")), self.fb(&t("ple_conv1d.weight")));
        let (taps, gap) = (self.sh.ple_kernel as u32, self.c.ple_gram as u32);
        if std::env::var("FN_PLE_ONE").map_or(true, |v| v != "1") {
            // the keys RW a token, the values N a token after all the stretch's keys
            let vat = b.cap * RW;
            g.mvnb(enc, &[(self.wt(&t("ple_key.weight")), 0, RW), (self.wt(&t("ple_value.weight")), vat, N)], (&b.emb, 0, N), &b.pk, nt);
            let norm = |from: &Buffer, w: &Buffer, to: &Buffer| g.small(enc, "gnormw", &su(&[N as u32, HC as u32, 0, 2, 0, 0, 0, 0, 0, HC as u32], &[self.c.eps]), &[(from, 0), (w, 0), (to, 0), (from, 0)], HC * nt, true);
            norm(&b.pk, nk, &b.pk);
            norm(&b.r, nq, &b.pq);
            g.small(enc, "plegateb", &su(&[N as u32, HC as u32, vat as u32, N as u32], &[]), &[(&b.pk, 0), (&b.pq, 0), (&b.pk, 0), (&b.pg, 0), (&b.pgate, 0)], HC * nt, true);
            // (the queries are not wanted again: their room takes the normed gated values)
            norm(&b.pg, nc, &b.pq);
            g.small(enc, "pleconvb", &su(&[RW as u32, pos0 as u32, taps, gap, PLE_RING as u32, nt as u32], &[]), &[(&b.r, 0), (&b.pg, 0), (&self.pn, 0), (kern, 0), (&b.pq, 0)], nt * RW, false);
            g.small(enc, "plering", &su(&[RW as u32, pos0 as u32, nt as u32, 0, PLE_RING as u32], &[]), &[(&b.pq, 0), (&self.pn, 0)], nt.min(PLE_RING) * RW, false);
            return;
        }
        let pkw = RW + N;
        g.mvnb(enc, &[(self.wt(&t("ple_key.weight")), 0, pkw), (self.wt(&t("ple_value.weight")), RW, pkw)], (&b.emb, 0, N), &b.pk, nt);
        let norm = |from: (&Buffer, u64), w: &Buffer, to: (&Buffer, u64), at: usize| g.small(enc, "gnormw", &su(&[N as u32, HC as u32, 0, 2, 0, at as u32, 0, 0, 0], &[self.c.eps]), &[from, (w, 0), to, from], HC, true);
        for i in 0..nt {
            let (pos, pk, rr) = (pos0 + i, (i * pkw * 4) as u64, (i * RW * 4) as u64);
            norm((&b.pk, pk), nk, (&b.pk, pk), 0);
            norm((&b.r, rr), nq, (&b.pq, rr), 0);
            g.small(enc, "plegate", &su(&[N as u32, HC as u32], &[]), &[(&b.pk, pk), (&b.pq, rr), (&b.pk, pk + (RW * 4) as u64), (&b.pg, rr), (&b.pgate, (i * 8 * 4) as u64)], HC, true);
            norm((&b.pg, rr), nc, (&self.pn, 0), (pos % PLE_RING) * RW);
            g.small(enc, "pleconv", &su(&[RW as u32, pos as u32, taps, gap, PLE_RING as u32], &[]), &[(&b.r, rr), (&b.pg, rr), (&self.pn, 0), (kern, 0)], RW, false);
        }
    }

    /// One chunk (`toks`, at most the rows there are) through every block.
    fn chunk(&mut self, toks: &[i64]) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (nt, pos0) = (toks.len(), self.toks.len());
        assert!(pos0 + nt <= self.ncap, "the conversation is as long as this was given room for");
        // the tokens' own rows and their rows of the n-gram table, read on the host; the turns of their places
        // (the cells taken in first: a picture's vectors and the places are the server's)
        let picture_rows: Vec<Option<Vec<f32>>> = toks.iter().map(|t| self.admit(*t)).collect();
        {
            let b = self.bt.as_ref().unwrap();
            let pt = |t: i64| Engine::ple_tok(&self.c, t);
            for (i, tok) in toks.iter().enumerate() {
                let e = picture_rows[i].clone().unwrap_or_else(|| rows(self.m, "token_embd.weight", *tok as usize, 1));
                for s in 0..HC {
                    put(&b.r, i * RW + s * N, &e);
                }
                let prev: Vec<Option<i64>> = (1..self.c.ple_gram).map(|back| (pos0 + i).checked_sub(back).map(|q| pt(self.toks[q]))).collect();
                let pe: Vec<f32> = ple_rows(&self.c, pt(*tok), &prev).iter().flat_map(|r| rows(self.m, "per_layer_token_embd.weight", *r, 1)).collect();
                put(&b.emb, i * N, &pe);
                put(&b.cs, i * 64, &turns(self.places[pos0 + i], self.sh.n_rot, self.sh.freq, &self.sh.sections));
            }
        }
        self.clear_flag();
        let none = vec![false; nt];
        for il in 0..self.n_layer {
            let state = self.is_state(il);
            let picks: Vec<bool> = (0..nt).map(|i| !state && self.picks_blocks(il, pos0 + i)).collect();
            let split = picks.iter().any(|p| *p);
            if std::env::var("FN_BPROF").is_ok() && !split {
                // (each kind of step in a command buffer of its own, for where a chunk's time goes)
                let mut lap = |e: &mut Engine, what: &str, f: &dyn Fn(&Engine, &ComputeCommandEncoderRef)| {
                    let g0 = e.gpu_s;
                    e.run(|e, enc| f(e, enc));
                    let d = e.gpu_s - g0;
                    match e.prof.iter_mut().find(|p| p.0 == what) {
                        Some(p) => p.1 += d,
                        None => e.prof.push((what.to_string(), d)),
                    }
                };
                if il > 0 {
                    lap(self, "the streams taking a result", &|e, enc| e.b_combine(enc, nt));
                }
                if self.has_ple(il) {
                    lap(self, "the n-gram block", &|e, enc| e.b_ple(enc, il, pos0, nt));
                }
                lap(self, "the mixes", &|e, enc| e.b_mix(enc, &format!("blk.{il}.hc_attn"), nt));
                if state {
                    lap(self, "state layers", &|e, enc| e.b_state(enc, il, pos0, nt));
                } else {
                    lap(self, "attention layers", &|e, enc| { e.b_attn_a(enc, il, pos0, nt); e.b_attn_b(enc, il, pos0, nt, &none); });
                }
                lap(self, "the streams taking a result", &|e, enc| e.b_combine(enc, nt));
                lap(self, "the mixes", &|e, enc| e.b_mix(enc, &format!("blk.{il}.hc_ffn"), nt));
                lap(self, "routers", &|e, enc| e.b_router(enc, il, nt));
            } else {
            self.run(|e, enc| {
                if il > 0 {
                    e.b_combine(enc, nt);
                }
                if e.has_ple(il) {
                    e.b_ple(enc, il, pos0, nt);
                }
                e.b_mix(enc, &format!("blk.{il}.hc_attn"), nt);
                if state {
                    e.b_state(enc, il, pos0, nt);
                } else {
                    e.b_attn_a(enc, il, pos0, nt);
                    if split {
                        return;
                    }
                    e.b_attn_b(enc, il, pos0, nt, &none);
                }
                e.b_combine(enc, nt);
                e.b_mix(enc, &format!("blk.{il}.hc_ffn"), nt);
                e.b_router(enc, il, nt);
            });
            }
            if split {
                // the indexer's choice for the tokens that have more whole blocks before them than it keeps
                for i in 0..nt {
                    if picks[i] {
                        let q = get(&self.bt.as_ref().unwrap().proj, i * PROJ + PROJ_IQ, self.sh.idx_heads * self.sh.idx_dim);
                        let mask = self.choose(il, pos0 + i, q);
                        put(&self.bt.as_ref().unwrap().mask, i * self.ncap, &mask);
                    }
                }
                self.run(|e, enc| {
                    e.b_attn_b(enc, il, pos0, nt, &picks);
                    e.b_combine(enc, nt);
                    e.b_mix(enc, &format!("blk.{il}.hc_ffn"), nt);
                    e.b_router(enc, il, nt);
                });
            }
            // the chunk's experts: in passes of as many tokens as the arena has slots for their experts
            let sel: Vec<u32> = {
                let b = self.bt.as_ref().unwrap();
                // SAFETY: the buffer holds ten numbers a token, and the graphics processor is not at work
                unsafe { std::slice::from_raw_parts(b.sel.contents() as *const u32, nt * NU) }.to_vec()
            };
            let room = self.arena.classes[self.arena.layers[il].class].n;
            let mut from = 0;
            while from < nt {
                let mut ids: Vec<u32> = Vec::new();
                let mut to = from;
                while to < nt {
                    let new: Vec<u32> = sel[to * NU..to * NU + NU].iter().filter(|e| !ids.contains(e)).cloned().collect();
                    if ids.len() + new.len() > room {
                        break;
                    }
                    ids.extend(new);
                    to += 1;
                }
                assert!(to > from, "an arena too small for one token's experts");
                let (places, missed) = self.arena.ensure(il, &ids);
                self.read_experts += missed;
                self.chunk_passes += 1;
                let grouped = self.g.gemm_on && self.by_groups;
                let mut groups: Vec<(crate::arena::Place, usize, usize)> = Vec::new();
                if grouped {
                    // the entries laid out by expert: an entry is one pick of one token
                    let mut ent: Vec<u32> = Vec::with_capacity((to - from) * NU);
                    let mut pos = vec![0u32; (to - from) * NU];
                    for (x, e) in ids.iter().enumerate() {
                        let start = ent.len();
                        for i in from..to {
                            for k in 0..NU {
                                if sel[i * NU + k] == *e {
                                    pos[(i - from) * NU + k] = ent.len() as u32;
                                    ent.push(i as u32);
                                }
                            }
                        }
                        groups.push((places[x], start, ent.len() - start));
                    }
                    let b = self.bt.as_ref().unwrap();
                    // SAFETY: the buffers hold ten numbers a token of the chunk, and the graphics processor is not at work
                    unsafe {
                        std::ptr::copy_nonoverlapping(ent.as_ptr(), b.ent.contents() as *mut u32, ent.len());
                        std::ptr::copy_nonoverlapping(pos.as_ptr(), b.pos.contents() as *mut u32, pos.len());
                    }
                } else {
                    let b = self.bt.as_ref().unwrap();
                    for i in from..to {
                        let at = |e: u32| places[ids.iter().position(|x| *x == e).unwrap()];
                        let gu: Vec<u64> = sel[i * NU..i * NU + NU].iter().flat_map(|e| [at(*e).gate, at(*e).up]).collect();
                        let dn: Vec<u64> = sel[i * NU..i * NU + NU].iter().map(|e| at(*e).down).collect();
                        // SAFETY: the buffers hold twenty and ten places a token, and the graphics processor is not at work
                        unsafe {
                            std::ptr::copy_nonoverlapping(gu.as_ptr(), (b.offs.contents() as *mut u64).add(i * (2 * NU)), 2 * NU);
                            std::ptr::copy_nonoverlapping(dn.as_ptr(), (b.doff.contents() as *mut u64).add(i * NU), NU);
                        }
                    }
                }
                let g0 = self.gpu_s;
                if grouped {
                    self.run(|e, enc| e.b_experts_g(enc, il, None, from, from, to, &groups));
                } else {
                    self.run(|e, enc| e.b_experts(enc, il, from, to));
                }
                let d = self.gpu_s - g0;
                match self.prof.iter_mut().find(|p| p.0 == "experts") {
                    Some(p) => p.1 += d,
                    None => self.prof.push(("experts".to_string(), d)),
                }
                from = to;
            }
            self.picks[il] = sel[(nt - 1) * NU..].iter().map(|e| *e as usize).collect();
        }
        self.run(|e, enc| e.b_combine(enc, nt));
    }

    /// A prompt's tokens taken in, `chunk` at a time; with `head`, the logits of what follows the last one are
    /// in `logits` after it.
    pub fn read(&mut self, toks: &[i64], chunk: usize, head: bool) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        if toks.is_empty() {
            return;
        }
        if self.mtp_owe.is_some() {
            self.mtp_settle();
        }
        if self.g.gemm_on && self.by_groups && std::env::var("FN_LM").map_or(true, |v| v != "0") {
            return self.read_lm(toks, chunk, head);
        }
        self.rows(chunk, chunk);
        let mut last = 0;
        for part in toks.chunks(chunk) {
            self.chunk(part);
            last = part.len();
        }
        // the last token's streams, in the decode path's own place for them: the head reads them there
        let r = get(&self.bt.as_ref().unwrap().r, (last - 1) * RW, RW);
        put(&self.r, 0, &r);
        if head {
            self.run(|e, enc| e.e_head(enc));
        }
    }

    /// A stretch's tokens' lists of cells written where the attention's orders read them, with room for `most`
    /// cells a token (more room is made if there was less).
    fn lists_put(&mut self, lists: &[Vec<u32>], most: usize) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let heads = self.sh.heads;
        let most = most.next_multiple_of(64);
        let b = self.bt.as_mut().unwrap();
        if b.lmax < most || b.lst.is_none() {
            b.lmax = most;
            b.lst = Some(self.g.bytes(b.cap * most * 4));
            b.scl = Some(self.g.bytes(b.cap * heads * most * 4));
        }
        let room = b.lmax;
        for (i, l) in lists.iter().enumerate() {
            assert!(l.len() <= room, "a token's cells are more than there is room for");
            // SAFETY: the buffers hold `room` cells and one count a token of the stretch, and the graphics processor is not at work
            unsafe {
                std::ptr::copy_nonoverlapping(l.as_ptr(), (b.lst.as_ref().unwrap().contents() as *mut u32).add(i * room), l.len());
                *(b.lcnt.contents() as *mut u32).add(i) = l.len() as u32;
            }
        }
    }

    /// What ends a stretch's turn in a block before its experts: the streams take the layer's result, the mix
    /// before the experts, the routers; and the stretch's streams, its vectors for the experts and its inject
    /// numbers are put by where the whole prompt's lie.
    #[allow(clippy::too_many_arguments)]
    fn lm_tail(&self, enc: &ComputeCommandEncoderRef, il: usize, c0: usize, nt: usize, ra: &Buffer, xa: &Buffer, inja: &Buffer) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (b, g) = (self.bt.as_ref().unwrap(), &self.g);
        self.b_combine(enc, nt);
        self.b_mix(enc, &format!("blk.{il}.hc_ffn"), nt);
        self.b_router(enc, il, nt);
        g.small(enc, "copyf", &su(&[0, (c0 * RW) as u32, (nt * RW) as u32], &[]), &[(&b.r, 0), (ra, 0)], nt * RW, false);
        g.small(enc, "copyf", &su(&[0, (c0 * N) as u32, (nt * N) as u32], &[]), &[(&b.x, 0), (xa, 0)], nt * N, false);
        g.small(enc, "copyf", &su(&[(b.cap * LOW) as u32, (c0 * HC) as u32, (nt * HC) as u32], &[]), &[(&b.lo, 0), (inja, 0)], nt * HC, false);
    }

    /// `read_lm` for a prompt of one stretch (`n` tokens from `pos0`) whose experts are all in the arena: every block's
    /// first part, its experts grouped on the graphics processor (`b_experts_gpu`), the streams taking their result,
    /// all in one command buffer: the host has nothing to do between a router and its experts. The same orders as
    /// read_lm's, in the same turn (the entries and tiles are the host's, made on the graphics processor), so the
    /// same results.
    #[allow(clippy::too_many_arguments)]
    fn read_one(&mut self, n: usize, pos0: usize, ra: &Buffer, xa: &Buffer, inja: &Buffer, ple_all: &[f32], cs_all: &[f32]) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (nt, p0) = (n, pos0);
        {
            let b = self.bt.as_ref().unwrap();
            if (0..self.n_layer).any(|il| self.has_ple(il)) {
                put(&b.emb, 0, &ple_all[..nt * N]);
            }
            put(&b.cs, 0, &cs_all[..nt * 64]);
        }
        if self.scan && (0..self.n_layer).any(|il| !self.is_state(il)) {
            // (every token's cells: all up to its own, the same for every attention block)
            let lists: Vec<Vec<u32>> = (0..nt).map(|i| (0..=(p0 + i) as u32).collect()).collect();
            self.lists_put(&lists, p0 + nt);
        }
        let none = vec![false; nt];
        self.run(|e, enc| {
            for il in 0..e.n_layer {
                let b = e.bt.as_ref().unwrap();
                e.g.small(enc, "copyf", &su(&[0, 0, (nt * RW) as u32], &[]), &[(ra, 0), (&b.r, 0)], nt * RW, false);
                if e.has_ple(il) {
                    e.b_ple(enc, il, p0, nt);
                }
                e.b_mix(enc, &format!("blk.{il}.hc_attn"), nt);
                if e.is_state(il) {
                    e.b_state(enc, il, p0, nt);
                } else {
                    e.b_attn_a(enc, il, p0, nt);
                    if e.scan {
                        e.b_attn_l(enc, il, p0, nt);
                    } else {
                        e.b_attn_b(enc, il, p0, nt, &none);
                    }
                }
                e.lm_tail(enc, il, 0, nt, ra, xa, inja);
                e.b_experts_gpu(enc, il, xa, 0, nt);
                let b = e.bt.as_ref().unwrap();
                e.g.small(enc, "combine", &su(&[N as u32, HC as u32, 0, 0, nt as u32], &[]), &[(ra, 0), (&b.out, 0), (inja, 0)], nt * RW, false);
                e.g.small(enc, "copyu", &su(&[((nt - 1) * NU) as u32, (il * NU) as u32, NU as u32], &[]), &[(&b.sel, 0), (&b.lsel, 0)], NU, false);
            }
        });
        let f = {
            // SAFETY: the flag is one number, and the graphics processor is not at work
            unsafe { *(self.g.flag.contents() as *const u32) }
        };
        assert!(f == 0, "an expert of block {} was not in the arena, which was said to hold every one", f.saturating_sub(1));
        self.chunk_passes += self.n_layer;
        let b = self.bt.as_ref().unwrap();
        // SAFETY: the buffer holds ten numbers a block, and the graphics processor is not at work
        let last: Vec<u32> = unsafe { std::slice::from_raw_parts(b.lsel.contents() as *const u32, self.n_layer * NU) }.to_vec();
        for il in 0..self.n_layer {
            self.picks[il] = last[il * NU..il * NU + NU].iter().map(|e| *e as usize).collect();
        }
    }

    /// (A study: `toks` read as `read_one` reads a stretch, every kind of step in a command buffer of its own; the
    /// graphics processor's ms by kind. The conversation goes on from them.)
    pub fn prof_few(&mut self, toks: &[i64]) -> Vec<(String, f64)> {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (nt, p0) = (toks.len(), self.toks.len());
        self.rows(nt.max(16), nt.max(16));
        let (ra, xa, inja) = (self.g.bytes(nt * RW * 4), self.g.bytes(nt * N * 4), self.g.bytes(nt * HC * 4));
        for (i, tok) in toks.iter().enumerate() {
            let e = self.admit(*tok).unwrap_or_else(|| rows(self.m, "token_embd.weight", *tok as usize, 1));
            for s in 0..HC {
                put(&ra, i * RW + s * N, &e);
            }
        }
        {
            let b = self.bt.as_ref().unwrap();
            let mut ple: Vec<f32> = Vec::new();
            let mut cs: Vec<f32> = Vec::new();
            for i in 0..nt {
                let at = p0 + i;
                let pt = |t: i64| Engine::ple_tok(&self.c, t);
                let prev: Vec<Option<i64>> = (1..self.c.ple_gram).map(|back| at.checked_sub(back).map(|q| pt(self.toks[q]))).collect();
                ple.extend(ple_rows(&self.c, pt(self.toks[at]), &prev).iter().flat_map(|r| rows(self.m, "per_layer_token_embd.weight", *r, 1)));
                let c0 = cs.len();
                cs.extend(turns(self.places[at], self.sh.n_rot, self.sh.freq, &self.sh.sections));
                cs.resize(c0 + 64, 0.0);
            }
            put(&b.emb, 0, &ple);
            put(&b.cs, 0, &cs);
        }
        let lists: Vec<Vec<u32>> = (0..nt).map(|i| (0..=(p0 + i) as u32).collect()).collect();
        self.lists_put(&lists, p0 + nt);
        let mut by: Vec<(String, f64)> = Vec::new();
        self.clear_flag();
        let n = self.n_layer;
        // (every block's steps of one kind in one command buffer, the best of five: what the kind costs the pass
        // without a hand-over between; the conversation's state is spoilt by it)
        let mut kind = |e: &mut Engine, what: &str, f: &dyn Fn(&Engine, &ComputeCommandEncoderRef)| {
            let best = (0..5).map(|_| { e.clear_flag(); e.g.run(|enc| f(e, enc)) }).fold(f64::MAX, f64::min) * 1e3;
            by.push((what.to_string(), best));
        };
        kind(self, "copies (3 a block)", &|e, enc| for _ in 0..n {
            let b = e.bt.as_ref().unwrap();
            e.g.small(enc, "copyf", &su(&[0, 0, (nt * RW) as u32], &[]), &[(&ra, 0), (&b.r, 0)], nt * RW, false);
            e.g.small(enc, "copyf", &su(&[0, 0, (nt * RW) as u32], &[]), &[(&b.r, 0), (&ra, 0)], nt * RW, false);
            e.g.small(enc, "copyf", &su(&[0, 0, (nt * N) as u32], &[]), &[(&b.x, 0), (&xa, 0)], nt * N, false);
        });
        kind(self, "mixes (2 a block)", &|e, enc| for il in 0..n { e.b_mix(enc, &format!("blk.{il}.hc_attn"), nt); e.b_mix(enc, &format!("blk.{il}.hc_ffn"), nt); });
        kind(self, "state layers", &|e, enc| for il in 0..n { if e.is_state(il) { e.b_state(enc, il, p0, nt); } });
        kind(self, "attention: products", &|e, enc| for il in 0..n { if !e.is_state(il) { e.b_attn_a(enc, il, p0, nt); } });
        kind(self, "attention: over the cells", &|e, enc| for il in 0..n { if !e.is_state(il) { e.b_attn_l(enc, il, p0, nt); } });
        kind(self, "combines (2 a block)", &|e, enc| for _ in 0..n { e.b_combine(enc, nt); let b = e.bt.as_ref().unwrap(); e.g.small(enc, "combine", &su(&[N as u32, HC as u32, 0, 0, nt as u32], &[]), &[(&ra, 0), (&b.out, 0), (&inja, 0)], nt * RW, false); });
        kind(self, "routers", &|e, enc| for il in 0..n { e.b_router(enc, il, nt); });
        kind(self, "experts", &|e, enc| for il in 0..n { e.b_experts_gpu(enc, il, &xa, 0, nt); });
        kind(self, "the n-gram block", &|e, enc| for il in 0..n { if e.has_ple(il) { e.b_ple(enc, il, p0, nt); } });
        kind(self, "the head (last row)", &|e, enc| { e.g.small(enc, "copyf", &su(&[((nt - 1) * RW) as u32, 0, RW as u32], &[]), &[(&ra, 0), (&e.r, 0)], RW, false); e.e_head(enc); });
        let empty = self.g.run(|_| {}) * 1e3;
        by.push(("(an empty command buffer)".to_string(), empty));
        by
    }

    /// A prompt read a block at a time: all its tokens through block 0, then all through block 1, and so on (in
    /// stretches of `cap` tokens, each block's recurrences going on from one stretch to the next). A block's
    /// experts are then wanted once for the whole prompt: each is read from the SSD once at most, where a prompt
    /// read chunk by chunk through all the blocks had every chunk bring its experts in again (866 tokens: 90 GB
    /// read), and an expert's matrices are multiplied with more tokens at a time. After a block's experts, what
    /// the prompt's last tokens picked is kept in the arena before the rest, since the reply goes on from them.
    pub fn read_lm(&mut self, toks: &[i64], cap: usize, head: bool) {
        #[allow(unused_variables)]
        let Dm { N, HC, RW, LOW, PROJ, FF, LOG, NE, NU, PROJ_Z, PROJ_ALPHA, PROJ_BETA, PROJ_K, PROJ_V, PROJ_IQ, PROJ_IK } = self.dm;
        let (n, pos0) = (toks.len(), self.toks.len());
        assert!(pos0 + n <= self.ncap, "the conversation is as long as this was given room for");
        // (a prompt of FN_AHEAD tokens or more — 2,500 unless said, 0: never — has every block's experts read ahead)
        let ahead = std::env::var("FN_AHEAD").ok().and_then(|v| v.parse::<usize>().ok()).map_or(n >= 2500, |a| a > 0 && n >= a);
        // A shorter prompt in four stretches or so (FN_PIPE=0: in as few as `cap` allows): a stretch's experts are
        // asked for as soon as its routers have picked them and read while the next stretches' first part is
        // worked out, where one stretch had the graphics processor wait for all of a block's reads (866 tokens:
        // 1 s of its work beside 2.5 s of reading).
        // (an arena with room for every expert of every block reads each once: then one stretch, whose products
        // have more groups to keep the graphics processor busy — 866 tokens on the M3 Ultra: 459 tok/s in four
        // stretches, 581 in one)
        let all_held = self.arena.classes.iter().all(|c| c.n >= NE * c.layers);
        let pipe = !ahead && std::env::var("FN_PIPE").map_or(!all_held, |v| v != "0");
        let parts = std::env::var("FN_PIPE_PARTS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|p| *p > 0).unwrap_or(4);
        let cap = if pipe { cap.min(n.div_ceil(parts).next_multiple_of(64).max(128)) } else { cap };
        let cap = cap.min(n).max(1);
        // the experts of up to `ecap` tokens at once: an expert's matrices are then multiplied with more of its
        // tokens' vectors at a time, while the blocks' first parts keep their stretches (the attention's lists
        // grow with a stretch). FN_ESTRETCH; unsaid: 8,192 where the arena holds every expert, else `cap`. On the
        // M3 Ultra, 7,495 tokens: the experts 4.7 s → 3.9, 646 tok/s → 701.
        let ecap = std::env::var("FN_ESTRETCH").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(if all_held { 8192 } else { 0 }).max(cap).min(n);
        self.rows(cap, ecap);
        let cap = self.bt.as_ref().unwrap().cap.min(cap);
        let (ra, xa, inja) = (self.g.bytes(n * RW * 4), self.g.bytes(n * N * 4), self.g.bytes(n * HC * 4));
        if !self.scan {
            // (a stretch's scores: for every token and head a number for every cell there may be by the stretch's
            // end — the way without the fused kernels only: every stretch goes by lists of cells with them)
            let want = cap * self.sh.heads * (pos0 + n).next_multiple_of(64) * 4;
            let b = self.bt.as_mut().unwrap();
            if b.scb.as_ref().map_or(true, |s| (s.length() as usize) < want) {
                b.scb = Some(self.g.bytes(want));
            }
        }
        let (mut sel_all, mut sw_all) = (vec![0u32; n * NU], vec![0f32; n * (NU + 2)]);
        // (the tokens' own rows, kept for the drafting block where it follows the conversation)
        let erows = self.mtp_live().then(|| self.g.bytes(n * N * 4));
        for (i, tok) in toks.iter().enumerate() {
            let e = self.admit(*tok).unwrap_or_else(|| rows(self.m, "token_embd.weight", *tok as usize, 1));
            for s in 0..HC {
                put(&ra, i * RW + s * N, &e);
            }
            if let Some(er) = &erows {
                put(er, i * N, &e);
            }
        }
        self.clear_flag();
        // the prompt's rows of the n-gram table, read once (they are the tokens' own, the same for every block that
        // has an n-gram block) and on several threads, a token's rows being its own: 7,495 tokens, 0.13 s → 0.01
        let ple_all: Vec<f32> = if (0..self.n_layer).any(|il| self.has_ple(il)) {
            let mut v = vec![0f32; n * N];
            let per = n.div_ceil(std::thread::available_parallelism().map_or(8, |c| c.get()).min(16)).max(1);
            let (c, m, all) = (&self.c, self.m, &self.toks);
            std::thread::scope(|sc| {
                for (w, part) in v.chunks_mut(per * N).enumerate() {
                    sc.spawn(move || {
                        for (k, o) in part.chunks_mut(N).enumerate() {
                            let at = pos0 + w * per + k;
                            let pt = |t: i64| Engine::ple_tok(c, t);
                            let prev: Vec<Option<i64>> = (1..c.ple_gram).map(|back| at.checked_sub(back).map(|q| pt(all[q]))).collect();
                            let pe: Vec<f32> = ple_rows(c, pt(all[at]), &prev).iter().flat_map(|r| rows(m, "per_layer_token_embd.weight", *r, 1)).collect();
                            o.copy_from_slice(&pe);
                        }
                    });
                }
            });
            v
        } else {
            Vec::new()
        };
        // and the turns of the cells' places, the same for every attention block
        let mut cs_all: Vec<f32> = Vec::with_capacity(n * 64);
        for i in 0..n {
            let at = cs_all.len();
            cs_all.extend(turns(self.places[pos0 + i], self.sh.n_rot, self.sh.freq, &self.sh.sections));
            cs_all.resize(at + 64, 0.0);
        }
        // Every expert of every block in the arena and the prompt in one stretch with no token the indexer picks
        // blocks for: the whole prompt in one command buffer, the experts grouped by the graphics processor
        // (FN_EGPU=0: block by block through the host, as below).
        let one = std::env::var("FN_EGPU").map_or(true, |v| v != "0") && std::env::var("FN_BPROF").is_err()
            && all_held && self.arena.held() >= NE * self.n_layer && self.arena.flying_len() == 0 && n <= cap
            && self.tile_wide.is_none() && std::env::var("FN_TMIX").map_or(true, |v| v != "0")
            && (0..self.n_layer).all(|il| self.is_state(il) || !self.picks_blocks(il, pos0 + n - 1));
        if one {
            self.read_one(n, pos0, &ra, &xa, &inja, &ple_all, &cs_all);
            if let Some(er) = &erows {
                self.mtp_read(pos0, n, &ra, er);
            }
            let r = get(&ra, (n - 1) * RW, RW);
            put(&self.r, 0, &r);
            if head {
                self.run(|e, enc| e.e_head(enc));
            }
            return;
        }
        let mut keep: Vec<Vec<u32>> = Vec::new();
        for il in 0..self.n_layer {
            let state = self.is_state(il);
            let mut asked: Vec<u32> = Vec::new();
            for c0 in (0..n).step_by(cap) {
                let (nt, p0) = (cap.min(n - c0), pos0 + c0);
                {
                    // what the host reads for the stretch: the n-gram table's rows, the turns of the tokens' places
                    let b = self.bt.as_ref().unwrap();
                    if self.has_ple(il) {
                        put(&b.emb, 0, &ple_all[c0 * N..(c0 + nt) * N]);
                    }
                    if !state {
                        put(&b.cs, 0, &cs_all[c0 * 64..(c0 + nt) * 64]);
                    }
                }
                let picks: Vec<bool> = (0..nt).map(|i| !state && self.picks_blocks(il, p0 + i)).collect();
                let split = picks.iter().any(|p| *p);
                let none = vec![false; nt];
                // an attention stretch whose tokens all look at every cell before them: their lists are known
                // before anything is worked out (a stretch the indexer chooses for: after its keys, below)
                let by_lists = self.scan && !state && !split;
                if by_lists {
                    let lists: Vec<Vec<u32>> = (0..nt).map(|i| (0..=(p0 + i) as u32).collect()).collect();
                    self.lists_put(&lists, p0 + nt);
                }
                let (rb, xb, ib) = (&ra, &xa, &inja);
                let g_before = self.gpu_s;
                if std::env::var("FN_BPROF").map_or(false, |v| v == "2") && state {
                    // (a state block's steps each in a command buffer of its own, for where its time goes)
                    let mut lap = |e: &mut Engine, what: &str, f: &dyn Fn(&Engine, &ComputeCommandEncoderRef)| {
                        let g0 = e.gpu_s;
                        e.run(|e, enc| f(e, enc));
                        let d = e.gpu_s - g0;
                        match e.prof.iter_mut().find(|p| p.0 == what) {
                            Some(p) => p.1 += d,
                            None => e.prof.push((what.to_string(), d)),
                        }
                    };
                    lap(self, "  copies in", &|e, enc| { let b = e.bt.as_ref().unwrap(); e.g.small(enc, "copyf", &su(&[(c0 * RW) as u32, 0, (nt * RW) as u32], &[]), &[(rb, 0), (&b.r, 0)], nt * RW, false); });
                    if self.has_ple(il) {
                        lap(self, "  the n-gram block", &|e, enc| e.b_ple(enc, il, p0, nt));
                    }
                    lap(self, "  the mix before the layer", &|e, enc| e.b_mix(enc, &format!("blk.{il}.hc_attn"), nt));
                    lap(self, "  the state layer", &|e, enc| e.b_state(enc, il, p0, nt));
                    lap(self, "  the streams taking the layer's result", &|e, enc| e.b_combine(enc, nt));
                    lap(self, "  the mix before the experts", &|e, enc| e.b_mix(enc, &format!("blk.{il}.hc_ffn"), nt));
                    lap(self, "  the routers", &|e, enc| e.b_router(enc, il, nt));
                    lap(self, "  copies out", &|e, enc| {
                        let b = e.bt.as_ref().unwrap();
                        e.g.small(enc, "copyf", &su(&[0, (c0 * RW) as u32, (nt * RW) as u32], &[]), &[(&b.r, 0), (rb, 0)], nt * RW, false);
                        e.g.small(enc, "copyf", &su(&[0, (c0 * N) as u32, (nt * N) as u32], &[]), &[(&b.x, 0), (xb, 0)], nt * N, false);
                        e.g.small(enc, "copyf", &su(&[(b.cap * LOW) as u32, (c0 * HC) as u32, (nt * HC) as u32], &[]), &[(&b.lo, 0), (ib, 0)], nt * HC, false);
                    });
                } else {
                self.run(|e, enc| {
                    let b = e.bt.as_ref().unwrap();
                    e.g.small(enc, "copyf", &su(&[(c0 * RW) as u32, 0, (nt * RW) as u32], &[]), &[(rb, 0), (&b.r, 0)], nt * RW, false);
                    if e.has_ple(il) {
                        e.b_ple(enc, il, p0, nt);
                    }
                    e.b_mix(enc, &format!("blk.{il}.hc_attn"), nt);
                    if state {
                        e.b_state(enc, il, p0, nt);
                    } else {
                        e.b_attn_a(enc, il, p0, nt);
                        if split {
                            return;
                        }
                        if by_lists {
                            e.b_attn_l(enc, il, p0, nt);
                        } else {
                            e.b_attn_b(enc, il, p0, nt, &none);
                        }
                    }
                    e.lm_tail(enc, il, c0, nt, rb, xb, ib);
                });
                }
                if split && self.scan {
                    // the indexer's choice for the tokens that have more whole blocks before them than it keeps: a
                    // list of cells a token (those it keeps whole: every cell up to their own)
                    let maxc = (self.top_blocks + 1) * self.sh.ratios[il] as usize;
                    let qw = self.sh.idx_heads * self.sh.idx_dim;
                    let qs: Vec<Vec<f32>> = (0..nt).map(|i| if picks[i] { get(&self.bt.as_ref().unwrap().proj, i * PROJ + PROJ_IQ, qw) } else { Vec::new() }).collect();
                    let lists = self.choose_lists(il, p0, &qs, &picks);
                    self.lists_put(&lists, maxc);
                    self.run(|e, enc| {
                        e.b_attn_l(enc, il, p0, nt);
                        e.lm_tail(enc, il, c0, nt, rb, xb, ib);
                    });
                } else if split {
                    // (the way without the fused kernels: a mask over every cell, a token at a time)
                    for i in 0..nt {
                        if picks[i] {
                            let q = get(&self.bt.as_ref().unwrap().proj, i * PROJ + PROJ_IQ, self.sh.idx_heads * self.sh.idx_dim);
                            let mask = self.choose(il, p0 + i, q);
                            put(&self.bt.as_ref().unwrap().mask, i * self.ncap, &mask);
                        }
                    }
                    self.run(|e, enc| {
                        e.b_attn_b(enc, il, p0, nt, &picks);
                        e.lm_tail(enc, il, c0, nt, rb, xb, ib);
                    });
                }
                {
                    // (where the time before the experts goes, by the kind of block)
                    let (what, d) = (if state { "state blocks before their experts" } else if split { "attention blocks (chosen cells) before their experts" } else { "attention blocks before their experts" }, self.gpu_s - g_before);
                    match self.prof.iter_mut().find(|p| p.0 == what) {
                        Some(p) => p.1 += d,
                        None => self.prof.push((what.to_string(), d)),
                    }
                }
                let b = self.bt.as_ref().unwrap();
                // SAFETY: the buffers hold ten picks and twelve shares a token of the stretch, and the graphics processor is not at work
                unsafe {
                    std::ptr::copy_nonoverlapping(b.sel.contents() as *const u32, sel_all.as_mut_ptr().add(c0 * NU), nt * NU);
                    std::ptr::copy_nonoverlapping(b.sw.contents() as *const f32, sw_all.as_mut_ptr().add(c0 * (NU + 2)), nt * (NU + 2));
                }
                if pipe {
                    // the stretch's experts asked for now, while there is room for all the block's so far at once
                    // (those of an earlier stretch must still be there when their turn comes)
                    let mut ids: Vec<u32> = sel_all[c0 * NU..(c0 + nt) * NU].to_vec();
                    ids.sort_unstable();
                    ids.dedup();
                    ids.retain(|e| !asked.contains(e));
                    if asked.len() + ids.len() <= self.arena.classes[self.arena.layers[il].class].n {
                        self.read_experts += self.arena.prefetch(il, &ids);
                        asked.extend(ids);
                    }
                }
            }
            // the block's experts, for all the prompt's tokens: what the last tokens picked in the blocks before
            // is the last to be given up for them
            for (l, ids) in keep.iter().enumerate() {
                self.arena.touch(l, ids);
            }
            let room = self.arena.classes[self.arena.layers[il].class].n;
            if ahead {
                // A long prompt picks nearly every expert of a block. All it picked of this block are made sure
                // of once (most were read ahead while the block before was at work), and the next block's are
                // asked for now: they are read while this block's experts and the next block's first part are
                // worked out, where the graphics processor waited for every block's reads before.
                let mut all: Vec<u32> = sel_all.clone();
                all.sort_unstable();
                all.dedup();
                if all.len() <= room {
                    let (_, missed) = self.arena.ensure(il, &all);
                    self.read_experts += missed;
                }
                if il + 1 < self.n_layer {
                    let (ca, cb) = (self.arena.layers[il].class, self.arena.layers[il + 1].class);
                    // (only into slots this block's own experts do not want: a block of the same size of slot as the
                    // next one leaves what its experts do not take, and nothing where it has to go through them in
                    // passes; slots still being read into are not counted on)
                    let free = if ca != cb { self.arena.classes[cb].n } else if all.len() <= room { room - all.len() } else { 0 };
                    let want: Vec<u32> = (0..(NE as u32).min(free.saturating_sub(self.arena.flying_len()) as u32)).collect();
                    self.read_experts += self.arena.prefetch(il + 1, &want);
                }
            }
            // The block's passes, worked out before any is run: a pass is the tokens of a stretch whose experts fit
            // in the arena together. Where all the block's experts fit at once, a stretch is one pass. Where they
            // do not (a slot size with few slots), a pass takes half the room at most, and the next pass's experts
            // are asked for while this one's are multiplied: they go into the other half, so nothing in use is
            // given up, and the graphics processor does not wait for them.
            let fit_all = {
                let mut all: Vec<u32> = sel_all.clone();
                all.sort_unstable();
                all.dedup();
                all.len() <= room
            };
            let limit = if fit_all { room } else { (room / 2).max(10) };
            let mut passes: Vec<(usize, usize, usize, Vec<u32>)> = Vec::new();
            for c0 in (0..n).step_by(ecap) {
                let nt = ecap.min(n - c0);
                let sel = &sel_all[c0 * NU..(c0 + nt) * NU];
                let mut from = 0;
                while from < nt {
                    let mut ids: Vec<u32> = Vec::new();
                    let mut have = [false; 512];
                    let mut to = from;
                    while to < nt {
                        let new: Vec<u32> = sel[to * NU..to * NU + NU].iter().filter(|e| !have[**e as usize]).cloned().collect();
                        if ids.len() + new.len() > limit {
                            break;
                        }
                        for e in &new {
                            have[*e as usize] = true;
                        }
                        ids.extend(new);
                        to += 1;
                    }
                    assert!(to > from, "an arena too small for one token's experts");
                    passes.push((c0, from, to, ids));
                    from = to;
                }
            }
            for pi in 0..passes.len() {
                let (c0, from, to) = (passes[pi].0, passes[pi].1, passes[pi].2);
                let nt = ecap.min(n - c0);
                let sel = &sel_all[c0 * NU..(c0 + nt) * NU];
                if from == 0 {
                    put(&self.bt.as_ref().unwrap().sw, 0, &sw_all[c0 * (NU + 2)..(c0 + nt) * (NU + 2)]);
                }
                let (places, missed) = self.arena.ensure(il, &passes[pi].3);
                self.read_experts += missed;
                self.chunk_passes += 1;
                if !fit_all && pi + 1 < passes.len() {
                    self.read_experts += self.arena.prefetch(il, &passes[pi + 1].3);
                }
                let ids = &passes[pi].3;
                let mut ent: Vec<u32> = Vec::with_capacity((to - from) * NU);
                let mut pos = vec![0u32; (to - from) * NU];
                let mut groups: Vec<(crate::arena::Place, usize, usize)> = Vec::new();
                let mut of: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 512];
                for i in from..to {
                    for k in 0..NU {
                        of[sel[i * NU + k] as usize].push((i, k));
                    }
                }
                for (x, e) in ids.iter().enumerate() {
                    let start = ent.len();
                    for (i, k) in &of[*e as usize] {
                        pos[(i - from) * NU + k] = ent.len() as u32;
                        ent.push((c0 + i) as u32);
                    }
                    groups.push((places[x], start, ent.len() - start));
                }
                {
                    let b = self.bt.as_ref().unwrap();
                    // SAFETY: the buffers hold ten numbers a token of the stretch, and the graphics processor is not at work
                    unsafe {
                        std::ptr::copy_nonoverlapping(ent.as_ptr(), b.ent.contents() as *mut u32, ent.len());
                        std::ptr::copy_nonoverlapping(pos.as_ptr(), b.pos.contents() as *mut u32, pos.len());
                    }
                }
                let (rb, xb, ib) = (&ra, &xa, &inja);
                let g0 = self.gpu_s;
                self.run(|e, enc| {
                    e.b_experts_g(enc, il, Some(xb), c0 + from, from, to, &groups);
                    // and the streams take the experts' result
                    let b = e.bt.as_ref().unwrap();
                    e.g.small(enc, "combine", &su(&[N as u32, HC as u32, 0, 0, (to - from) as u32], &[]),
                        &[(rb, ((c0 + from) * RW * 4) as u64), (&b.out, (from * N * 4) as u64), (ib, ((c0 + from) * HC * 4) as u64)], (to - from) * RW, false);
                });
                let d = self.gpu_s - g0;
                match self.prof.iter_mut().find(|p| p.0 == "experts") {
                    Some(p) => p.1 += d,
                    None => self.prof.push(("experts".to_string(), d)),
                }
            }
            let last = n.saturating_sub(64);
            let mut recent: Vec<u32> = sel_all[last * NU..].to_vec();
            recent.sort_unstable();
            recent.dedup();
            keep.push(recent);
            self.picks[il] = sel_all[(n - 1) * NU..].iter().map(|e| *e as usize).collect();
        }
        self.arena.settle_all();
        // (the first blocks' last: a prompt that follows wants the first blocks' experts first, so they are the
        // last given up)
        for (l, ids) in keep.iter().enumerate().rev() {
            self.arena.touch(l, ids);
        }
        if let Some(er) = &erows {
            self.mtp_read(pos0, n, &ra, er);
        }
        // the last token's streams, in the decode path's own place for them: the head reads them there
        let r = get(&ra, (n - 1) * RW, RW);
        put(&self.r, 0, &r);
        if head {
            self.run(|e, enc| e.e_head(enc));
        }
    }
}
