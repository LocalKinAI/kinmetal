//! Flash-Next whole, a token at a time, on the graphics processor: kernels.metal's products and model.metal's
//! other steps put together as flashnext's reference puts them (refmodel.rs, whole.rs), with the routed experts
//! in the arena. After each block's router the picks come to the host, which brings in the experts that are
//! not there and tells the experts' orders where they lie: a command buffer a stretch between two such
//! hand-overs. One conversation; nothing batched, no drafts.
use crate::arena::Arena;
use crate::gpu::{Gpu, Wt, S};
use flashnext::gguf::Model;
use flashnext::refmodel::{ple_rows, rows, whole, Cfg};
use flashnext::whole::{rope, Shape};
use metal::{Buffer, ComputeCommandEncoderRef};
use std::collections::HashMap;

pub struct Engine<'a> {
    pub m: &'a Model,
    pub g: Gpu,
    pub c: Cfg,
    pub sh: Shape,
    pub(crate) w: HashMap<String, Wt>,
    pub(crate) f: HashMap<String, Buffer>,
    pub arena: Arena,
    pub(crate) abuf: Buffer,
    pub n_layer: usize,
    pub n_vocab: usize,
    /// positions a conversation has room for
    pub ncap: usize,
    /// which state layer (of those there are) a block is, or which attention layer
    pub state_of: Vec<Option<usize>>,
    pub attn_of: Vec<Option<usize>>,
    // what a token's steps read and write (all floats)
    pub r: Buffer,
    pub(crate) xn: Buffer,
    pub lo: Buffer,
    pub(crate) gt: Buffer,
    pub x: Buffer,
    pub proj: Buffer,
    pub(crate) act: Buffer,
    pub(crate) qk: Buffer,
    pub(crate) att: Buffer,
    pub(crate) fin: Buffer,
    pub out: Buffer,
    pub(crate) hist: Buffer,
    pub st: Buffer,
    pub q: Buffer,
    pub(crate) sc: Buffer,
    pub(crate) mask: Buffer,
    pub cs: Buffer,
    pub(crate) gated: Buffer,
    pub pre: Buffer,
    pub log: Buffer,
    pub(crate) eact: Buffer,
    pub sw: Buffer,
    pub(crate) offs: Buffer,
    pub(crate) doff: Buffer,
    pub emb: Buffer,
    pub(crate) pk: Buffer,
    pub(crate) pq: Buffer,
    pub(crate) pg: Buffer,
    pub pgate: Buffer,
    pub(crate) pn: Buffer,
    pub logits: Buffer,
    pub kc: Vec<Buffer>,
    pub vc: Vec<Buffer>,
    pub(crate) ikc: Vec<Buffer>,
    // the conversation
    pub toks: Vec<i64>,
    pub(crate) pooled: Vec<Vec<Vec<f32>>>,
    /// blocks of pooled keys a token looks through whole before the indexer picks among them
    pub top_blocks: usize,
    pub masked_tokens: usize,
    /// the experts the last token picked, a block's likeliest first
    pub picks: Vec<Vec<usize>>,
    // where the time went, in seconds, since `clock` was last called
    pub gpu_s: f64,
    pub buffers: usize,
    pub read_experts: usize,
    /// the ten experts each block picked (the graphics processor's own router writes them), the map
    /// (layer, expert) -> slot it looks them up in, and where each layer's slots lie (model.metal's Lay)
    pub(crate) sel: Buffer,
    pub(crate) smap: Buffer,
    pub(crate) lay: Buffer,
    /// the routers on the host, a command buffer a block, as the first assembly had it (FN_HANDOVER=1)
    pub by_host: bool,
    /// blocks to a command buffer when the routers are the graphics processor's (FN_CHUNK; 6: on the M5 Max the
    /// Python prompt wrote 35.8 tok/s with 6, 33.4 with 8; the Chinese one 34.9 with 4, 35.3 with 8, 31.7 with 16,
    /// 23.6 with all 48 in one)
    pub chunk: usize,
    /// the last token written found an expert missing: the next one goes six blocks to a buffer again
    missed_last: bool,
    /// a token's small orders put into their neighbours where the result is the same to the bit (FN_FUSE)
    pub(crate) fuse: bool,
    /// the kernel that norms a stream: gnormw, or gnorm as the first assembly had it (FN_GNORM=old)
    pub(crate) wide_norm: &'static str,
    /// the graphics processor kept at work while experts are read (FN_IDLE=0: left to rest)
    pub(crate) keep_busy: bool,
    pub(crate) idle_out: Buffer,
    /// what a prompt's chunk reads and writes (batch.rs), made when the first prompt is read in chunks
    pub(crate) bt: Option<crate::batch::Rows>,
    /// the passes the chunks' experts took (one a layer of a chunk, and more where the arena has too few slots)
    pub chunk_passes: usize,
    /// a prompt's routed experts are multiplied by groups (batch.rs's b_experts_g) unless FN_EGROUP=0
    pub(crate) by_groups: bool,
    /// a prompt's state layers go through a stretch's tokens in a few orders (FN_SCAN=0: four a token)
    pub(crate) scan: bool,
    /// The indexer's choice for a token written, on the graphics processor (FN_DCHOOSE=host: the host's, a
    /// hand-over each attention block): the pooled keys of every attention block (`ipk`, a key a block), the
    /// turns of the blocks' first places (`pcs`, rows made so far: `pcs_n`), how many blocks each has pooled
    /// (`gpu_pooled`), the blocks' scores, and the chosen cells (`dlist`, `dcnt`, room `dmaxc`) with their scores
    pub(crate) gpu_choose: bool,
    pub(crate) ipk: Vec<Buffer>,
    pub(crate) pcs: Buffer,
    pub(crate) pcs_n: usize,
    pub(crate) gpu_pooled: Vec<usize>,
    pub(crate) isc: Buffer,
    pub(crate) dlist: Buffer,
    pub(crate) dcnt: Buffer,
    pub(crate) dscl: Buffer,
    pub(crate) dmaxc: usize,
    /// a written token's attention in pieces of 64 cells (`dattn`, `dcomb`): the pieces' partial results; for
    /// the chosen cells, and for every cell of a token the indexer lets look at all (FN_DATT_ALL=0: there the
    /// group a head and cell of before). Measured on the M5 Max after a prompt of 3,568 / 7,495 tokens: 28.9 /
    /// 28.2 tok/s before, 36.2 / 35.4 after; the same 300 tokens written either way on all five prompts tried.
    pub(crate) dpo: Buffer,
    pub(crate) dpml: Buffer,
    pub(crate) datt: bool,
    pub(crate) datt_all: bool,
    /// tiles of 32 entries or of 16 (FN_TILE=32 or 16; unsaid: 32 for a stretch of 1,024 tokens or more, where an
    /// expert has that many tokens, else 16)
    pub(crate) tile_wide: Option<usize>,
    /// seconds of the graphics processor by kind of step, while prompts were read in chunks (FN_BPROF: every kind; else the experts only)
    pub prof: Vec<(String, f64)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Start,
    /// an attention block whose projections are made and whose mask the host has just written
    AfterProj,
    /// a block whose router has run: its experts have just been brought in
    AtRoute,
}

/// What a conversation has kept after so many tokens (`Engine::mark`).
pub struct Mark {
    pub at: usize,
    st: Vec<u8>,
    hist: Vec<u8>,
    pn: Vec<u8>,
}

pub(crate) fn su(u: &[u32], f: &[f32]) -> S {
    let mut s = S::default();
    s.u[..u.len()].copy_from_slice(u);
    s.f[..f.len()].copy_from_slice(f);
    s
}

pub fn put(b: &Buffer, at: usize, v: &[f32]) {
    // SAFETY: the caller's place lies within the buffer, and the graphics processor is not at work
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), (b.contents() as *mut f32).add(at), v.len()) };
}
pub fn get(b: &Buffer, at: usize, n: usize) -> Vec<f32> {
    // SAFETY: as above
    unsafe { std::slice::from_raw_parts((b.contents() as *const f32).add(at), n) }.to_vec()
}

pub(crate) const PROJ_Z: usize = 10240;
pub(crate) const PROJ_ALPHA: usize = 16384;
pub(crate) const PROJ_BETA: usize = 16432;
pub(crate) const PROJ_K: usize = 12288;
pub(crate) const PROJ_V: usize = 12800;
pub(crate) const PROJ_IQ: usize = 13312;
pub(crate) const PROJ_IK: usize = 13824;
pub(crate) const PLE_RING: usize = 10;

impl<'a> Engine<'a> {
    pub fn new(m: &'a Model, g: Gpu, arena_bytes: u64, readers: usize, ncap: usize) -> Engine<'a> {
        let (c, sh) = (Cfg::of(m), Shape::of(m));
        let n_layer = m.uint("qwen4exp.block_count").unwrap() as usize;
        let (n, hc, d) = (c.n_embd, c.hc, c.state);
        assert!(n == 2560 && hc == 4 && d == 128 && c.conv == 4 && sh.head == 256 && sh.n_rot == 64 && c.n_used == 10 && sh.idx_dim == 128, "sizes this was not written for");
        let (mut w, mut f) = (HashMap::new(), HashMap::new());
        for t in &m.tensors {
            if t.name.contains("_exps.") || t.name == "per_layer_token_embd.weight" || t.name == "token_embd.weight" {
                continue;
            }
            let product = (t.dims.len() == 2 || t.name.ends_with("gate_inp_shexp.weight")) && t.dims[0] % 32 == 0;
            if product {
                w.insert(t.name.clone(), g.wrap(m, t));
            } else {
                // norms, biases, the kernels of four taps: few numbers, kept as floats
                f.insert(t.name.clone(), g.floats(&whole(m, &t.name)));
            }
        }
        let mut arena = Arena::new(Some(&g.dev), m, arena_bytes, readers);
        let abuf = arena.buf.clone().unwrap();
        // (where every expert has room, a prompt's products by kernels built for one kind of weight each, the
        // same arithmetic with nothing to decide in the loop: the M3 Ultra's 385 / 672 / 866-token prompts
        // 610 → 628, 683 → 702, 715 → 733 tok/s; on the laptop they gave nothing and cost a second at the first
        // prompt. FN_KIND=1 or 0 says.)
        let mut g = g;
        if std::env::var("FN_KIND").is_err() && arena.classes.iter().all(|c| c.n >= 512 * c.layers) {
            g.by_kind = true;
        }
        // the map the graphics processor's router looks experts up in (kept by the arena as it brings experts in
        // and gives them up), and each layer's places
        let (sel, smap, lay) = (g.bytes(n_layer * 10 * 4), g.bytes(n_layer * 512 * 4), g.bytes(n_layer * 96));
        // SAFETY: the buffers were made that long
        unsafe {
            std::slice::from_raw_parts_mut(smap.contents() as *mut u32, n_layer * 512).fill(u32::MAX);
            let into = std::slice::from_raw_parts_mut(lay.contents() as *mut u64, n_layer * 12);
            for (il, l) in arena.layers.iter().enumerate() {
                let c = &arena.classes[l.class];
                let v = [c.base, c.slot, c.first as u64, l.parts[0].at, l.parts[1].at, l.parts[2].at, l.parts[0].per, l.parts[1].per, l.parts[2].per, c.pages[0], c.pages[1], c.pages[2]];
                into[il * 12..il * 12 + 12].copy_from_slice(&v);
            }
        }
        arena.smap = smap.contents() as *mut u32;
        let state: Vec<bool> = (0..n_layer).map(|il| m.tensor(&format!("blk.{il}.ssm_a")).is_some()).collect();
        let (mut state_of, mut attn_of, mut ns, mut na) = (Vec::new(), Vec::new(), 0, 0);
        for s in &state {
            state_of.push(s.then(|| { ns += 1; ns - 1 }));
            attn_of.push((!s).then(|| { na += 1; na - 1 }));
        }
        let ch = 2 * d * c.k_heads + d * c.v_heads;
        assert!(ch == 10240 && c.v_heads == 48 && c.k_heads == 16 && sh.heads == 24 && sh.kv_heads == 2);
        let fl = |k: usize| g.bytes(k * 4);
        let n_vocab = m.tensor("output.weight").unwrap().dims[1];
        let cell = sh.kv_heads * sh.head;
        let top_k = std::env::var("FN_TOPK").ok().and_then(|v| v.parse().ok()).unwrap_or(sh.top_k);
        Engine {
            r: fl(n * hc), xn: fl(n * hc), lo: fl(324), gt: fl(n * hc), x: fl(n), proj: fl(16480), act: fl(ch), qk: fl(2 * d * c.k_heads), att: fl(d * c.v_heads), fin: fl(d * c.v_heads), out: fl(n),
            hist: fl(ns * 3 * ch), st: fl(ns * c.v_heads * d * d), q: fl(sh.heads * sh.head), sc: fl(sh.heads * ncap), mask: fl(ncap), cs: fl(64), gated: fl(sh.heads * sh.head), pre: fl(sh.heads * sh.head),
            log: fl(520), eact: fl(11 * 640), sw: fl(12), offs: g.bytes(20 * 8), doff: g.bytes(10 * 8), emb: fl(n), pk: fl(n * hc + n), pq: fl(n * hc), pg: fl(n * hc), pgate: fl(8), pn: fl(PLE_RING * n * hc), logits: fl(n_vocab),
            kc: (0..na).map(|_| fl(ncap * cell)).collect(), vc: (0..na).map(|_| fl(ncap * cell)).collect(), ikc: (0..na).map(|_| fl(ncap * sh.idx_dim)).collect(),
            gpu_choose: std::env::var("FN_DCHOOSE").map_or(true, |v| v != "host"),
            ipk: (0..na).map(|_| fl((ncap + 1) * sh.idx_dim)).collect(), pcs: fl((ncap + 1) * 64), pcs_n: 0, gpu_pooled: vec![0; na], isc: fl(ncap + 1),
            dlist: g.bytes(((top_k / 4 + 1) * 4).next_multiple_of(64) * 4), dcnt: g.bytes(16), dscl: fl(sh.heads * ((top_k / 4 + 1) * 4).next_multiple_of(64)),
            dmaxc: ((top_k / 4 + 1) * 4).next_multiple_of(64),
            dpo: fl((ncap / 16 + 2) * sh.heads * sh.head), dpml: fl((ncap / 16 + 2) * sh.heads * 2),
            datt: std::env::var("FN_DATT").map_or(true, |v| v != "0"), datt_all: std::env::var("FN_DATT_ALL").map_or(true, |v| v != "0"),
            toks: Vec::new(), pooled: vec![Vec::new(); na], top_blocks: top_k / 4, masked_tokens: 0, picks: vec![Vec::new(); n_layer],
            gpu_s: 0.0, buffers: 0, read_experts: 0,
            sel, smap, lay, by_host: std::env::var("FN_HANDOVER").is_ok(),
            // (blocks a command buffer when a token is written: after a missing expert the rest of a buffer does
            // nothing, and that nothing is not free, so six; where the arena has room for every expert a miss is
            // rare and the whole token is one buffer, the graphics processor never resting between: on the M3
            // Ultra 42.1 → 45.9 tok/s)
            chunk: std::env::var("FN_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(if arena.classes.iter().all(|c| c.n >= 512 * c.layers) { n_layer } else { 6 }),
            wide_norm: if std::env::var("FN_GNORM").map_or(false, |v| v == "old") { "gnorm" } else { "gnormw" },
            keep_busy: std::env::var("FN_IDLE").map_or(true, |v| v != "0"), idle_out: fl(64), bt: None, chunk_passes: 0, by_groups: std::env::var("FN_EGROUP").map_or(true, |v| v != "0"), scan: std::env::var("FN_SCAN").map_or(true, |v| v != "0"), tile_wide: std::env::var("FN_TILE").ok().and_then(|v| v.parse().ok()), prof: Vec::new(),
            missed_last: false, fuse: std::env::var("FN_FUSE").map_or(true, |v| v != "0"),
            m, g, c, sh, w, f, arena, abuf, n_layer, n_vocab, ncap, state_of, attn_of,
        }
    }

    /// Where the arena has room for every expert: the experts of the first block not yet all in it read in, and
    /// waited for (about 1 GB, a fifth of a second on the box's SSD). True while there was something to read.
    /// For a server before its first question: the experts a conversation will want are then there before it wants them.
    pub fn warm_layer(&mut self) -> bool {
        if !self.arena.classes.iter().all(|c| c.n >= 512 * c.layers) {
            return false;
        }
        for il in 0..self.n_layer {
            let want = self.arena.missing(il);
            if !want.is_empty() {
                self.read_experts += self.arena.prefetch(il, &want);
                self.arena.settle_all();
                return true;
            }
        }
        false
    }

    pub(crate) fn wt(&self, name: &str) -> &Wt {
        self.w.get(name).unwrap_or_else(|| panic!("no matrix {name}"))
    }
    pub(crate) fn fb(&self, name: &str) -> &Buffer {
        self.f.get(name).unwrap_or_else(|| panic!("no numbers {name}"))
    }
    pub fn is_state(&self, il: usize) -> bool {
        self.state_of[il].is_some()
    }
    pub fn has_ple(&self, il: usize) -> bool {
        self.sh.ple_layers.contains(&(il as i64))
    }

    /// The conversation begun again: nothing kept of the tokens before (the arena keeps its experts).
    pub fn reset(&mut self) {
        // SAFETY: the buffer is that long, and the graphics processor is not at work
        unsafe { std::ptr::write_bytes(self.st.contents() as *mut u8, 0, self.st.length() as usize) };
        self.toks.clear();
        self.pooled.iter_mut().for_each(|p| p.clear());
        self.gpu_pooled.iter_mut().for_each(|p| *p = 0);
        self.masked_tokens = 0;
    }

    /// What the conversation has kept after its first `at` tokens, copied out (state layers, their convolution's
    /// history, the n-gram block's ring), so that a request that goes on from those tokens can be read from there
    /// (`back_to`). Keys, values and the indexer's keys are kept by place and need no copy. 118 MB.
    pub fn mark(&self) -> Mark {
        let bytes = |b: &Buffer| {
            // SAFETY: the buffer is that long, and the graphics processor is not at work
            unsafe { std::slice::from_raw_parts(b.contents() as *const u8, b.length() as usize) }.to_vec()
        };
        Mark { at: self.toks.len(), st: bytes(&self.st), hist: bytes(&self.hist), pn: bytes(&self.pn) }
    }

    /// The conversation as it was when `m` was made: what came after it forgotten.
    pub fn back_to(&mut self, m: &Mark) {
        for (b, from) in [(&self.st, &m.st), (&self.hist, &m.hist), (&self.pn, &m.pn)] {
            assert!(b.length() as usize == from.len());
            // SAFETY: as above
            unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), b.contents() as *mut u8, from.len()) };
        }
        self.toks.truncate(m.at);
        let ratio = self.sh.ratios.iter().copied().find(|r| *r > 0).unwrap_or(1).max(1) as usize;
        self.pooled.iter_mut().for_each(|p| p.truncate(m.at / ratio));
        self.gpu_pooled.iter_mut().for_each(|p| *p = (*p).min(m.at / ratio));
    }

    /// The cosines and sines a token at `pos` turns a head by (whole.rs's `rope`).
    pub fn turn(&self, pos: usize) {
        let scale = self.sh.freq.powf(-2.0 / self.sh.n_rot as f32);
        let mut theta = pos as f32;
        let mut cs = Vec::with_capacity(64);
        for _ in 0..self.sh.n_rot / 2 {
            cs.extend([theta.cos(), theta.sin()]);
            theta *= scale;
        }
        put(&self.cs, 0, &cs);
    }

    /// A hyper-connection mix (`prefix`: blk.N.hc_attn, blk.N.hc_ffn, output_hc): the streams in `r` → the one
    /// stream in `x`, and (but for the head's) the four inject numbers, still to be divided by four, in lo[320..].
    pub fn e_mix(&self, enc: &ComputeCommandEncoderRef, prefix: &str) {
        let (n, hc) = (self.c.n_embd, self.c.hc);
        self.g.small(enc, self.wide_norm, &su(&[n as u32, hc as u32, 0, 2, 0, 0, 0, 0, 0], &[self.c.eps]), &[(&self.r, 0), (self.fb(&format!("{prefix}_norm.weight")), 0), (&self.xn, 0), (&self.xn, 0)], hc, true);
        self.e_mix_rest(enc, prefix);
    }

    /// The streams take the block's output (`e_combine`) and the mix `prefix` follows: as one order with the mix's
    /// norm (`combnorm`) unless FN_FUSE=0.
    pub fn e_combine_mix(&self, enc: &ComputeCommandEncoderRef, prefix: &str) {
        if !self.fuse || self.wide_norm != "gnormw" {
            self.e_combine(enc);
            return self.e_mix(enc, prefix);
        }
        let (n, hc) = (self.c.n_embd, self.c.hc);
        self.g.small(enc, "combnorm", &su(&[n as u32, hc as u32, 320], &[self.c.eps]), &[(&self.r, 0), (&self.out, 0), (&self.lo, 0), (self.fb(&format!("{prefix}_norm.weight")), 0), (&self.xn, 0)], hc, true);
        self.e_mix_rest(enc, prefix);
    }

    /// A mix after its norm: the narrow down (and the inject rows), the middle, the up, the one stream. With
    /// `fuse` (FN_FUSE, unsaid on) the middle is the down's order's and the end the up's: three orders, not five,
    /// the same to the bit (the M3 Ultra: 97 mixes a token 4.6 ms, of them ~1 ms the two small orders).
    fn e_mix_rest(&self, enc: &ComputeCommandEncoderRef, prefix: &str) {
        let (n, hc) = (self.c.n_embd, self.c.hc);
        let g = &self.g;
        let down = self.wt(&format!("{prefix}_down.weight"));
        let inject = self.w.get(&format!("{prefix}_inject.weight"));
        let ws: Vec<(&Wt, usize, usize)> = match inject {
            Some(inject) => vec![(down, 0, 0), (inject, 320, 0)],
            None => vec![(down, 0, 0)],
        };
        let up = self.wt(&format!("{prefix}_up.weight"));
        if self.fuse {
            g.mvn_flags(enc, &ws, &self.xn, &self.lo, 4 | ((hc as u32) << 8), 1);
            return g.mvmix(enc, up, &self.lo, &self.xn, &self.x, n, hc);
        }
        g.mvn(enc, &ws, &self.xn, &self.lo, false, 1);
        g.small(enc, "mixmid", &su(&[320, 0], &[hc as f32]), &[(&self.lo, 0)], 320, false);
        g.mv(enc, up, 0, up.rows, &self.lo, &self.gt, 0, false, None, 1);
        g.small(enc, "mixout", &su(&[n as u32, hc as u32, 0], &[]), &[(&self.xn, 0), (&self.gt, 0), (&self.x, 0)], n, false);
    }

    /// Every stream takes what is in `out`, by the inject numbers the last mix left.
    pub fn e_combine(&self, enc: &ComputeCommandEncoderRef) {
        let (n, hc) = (self.c.n_embd, self.c.hc);
        self.g.small(enc, "combine", &su(&[n as u32, hc as u32, 320, 0], &[]), &[(&self.r, 0), (&self.out, 0), (&self.lo, 0)], n * hc, false);
    }

    /// A state layer for the token at `pos`: `x` → `out`.
    pub fn e_state(&self, enc: &ComputeCommandEncoderRef, il: usize, pos: usize) {
        let (c, g) = (&self.c, &self.g);
        let (d, hk, hv) = (c.state, c.k_heads, c.v_heads);
        let (si, ch) = (self.state_of[il].unwrap(), 2 * d * hk + d * hv);
        let t = |s: &str| format!("blk.{il}.{s}");
        g.mvn(enc, &[(self.wt(&t("attn_qkv.weight")), 0, 0), (self.wt(&t("attn_gate.weight")), PROJ_Z, 0), (self.wt(&t("ssm_alpha.weight")), PROJ_ALPHA, 0), (self.wt(&t("ssm_beta.weight")), PROJ_BETA, 0)], &self.x, &self.proj, false, 1);
        g.small(enc, "conv", &su(&[ch as u32, pos as u32, (si * 3 * ch) as u32, 0], &[]), &[(&self.proj, 0), (self.fb(&t("ssm_conv1d.weight")), 0), (&self.hist, 0), (&self.act, 0)], ch, false);
        g.small(enc, "gnorm", &su(&[d as u32, 2 * hk as u32, 1, 0, 0, 0, 0, 0, 0], &[c.eps]), &[(&self.act, 0), (&self.act, 0), (&self.qk, 0), (&self.act, 0)], 2 * hk, true);
        g.small(enc, "delta", &su(&[d as u32, hk as u32, 0, 0, PROJ_ALPHA as u32, 0, 0, PROJ_BETA as u32], &[1.0 / (d as f32).sqrt()]),
            &[(&self.st, (si * hv * d * d * 4) as u64), (&self.qk, 0), (&self.act, 0), (&self.proj, 0), (self.fb(&t("ssm_dt.bias")), 0), (self.fb(&t("ssm_a")), 0), (&self.proj, 0), (&self.att, 0)], hv * d, true);
        g.small(enc, "gnorm", &su(&[d as u32, hv as u32, 0, 1, 0, 0, 1, PROJ_Z as u32, 0], &[c.eps]), &[(&self.att, 0), (self.fb(&t("ssm_norm.weight")), 0), (&self.fin, 0), (&self.proj, 0)], hv, true);
        let o = self.wt(&t("ssm_out.weight"));
        g.mv(enc, o, 0, o.rows, &self.fin, &self.out, 0, false, None, 1);
    }

    /// An attention layer's projections of `x` (query with its gate, key, value, the indexer's two), the
    /// indexer's raw key kept at the token's cell.
    pub fn e_attn_a(&self, enc: &ComputeCommandEncoderRef, il: usize, pos: usize) {
        let ai = self.attn_of[il].unwrap();
        let t = |s: &str| format!("blk.{il}.{s}");
        self.g.mvn(enc, &[(self.wt(&t("attn_q.weight")), 0, 0), (self.wt(&t("attn_k.weight")), PROJ_K, 0), (self.wt(&t("attn_v.weight")), PROJ_V, 0), (self.wt(&t("indexer.q_proj.weight")), PROJ_IQ, 0), (self.wt(&t("indexer.k_proj.weight")), PROJ_IK, 0)], &self.x, &self.proj, false, 1);
        let d = self.sh.idx_dim;
        self.g.small(enc, "copyf", &su(&[PROJ_IK as u32, (pos * d) as u32, d as u32], &[]), &[(&self.proj, 0), (&self.ikc[ai], 0)], d, false);
    }

    /// The pooled key of the block the token at `pos` completes, if it completes one (after `e_attn_a`).
    pub fn e_pool(&self, enc: &ComputeCommandEncoderRef, il: usize, pos: usize) {
        let ratio = self.sh.ratios[il] as usize;
        if ratio == 0 || (pos + 1) % ratio != 0 {
            return;
        }
        let ai = self.attn_of[il].unwrap();
        let kn = self.fb(&format!("blk.{il}.indexer.k_norm.weight"));
        self.g.small(enc, "ipool", &su(&[ratio as u32, self.sh.idx_dim as u32, (pos / ratio) as u32], &[self.c.eps]), &[(&self.ikc[ai], 0), (kn, 0), (&self.pcs, 0), (&self.ipk[ai], 0)], 1, true);
    }

    /// The indexer's choice for the token at `pos` on the graphics processor: its cells into `dlist` / `dcnt`.
    pub fn e_choose(&self, enc: &ComputeCommandEncoderRef, il: usize, pos: usize) {
        let ai = self.attn_of[il].unwrap();
        let ratio = self.sh.ratios[il] as u32;
        let qn = self.fb(&format!("blk.{il}.indexer.q_norm.weight"));
        let p = su(&[pos as u32, ratio, self.top_blocks as u32, self.sh.idx_heads as u32, self.sh.idx_dim as u32, PROJ_IQ as u32], &[self.c.eps]);
        self.g.small(enc, "ichoose", &p, &[(&self.proj, 0), (qn, 0), (&self.cs, 0), (&self.ipk[ai], 0), (&self.isc, 0), (&self.dlist, 0), (&self.dcnt, 0)], 1, true);
    }

    /// The attention for the token at `pos` over the cells `e_choose` chose: → `out`.
    pub fn e_attn_list(&self, enc: &ComputeCommandEncoderRef, il: usize, pos: usize) {
        let (sh, g) = (&self.sh, &self.g);
        let ai = self.attn_of[il].unwrap();
        let (hd, nh, nkv, qh) = (sh.head as u32, sh.heads as u32, sh.kv_heads as u32, sh.heads * sh.head);
        let t = |s: &str| format!("blk.{il}.{s}");
        let p = su(&[hd, nh, nkv, pos as u32, self.ncap as u32, PROJ_K as u32, PROJ_V as u32], &[self.c.eps]);
        g.small(enc, "aprep", &p, &[(&self.proj, 0), (&self.proj, 0), (self.fb(&t("attn_q_norm.weight")), 0), (self.fb(&t("attn_k_norm.weight")), 0), (&self.cs, 0), (&self.q, 0), (&self.kc[ai], 0), (&self.vc[ai], 0)], sh.heads + 2 * sh.kv_heads, true);
        if self.datt {
            // (the chosen cells: the blocks', and those of the token's own unfinished block)
            let ratio = self.sh.ratios[il] as usize;
            let count = self.top_blocks * ratio + (pos + 1 - (pos + 1) / ratio * ratio);
            return self.e_attn_pieces(enc, il, pos, Some(count));
        }
        let p = su(&[hd, nh, nkv, pos as u32, self.dmaxc as u32, 0, 0, 1, 16480, qh as u32], &[1.0 / (hd as f32).sqrt()]);
        g.grid(enc, "ascorel", &p, &[(&self.q, 0), (&self.kc[ai], 0), (&self.dscl, 0), (&self.dlist, 0), (&self.dcnt, 0)], self.dmaxc, sh.heads, 1);
        g.small(enc, "asoftl", &p, &[(&self.dscl, 0), (&self.dcnt, 0)], sh.heads, true);
        g.small(enc, "amixt", &p, &[(&self.dscl, 0), (&self.vc[ai], 0), (&self.proj, 0), (&self.gated, 0), (&self.pre, 0), (&self.dlist, 0), (&self.dcnt, 0)], qh, false);
        let o = self.wt(&t("attn_output.weight"));
        g.mv(enc, o, 0, o.rows, &self.gated, &self.out, 0, false, None, 1);
    }

    /// The attention of the token at `pos` in pieces of 64 cells (after its `aprep`): over the chosen cells
    /// (`listed`: how many, in `dlist`), or over every cell up to its own (None).
    pub fn e_attn_pieces(&self, enc: &ComputeCommandEncoderRef, il: usize, pos: usize, listed: Option<usize>) {
        let (sh, g) = (&self.sh, &self.g);
        let ai = self.attn_of[il].unwrap();
        let (hd, nh, nkv, qh) = (sh.head as u32, sh.heads as u32, sh.kv_heads as u32, sh.heads * sh.head);
        assert!(sh.kv_heads == 2 && sh.heads / sh.kv_heads <= 12 && sh.head == 256);
        let count = listed.unwrap_or(pos + 1);
        // (pieces of 64 cells while that gives the graphics processor 160 threadgroups or more, else of 32 or 16;
        // FN_DPIECE: one size)
        let pc = std::env::var("FN_DPIECE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or_else(|| [64usize, 32].into_iter().find(|c| count.div_ceil(*c) * sh.kv_heads >= 160).unwrap_or(16));
        let pieces = count.div_ceil(pc);
        let kernel = match pc { 16 => "dattn16", 32 => "dattn32", _ => "dattn" };
        let p = su(&[hd, nh, nkv, pc as u32, listed.is_none() as u32, count as u32, pieces as u32, 0, 0, qh as u32], &[1.0 / (hd as f32).sqrt()]);
        g.small(enc, kernel, &p, &[(&self.q, 0), (&self.kc[ai], 0), (&self.vc[ai], 0), (&self.dlist, 0), (&self.dcnt, 0), (&self.dpo, 0), (&self.dpml, 0)], pieces, true);
        g.small(enc, "dcomb", &p, &[(&self.dpo, 0), (&self.dpml, 0), (&self.proj, 0), (&self.gated, 0), (&self.pre, 0)], qh, false);
        let o = self.wt(&format!("blk.{il}.attn_output.weight"));
        g.mv(enc, o, 0, o.rows, &self.gated, &self.out, 0, false, None, 1);
    }

    /// Before a token is written at `pos`: the turns of every block's first place up to the block it may
    /// complete, and the pooled keys of the blocks completed before it that the graphics processor has not
    /// pooled yet (a prompt read before it), in one command buffer.
    pub fn pool_before(&mut self, pos: usize) {
        let ratio = self.sh.ratios.iter().copied().find(|r| *r > 0).unwrap_or(0) as usize;
        if ratio == 0 {
            return;
        }
        let want = (pos + 1) / ratio + 1;
        if self.pcs_n < want {
            let scale = self.sh.freq.powf(-2.0 / self.sh.n_rot as f32);
            let mut rows: Vec<f32> = Vec::with_capacity((want - self.pcs_n) * 64);
            for b in self.pcs_n..want {
                let mut theta = (b * ratio) as f32;
                for _ in 0..self.sh.n_rot / 2 {
                    rows.extend([theta.cos(), theta.sin()]);
                    theta *= scale;
                }
            }
            put(&self.pcs, self.pcs_n * 64, &rows);
            self.pcs_n = want;
        }
        let done = pos / ratio;
        if self.gpu_pooled.iter().all(|g| *g >= done) {
            return;
        }
        let layers: Vec<usize> = (0..self.n_layer).filter(|il| self.attn_of[*il].is_some() && self.sh.ratios[*il] as usize == ratio).collect();
        self.run(|e, enc| {
            for &il in &layers {
                let ai = e.attn_of[il].unwrap();
                let from = e.gpu_pooled[ai];
                if from < done {
                    let kn = e.fb(&format!("blk.{il}.indexer.k_norm.weight"));
                    e.g.small(enc, "ipool", &su(&[ratio as u32, e.sh.idx_dim as u32, from as u32], &[e.c.eps]), &[(&e.ikc[ai], 0), (kn, 0), (&e.pcs, 0), (&e.ipk[ai], 0)], done - from, true);
                }
            }
        });
        for g in self.gpu_pooled.iter_mut() {
            *g = (*g).max(done);
        }
    }

    /// The attention itself for the token at `pos` (its projections made, `cs` set for its place): → `out`.
    /// `masked`: only the cells the mask lets through (the indexer's choice).
    pub fn e_attn_b(&self, enc: &ComputeCommandEncoderRef, il: usize, pos: usize, masked: bool) {
        let (sh, g) = (&self.sh, &self.g);
        let ai = self.attn_of[il].unwrap();
        let (hd, nh, nkv, cells) = (sh.head as u32, sh.heads as u32, sh.kv_heads as u32, pos as u32 + 1);
        let t = |s: &str| format!("blk.{il}.{s}");
        let p = su(&[hd, nh, nkv, pos as u32, self.ncap as u32, PROJ_K as u32, PROJ_V as u32], &[self.c.eps]);
        g.small(enc, "aprep", &p, &[(&self.proj, 0), (&self.proj, 0), (self.fb(&t("attn_q_norm.weight")), 0), (self.fb(&t("attn_k_norm.weight")), 0), (&self.cs, 0), (&self.q, 0), (&self.kc[ai], 0), (&self.vc[ai], 0)], sh.heads + 2 * sh.kv_heads, true);
        let p = su(&[hd, nh, nkv, cells, self.ncap as u32, masked as u32], &[1.0 / (hd as f32).sqrt()]);
        g.small(enc, "ascore", &p, &[(&self.q, 0), (&self.kc[ai], 0), (&self.sc, 0)], sh.heads * (pos + 1), true);
        g.small(enc, "asoft", &p, &[(&self.sc, 0), (&self.mask, 0)], sh.heads, true);
        g.small(enc, "amix", &p, &[(&self.sc, 0), (&self.vc[ai], 0), (&self.proj, 0), (&self.gated, 0), (&self.pre, 0)], sh.heads * sh.head, true);
        let o = self.wt(&t("attn_output.weight"));
        g.mv(enc, o, 0, o.rows, &self.gated, &self.out, 0, false, None, 1);
    }

    /// The router's 512 numbers and the shared expert's gate, from `x`, into `log`.
    pub fn e_router(&self, enc: &ComputeCommandEncoderRef, il: usize) {
        let t = |s: &str| format!("blk.{il}.{s}");
        self.g.mvn(enc, &[(self.wt(&t("ffn_gate_inp.weight")), 0, 0), (self.wt(&t("ffn_gate_inp_shexp.weight")), 512, 0)], &self.x, &self.log, false, 1);
    }

    /// The host's turn after a router: the ten likeliest experts and their shares (made to sum to one), the
    /// experts that are not in the arena brought in, and the experts' orders told where they lie.
    pub fn route(&mut self, il: usize) {
        let lg = get(&self.log, 0, 513);
        let top = lg[..512].iter().cloned().fold(f32::MIN, f32::max);
        let e: Vec<f64> = lg[..512].iter().map(|l| ((*l - top) as f64).exp()).collect();
        let sum: f64 = e.iter().sum();
        let probs: Vec<f32> = e.iter().map(|v| (*v / sum) as f32).collect();
        let mut order: Vec<usize> = (0..512).collect();
        order.sort_by(|a, b| probs[*b].partial_cmp(&probs[*a]).unwrap().then(a.cmp(b)));
        let picked = order[..10].to_vec();
        let share: f32 = picked.iter().map(|i| probs[*i]).sum();
        let ids: Vec<u32> = picked.iter().map(|e| *e as u32).collect();
        let (places, missed) = self.arena.ensure(il, &ids);
        self.read_experts += missed;
        let gu: Vec<u64> = places.iter().flat_map(|p| [p.gate, p.up]).collect();
        let dn: Vec<u64> = places.iter().map(|p| p.down).collect();
        // SAFETY: the buffers are that long, and the graphics processor is not at work
        unsafe {
            std::ptr::copy_nonoverlapping(gu.as_ptr(), self.offs.contents() as *mut u64, 20);
            std::ptr::copy_nonoverlapping(dn.as_ptr(), self.doff.contents() as *mut u64, 10);
        }
        let mut sw: Vec<f32> = picked.iter().map(|i| probs[*i] / share).collect();
        sw.push(1.0 / (1.0 + (-lg[512]).exp()));
        put(&self.sw, 0, &sw);
        self.picks[il] = picked;
    }

    /// The router's turn on the graphics processor (model.metal's `route`): picks, shares, places; the flag set
    /// when an expert is not in the arena.
    pub fn e_route(&self, enc: &ComputeCommandEncoderRef, il: usize) {
        self.g.small(enc, "route", &su(&[il as u32, 512, 10, crate::arena::PG as u32, 0, 0, 0], &[]), &[(&self.log, 0), (&self.sel, 0), (&self.sw, 0), (&self.smap, 0), (&self.lay, 0), (&self.offs, 0), (&self.doff, 0)], 1, true);
    }

    pub fn sel_of(&self, il: usize) -> Vec<u32> {
        // SAFETY: the buffer holds ten numbers a block, and the graphics processor is not at work
        unsafe { std::slice::from_raw_parts((self.sel.contents() as *const u32).add(il * 10), 10) }.to_vec()
    }
    fn flag(&self) -> u32 {
        // SAFETY: as above
        unsafe { *(self.g.flag.contents() as *const u32) }
    }
    pub fn clear_flag(&self) {
        // SAFETY: as above
        unsafe { *(self.g.flag.contents() as *mut u32) = 0 };
    }

    /// A token's orders from block `from` on, to the logits (with `head`): written as if every picked expert
    /// were in the arena. A router that finds one missing sets the flag, and every order after it does nothing.
    /// Stops before an attention block's attention when the indexer has to pick its blocks first (Some(block)).
    fn encode(&self, enc: &ComputeCommandEncoderRef, from: usize, upto: usize, phase: Phase, pos: usize, head: bool) -> Option<usize> {
        // (the last block's experts' result not yet taken by the streams: the next block's first mix takes it
        // with its norm, in the same buffer)
        let mut owed = false;
        for il in from..upto {
            let ph = if il == from { phase } else { Phase::Start };
            if ph == Phase::Start {
                if owed {
                    owed = false;
                    self.e_combine_mix(enc, &format!("blk.{il}.hc_attn"));
                } else {
                    if self.has_ple(il) {
                        self.e_ple(enc, il, pos);
                    }
                    self.e_mix(enc, &format!("blk.{il}.hc_attn"));
                }
                if self.is_state(il) {
                    self.e_state(enc, il, pos);
                } else {
                    self.e_attn_a(enc, il, pos);
                    if self.gpu_choose {
                        self.e_pool(enc, il, pos);
                        if self.picks_blocks(il, pos) {
                            self.e_choose(enc, il, pos);
                        }
                    } else if self.picks_blocks(il, pos) {
                        return Some(il);
                    }
                }
            }
            if ph != Phase::AtRoute {
                if !self.is_state(il) {
                    if self.gpu_choose && self.picks_blocks(il, pos) {
                        self.e_attn_list(enc, il, pos);
                    } else if self.datt_all && ph != Phase::AfterProj {
                        let (sh, ai) = (&self.sh, self.attn_of[il].unwrap());
                        let t = |s: &str| format!("blk.{il}.{s}");
                        let p = su(&[sh.head as u32, sh.heads as u32, sh.kv_heads as u32, pos as u32, self.ncap as u32, PROJ_K as u32, PROJ_V as u32], &[self.c.eps]);
                        self.g.small(enc, "aprep", &p, &[(&self.proj, 0), (&self.proj, 0), (self.fb(&t("attn_q_norm.weight")), 0), (self.fb(&t("attn_k_norm.weight")), 0), (&self.cs, 0), (&self.q, 0), (&self.kc[ai], 0), (&self.vc[ai], 0)], sh.heads + 2 * sh.kv_heads, true);
                        self.e_attn_pieces(enc, il, pos, None);
                    } else {
                        self.e_attn_b(enc, il, pos, ph == Phase::AfterProj);
                    }
                }
                self.e_combine_mix(enc, &format!("blk.{il}.hc_ffn"));
                self.e_router(enc, il);
            }
            self.e_route(enc, il);
            self.e_experts(enc, il);
            if self.fuse && il + 1 < upto && !self.has_ple(il + 1) {
                owed = true;
            } else {
                self.e_combine(enc);
            }
        }
        if head && upto == self.n_layer {
            self.e_head(enc);
        }
        None
    }

    /// The conversation's next token taken in, in as few command buffers as its experts allow: one, and one
    /// more for every block that picks an expert the arena does not hold (and for every attention block whose
    /// indexer picks blocks).
    pub fn token_few(&mut self, tok: i64, head: bool) {
        let pos = self.toks.len();
        assert!(pos < self.ncap, "the conversation is as long as this was given room for");
        self.toks.push(tok);
        self.embed(tok, pos, &self.toks);
        self.turn(pos);
        if self.gpu_choose {
            self.pool_before(pos);
            let n = (0..self.n_layer).filter(|il| !self.is_state(*il) && self.picks_blocks(*il, pos)).count();
            self.masked_tokens += n;
        }
        let (mut from, mut phase) = (0usize, Phase::Start);
        // (a whole token to a buffer only while no expert has been found missing: one that was is likely to be
        // followed by more, as a conversation turns to what the arena does not hold yet)
        let chunk = if self.chunk >= self.n_layer && self.missed_last { 6 } else { self.chunk };
        self.missed_last = false;
        loop {
            self.clear_flag();
            let mut stop = None;
            // (so many blocks to a buffer: after a missing expert the rest of the buffer does nothing, and
            // that nothing is not free)
            let upto = (from + chunk).min(self.n_layer);
            self.run(|e, enc| stop = e.encode(enc, from, upto, phase, pos, head));
            let f = self.flag() as usize;
            // the blocks whose experts ran in this buffer: used, the last to be given up
            let done = if f != 0 { f - 1 } else { stop.unwrap_or(upto) };
            let first = from + (phase == Phase::AtRoute) as usize;
            for il in first.min(done)..done {
                let ids = self.sel_of(il);
                self.arena.touch(il, &ids);
            }
            if f != 0 {
                self.missed_last = true;
                let ids = self.sel_of(f - 1);
                // while the experts are read the graphics processor is kept at work with a small product (into
                // a place nothing reads): rested, it is slower over the next buffer by about as long as it rested
                self.clear_flag();
                let (g, small, x, scratch) = (&self.g, self.w.get("blk.0.hc_attn_inject.weight").expect("a small matrix"), &self.xn, &self.idle_out);
                let busy = || {
                    g.run(|enc| g.mv(enc, small, 0, small.rows, x, scratch, 0, false, None, 1));
                };
                let (_, missed) = self.arena.ensure_with(f - 1, &ids, self.keep_busy.then_some(&busy as &dyn Fn()));
                self.read_experts += missed;
                (from, phase) = (f - 1, Phase::AtRoute);
            } else if let Some(il) = stop {
                self.choose_blocks(il, pos);
                (from, phase) = (il, Phase::AfterProj);
            } else if upto < self.n_layer {
                (from, phase) = (upto, Phase::Start);
            } else {
                break;
            }
        }
        for il in 0..self.n_layer {
            self.picks[il] = self.sel_of(il).iter().map(|e| *e as usize).collect();
        }
        if self.gpu_choose {
            // (the block this token completed, if it completed one, was pooled in its own buffer)
            for (ai, g) in self.gpu_pooled.iter_mut().enumerate() {
                let il = self.attn_of.iter().position(|a| *a == Some(ai)).unwrap();
                let r = self.sh.ratios[il] as usize;
                if r > 0 && (pos + 1) % r == 0 && *g == pos / r {
                    *g = pos / r + 1;
                }
            }
        }
    }

    /// The picked experts and the shared one, from `x` → `out` (after `route`).
    pub fn e_experts(&self, enc: &ComputeCommandEncoderRef, il: usize) {
        let l = &self.arena.layers[il];
        let (n, ff) = (self.c.n_embd, 640);
        let t = |s: &str| format!("blk.{il}.{s}");
        self.g.gateup2(enc, l.parts[0].kind, n, ff, 10, (&self.abuf, 0), (&self.abuf, 0), &self.offs, self.wt(&t("ffn_gate_shexp.weight")), self.wt(&t("ffn_up_shexp.weight")), &self.x, &self.eact, false, 1);
        self.g.down2(enc, l.parts[2].kind, ff, n, 10, (&self.abuf, 0), &self.doff, self.wt(&t("ffn_down_shexp.weight")), &self.eact, &self.sw, &self.out, 0, false, 1);
    }

    /// The n-gram block before block `il` reads the streams (the table's rows of the token in `emb`).
    pub fn e_ple(&self, enc: &ComputeCommandEncoderRef, il: usize, pos: usize) {
        let (n, hc, g) = (self.c.n_embd, self.c.hc, &self.g);
        let t = |s: &str| format!("blk.{il}.{s}");
        let grouped = |from: &Buffer, w: &str, to: &Buffer, at: usize| g.small(enc, self.wide_norm, &su(&[n as u32, hc as u32, 0, 2, 0, at as u32, 0, 0, 0], &[self.c.eps]), &[(from, 0), (self.fb(&t(w)), 0), (to, 0), (from, 0)], hc, true);
        g.mvn(enc, &[(self.wt(&t("ple_key.weight")), 0, 0), (self.wt(&t("ple_value.weight")), n * hc, 0)], &self.emb, &self.pk, false, 1);
        grouped(&self.pk, "ple_norm_key.weight", &self.pk, 0);
        grouped(&self.r, "ple_norm_query.weight", &self.pq, 0);
        g.small(enc, "plegate", &su(&[n as u32, hc as u32], &[]), &[(&self.pk, 0), (&self.pq, 0), (&self.pk, (n * hc * 4) as u64), (&self.pg, 0), (&self.pgate, 0)], hc, true);
        grouped(&self.pg, "ple_norm_conv.weight", &self.pn, (pos % PLE_RING) * n * hc);
        g.small(enc, "pleconv", &su(&[(n * hc) as u32, pos as u32, self.sh.ple_kernel as u32, self.c.ple_gram as u32, PLE_RING as u32], &[]), &[(&self.r, 0), (&self.pg, 0), (&self.pn, 0), (self.fb(&t("ple_conv1d.weight")), 0)], n * hc, false);
    }

    /// The head: one more mix, then the vocabulary's matrix → `logits`.
    pub fn e_head(&self, enc: &ComputeCommandEncoderRef) {
        self.e_mix(enc, "output_hc");
        self.e_logits(enc);
    }
    pub fn e_logits(&self, enc: &ComputeCommandEncoderRef) {
        let o = self.wt("output.weight");
        self.g.mv(enc, o, 0, o.rows, &self.x, &self.logits, 0, false, None, 1);
    }

    /// The token's own row and, for the n-gram block, its rows of the table, read on the host.
    pub fn embed(&self, tok: i64, pos: usize, before: &[i64]) {
        let e = rows(self.m, "token_embd.weight", tok as usize, 1);
        for s in 0..self.c.hc {
            put(&self.r, s * self.c.n_embd, &e);
        }
        let prev: Vec<Option<i64>> = (1..self.c.ple_gram).map(|s| pos.checked_sub(s).map(|q| before[q])).collect();
        let pe: Vec<f32> = ple_rows(&self.c, tok, &prev).iter().flat_map(|r| rows(self.m, "per_layer_token_embd.weight", *r, 1)).collect();
        put(&self.emb, 0, &pe);
    }

    /// Does the indexer pick among the blocks for the token at `pos` of attention block `il`? With no more
    /// whole blocks than it keeps anyway, the token looks at every cell up to its own.
    pub fn picks_blocks(&self, il: usize, pos: usize) -> bool {
        let ratio = self.sh.ratios[il] as usize;
        ratio > 0 && (pos + 1) / ratio > self.top_blocks
    }

    /// The indexer's choice for the token at `pos` (after `e_attn_a`): the blocks of `ratio` tokens whose
    /// pooled key answers the token's query best, and the token's own unfinished block; the other cells masked.
    /// NOT checked against llama.cpp (no run kept is 2,048 tokens long): written after whole.rs's account of it,
    /// in plain floats where llama.cpp keeps halves.
    pub fn choose_blocks(&mut self, il: usize, pos: usize) {
        let mask = self.choose(il, pos, get(&self.proj, PROJ_IQ, self.sh.idx_heads * self.sh.idx_dim));
        put(&self.mask, 0, &mask);
    }

    /// The mask `choose_blocks` writes, for the token at `pos` whose indexer query (as projected) is `q`.
    pub(crate) fn choose(&mut self, il: usize, pos: usize, mut q: Vec<f32>) -> Vec<f32> {
        let ai = self.attn_of[il].unwrap();
        let (ratio, d, heads) = (self.sh.ratios[il] as usize, self.sh.idx_dim, self.sh.idx_heads);
        let visible = (pos + 1) / ratio;
        let kn = whole(self.m, &format!("blk.{il}.indexer.k_norm.weight"));
        let qn = whole(self.m, &format!("blk.{il}.indexer.q_norm.weight"));
        let rms = |x: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / x.len() as f64;
            let s = 1.0 / (ms + self.c.eps as f64).sqrt();
            x.iter().map(|v| (*v as f64 * s) as f32).collect()
        };
        while self.pooled[ai].len() < visible {
            let b = self.pooled[ai].len();
            let raw = get(&self.ikc[ai], b * ratio * d, ratio * d);
            let mean: Vec<f32> = (0..d).map(|i| (0..ratio).map(|j| raw[j * d + i]).sum::<f32>() / ratio as f32).collect();
            let mut key: Vec<f32> = rms(&mean).iter().zip(&kn).map(|(a, b)| a * b).collect();
            rope(&mut key, b * ratio, self.sh.n_rot, self.sh.freq);
            self.pooled[ai].push(key);
        }
        for h in 0..heads {
            let r = rms(&q[h * d..(h + 1) * d]);
            for i in 0..d {
                q[h * d + i] = r[i] * qn[i];
            }
            rope(&mut q[h * d..(h + 1) * d], pos, self.sh.n_rot, self.sh.freq);
        }
        let score: Vec<f32> = self.pooled[ai][..visible].iter().map(|k| (0..heads).map(|h| (0..d).map(|i| q[h * d + i] * k[i]).sum::<f32>().max(0.0)).sum::<f32>() / (d as f32).sqrt()).collect();
        let mut order: Vec<usize> = (0..visible).collect();
        order.sort_by(|a, b| score[*b].partial_cmp(&score[*a]).unwrap().then(a.cmp(b)));
        let mut mask = vec![f32::NEG_INFINITY; pos + 1];
        for b in &order[..self.top_blocks.min(visible)] {
            mask[b * ratio..(b + 1) * ratio].fill(0.0);
        }
        mask[visible * ratio..].fill(0.0);
        self.masked_tokens += 1;
        mask
    }

    /// For a stretch of tokens from `p0` (after their `b_attn_a`): the cells each may look at, in their order —
    /// all up to its own for a token the indexer lets look at everything (`picks` false), else the blocks `choose`
    /// lets through and the token's own unfinished block (the same arithmetic as `choose`, so the same blocks).
    /// `qs[i]`: token i's indexer query as projected. The tokens' choices are worked out side by side.
    pub(crate) fn choose_lists(&mut self, il: usize, p0: usize, qs: &[Vec<f32>], picks: &[bool]) -> Vec<Vec<u32>> {
        let ai = self.attn_of[il].unwrap();
        let (ratio, d, heads, top) = (self.sh.ratios[il] as usize, self.sh.idx_dim, self.sh.idx_heads, self.top_blocks);
        let (eps, n_rot, freq, nt) = (self.c.eps as f64, self.sh.n_rot, self.sh.freq, picks.len());
        let rms = move |x: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / x.len() as f64;
            let s = 1.0 / (ms + eps).sqrt();
            x.iter().map(|v| (*v as f64 * s) as f32).collect()
        };
        let most = (p0 + nt) / ratio;
        if self.pooled[ai].len() < most {
            let kn = whole(self.m, &format!("blk.{il}.indexer.k_norm.weight"));
            while self.pooled[ai].len() < most {
                let b = self.pooled[ai].len();
                let raw = get(&self.ikc[ai], b * ratio * d, ratio * d);
                let mean: Vec<f32> = (0..d).map(|i| (0..ratio).map(|j| raw[j * d + i]).sum::<f32>() / ratio as f32).collect();
                let mut key: Vec<f32> = rms(&mean).iter().zip(&kn).map(|(a, b)| a * b).collect();
                rope(&mut key, b * ratio, n_rot, freq);
                self.pooled[ai].push(key);
            }
        }
        let qn = whole(self.m, &format!("blk.{il}.indexer.q_norm.weight"));
        let pooled = &self.pooled[ai];
        let mut out: Vec<Vec<u32>> = vec![Vec::new(); nt];
        let per = nt.div_ceil(std::thread::available_parallelism().map_or(8, |n| n.get()).min(16)).max(1);
        std::thread::scope(|sc| {
            for (w, part) in out.chunks_mut(per).enumerate() {
                let qn = &qn;
                sc.spawn(move || {
                    for (k, o) in part.iter_mut().enumerate() {
                        let i = w * per + k;
                        let pos = p0 + i;
                        if !picks[i] {
                            *o = (0..=pos as u32).collect();
                            continue;
                        }
                        let visible = (pos + 1) / ratio;
                        let mut q = qs[i].clone();
                        for h in 0..heads {
                            let r = rms(&q[h * d..(h + 1) * d]);
                            for j in 0..d {
                                q[h * d + j] = r[j] * qn[j];
                            }
                            rope(&mut q[h * d..(h + 1) * d], pos, n_rot, freq);
                        }
                        // (a product summed in eight parts side by side, which the processor does eight at a time: the
                        // last bits differ from `choose`'s one sum, the blocks picked only where two score the same
                        // to those bits; and only the best `top` are parted from the rest, not all put in order)
                        let dot = |a: &[f32], b: &[f32]| -> f32 {
                            let mut acc = [0f32; 8];
                            for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
                                for k in 0..8 {
                                    acc[k] += x[k] * y[k];
                                }
                            }
                            let tail: f32 = a.chunks_exact(8).remainder().iter().zip(b.chunks_exact(8).remainder()).map(|(x, y)| x * y).sum();
                            acc.iter().sum::<f32>() + tail
                        };
                        let score: Vec<f32> = pooled[..visible].iter().map(|key| (0..heads).map(|h| dot(&q[h * d..(h + 1) * d], key).max(0.0)).sum::<f32>() / (d as f32).sqrt()).collect();
                        let mut order: Vec<usize> = (0..visible).collect();
                        let keep = top.min(visible);
                        if keep < visible {
                            order.select_nth_unstable_by(keep, |a, b| score[*b].partial_cmp(&score[*a]).unwrap().then(a.cmp(b)));
                        }
                        let mut blocks: Vec<usize> = order[..keep].to_vec();
                        blocks.sort_unstable();
                        let mut cells: Vec<u32> = blocks.iter().flat_map(|b| (b * ratio..(b + 1) * ratio).map(|c| c as u32)).collect();
                        cells.extend((visible * ratio..=pos).map(|c| c as u32));
                        *o = cells;
                    }
                });
            }
        });
        self.masked_tokens += picks.iter().filter(|p| **p).count();
        out
    }

    pub(crate) fn run(&mut self, f: impl FnOnce(&Engine, &ComputeCommandEncoderRef)) {
        let s = self.g.run(|enc| f(self, enc));
        self.gpu_s += s;
        self.buffers += 1;
    }

    /// The conversation's next token taken in; with `head`, the logits of what follows it are in `logits`.
    pub fn token(&mut self, tok: i64, head: bool) {
        if !self.by_host {
            return self.token_few(tok, head);
        }
        let pos = self.toks.len();
        assert!(pos < self.ncap, "the conversation is as long as this was given room for");
        self.toks.push(tok);
        self.embed(tok, pos, &self.toks);
        self.turn(pos);
        for il in 0..self.n_layer {
            let split = !self.is_state(il) && self.picks_blocks(il, pos);
            self.run(|e, enc| {
                if il > 0 {
                    e.e_experts(enc, il - 1);
                    e.e_combine(enc);
                }
                if e.has_ple(il) {
                    e.e_ple(enc, il, pos);
                }
                e.e_mix(enc, &format!("blk.{il}.hc_attn"));
                if e.is_state(il) {
                    e.e_state(enc, il, pos);
                } else {
                    e.e_attn_a(enc, il, pos);
                    if split {
                        return;
                    }
                    e.e_attn_b(enc, il, pos, false);
                }
                e.e_combine(enc);
                e.e_mix(enc, &format!("blk.{il}.hc_ffn"));
                e.e_router(enc, il);
            });
            if split {
                self.choose_blocks(il, pos);
                self.run(|e, enc| {
                    e.e_attn_b(enc, il, pos, true);
                    e.e_combine(enc);
                    e.e_mix(enc, &format!("blk.{il}.hc_ffn"));
                    e.e_router(enc, il);
                });
            }
            self.route(il);
        }
        let last = self.n_layer - 1;
        self.run(|e, enc| {
            e.e_experts(enc, last);
            e.e_combine(enc);
            if head {
                e.e_head(enc);
            }
        });
    }

    /// One more token taken in with every step in a command buffer of its own: where a token's time on the
    /// graphics processor goes, in seconds by kind of step (their sum is more than a token costs in `token`: each
    /// step pays a hand-over here), and what so many empty command buffers as `token` sends cost by themselves.
    pub fn profile(&mut self, tok: i64) -> Vec<(String, f64, usize)> {
        let pos = self.toks.len();
        self.toks.push(tok);
        self.embed(tok, pos, &self.toks);
        self.turn(pos);
        let mut by: Vec<(String, f64, usize)> = Vec::new();
        let mut add = |name: &str, s: f64| match by.iter_mut().find(|b| b.0 == name) {
            Some(b) => { b.1 += s; b.2 += 1 }
            None => by.push((name.to_string(), s, 1)),
        };
        for il in 0..self.n_layer {
            if self.has_ple(il) {
                add("the n-gram block", self.g.run(|enc| self.e_ple(enc, il, pos)));
            }
            add("a mix (two a block, one for the head)", self.g.run(|enc| self.e_mix(enc, &format!("blk.{il}.hc_attn"))));
            if self.is_state(il) {
                add("a state layer", self.g.run(|enc| self.e_state(enc, il, pos)));
            } else {
                add("an attention layer", self.g.run(|enc| {
                    self.e_attn_a(enc, il, pos);
                    self.e_attn_b(enc, il, pos, false);
                }));
            }
            add("the streams taking a result (two a block)", self.g.run(|enc| self.e_combine(enc)));
            add("a mix (two a block, one for the head)", self.g.run(|enc| self.e_mix(enc, &format!("blk.{il}.hc_ffn"))));
            add("a router", self.g.run(|enc| self.e_router(enc, il)));
            let t = std::time::Instant::now();
            self.route(il);
            add("the host's turn after a router", t.elapsed().as_secs_f64());
            add("a block's experts", self.g.run(|enc| self.e_experts(enc, il)));
            add("the streams taking a result (two a block)", self.g.run(|enc| self.e_combine(enc)));
        }
        add("a mix (two a block, one for the head)", self.g.run(|enc| self.e_mix(enc, "output_hc")));
        add("the last product", self.g.run(|enc| self.e_logits(enc)));
        for _ in 0..self.n_layer + 1 {
            add("an empty command buffer (as many as a token's hand-overs)", self.g.run(|_| {}));
        }
        by
    }

    /// The likeliest token by the logits.
    pub fn likeliest(&self) -> usize {
        let l = get(&self.logits, 0, self.n_vocab);
        (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b })
    }
}
