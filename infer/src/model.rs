//! The transformer (the "llama" family: RMS norm, rotary positions, grouped attention, SwiGLU), run on
//! the processor, one token at a time, with what was computed for earlier tokens kept.
//!
//! Weights stay as the file has them: 8-bit numbers in blocks of 32 with a scale each (Q8_0). What is
//! multiplied with them is brought to the same form first, as llama.cpp does on a processor, so a product
//! is a sum of small integers — the processor's fastest work — times two scales.
use crate::gguf::{self, Gguf, Tensor};
use crate::num;
use alloc::vec;
use alloc::vec::Vec;

type R<T> = Result<T, &'static str>;

/// Work over 0..n given out to the processors there are: `f(from, to)` is called for pieces that together
/// are 0..n, each once, and `run` returns when all are done.
pub trait Par: Sync {
    fn run(&self, n: usize, f: &(dyn Fn(usize, usize) + Sync));
}

/// One processor.
pub struct Alone;

impl Par for Alone {
    fn run(&self, n: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        f(0, n)
    }
}

/// Whether the processor has the dot-product instruction (set by whoever knows: asking the processor is
/// the system's business). With it a block's 32 products are two instructions.
pub static DOTPROD: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

struct Out(*mut f32);
// SAFETY: the pieces of work write places that do not overlap
unsafe impl Sync for Out {}

pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub eps: f32,
    pub rope_base: f32,
}

/// A matrix of Q8_0 rows: each row `cols / 32` blocks of (a half-precision scale, 32 signed bytes).
pub struct Q8<'a> {
    data: &'a [u8],
    pub rows: usize,
    pub cols: usize,
    /// the blocks' scales as ordinary floats, row after row
    scale: Vec<f32>,
}

const BLOCK: usize = 34;

/// The reference path: the weights as floats times the vector as it is, nothing rounded. Slow; for checking.
pub static EXACT: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

impl<'a> Q8<'a> {
    fn new(t: &Tensor<'a>) -> R<Q8<'a>> {
        if t.ty != gguf::Q8_0 || t.dims.len() != 2 || t.dims[0] % 32 != 0 {
            return Err("model: a weight is not a Q8_0 matrix");
        }
        let (cols, rows) = (t.dims[0], t.dims[1]);
        let nb = rows * cols / 32;
        let mut scale = Vec::with_capacity(nb);
        for b in 0..nb {
            scale.push(num::f16_to_f32(u16::from_le_bytes([t.data[b * BLOCK], t.data[b * BLOCK + 1]])));
        }
        Ok(Q8 { data: t.data, rows, cols, scale })
    }

    /// Row `r` as floats.
    fn row(&self, r: usize, out: &mut [f32]) {
        let nb = self.cols / 32;
        for b in 0..nb {
            let at = (r * nb + b) * BLOCK + 2;
            let d = self.scale[r * nb + b];
            for i in 0..32 {
                out[b * 32 + i] = d * (self.data[at + i] as i8) as f32;
            }
        }
    }

    /// out[r] = row r · x, for the first `rows` rows.
    fn mul(&self, par: &dyn Par, x: &Act, rows: usize, out: &mut [f32]) {
        let nb = self.cols / 32;
        assert!(x.q.len() == self.cols && out.len() >= rows && rows <= self.rows);
        let (from, to) = (0, rows);
        if EXACT.load(core::sync::atomic::Ordering::Relaxed) {
            let mut row = vec![0.0f32; self.cols];
            for r in from..to {
                self.row(r, &mut row);
                out[r - from] = dot(&row, &x.f);
            }
            return;
        }
        let dp = DOTPROD.load(core::sync::atomic::Ordering::Relaxed);
        let out = Out(out.as_mut_ptr());
        par.run(rows, &|from, to| {
            let out = &out;
            for r in from..to {
                let w = &self.data[r * nb * BLOCK..(r + 1) * nb * BLOCK];
                let ws = &self.scale[r * nb..(r + 1) * nb];
                // SAFETY: r < rows <= out's length, and no other piece has this r
                unsafe { *out.0.add(r) = dot_q8(w, ws, &x.q, &x.scale, dp) };
            }
        });
    }
}

/// A vector brought to Q8_0's form: per block of 32 a scale and 32 signed bytes.
pub struct Act {
    q: Vec<i8>,
    scale: Vec<f32>,
    /// the vector itself, for the reference path
    f: Vec<f32>,
}

impl Act {
    fn new(n: usize) -> Act {
        Act { q: vec![0; n], scale: vec![0.0; n / 32], f: vec![0.0; n] }
    }

    /// As llama.cpp's quantize_row_q8_0: the scale is the largest magnitude over 127, kept at half
    /// precision; each number is rounded to the nearest step (ties to even).
    fn set(&mut self, x: &[f32]) {
        debug_assert!(x.len() == self.q.len());
        if EXACT.load(core::sync::atomic::Ordering::Relaxed) {
            self.f.copy_from_slice(x);
            return;
        }
        for (b, blk) in x.chunks_exact(32).enumerate() {
            let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            self.scale[b] = num::f16_to_f32(num::f32_to_f16(d));
            round_block(blk, id, &mut self.q[b * 32..b * 32 + 32]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn round_block(x: &[f32], id: f32, q: &mut [i8]) {
    use core::arch::aarch64::*;
    // SAFETY: both slices are 32 long; NEON is part of every 64-bit ARM processor this is built for
    unsafe {
        for j in 0..8 {
            let v = vmulq_n_f32(vld1q_f32(x.as_ptr().add(j * 4)), id);
            let i = vcvtnq_s32_f32(v);
            let n = vqmovn_s16(vcombine_s16(vqmovn_s32(i), vqmovn_s32(i)));
            let mut four = [0i8; 8];
            vst1_s8(four.as_mut_ptr(), n);
            q[j * 4..j * 4 + 4].copy_from_slice(&four[..4]);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn round_block(x: &[f32], id: f32, q: &mut [i8]) {
    for i in 0..32 {
        q[i] = libm::rintf(x[i] * id) as i8;
    }
}

/// One row times a vector, both Q8_0: per block the integer sum of 32 products, times the two scales.
/// Summed as llama.cpp sums it (two running sums of four lanes, blocks taken in pairs). `dp`: the
/// processor has the dot-product instruction; the sums are the same numbers either way.
#[cfg(target_arch = "aarch64")]
fn dot_q8(w: &[u8], ws: &[f32], q: &[i8], qs: &[f32], dp: bool) -> f32 {
    use core::arch::aarch64::*;
    let nb = ws.len();
    assert!(w.len() == nb * BLOCK && q.len() == nb * 32 && qs.len() == nb);

    /// four products to a lane, as the dot-product instruction gives them
    #[inline(always)]
    unsafe fn block(w: *const u8, q: *const i8) -> float32x4_t {
        let (a0, a1) = (vld1q_s8(w as *const i8), vld1q_s8(w.add(16) as *const i8));
        let (b0, b1) = (vld1q_s8(q), vld1q_s8(q.add(16)));
        let p0 = vpaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(a0), vget_low_s8(b0))), vpaddlq_s16(vmull_high_s8(a0, b0)));
        let p1 = vpaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(a1), vget_low_s8(b1))), vpaddlq_s16(vmull_high_s8(a1, b1)));
        vcvtq_f32_s32(vaddq_s32(p0, p1))
    }
    #[inline]
    #[target_feature(enable = "dotprod")]
    unsafe fn block_dp(w: *const u8, q: *const i8) -> float32x4_t {
        let (a0, a1) = (vld1q_s8(w as *const i8), vld1q_s8(w.add(16) as *const i8));
        let (b0, b1) = (vld1q_s8(q), vld1q_s8(q.add(16)));
        let mut acc = vdupq_n_s32(0);
        core::arch::asm!(
            "sdot {acc:v}.4s, {a0:v}.16b, {b0:v}.16b",
            "sdot {acc:v}.4s, {a1:v}.16b, {b1:v}.16b",
            acc = inout(vreg) acc, a0 = in(vreg) a0, b0 = in(vreg) b0, a1 = in(vreg) a1, b1 = in(vreg) b1,
            options(pure, nomem, nostack)
        );
        vcvtq_f32_s32(acc)
    }
    macro_rules! row {
        ($block:ident, $w:ident, $ws:ident, $q:ident, $qs:ident, $nb:ident) => {{
            let (w, ws, q, qs, nb) = ($w, $ws, $q, $qs, $nb);
            let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (wp, qp) = (w.as_ptr(), q.as_ptr());
            let mut i = 0;
            while i + 1 < nb {
                s0 = vmlaq_n_f32(s0, $block(wp.add(i * BLOCK + 2), qp.add(i * 32)), ws[i] * qs[i]);
                s1 = vmlaq_n_f32(s1, $block(wp.add((i + 1) * BLOCK + 2), qp.add((i + 1) * 32)), ws[i + 1] * qs[i + 1]);
                i += 2;
            }
            let mut sum = vaddvq_f32(s0) + vaddvq_f32(s1);
            if i < nb {
                sum += vaddvq_f32($block(wp.add(i * BLOCK + 2), qp.add(i * 32))) * ws[i] * qs[i];
            }
            sum
        }};
    }
    #[target_feature(enable = "dotprod")]
    unsafe fn with_dp(w: &[u8], ws: &[f32], q: &[i8], qs: &[f32], nb: usize) -> f32 {
        row!(block_dp, w, ws, q, qs, nb)
    }
    // SAFETY: the lengths were checked above; `dp` says the instruction is there
    unsafe {
        if dp {
            with_dp(w, ws, q, qs, nb)
        } else {
            row!(block, w, ws, q, qs, nb)
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dot_q8(w: &[u8], ws: &[f32], q: &[i8], qs: &[f32], _dp: bool) -> f32 {
    let mut sum = 0.0;
    for b in 0..ws.len() {
        let mut s = 0i32;
        for i in 0..32 {
            s += (w[b * BLOCK + 2 + i] as i8) as i32 * q[b * 32 + i] as i32;
        }
        sum += s as f32 * ws[b] * qs[b];
    }
    sum
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 4];
    let n = a.len() / 4 * 4;
    for i in (0..n).step_by(4) {
        for k in 0..4 {
            s[k] += a[i + k] * b[i + k];
        }
    }
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
    for i in n..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

fn floats(g: &Gguf, name: &str, n: usize) -> R<Vec<f32>> {
    let t = g.tensor(name).ok_or("model: a tensor is missing")?;
    if t.ty != gguf::F32 || t.data.len() != n * 4 {
        return Err("model: a vector is not what the model's size says");
    }
    Ok(t.data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

/// x scaled to unit root-mean-square, times the layer's own weights.
fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f64 = x.iter().map(|v| (*v * *v) as f64).sum();
    let scale = 1.0 / num::sqrt((ss / x.len() as f64) as f32 + eps);
    for i in 0..x.len() {
        out[i] = x[i] * scale * w[i];
    }
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    q: Q8<'a>,
    k: Q8<'a>,
    v: Q8<'a>,
    o: Q8<'a>,
    ffn_norm: Vec<f32>,
    gate: Q8<'a>,
    up: Q8<'a>,
    down: Q8<'a>,
}

pub struct Model<'a> {
    pub cfg: Config,
    embd: Q8<'a>,
    layers: Vec<Layer<'a>>,
    out_norm: Vec<f32>,
    /// its own matrix out, when the file has one (else the token matrix serves both ways)
    output: Option<Q8<'a>>,
    /// the processors its products are given out to
    pub par: &'a dyn Par,
}

/// What a conversation has run up: the keys and values of every token so far, and working room.
pub struct Session {
    pub n_ctx: usize,
    pub n_past: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    kv: Vec<f32>,
    att: Vec<f32>,
    mix: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    a_embd: Act,
    a_ff: Act,
    /// (cosine, sine) of each pair's angle at the token's position
    turn: Vec<(f32, f32)>,
    /// how likely each token is to come next, before the softmax: filled by `eval` with `want` true
    pub logits: Vec<f32>,
}

impl<'a> Model<'a> {
    pub fn load(g: &Gguf<'a>) -> R<Model<'a>> {
        if g.str("general.architecture") != Some("llama") {
            return Err("model: only the llama family is in this build");
        }
        let u = |k: &str| g.uint(k).map(|v| v as usize);
        let n_embd = u("llama.embedding_length").ok_or("model: no embedding length")?;
        let n_head = u("llama.attention.head_count").ok_or("model: no head count")?;
        let embd = Q8::new(g.tensor("token_embd.weight").ok_or("model: no token matrix")?)?;
        let cfg = Config {
            n_layer: u("llama.block_count").ok_or("model: no layer count")?,
            n_embd,
            n_ff: u("llama.feed_forward_length").ok_or("model: no feed-forward length")?,
            n_head,
            n_kv_head: u("llama.attention.head_count_kv").unwrap_or(n_head),
            head_dim: n_embd / n_head.max(1),
            n_vocab: embd.rows,
            n_ctx_train: u("llama.context_length").unwrap_or(2048),
            eps: g.float("llama.attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            rope_base: g.float("llama.rope.freq_base").unwrap_or(10000.0) as f32,
        };
        if cfg.n_head == 0 || cfg.n_kv_head == 0 || n_embd % n_head != 0 || n_head % cfg.n_kv_head != 0 || cfg.head_dim % 2 != 0
            || n_embd % 32 != 0 || cfg.n_ff % 32 != 0 || embd.cols != n_embd
        {
            return Err("model: sizes this build cannot run");
        }
        let kv_dim = cfg.n_kv_head * cfg.head_dim;
        let mut name = alloc::string::String::new();
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let mut t = |what: &str, rows: usize, cols: usize| -> R<Q8<'a>> {
                use core::fmt::Write;
                name.clear();
                let _ = write!(name, "blk.{l}.{what}.weight");
                let q = Q8::new(g.tensor(&name).ok_or("model: a layer's matrix is missing")?)?;
                if q.rows != rows || q.cols != cols {
                    return Err("model: a layer's matrix is not the size the model says");
                }
                Ok(q)
            };
            let (q, k, v) = (t("attn_q", n_embd, n_embd)?, t("attn_k", kv_dim, n_embd)?, t("attn_v", kv_dim, n_embd)?);
            let o = t("attn_output", n_embd, n_embd)?;
            let (gate, up, down) = (t("ffn_gate", cfg.n_ff, n_embd)?, t("ffn_up", cfg.n_ff, n_embd)?, t("ffn_down", n_embd, cfg.n_ff)?);
            let norm = |what: &str| floats(g, &alloc::format!("blk.{l}.{what}.weight"), n_embd);
            layers.push(Layer { attn_norm: norm("attn_norm")?, q, k, v, o, ffn_norm: norm("ffn_norm")?, gate, up, down });
        }
        let output = match g.tensor("output.weight") {
            Some(t) => Some(Q8::new(t)?),
            None => None,
        };
        Ok(Model { out_norm: floats(g, "output_norm.weight", n_embd)?, cfg, embd, layers, output, par: &Alone })
    }

    /// Work to time, each returning something so that it is done: the token matrix times a vector (the
    /// largest product of a token), a vector rounded 1000 times, 100,000 exponentials, 100,000 sines.
    pub fn bench(&self, s: &mut Session, what: usize) -> f32 {
        let c = &self.cfg;
        match what {
            0 => {
                for (i, v) in s.h.iter_mut().enumerate() {
                    *v = (i % 13) as f32 - 6.0;
                }
                s.a_embd.set(&s.h);
                self.embd.mul(self.par, &s.a_embd, c.n_vocab, &mut s.logits);
                s.logits[1]
            }
            1 => {
                for _ in 0..1000 {
                    s.a_embd.set(&s.h);
                }
                s.a_embd.scale[0]
            }
            2 => (0..100_000).map(|i| num::exp(-(i % 97) as f32 * 0.1)).sum(),
            _ => (0..100_000).map(|i| num::sin(i as f32 * 0.37)).sum(),
        }
    }

    /// Room for a conversation of `n_ctx` tokens.
    pub fn session(&self, n_ctx: usize) -> Session {
        let c = &self.cfg;
        let kv_dim = c.n_kv_head * c.head_dim;
        Session {
            n_ctx,
            n_past: 0,
            keys: vec![0.0; c.n_layer * n_ctx * kv_dim],
            values: vec![0.0; c.n_layer * n_ctx * kv_dim],
            x: vec![0.0; c.n_embd],
            h: vec![0.0; c.n_embd],
            q: vec![0.0; c.n_embd],
            kv: vec![0.0; kv_dim],
            att: vec![0.0; n_ctx],
            mix: vec![0.0; c.n_embd],
            gate: vec![0.0; c.n_ff],
            up: vec![0.0; c.n_ff],
            a_embd: Act::new(c.n_embd),
            a_ff: Act::new(c.n_ff),
            turn: vec![(1.0, 0.0); c.head_dim / 2],
            logits: vec![0.0; c.n_vocab],
        }
    }

    /// The next token of the conversation taken in. With `want`, `s.logits` is filled: what may follow it.
    pub fn eval(&self, s: &mut Session, token: u32, want: bool) -> R<()> {
        let c = &self.cfg;
        if s.n_past >= s.n_ctx {
            return Err("model: the conversation is as long as its room");
        }
        if token as usize >= c.n_vocab {
            return Err("model: no such token");
        }
        let pos = s.n_past;
        let (hd, kv_dim) = (c.head_dim, c.n_kv_head * c.head_dim);
        let group = c.n_head / c.n_kv_head;
        self.embd.row(token as usize, &mut s.x);

        // the turning of each pair of numbers by the position, as llama.cpp builds it
        let theta_scale = num::pow(c.rope_base, -2.0 / hd as f32);
        let mut theta = pos as f32;
        for cs in s.turn.iter_mut() {
            *cs = (num::cos(theta), num::sin(theta));
            theta *= theta_scale;
        }
        let turn = core::mem::take(&mut s.turn);
        let rotate = |v: &mut [f32]| {
            for head in v.chunks_exact_mut(hd) {
                for (pair, (cos, sin)) in head.chunks_exact_mut(2).zip(&turn) {
                    let (a, b) = (pair[0], pair[1]);
                    pair[0] = a * cos - b * sin;
                    pair[1] = a * sin + b * cos;
                }
            }
        };

        for (l, layer) in self.layers.iter().enumerate() {
            // attention
            rms_norm(&s.x, &layer.attn_norm, c.eps, &mut s.h);
            s.a_embd.set(&s.h);
            layer.q.mul(self.par, &s.a_embd, c.n_embd, &mut s.q);
            let at = (l * s.n_ctx + pos) * kv_dim;
            layer.k.mul(self.par, &s.a_embd, kv_dim, &mut s.kv);
            rotate(&mut s.kv);
            s.keys[at..at + kv_dim].copy_from_slice(&s.kv);
            layer.v.mul(self.par, &s.a_embd, kv_dim, &mut s.values[at..at + kv_dim]);
            rotate(&mut s.q);
            let scale = 1.0 / num::sqrt(hd as f32);
            let base = l * s.n_ctx * kv_dim;
            for head in 0..c.n_head {
                let q = &s.q[head * hd..(head + 1) * hd];
                let off = (head / group) * hd;
                let mut max = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let k = &s.keys[base + t * kv_dim + off..base + t * kv_dim + off + hd];
                    let a = dot(q, k) * scale;
                    s.att[t] = a;
                    max = max.max(a);
                }
                let mut sum = 0.0f32;
                for t in 0..=pos {
                    s.att[t] = num::exp(s.att[t] - max);
                    sum += s.att[t];
                }
                let out = &mut s.mix[head * hd..(head + 1) * hd];
                out.fill(0.0);
                for t in 0..=pos {
                    let p = s.att[t] / sum;
                    let v = &s.values[base + t * kv_dim + off..base + t * kv_dim + off + hd];
                    for i in 0..hd {
                        out[i] += p * v[i];
                    }
                }
            }
            s.a_embd.set(&s.mix);
            layer.o.mul(self.par, &s.a_embd, c.n_embd, &mut s.h);
            for i in 0..c.n_embd {
                s.x[i] += s.h[i];
            }
            // feed-forward: silu(gate) * up, then down
            rms_norm(&s.x, &layer.ffn_norm, c.eps, &mut s.h);
            s.a_embd.set(&s.h);
            layer.gate.mul(self.par, &s.a_embd, c.n_ff, &mut s.gate);
            layer.up.mul(self.par, &s.a_embd, c.n_ff, &mut s.up);
            for i in 0..c.n_ff {
                let g = s.gate[i];
                s.gate[i] = g / (1.0 + num::exp(-g)) * s.up[i];
            }
            s.a_ff.set(&s.gate);
            layer.down.mul(self.par, &s.a_ff, c.n_embd, &mut s.h);
            for i in 0..c.n_embd {
                s.x[i] += s.h[i];
            }
        }
        s.turn = turn;
        s.n_past += 1;
        if want {
            rms_norm(&s.x, &self.out_norm, c.eps, &mut s.h);
            s.a_embd.set(&s.h);
            self.output.as_ref().unwrap_or(&self.embd).mul(self.par, &s.a_embd, c.n_vocab, &mut s.logits);
        }
        Ok(())
    }
}

/// The likeliest token.
pub fn greedy(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// A token drawn from the likeliest: among the 40 likeliest, those that together make `top_p` of the
/// chance, each in proportion to its share at this `temperature` (0: the likeliest, always). `rng` is the
/// state of the dice (never 0).
pub fn sample(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> u32 {
    if temperature <= 0.0 {
        return greedy(logits);
    }
    const K: usize = 40;
    let mut top: [(f32, u32); K] = [(f32::NEG_INFINITY, 0); K];
    for (i, v) in logits.iter().enumerate() {
        if *v > top[K - 1].0 {
            let mut at = K - 1;
            while at > 0 && top[at - 1].0 < *v {
                top[at] = top[at - 1];
                at -= 1;
            }
            top[at] = (*v, i as u32);
        }
    }
    let n = K.min(logits.len());
    let mut p = [0.0f32; K];
    let mut sum = 0.0;
    for i in 0..n {
        p[i] = num::exp((top[i].0 - top[0].0) / temperature);
        sum += p[i];
    }
    let (mut kept, mut mass) = (0, 0.0);
    while kept < n {
        mass += p[kept] / sum;
        kept += 1;
        if mass >= top_p {
            break;
        }
    }
    let total: f32 = p[..kept].iter().sum();
    // xorshift64*
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let u = ((rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32) * total;
    let mut acc = 0.0;
    for i in 0..kept {
        acc += p[i];
        if u < acc {
            return top[i].1;
        }
    }
    top[kept - 1].1
}
