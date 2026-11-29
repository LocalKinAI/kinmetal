//! The same model on the graphics processor, with arithmetic of our own written for it (Metal): no
//! llama.cpp and no MLX under it. For the two families kinfer-bare knows, weights of 8 bits.
//!   kgpu <model.gguf> chat <message> [n]      the reply, the likeliest token each time
//!   kgpu <model.gguf> gen <prompt> [n]
//! KGPU_TOP=1 shows the five likeliest at every step; KGPU_AHEAD=k has the graphics processor write k tokens
//! before the processor looks (default 1: it looks after every token).
use kinfer_core::gguf::{self, Gguf, Tensor};
use kinfer_core::tok;
use metal::*;
use std::io::Write;
use std::time::Instant;

mod bench;
mod big;
mod ornith;
mod ornith_batch;
mod ornith_gpu;
mod serve;
mod serve_fn;
mod tools;

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct P {
    uint w, s, f, rows;
    uint cols, nb, flags, n;
    uint pos, base, n_ctx, hd;
    uint n_head, group, n_embd, tok;
    float eps, scale, rope_base, pad;
    uint w2, s2, halves, nkv;
    uint sgs, rps, nf, p3;
};

// A row of 8-bit weights (32 to a block, a half-precision scale a block) times a vector of floats, as one
// of the 32 threads that share the row sees it: thread `ti` takes every 32nd piece of 16 weights, and the
// 32 sums are added up by whoever called. (A thread of this processor is slow at a long loop and there are
// very many threads: a row is cut up small.)
static inline float row_part(const device int *W, const device half *S, const device float4 *x, uint w, uint s, uint nb, uint ti) {
    float sum = 0.0f;
    for (uint u = ti; u < nb * 2; u += 32) {
        uint wb = w + u * 4, xb = u * 4;
        float4 a = float4(as_type<char4>(W[wb])) * x[xb] + float4(as_type<char4>(W[wb + 1])) * x[xb + 1]
                 + float4(as_type<char4>(W[wb + 2])) * x[xb + 2] + float4(as_type<char4>(W[wb + 3])) * x[xb + 3];
        sum += (a.x + a.y + a.z + a.w) * float(S[s + u / 2]);
    }
    return sum;
}

// The same with the vector taken through a layer's norm on the way: each of its numbers times the norm's
// own weight (the scaling to unit root-mean-square is one number, multiplied in afterwards by the caller).
static inline float row_part_n(const device int *W, const device half *S, const device float4 *x, const device float4 *nw,
                               uint w, uint s, uint nb, uint ti) {
    float sum = 0.0f;
    for (uint u = ti; u < nb * 2; u += 32) {
        uint wb = w + u * 4, xb = u * 4;
        float4 a = float4(as_type<char4>(W[wb])) * (x[xb] * nw[xb]) + float4(as_type<char4>(W[wb + 1])) * (x[xb + 1] * nw[xb + 1])
                 + float4(as_type<char4>(W[wb + 2])) * (x[xb + 2] * nw[xb + 2]) + float4(as_type<char4>(W[wb + 3])) * (x[xb + 3] * nw[xb + 3]);
        sum += (a.x + a.y + a.z + a.w) * float(S[s + u / 2]);
    }
    return sum;
}

// one over the root-mean-square of x (n numbers), worked out by the 32 threads together
static inline float unit_scale(const device float4 *x, uint n, float eps, uint ti) {
    float ss = 0.0f;
    for (uint k = ti; k < n / 4; k += 32) ss += dot(x[k], x[k]);
    return 1.0f / sqrt(simd_sum(ss) / float(n) + eps);
}

// the token's row of the token matrix, as floats
kernel void embed(constant P &p [[buffer(0)]], const device char *W [[buffer(1)]], const device half *S [[buffer(2)]],
                  const device uint *tok [[buffer(3)]], device float *x [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.cols) return;
    uint t = tok[p.tok];
    x[i] = float(W[p.w * 4 + t * p.cols + i]) * float(S[p.s + t * p.nb + i / 32]);
}

// out[r] = row r . x (+ what is added to it, + what was there); 32 threads to `rps` rows. With flag 4, x is
// first taken through the norm whose weights are at N.
kernel void matvec(constant P &p [[buffer(0)]], const device int *W [[buffer(1)]], const device half *S [[buffer(2)]],
                   const device float *F [[buffer(3)]], const device float4 *x [[buffer(4)]], device float *out [[buffer(5)]],
                   const device float4 *N [[buffer(6)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r0 = (tg.x * p.sgs + sg) * p.rps;
    if (r0 >= p.rows) return;
    bool normed = (p.flags & 4) != 0;
    float scale = normed ? unit_scale(x, p.cols, p.eps, ti) : 1.0f;
    for (uint k = 0; k < p.rps; k++) {
        uint r = r0 + k;
        if (r >= p.rows) break;
        uint w = p.w + r * (p.cols / 4), s = p.s + r * p.nb;
        float v = normed ? scale * simd_sum(row_part_n(W, S, x, N + p.nf / 4, w, s, p.nb, ti)) : simd_sum(row_part(W, S, x, w, s, p.nb, ti));
        if (ti == 0) {
            if (p.flags & 1) v += F[p.f + r];
            if (p.flags & 2) v += out[r];
            out[r] = v;
        }
    }
}

// x scaled to unit root-mean-square, times a norm's own weights: for the product with so many rows that
// working the scaling out in every one of them costs more than an order of its own (one group of 1024
// threads; the sum of squares gathered through the 32 smaller groups)
kernel void rmsnorm(constant P &p [[buffer(0)]], const device float *x [[buffer(1)]], const device float *F [[buffer(2)]],
                    device float *h [[buffer(3)]], uint i [[thread_index_in_threadgroup]], ushort ti [[thread_index_in_simdgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    float v = i < p.n ? x[i] : 0.0f;
    float ss = simd_sum(v * v);
    if (ti == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint k = 0; k < 32; k++) ss += part[k];
    if (i < p.n) h[i] = v * (1.0f / sqrt(ss / float(p.n) + p.eps)) * F[p.nf + i];
}

// silu(gate row . h) * (up row . h); 32 threads to a row
kernel void gateup(constant P &p [[buffer(0)]], const device int *W [[buffer(1)]], const device half *S [[buffer(2)]],
                   const device float4 *x [[buffer(4)]], device float *out [[buffer(5)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r = tg.x * p.sgs + sg;
    if (r >= p.rows) return;
    float g = simd_sum(row_part(W, S, x, p.w + r * (p.cols / 4), p.s + r * p.nb, p.nb, ti));
    float u = simd_sum(row_part(W, S, x, p.w2 + r * (p.cols / 4), p.s2 + r * p.nb, p.nb, ti));
    if (ti == 0) out[r] = g / (1.0f + exp(-g)) * u;
}

// q and k turned by the position; k and v put with those of the tokens before
kernel void kvstore(constant P &p [[buffer(0)]], const device float *qkv [[buffer(1)]], device float *qr [[buffer(2)]],
                    device float *keys [[buffer(3)]], device float *vals [[buffer(4)]], const device float *turn [[buffer(5)]],
                    uint i [[thread_position_in_grid]]) {
    uint hd = p.hd, kv = p.nkv * hd;
    if (i >= p.n_embd + kv) return;
    uint j = i % hd, hh = hd / 2;
    uint pair = p.halves ? j % hh : j / 2;
    bool first = p.halves ? j < hh : (j & 1) == 0;
    uint step = p.halves ? hh : 1;
    float a = qkv[i], b = qkv[first ? i + step : i - step];
    float c = turn[2 * pair], s = turn[2 * pair + 1];
    float rot = first ? a * c - b * s : b * s + a * c;
    if (i < p.n_embd) {
        qr[i] = rot;
    } else {
        uint m = i - p.n_embd;
        uint at = p.base + ((m / hd) * p.n_ctx + p.pos) * hd + j;
        keys[at] = rot;
        vals[at] = qkv[i + kv];
    }
}

// One head's attention, a group of 1024 threads to a head: how well each earlier token's key answers the
// head's question, those scores made shares that add up to one, and the values mixed by the shares. A thread
// has every 1024th token; the largest score and the sum are gathered through the 32 smaller groups a group
// is made of; for the mixing 1024 / hd threads share each number of the result.
kernel void attend(constant P &p [[buffer(0)]], const device float4 *qr [[buffer(1)]], const device float4 *keys [[buffer(2)]],
                   const device float *vals [[buffer(3)]], device float *out [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                   uint i [[thread_index_in_threadgroup]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[2048];
    threadgroup float part[1024];
    uint h = tg.x, hd = p.hd;
    uint q4 = h * hd / 4;
    uint kb = p.base + (h / p.group) * p.n_ctx * hd;
    float m = -INFINITY;
    for (uint t = i; t < p.n; t += 1024) {
        float4 a = float4(0.0f);
        uint k4 = (kb + t * hd) / 4;
        for (uint j = 0; j < hd / 4; j++) a += qr[q4 + j] * keys[k4 + j];
        float v = (a.x + a.y + a.z + a.w) * p.scale;
        sh[t] = v;
        m = max(m, v);
    }
    m = simd_max(m);
    if (ti == 0) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = part[0];
    for (uint k = 1; k < 32; k++) m = max(m, part[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint t = i; t < p.n; t += 1024) { float e = exp(sh[t] - m); sh[t] = e; sum += e; }
    sum = simd_sum(sum);
    if (ti == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint k = 0; k < 32; k++) sum += part[k];
    float inv = 1.0f / sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint j = i % hd, stripe = i / hd, stripes = 1024 / hd;
    float acc = 0.0f;
    for (uint t = stripe; t < p.n; t += stripes) acc += sh[t] * vals[kb + t * hd + j];
    part[i] = acc * inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < hd) {
        float o = 0.0f;
        for (uint k = 0; k < stripes; k++) o += part[k * hd + i];
        out[h * hd + i] = o;
    }
}

// the likeliest token, written where the next token is read from (one group of 1024 threads: each looks
// through its share, then the best of two is kept in ten halvings; of equals the earlier)
kernel void argmax(constant P &p [[buffer(0)]], const device float *logits [[buffer(1)]], device uint *tok [[buffer(2)]],
                   uint i [[thread_position_in_threadgroup]]) {
    threadgroup float bv[1024];
    threadgroup uint bi[1024];
    float v = -INFINITY;
    uint at = 0xffffffffu;
    for (uint k = i; k < p.n; k += 1024) {
        if (logits[k] > v) { v = logits[k]; at = k; }
    }
    bv[i] = v;
    bi[i] = at;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 512; s > 0; s >>= 1) {
        if (i < s) {
            float ov = bv[i + s];
            uint oi = bi[i + s];
            if (ov > bv[i] || (ov == bv[i] && oi < bi[i])) { bv[i] = ov; bi[i] = oi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i == 0) tok[p.tok] = bi[0];
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct P {
    w: u32,
    s: u32,
    f: u32,
    rows: u32,
    cols: u32,
    nb: u32,
    flags: u32,
    n: u32,
    pos: u32,
    base: u32,
    n_ctx: u32,
    hd: u32,
    n_head: u32,
    group: u32,
    n_embd: u32,
    tok: u32,
    eps: f32,
    scale: f32,
    rope_base: f32,
    pad: f32,
    w2: u32,
    s2: u32,
    halves: u32,
    nkv: u32,
    /// rows a group of threads takes (32 threads to a row)
    sgs: u32,
    /// rows the 32 threads of one small group take, one after another
    rps: u32,
    /// where the norm's weights are, when the vector goes through a norm on the way
    nf: u32,
    p3: u32,
}

/// Where a matrix lies in the weights (in words of four bytes) and in the scales, and its size.
#[derive(Clone, Copy)]
struct Mat {
    w: u32,
    s: u32,
    rows: u32,
    cols: u32,
}

struct Layer {
    norm1: u32,
    qkv: Mat,
    bias: u32,
    o: Mat,
    norm2: u32,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// The weights put where the graphics processor reads them: the 8-bit numbers of all matrices one after
/// another, their scales (as the file has them, half precision), and the float vectors. With nowhere to
/// put them it only counts.
struct Fill {
    w: *mut u8,
    s: *mut u16,
    f: *mut f32,
    w_at: usize,
    s_at: usize,
    f_at: usize,
}

impl Fill {
    fn mat(&mut self, t: &Tensor, rows: usize, cols: usize) -> Mat {
        assert!(t.ty == gguf::Q8_0 && t.dims.len() == 2 && t.dims[0] == cols && t.dims[1] == rows && cols % 32 == 0, "a matrix is not what this build reads: {}", t.name);
        let blocks = rows * cols / 32;
        assert!(t.data.len() == blocks * 34);
        let m = Mat { w: (self.w_at / 4) as u32, s: self.s_at as u32, rows: rows as u32, cols: cols as u32 };
        if !self.w.is_null() {
            for b in 0..blocks {
                let src = &t.data[b * 34..b * 34 + 34];
                // SAFETY: the room was counted by a first pass of this same code
                unsafe {
                    *self.s.add(self.s_at + b) = u16::from_le_bytes([src[0], src[1]]);
                    std::ptr::copy_nonoverlapping(src.as_ptr().add(2), self.w.add(self.w_at + b * 32), 32);
                }
            }
        }
        self.w_at += rows * cols;
        self.s_at += blocks;
        m
    }

    fn vec(&mut self, t: Option<&Tensor>, n: usize) -> u32 {
        let at = self.f_at;
        if !self.f.is_null() {
            for i in 0..n {
                let v = match t {
                    Some(t) => {
                        assert!(t.ty == gguf::F32 && t.data.len() == n * 4, "a vector is not what this build reads: {}", t.name);
                        f32::from_le_bytes(t.data[i * 4..i * 4 + 4].try_into().unwrap())
                    }
                    None => 0.0,
                };
                // SAFETY: as above
                unsafe { *self.f.add(at + i) = v };
            }
        }
        self.f_at += n;
        at as u32
    }
}

struct Cfg {
    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    nkv: usize,
    hd: usize,
    n_vocab: usize,
    eps: f32,
    rope_base: f32,
    halves: bool,
}

struct Plan {
    embd: Mat,
    out: Mat,
    out_norm: u32,
    layers: Vec<Layer>,
}

fn plan(g: &Gguf, c: &Cfg, fill: &mut Fill) -> Plan {
    let t = |name: &str| g.tensor(name).unwrap_or_else(|| panic!("no {name} in the file"));
    let embd = fill.mat(t("token_embd.weight"), c.n_vocab, c.n_embd);
    let out = match g.tensor("output.weight") {
        Some(o) => fill.mat(o, c.n_vocab, c.n_embd),
        None => embd,
    };
    let out_norm = fill.vec(Some(t("output_norm.weight")), c.n_embd);
    let kv = c.nkv * c.hd;
    let mut layers = Vec::new();
    for l in 0..c.n_layer {
        let n = |what: &str| format!("blk.{l}.{what}");
        let norm1 = fill.vec(Some(t(&n("attn_norm.weight"))), c.n_embd);
        // q, k and v one after another: one product for the three
        let q = fill.mat(t(&n("attn_q.weight")), c.n_embd, c.n_embd);
        fill.mat(t(&n("attn_k.weight")), kv, c.n_embd);
        fill.mat(t(&n("attn_v.weight")), kv, c.n_embd);
        let bias = fill.vec(g.tensor(&n("attn_q.bias")), c.n_embd);
        fill.vec(g.tensor(&n("attn_k.bias")), kv);
        fill.vec(g.tensor(&n("attn_v.bias")), kv);
        let o = fill.mat(t(&n("attn_output.weight")), c.n_embd, c.n_embd);
        let norm2 = fill.vec(Some(t(&n("ffn_norm.weight"))), c.n_embd);
        let gate = fill.mat(t(&n("ffn_gate.weight")), c.n_ff, c.n_embd);
        let up = fill.mat(t(&n("ffn_up.weight")), c.n_ff, c.n_embd);
        let down = fill.mat(t(&n("ffn_down.weight")), c.n_embd, c.n_ff);
        layers.push(Layer { norm1, qkv: Mat { rows: (c.n_embd + 2 * kv) as u32, ..q }, bias, o, norm2, gate, up, down });
    }
    Plan { embd, out, out_norm, layers }
}

struct Gpu {
    c: Cfg,
    n_ctx: usize,
    plan: Plan,
    queue: CommandQueue,
    k_embed: ComputePipelineState,
    k_norm: ComputePipelineState,
    k_matvec: ComputePipelineState,
    k_gateup: ComputePipelineState,
    k_kvstore: ComputePipelineState,
    k_attend: ComputePipelineState,
    k_argmax: ComputePipelineState,
    w: Buffer,
    s: Buffer,
    f: Buffer,
    x: Buffer,
    h: Buffer,
    qkv: Buffer,
    qr: Buffer,
    mixed: Buffer,
    act: Buffer,
    keys: Buffer,
    vals: Buffer,
    logits: Buffer,
    tok: Buffer,
    group: u64,
    /// rows a group of threads takes in a product
    rows: u64,
    /// rows 32 threads take one after another in the last product (it has very many short rows)
    out_rps: u64,
}

fn size(n: u64) -> MTLSize {
    MTLSize { width: n, height: 1, depth: 1 }
}

impl Gpu {
    fn go(&self, enc: &ComputeCommandEncoderRef, k: &ComputePipelineState, p: &P, bufs: &[(u64, &Buffer)], threads: u64) {
        enc.set_compute_pipeline_state(k);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, p as *const P as *const _);
        for (i, b) in bufs {
            enc.set_buffer(*i, Some(b), 0);
        }
        enc.dispatch_threads(size(threads), size(self.group.min(threads)));
    }

    /// As `go`, for the kinds of order that give 32 threads to `rps` of `n` rows (`self.rows` such small
    /// groups to a group).
    fn go32(&self, enc: &ComputeCommandEncoderRef, k: &ComputePipelineState, p: &P, bufs: &[(u64, &Buffer)], n: u64, rps: u64) {
        let p = P { sgs: self.rows as u32, rps: rps as u32, ..*p };
        enc.set_compute_pipeline_state(k);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
        for (i, b) in bufs {
            enc.set_buffer(*i, Some(b), 0);
        }
        enc.dispatch_thread_groups(size(n.div_ceil(self.rows * rps)), size(32 * self.rows));
    }

    fn base(&self, pos: usize) -> P {
        let c = &self.c;
        P {
            n_embd: c.n_embd as u32,
            hd: c.hd as u32,
            n_head: c.n_head as u32,
            group: (c.n_head / c.nkv) as u32,
            nkv: c.nkv as u32,
            n_ctx: self.n_ctx as u32,
            pos: pos as u32,
            n: (pos + 1) as u32,
            eps: c.eps,
            scale: 1.0 / (c.hd as f32).sqrt(),
            halves: c.halves as u32,
            ..P::default()
        }
    }

    // the six kinds of order a layer is made of, and the three around the layers
    fn o_embed(&self, enc: &ComputeCommandEncoderRef, b: &P, tok: usize) {
        let e = &self.plan.embd;
        let p = P { tok: tok as u32, w: e.w, s: e.s, rows: e.rows, cols: e.cols, nb: e.cols / 32, ..*b };
        self.go(enc, &self.k_embed, &p, &[(1, &self.w), (2, &self.s), (3, &self.tok), (4, &self.x)], self.c.n_embd as u64);
    }
    /// out = (+)= m . from; `norm`: `from` goes through the norm with those weights on the way
    fn o_mat(&self, enc: &ComputeCommandEncoderRef, b: &P, m: &Mat, flags: u32, bias: u32, norm: Option<u32>, from: &Buffer, out: &Buffer, rps: u64) {
        let p = P { w: m.w, s: m.s, rows: m.rows, cols: m.cols, nb: m.cols / 32, flags: flags | if norm.is_some() { 4 } else { 0 }, f: bias, nf: norm.unwrap_or(0), ..*b };
        self.go32(enc, &self.k_matvec, &p, &[(1, &self.w), (2, &self.s), (3, &self.f), (4, from), (5, out), (6, &self.f)], m.rows as u64, rps);
    }
    /// h = x through the norm with the weights at `f`
    fn o_norm(&self, enc: &ComputeCommandEncoderRef, b: &P, f: u32) {
        enc.set_compute_pipeline_state(&self.k_norm);
        let p = P { nf: f, n: self.c.n_embd as u32, ..*b };
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
        enc.set_buffer(1, Some(&self.x), 0);
        enc.set_buffer(2, Some(&self.f), 0);
        enc.set_buffer(3, Some(&self.h), 0);
        enc.dispatch_thread_groups(size(1), size(1024));
    }
    fn o_gateup(&self, enc: &ComputeCommandEncoderRef, b: &P, l: &Layer) {
        let m = &l.gate;
        let p = P { w: m.w, s: m.s, rows: m.rows, cols: m.cols, nb: m.cols / 32, w2: l.up.w, s2: l.up.s, ..*b };
        self.go32(enc, &self.k_gateup, &p, &[(1, &self.w), (2, &self.s), (4, &self.h), (5, &self.act)], m.rows as u64, 1);
    }
    fn o_keep(&self, enc: &ComputeCommandEncoderRef, at: &P, turn: &[f32]) {
        let c = &self.c;
        enc.set_compute_pipeline_state(&self.k_kvstore);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, at as *const P as *const _);
        enc.set_buffer(1, Some(&self.qkv), 0);
        enc.set_buffer(2, Some(&self.qr), 0);
        enc.set_buffer(3, Some(&self.keys), 0);
        enc.set_buffer(4, Some(&self.vals), 0);
        enc.set_bytes(5, (c.hd * 4) as u64, turn.as_ptr() as *const _);
        enc.dispatch_threads(size((c.n_embd + c.nkv * c.hd) as u64), size(self.group));
    }
    fn o_attend(&self, enc: &ComputeCommandEncoderRef, at: &P) {
        enc.set_compute_pipeline_state(&self.k_attend);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, at as *const P as *const _);
        enc.set_buffer(1, Some(&self.qr), 0);
        enc.set_buffer(2, Some(&self.keys), 0);
        enc.set_buffer(3, Some(&self.vals), 0);
        enc.set_buffer(4, Some(&self.mixed), 0);
        enc.dispatch_thread_groups(size(self.c.n_head as u64), size(1024));
    }
    fn o_pick(&self, enc: &ComputeCommandEncoderRef, b: &P, into: usize) {
        enc.set_compute_pipeline_state(&self.k_argmax);
        let p = P { n: self.c.n_vocab as u32, tok: into as u32, ..*b };
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
        enc.set_buffer(1, Some(&self.logits), 0);
        enc.set_buffer(2, Some(&self.tok), 0);
        enc.dispatch_thread_groups(size(1), size(1024));
    }

    /// The orders for one token: the token at place `tok` of the token buffer taken in at position `pos`;
    /// with `want`, what may follow it is worked out, and with `pick` the likeliest is written at place
    /// `tok + 1` (so that the next token's orders can follow without the processor looking).
    fn token(&self, enc: &ComputeCommandEncoderRef, pos: usize, tok: usize, want: bool, pick: bool) {
        let c = &self.c;
        let base = self.base(pos);
        // the turning of each pair of numbers by the position, as llama.cpp builds it
        let mut turn = [0.0f32; 512];
        let theta_scale = c.rope_base.powf(-2.0 / c.hd as f32);
        let mut theta = pos as f32;
        for i in 0..c.hd / 2 {
            turn[2 * i] = theta.cos();
            turn[2 * i + 1] = theta.sin();
            theta *= theta_scale;
        }
        self.o_embed(enc, &base, tok);
        for (l, layer) in self.plan.layers.iter().enumerate() {
            let at = P { base: (l * c.nkv * self.n_ctx * c.hd) as u32, ..base };
            self.o_mat(enc, &base, &layer.qkv, 1, layer.bias, Some(layer.norm1), &self.x, &self.qkv, 1);
            self.o_keep(enc, &at, &turn);
            self.o_attend(enc, &at);
            self.o_mat(enc, &base, &layer.o, 2, 0, None, &self.mixed, &self.x, 1);
            self.o_norm(enc, &base, layer.norm2);
            self.o_gateup(enc, &base, layer);
            self.o_mat(enc, &base, &layer.down, 2, 0, None, &self.act, &self.x, 1);
        }
        if want {
            self.o_mat(enc, &base, &self.plan.out, 0, 0, Some(self.plan.out_norm), &self.x, &self.logits, self.out_rps);
            if pick {
                self.o_pick(enc, &base, tok + 1);
            }
        }
    }

    /// Each kind of order timed by itself: 100 of it in one go, at position `pos` of layer 0.
    fn prof(&self, pos: usize) {
        let c = &self.c;
        let base = self.base(pos);
        let l = &self.plan.layers[0];
        let turn = [0.5f32; 512];
        let per_token = c.n_layer as f64;
        let mut total = 0.0;
        let mut time = |name: &str, times: f64, f: &dyn Fn(&ComputeCommandEncoderRef)| {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = Instant::now();
                self.run(|enc| {
                    for _ in 0..100 {
                        f(enc);
                    }
                });
                best = best.min(t.elapsed().as_secs_f64());
            }
            let us = best * 1e6 / 100.0;
            total += us * times;
            eprintln!("   {:22} {:7.1} microseconds each, x {:3.0} a token = {:6.2} ms", name, us, times, us * times / 1e3);
        };
        time("embed", 1.0, &|enc| self.o_embed(enc, &base, 0));
        time("norm, q k v", per_token, &|enc| self.o_mat(enc, &base, &l.qkv, 1, l.bias, Some(l.norm1), &self.x, &self.qkv, 1));
        time("turn and keep", per_token, &|enc| self.o_keep(enc, &base, &turn));
        time("attend", per_token, &|enc| self.o_attend(enc, &base));
        time("o", per_token, &|enc| self.o_mat(enc, &base, &l.o, 2, 0, None, &self.mixed, &self.x, 1));
        time("norm", per_token, &|enc| self.o_norm(enc, &base, l.norm2));
        time("gate and up", per_token, &|enc| self.o_gateup(enc, &base, l));
        time("down", per_token, &|enc| self.o_mat(enc, &base, &l.down, 2, 0, None, &self.act, &self.x, 1));
        time("norm, out", 1.0, &|enc| self.o_mat(enc, &base, &self.plan.out, 0, 0, Some(self.plan.out_norm), &self.x, &self.logits, self.out_rps));
        time("pick", 1.0, &|enc| self.o_pick(enc, &base, 1));
        eprintln!("   together {:.2} ms a token", total / 1e3);
    }

    /// Orders written by `f`, sent, and waited for.
    fn run(&self, f: impl FnOnce(&ComputeCommandEncoderRef)) {
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            f(enc);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert!(cb.status() == MTLCommandBufferStatus::Completed, "the graphics processor did not finish its orders");
        });
    }

    fn toks(&self) -> &mut [u32] {
        // SAFETY: the buffer is n_ctx tokens long, and the graphics processor is not at work when this is called
        unsafe { std::slice::from_raw_parts_mut(self.tok.contents() as *mut u32, self.n_ctx) }
    }

    fn logits(&self) -> &[f32] {
        // SAFETY: as above
        unsafe { std::slice::from_raw_parts(self.logits.contents() as *const f32, self.c.n_vocab) }
    }
}

/// A file's bytes without reading them in: the system brings a part in when it is looked at (a large model
/// is then not held twice while its weights are put on the graphics processor).
/// The whole of a mapped file will be needed: the system may read ahead.
pub(crate) fn needed(file: &'static [u8]) {
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    // SAFETY: advice (3: will be needed) about a view that `map` made and that is never unmapped
    unsafe { madvise(file.as_ptr() as *mut _, file.len(), 3) };
}

pub(crate) fn map(path: &str) -> &'static [u8] {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
    }
    let f = std::fs::File::open(path).expect("open the model");
    let len = f.metadata().expect("the model's size").len() as usize;
    // SAFETY: a private, read-only view of a file that is open; it is never unmapped (the program ends first)
    let p = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, f.as_raw_fd(), 0) };
    assert!(p as isize != -1, "the model could not be mapped");
    // SAFETY: the view is `len` bytes and lasts as long as the program
    unsafe { std::slice::from_raw_parts(p as *const u8, len) }
}

fn top(tk: &tok::Tokenizer, l: &[f32], n: usize) -> String {
    let max = l.iter().cloned().fold(f32::MIN, f32::max);
    let sum: f64 = l.iter().map(|v| ((*v - max) as f64).exp()).sum();
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|x, y| l[*y].partial_cmp(&l[*x]).unwrap());
    idx[..n].iter().map(|&i| format!("{:?} {:.4}", tk.tokens[i], ((l[i] - max) as f64).exp() / sum)).collect::<Vec<_>>().join(" | ")
}

/// Ornith on the graphics processor against the processor's working-out: the prompt through both, and for its
/// last token the vector after every layer, the experts picked, and what may follow.
fn ornith_check(path: &str, message: &str) {
    let file = map(path);
    let g = Gguf::parse(file).expect("gguf");
    let tk = tok::Tokenizer::load(&g).expect("tokenizer");
    let mut ids = tk.encode(&ornith::prompt(message));
    if let Some(n) = std::env::var("KGPU_FIRST").ok().and_then(|v| v.parse::<usize>().ok()) {
        ids.truncate(n.max(1));
    }
    let t = Instant::now();
    let gpu = ornith_gpu::Ornith::load(&g, (ids.len() + 1).max(256), 1);
    eprintln!("[{:.1} GiB of weights on the graphics processor after {:.1} s; prompt {} tokens]", gpu.bytes as f64 / 1073741824.0, t.elapsed().as_secs_f64(), ids.len());
    let mut r = ornith::Ref::new(&g);
    let last = ids.len() - 1;
    gpu.toks(0)[..ids.len()].copy_from_slice(&ids);
    if std::env::var("KGPU_BATCH").map_or(false, |v| v != "0") {
        let mut at = 0;
        while at < last {
            let n = (last - at).min(gpu.batch_most(at));
            gpu.batch(0, at, at, n, false);
            at += n;
        }
    } else {
        gpu.run(|enc| {
            for i in 0..last {
                gpu.token(enc, 0, i, i, false, false);
            }
        });
    }
    for id in &ids[..last] {
        r.eval(*id, false);
    }
    r.tracing = true;
    r.deep = std::env::var("KGPU_DEEP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let want = r.eval(ids[last], true);
    let differ = |a: &[f32], b: &[f32]| -> f64 {
        let size = b.iter().fold(0.0f64, |m, v| m.max(v.abs() as f64));
        a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((*x as f64 - *y as f64).abs())) / size.max(1e-9)
    };
    gpu.run(|enc| gpu.embed(enc, 0, last, last));
    println!("after the token's own row: differs by {:.1e} of the largest number", differ(gpu.x(), &r.trace[0]));
    let mut worst = 0.0f64;
    for il in 0..gpu.c.n_layer {
        gpu.run(|enc| gpu.layer(enc, 0, il, last));
        if il == r.deep {
            for (what, want) in &r.steps {
                println!("      {:26} differs by {:.1e}", what, differ(gpu.peek(what, want.len()), want));
            }
        }
        let d = differ(gpu.x(), &r.trace[il + 1]);
        worst = worst.max(d);
        let (mut a, mut b) = (gpu.picked(), r.picked[il].clone());
        a.sort_by_key(|e| e.0);
        b.sort_by_key(|e| e.0);
        let same = a.iter().map(|e| e.0).eq(b.iter().map(|e| e.0));
        let wd = a.iter().zip(&b).fold(0.0f32, |m, (x, y)| m.max((x.1 - y.1).abs()));
        println!("layer {:2} ({}): differs by {:.1e}; experts {}", il, if gpu.c.keeps_state(il) { "state    " } else { "attention" }, d, if same { format!("the same, shares within {:.1e}", wd) } else { format!("DIFFERENT {:?} for {:?}", a, b) });
    }
    gpu.run(|enc| gpu.head(enc, 0, last, None));
    println!("worst layer: {:.1e}", worst);
    println!("processor:          {}", top(&tk, &want, 5));
    println!("graphics processor: {}", top(&tk, gpu.logits(), 5));
}

/// Each kind of ornith's orders timed by itself: 100 of it in one go, at position `pos`.
fn ornith_prof(path: &str, pos: usize) {
    let g = Gguf::parse(map(path)).expect("gguf");
    let gpu = ornith_gpu::Ornith::load(&g, (pos + 8).next_multiple_of(4), 1);
    let time = |f: &dyn Fn(&ComputeCommandEncoderRef)| -> f64 {
        (0..5).map(|_| {
            let t = Instant::now();
            gpu.run(|enc| (0..100).for_each(|_| f(enc)));
            t.elapsed().as_secs_f64() * 1e4
        }).fold(f64::MAX, f64::min)
    };
    let (states, attns) = ((0..gpu.c.n_layer).filter(|l| gpu.c.keeps_state(*l)).count() as f64, (0..gpu.c.n_layer).filter(|l| !gpu.c.keeps_state(*l)).count() as f64);
    let mut total = 0.0;
    for (kind, il, times) in [("a state layer", 0usize, states), ("an attention layer", 3, attns)] {
        eprintln!("   {kind} (x {times} a token):");
        for (k, name) in ornith_gpu::Ornith::ORDERS.iter().enumerate() {
            if (kind.contains("attention") && k == 6) || (il == 3 && k >= 8) {
                continue;
            }
            let part = name.split(" | ").nth(if il == 3 && name.contains(" | ") { 1 } else { 0 }).unwrap();
            if part == "-" {
                continue;
            }
            let us = time(&|enc| gpu.layer_only(enc, 0, il, pos, Some(k)));
            let n = if k >= 8 { states + attns } else { times };
            total += us * n;
            eprintln!("      {:26} {:7.1} microseconds, x {:2.0} = {:5.2} ms", part, us, n, us * n / 1e3);
        }
    }
    let us = time(&|enc| gpu.head(enc, 0, pos, None));
    total += us;
    eprintln!("   the last norm and product      {:7.1} microseconds", us);
    eprintln!("   together {:.2} ms a token", total / 1e3);
}

/// Ornith on the graphics processor: the reply to one message, the likeliest token each time.
fn ornith_write(path: &str, message: &str, n: usize) {
    let file = map(path);
    let g = Gguf::parse(file).expect("gguf");
    let tk = tok::Tokenizer::load(&g).expect("tokenizer");
    let ids = tk.encode(&ornith::prompt(message));
    let ahead: usize = std::env::var("KGPU_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let t = Instant::now();
    let gpu = ornith_gpu::Ornith::load(&g, (ids.len() + n + ahead + 1).next_multiple_of(4), 1);
    eprintln!("[{:.1} GiB of weights on the graphics processor after {:.1} s; prompt {} tokens]", gpu.bytes as f64 / 1073741824.0, t.elapsed().as_secs_f64(), ids.len());
    let t1 = Instant::now();
    gpu.toks(0)[..ids.len()].copy_from_slice(&ids);
    let last = ids.len() - 1;
    if std::env::var("KGPU_BATCH").map_or(true, |v| v != "0") {
        // the question read in batches, its last token by itself (what follows it is wanted)
        let mut at = 0;
        while at < last {
            let n = (last - at).min(gpu.batch_most(at));
            gpu.batch(0, at, at, n, false);
            at += n;
        }
        gpu.run(|enc| gpu.token(enc, 0, last, last, true, true));
    } else {
        gpu.run(|enc| {
            for i in 0..ids.len() {
                gpu.token(enc, 0, i, i, i + 1 == ids.len(), true);
            }
        });
    }
    if std::env::var("KGPU_TOP").is_ok() {
        // the five likeliest first words and their shares
        let l = gpu.logits();
        let mut idx: Vec<usize> = (0..l.len()).collect();
        idx.sort_by(|x, y| l[*y].partial_cmp(&l[*x]).unwrap());
        let max = l[idx[0]];
        let sum: f64 = l.iter().map(|v| ((*v - max) as f64).exp()).sum();
        let top: Vec<String> = idx[..5].iter().map(|&i| format!("{:?} {:.4}", tk.tokens[i], ((l[i] - max) as f64).exp() / sum)).collect();
        eprintln!("  first word: {}", top.join(" | "));
    }
    let prompt_s = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let (mut bytes, mut made, mut at) = (Vec::new(), 0usize, ids.len());
    let stop = |id: u32| Some(id) == tk.eos || tk.is_mark(id);
    'all: while made < n {
        if stop(gpu.toks(0)[at]) {
            break;
        }
        let k = ahead.min(n - made);
        gpu.run(|enc| {
            for i in 0..k {
                gpu.token(enc, 0, at + i, at + i, true, true);
            }
        });
        for i in 0..k {
            let id = gpu.toks(0)[at + i];
            if stop(id) {
                break 'all;
            }
            made += 1;
            tk.bytes(id, &mut bytes);
            let whole = match std::str::from_utf8(&bytes) {
                Ok(_) => bytes.len(),
                Err(e) => e.valid_up_to(),
            };
            std::io::stdout().write_all(&bytes[..whole]).unwrap();
            std::io::stdout().flush().unwrap();
            bytes.drain(..whole);
        }
        at += k;
    }
    println!();
    eprintln!("[prompt {:.1} tok/s; {} tokens made, {:.1} tok/s = {:.2} ms a token]", ids.len() as f64 / prompt_s, made, made as f64 / t2.elapsed().as_secs_f64(), t2.elapsed().as_secs_f64() * 1e3 / made.max(1) as f64);
}

/// How often ornith's own guessing head has the next token right (worked out on the processor, slowly).
fn accept(path: &str, message: &str, n: usize) {
    let g = Gguf::parse(map(path)).expect("gguf");
    let tk = tok::Tokenizer::load(&g).expect("tokenizer");
    let ids = tk.encode(&ornith::prompt(message));
    let mut r = ornith::Ref::new(&g);
    let best = |l: &[f32]| (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as u32;
    let mut logits = Vec::new();
    for (i, id) in ids.iter().enumerate() {
        r.head(*id, false);
        logits = r.eval(*id, i + 1 == ids.len());
    }
    let (mut right, mut made, mut bytes, mut run, mut runs) = (0, 0, Vec::new(), 0usize, Vec::new());
    let mut tok = best(&logits);
    while made < n && Some(tok) != tk.eos && !tk.is_mark(tok) {
        made += 1;
        tk.bytes(tok, &mut bytes);
        // the head reads the token before the model does, and says what it expects after it
        let guess = best(&r.head(tok, true));
        let next = best(&r.eval(tok, true));
        if guess == next {
            right += 1;
            run += 1;
        } else {
            runs.push(run);
            run = 0;
        }
        tok = next;
    }
    println!("{}", String::from_utf8_lossy(&bytes));
    println!("[{} tokens written; the head had the next one right {} times: {:.0}%]", made, right, right as f64 * 100.0 / made.max(1) as f64);
}

/// Ornith worked out on the processor (slow): the reply to one message, the likeliest token each time.
fn reference(path: &str, message: &str, n: usize) {
    let file = map(path);
    let g = Gguf::parse(file).expect("gguf");
    let tk = tok::Tokenizer::load(&g).expect("tokenizer");
    let ids = tk.encode(&ornith::prompt(message));
    eprintln!("[prompt {} tokens: {:?}]", ids.len(), ids);
    let mut r = ornith::Ref::new(&g);
    let t = Instant::now();
    let mut logits = Vec::new();
    for (i, id) in ids.iter().enumerate() {
        logits = r.eval(*id, i + 1 == ids.len());
    }
    eprintln!("[prompt read in {:.1} s]", t.elapsed().as_secs_f64());
    let (mut bytes, mut out) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let mut best = 0;
        for (i, v) in logits.iter().enumerate() {
            if *v > logits[best] {
                best = i;
            }
        }
        if std::env::var("KGPU_TOP").is_ok() {
            let max = logits[best];
            let sum: f64 = logits.iter().map(|v| ((*v - max) as f64).exp()).sum();
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|x, y| logits[*y].partial_cmp(&logits[*x]).unwrap());
            let top: Vec<String> = idx[..3].iter().map(|&i| format!("{:?} {:.4}", tk.tokens[i], ((logits[i] - max) as f64).exp() / sum)).collect();
            eprintln!("  top: {}", top.join(" | "));
        }
        if Some(best as u32) == tk.eos || tk.is_mark(best as u32) {
            break;
        }
        out.push(best as u32);
        tk.bytes(best as u32, &mut bytes);
        logits = r.eval(best as u32, true);
    }
    println!("{}", String::from_utf8_lossy(&bytes));
    eprintln!("[{} tokens: {:?}; {:.1} s in all]", out.len(), out, t.elapsed().as_secs_f64());
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() >= 3 && a[2] == "products" {
        return big::products(&a[1]);
    }
    if a.len() >= 3 && a[2] == "oprof" {
        return ornith_prof(&a[1], a.get(3).and_then(|v| v.parse().ok()).unwrap_or(120));
    }
    if a.len() >= 4 && a[2] == "otogether" {
        // several messages, a conversation each, written together a token at a time (the likeliest each time)
        let g = Gguf::parse(map(&a[1])).expect("gguf");
        let tk = tok::Tokenizer::load(&g).expect("tokenizer");
        let n: usize = std::env::var("KGPU_N").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
        let msgs = &a[3..];
        let gpu = ornith_gpu::Ornith::load(&g, 1024, msgs.len());
        let best = |l: &[f32]| if std::env::var("KGPU_SLOW_PICK").is_ok() { (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as u32 } else { kinfer_core::model::greedy(l) };
        let (mut pos, mut next, mut text, mut live) = (Vec::new(), Vec::new(), vec![Vec::new(); msgs.len()], vec![true; msgs.len()]);
        for (slot, m) in msgs.iter().enumerate() {
            let ids = tk.encode(&ornith::prompt(m));
            gpu.toks(slot)[..ids.len()].copy_from_slice(&ids);
            if ids.len() > 1 {
                gpu.batch(slot, 0, 0, ids.len() - 1, false);
            }
            gpu.run(|enc| gpu.token(enc, slot, ids.len() - 1, ids.len() - 1, true, false));
            next.push(best(gpu.logits()));
            pos.push(ids.len());
        }
        let t = Instant::now();
        let mut made = 0;
        let prof = std::env::var("KGPU_PROF").is_ok();
        let (mut costs, mut steps): (Vec<(&'static str, f64)>, usize) = (Vec::new(), 0);
        for _ in 0..n {
            let mut rows = Vec::new();
            for slot in 0..msgs.len() {
                if !live[slot] {
                    continue;
                }
                if Some(next[slot]) == tk.eos || tk.is_mark(next[slot]) {
                    live[slot] = false;
                    continue;
                }
                tk.bytes(next[slot], &mut text[slot]);
                gpu.toks(slot)[pos[slot]] = next[slot];
                rows.push((slot, pos[slot]));
            }
            if rows.is_empty() {
                break;
            }
            if rows.len() == 1 && std::env::var("KGPU_ALWAYS_STEP").is_err() {
                let (slot, p) = rows[0];
                gpu.run(|enc| gpu.token(enc, slot, p, p, true, false));
                next[slot] = best(gpu.logits());
            } else {
                for (name, t) in gpu.step_timed(&rows, prof) {
                    match costs.iter_mut().find(|(n, _)| *n == name) {
                        Some(c) => c.1 += t,
                        None => costs.push((name, t)),
                    }
                }
                steps += 1;
                for (i, (slot, _)) in rows.iter().enumerate() {
                    next[*slot] = best(gpu.logits_of(i));
                }
            }
            for (slot, _) in &rows {
                pos[*slot] += 1;
            }
            made += rows.len();
        }
        let s = t.elapsed().as_secs_f64();
        for (slot, tx) in text.iter().enumerate() {
            println!("[{}] {}", slot, String::from_utf8_lossy(tx));
        }
        eprintln!("[{} conversations together: {} tokens in {:.2} s = {:.1} tok/s together]", msgs.len(), made, s, made as f64 / s);
        if prof && steps > 0 {
            let all: f64 = costs.iter().map(|c| c.1).sum();
            for (name, t) in &costs {
                eprintln!("   {:<14} {:>7.3} ms a step", name, t * 1e3 / steps as f64);
            }
            eprintln!("   {:<14} {:>7.3} ms a step", "together", all * 1e3 / steps as f64);
        }
        return;
    }
    if a.len() >= 3 && a[2] == "gpubench" {
        return bench::run();
    }
    if a.len() >= 3 && a[2] == "serve" {
        let port = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(11598);
        // the model the file is decides the engine: Flash-Next (qwen4exp) its own, everything else ornith's
        if Gguf::parse_keys(map(&a[1])).map_or(false, |g| serve_fn::is_ours(&g)) {
            return serve_fn::serve(&a[1], port);
        }
        return serve::serve(&a[1], port);
    }
    if a.len() >= 3 && a[2] == "xbench" {
        // the experts' product by itself, several shapes of lists (timing only)
        let g = Gguf::parse(map(&a[1])).expect("gguf");
        let gpu = ornith_gpu::Ornith::load(&g, 2048, 1);
        eprintln!("[{} matrix products]", match (gpu.tensor, gpu.half) { (true, true) => "16-bit", (true, false) => "32-bit", _ => "the older" });
        gpu.bench_experts();
        return;
    }
    if a.len() >= 4 && a[2] == "xchain" {
        // writing with the head's guess read beside the true token (two positions a go), the guess taken back
        // when wrong. KGPU_GUESS=0: no guessing, a token a go (the same words either way).
        let g = Gguf::parse(map(&a[1])).expect("gguf");
        let tk = tok::Tokenizer::load(&g).expect("tokenizer");
        let ids = tk.encode(&ornith::prompt(&a[3]));
        let n: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(200);
        let guessing = std::env::var("KGPU_GUESS").map_or(true, |v| v != "0");
        let gpu = ornith_gpu::Ornith::load(&g, (ids.len() + n + 8).next_multiple_of(4), 1);
        gpu.toks(0)[..ids.len()].copy_from_slice(&ids);
        let best = |l: &[f32]| kinfer_core::model::greedy(l);
        let stop = |id: u32| Some(id) == tk.eos || tk.is_mark(id);
        let last = ids.len() - 1;
        let t0 = Instant::now();
        let mut at = 0;
        while at < last {
            let n = (last - at).min(gpu.batch_most(at));
            gpu.batch(0, at, at, n, false);
            at += n;
        }
        gpu.run(|enc| gpu.token(enc, 0, last, last, true, false));
        let read_s = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        if guessing {
            // the head reads the question too
            let mut at = 0;
            while at < ids.len() {
                let n = (ids.len() - at).min(gpu.batch_most(at));
                gpu.head_batch(0, at, n);
                at += n;
            }
        }
        let head_s = t0.elapsed().as_secs_f64();
        let mut pos = ids.len();
        let mut next = best(gpu.logits());
        gpu.toks(0)[pos] = next;
        let (mut bytes, mut made, mut pairs, mut kept) = (Vec::new(), 0usize, 0usize, 0usize);
        let (mut undo, mut caught) = (false, false);
        let t = Instant::now();
        while made < n && !stop(next) {
            tk.bytes(next, &mut bytes);
            made += 1;
            if !guessing {
                gpu.run(|enc| gpu.token(enc, 0, pos, pos, true, false));
                next = best(gpu.logits());
                pos += 1;
                gpu.toks(0)[pos] = next;
                continue;
            }
            gpu.guess_pair(0, pos, undo, caught, false);
            pairs += 1;
            let (guess, first) = (gpu.toks(0)[pos + 1], best(gpu.logits_of(0)));
            if first == guess && !stop(first) && made < n {
                // right: the token after it comes with it
                kept += 1;
                tk.bytes(first, &mut bytes);
                made += 1;
                next = best(gpu.logits_of(1));
                pos += 2;
                (undo, caught) = (false, true);
            } else {
                next = first;
                pos += 1;
                (undo, caught) = (true, false);
            }
            gpu.toks(0)[pos] = next;
        }
        let s = t.elapsed().as_secs_f64();
        println!("{}", String::from_utf8_lossy(&bytes));
        eprintln!("   {} tokens in {:.2} s = {:.1} tok/s; {} goes of two, the guess right in {} ({:.1}%); the question of {} tokens read in {:.3} s, by the head in {:.3} s", made, s, made as f64 / s, pairs, kept, kept as f64 * 100.0 / pairs.max(1) as f64, ids.len(), read_s, head_s);
        return;
    }
    if a.len() >= 4 && a[2] == "rbench" {
        // a question read in batches as the server reads it, several times over from nothing (timing only)
        let g = Gguf::parse(map(&a[1])).expect("gguf");
        let tk = tok::Tokenizer::load(&g).expect("tokenizer");
        let ids = tk.encode(&ornith::prompt(&a[3]));
        let gpu = ornith_gpu::Ornith::load(&g, 2048, 1);
        let c = &gpu.c;
        eprintln!("[{} matrix products; layers {}, d {}, experts {} of {}, each {} wide; state {} wide; heads {} of {}]", match (gpu.tensor, gpu.half) { (true, true) => "16-bit", (true, false) => "32-bit", _ => "the older" }, c.n_layer, c.d, c.n_used, c.n_exp, c.ff_exp, c.d_inner, c.n_head, c.hd);
        gpu.toks(0)[..ids.len()].copy_from_slice(&ids);
        let last = ids.len() - 1;
        let times = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(6);
        let mut all = vec![];
        let rest = std::env::var("KGPU_REST").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
        for _ in 0..times {
            gpu.reset(0);
            // (KGPU_REST=seconds: a rest before every read, as a question asked after a pause finds the machine)
            std::thread::sleep(std::time::Duration::from_secs_f64(rest));
            let t = Instant::now();
            let mut at = 0;
            while at < last {
                let n = (last - at).min(gpu.batch_most(at));
                gpu.batch(0, at, at, n, false);
                at += n;
            }
            all.push(t.elapsed().as_secs_f64());
        }
        let best = all[1..].iter().cloned().fold(f64::MAX, f64::min);
        eprintln!("{} tokens read {} times: {} ms; the best after the first {:.1} ms = {:.0} tok/s", last, times, all.iter().map(|s| format!("{:.1}", s * 1e3)).collect::<Vec<_>>().join(", "), best * 1e3, last as f64 / best);
        return;
    }
    if a.len() >= 4 && a[2] == "oprofb" {
        // a question read in batches, every order sent by itself and timed
        let g = Gguf::parse(map(&a[1])).expect("gguf");
        let tk = tok::Tokenizer::load(&g).expect("tokenizer");
        let ids = tk.encode(&ornith::prompt(&a[3]));
        let gpu = ornith_gpu::Ornith::load(&g, (ids.len() + 8).next_multiple_of(4), 1);
        gpu.toks(0)[..ids.len()].copy_from_slice(&ids);
        let mut sum: std::collections::BTreeMap<&str, (f64, usize)> = Default::default();
        let (mut at, last) = (0, ids.len() - 1);
        while at < last {
            let n = (last - at).min(gpu.batch_most(at));
            for (name, s) in gpu.batch(0, at, at, n, true) {
                let e = sum.entry(name).or_default();
                e.0 += s;
                e.1 += 1;
            }
            at += n;
        }
        let mut rows: Vec<_> = sum.into_iter().collect();
        rows.sort_by(|x, y| y.1 .0.partial_cmp(&x.1 .0).unwrap());
        let quickest = rows.iter().map(|r| r.1 .0 / r.1 .1 as f64).fold(f64::MAX, f64::min);
        eprintln!("{} tokens read; each order sent by itself (sending one costs about {:.2} ms, taken off below)", last, quickest * 1e3);
        for (name, (s, n)) in rows {
            eprintln!("   {:20} {:4} orders  {:7.1} ms", name, n, (s - quickest * n as f64).max(0.0) * 1e3);
        }
        return;
    }
    if a.len() >= 4 && a[2] == "ocheck" {
        return ornith_check(&a[1], &a[3]);
    }
    if a.len() >= 4 && a[2] == "ornith" {
        return ornith_write(&a[1], &a[3], a.get(4).and_then(|v| v.parse().ok()).unwrap_or(64));
    }
    if a.len() >= 4 && a[2] == "accept" {
        return accept(&a[1], &a[3], a.get(4).and_then(|v| v.parse().ok()).unwrap_or(60));
    }
    if a.len() >= 4 && a[2] == "ref" {
        return reference(&a[1], &a[3], a.get(4).and_then(|v| v.parse().ok()).unwrap_or(24));
    }
    if a.len() < 4 {
        eprintln!("usage: kgpu <model.gguf> chat|gen <text> [n]   |   kgpu <model.gguf> products");
        std::process::exit(2);
    }
    let t0 = Instant::now();
    let file = std::fs::read(&a[1]).expect("read the model");
    let g = Gguf::parse(&file).expect("gguf");
    let tk = tok::Tokenizer::load(&g).expect("tokenizer");
    let arch = match g.str("general.architecture") {
        Some(a @ ("llama" | "qwen2")) => a,
        _ => panic!("only the llama and qwen2 families are in this build"),
    };
    let u = |k: &str| g.uint(&format!("{arch}.{k}")).map(|v| v as usize);
    let (n_embd, n_head) = (u("embedding_length").unwrap(), u("attention.head_count").unwrap());
    let c = Cfg {
        n_layer: u("block_count").unwrap(),
        n_embd,
        n_ff: u("feed_forward_length").unwrap(),
        n_head,
        nkv: u("attention.head_count_kv").unwrap_or(n_head),
        hd: n_embd / n_head,
        n_vocab: g.tensor("token_embd.weight").unwrap().dims[1],
        eps: g.float(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-5) as f32,
        rope_base: g.float(&format!("{arch}.rope.freq_base")).unwrap_or(10000.0) as f32,
        halves: arch == "qwen2",
    };
    assert!(c.n_embd <= 1024 && c.n_embd % 32 == 0 && c.n_ff % 32 == 0 && c.hd % 4 == 0 && c.hd <= 512 && 1024 % c.hd == 0 && c.n_head % c.nkv == 0, "sizes this build cannot run");
    let n: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(64);
    let ahead: usize = std::env::var("KGPU_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let show_top = std::env::var("KGPU_TOP").is_ok();
    let prompt = if a[2] == "chat" { tok::chatml(None, &[("user", &a[3])]) } else { a[3].clone() };
    let ids = tk.encode(&prompt);
    let n_ctx = (ids.len() + n + ahead + 1).next_multiple_of(4);
    assert!(n_ctx <= 2048, "this build keeps at most 2048 tokens");

    let dev = Device::system_default().expect("no graphics processor");
    let lib = dev.new_library_with_source(SRC, &CompileOptions::new()).expect("the graphics processor's program");
    let kernel = |name: &str| dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap()).unwrap();
    // counted first, then put in place
    let mut count = Fill { w: std::ptr::null_mut(), s: std::ptr::null_mut(), f: std::ptr::null_mut(), w_at: 0, s_at: 0, f_at: 0 };
    plan(&g, &c, &mut count);
    let shared = MTLResourceOptions::StorageModeShared;
    let room = |bytes: usize| dev.new_buffer((bytes.next_multiple_of(16) + 64) as u64, shared);
    let (w, s, f) = (room(count.w_at), room(count.s_at * 2), room(count.f_at * 4));
    let mut fill = Fill { w: w.contents() as *mut u8, s: s.contents() as *mut u16, f: f.contents() as *mut f32, w_at: 0, s_at: 0, f_at: 0 };
    let plan = plan(&g, &c, &mut fill);
    let kv = c.nkv * c.hd;
    let floats = |n: usize| room(n * 4);
    let gpu = Gpu {
        queue: dev.new_command_queue(),
        k_embed: kernel("embed"),
        k_norm: kernel("rmsnorm"),
        k_matvec: kernel("matvec"),
        k_gateup: kernel("gateup"),
        k_kvstore: kernel("kvstore"),
        k_attend: kernel("attend"),
        k_argmax: kernel("argmax"),
        w,
        s,
        f,
        x: floats(c.n_embd),
        h: floats(c.n_embd),
        qkv: floats(c.n_embd + 2 * kv),
        qr: floats(c.n_embd),
        mixed: floats(c.n_embd),
        act: floats(c.n_ff),
        keys: floats(c.n_layer * kv * n_ctx),
        vals: floats(c.n_layer * kv * n_ctx),
        logits: floats(c.n_vocab),
        tok: room(n_ctx * 4),
        group: std::env::var("KGPU_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
        rows: std::env::var("KGPU_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(2),
        out_rps: std::env::var("KGPU_OUT_RPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4),
        plan,
        n_ctx,
        c,
    };
    eprintln!("[{}; loaded in {:.3} s; {:.0} MiB of weights; prompt {} tokens]", dev.name(), t0.elapsed().as_secs_f64(), (count.w_at + count.s_at * 2) as f64 / 1048576.0, ids.len());

    if a[2] == "prof" {
        gpu.prof(n.min(n_ctx - 2));
        return;
    }
    // the prompt: every token's orders in one go
    let t1 = Instant::now();
    gpu.toks()[..ids.len()].copy_from_slice(&ids);
    gpu.run(|enc| {
        for i in 0..ids.len() {
            gpu.token(enc, i, i, i + 1 == ids.len(), ahead > 1);
        }
    });
    let prompt_s = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let (mut bytes, mut made, mut at) = (Vec::new(), 0usize, ids.len());
    let stop = |id: u32| Some(id) == tk.eos || tk.is_mark(id);
    let mut say = |id: u32, bytes: &mut Vec<u8>| {
        tk.bytes(id, bytes);
        let whole = match std::str::from_utf8(bytes) {
            Ok(_) => bytes.len(),
            Err(e) => e.valid_up_to(),
        };
        std::io::stdout().write_all(&bytes[..whole]).unwrap();
        std::io::stdout().flush().unwrap();
        bytes.drain(..whole);
    };
    if ahead == 1 {
        // the processor looks after every token
        while made < n {
            let l = gpu.logits();
            let mut best = 0;
            for (i, v) in l.iter().enumerate() {
                if *v > l[best] {
                    best = i;
                }
            }
            if show_top {
                let max = l[best];
                let sum: f64 = l.iter().map(|v| ((*v - max) as f64).exp()).sum();
                let mut idx: Vec<usize> = (0..l.len()).collect();
                idx.sort_by(|x, y| l[*y].partial_cmp(&l[*x]).unwrap());
                let top: Vec<String> = idx[..5].iter().map(|&i| format!("{:?} {:.4}", tk.tokens[i], ((l[i] - max) as f64).exp() / sum)).collect();
                eprintln!("  top: {}", top.join(" | "));
            }
            if stop(best as u32) {
                break;
            }
            made += 1;
            say(best as u32, &mut bytes);
            gpu.toks()[at] = best as u32;
            gpu.run(|enc| gpu.token(enc, at, at, true, false));
            at += 1;
        }
    } else {
        // the graphics processor picks the likeliest itself and goes on: `ahead` tokens to a go. The
        // prompt's go has already put the first of them at place `at`.
        'all: while made < n {
            let id = gpu.toks()[at];
            if stop(id) {
                break;
            }
            let k = ahead.min(n - made);
            gpu.run(|enc| {
                for i in 0..k {
                    gpu.token(enc, at + i, at + i, true, true);
                }
            });
            for i in 0..k {
                let id = gpu.toks()[at + i];
                if stop(id) {
                    break 'all;
                }
                made += 1;
                say(id, &mut bytes);
            }
            at += k;
        }
    }
    println!();
    eprintln!("[prompt {:.1} tok/s; {} tokens made, {:.1} tok/s]", ids.len() as f64 / prompt_s, made, made as f64 / t2.elapsed().as_secs_f64());
}
