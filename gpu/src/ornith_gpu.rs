//! Ornith on the graphics processor, with kernels of our own (Metal): the model of ornith.rs, order by
//! order. Text only, one conversation, the likeliest token each time.
//!
//! The weights stay as the file has them (4 and 6 bits, 256 to a block), each tensor in a buffer of its
//! own; a row is shared by 32 threads, each taking every 32nd piece of it.
use crate::ornith::{floats, Cfg};
use kinfer_core::gguf::{self, Gguf, Tensor};
use metal::*;
use std::collections::HashMap;

pub(crate) const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct R {
    uint ty, rows, nsb, wbase;     // a matrix: its kind (0: 4 bits, 1: 6 bits), rows, blocks to a row, first row's byte
    uint sgs, rps, flags, ooff;    // rows to a group of threads; rows 32 threads take in turn; 2: add to what is there, 8: convolve; where the result begins
    uint pos, n, n_ctx, lbase;     // the token's position, and that plus one; tokens kept; where the layer's kept numbers begin
    uint f0, f1, f2, ty2;          // places among the floats; a second matrix's kind
    uint d, hd, n_head, group;     // width; attention's head length, heads, heads to a key head
    uint nk, nv, kd, vd;           // a state layer's key heads, value heads and their lengths
    uint n_exp, n_used, ff, tok;   // experts, experts used, an expert's width; the token's place
    uint n_rot, n_kv, pad0, pad1;
    float eps, scale, pad2, pad3;
};

static inline float half_at(const device uchar *p) {
    return float(as_type<half>(ushort(ushort(p[0]) | (ushort(p[1]) << 8))));
}

static inline float silu(float x) { return x / (1.0f + exp(-x)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// the scale and the offset (6 bits each) of run j of a 4-bit block; q: the block's 12 bytes of them
static inline void scale_min(const device uchar *q, uint j, thread float &sc, thread float &m) {
    if (j < 4) {
        sc = float(q[j] & 63);
        m = float(q[j + 4] & 63);
    } else {
        sc = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// 4 bits (Q4_K): 256 weights to a block of 144 bytes: two half-precision numbers (a scale and an offset for the
// block), 12 bytes holding 8 scales and 8 offsets of 6 bits, then 128 bytes of weights: 32 bytes hold two runs of
// 32 weights, one in the low halves of the bytes, one in the high. This is pair `pr` of a row that begins at byte
// `row`, times the vector x (a mask leaves four weights in four bytes, which become four floats at once).
static inline float unit_q4k(const device uchar *W, const device uint *W4, const device float4 *x, uint row, uint pr) {
    uint blk = row + (pr / 4) * 144;
    uint c = pr & 3;
    float sc0, m0, sc1, m1;
    scale_min(W + blk + 4, 2 * c, sc0, m0);
    scale_min(W + blk + 4, 2 * c + 1, sc1, m1);
    uint w4 = (blk + 16 + c * 32) / 4;
    uint xb = pr * 16;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), t0 = float4(0.0f), t1 = float4(0.0f);
    for (uint l = 0; l < 8; l++) {
        uint v = W4[w4 + l];
        float4 x0 = x[xb + l], x1 = x[xb + 8 + l];
        a0 += float4(as_type<uchar4>(v & 0x0F0F0F0Fu)) * x0;
        a1 += float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)) * x1;
        t0 += x0;
        t1 += x1;
    }
    return half_at(W + blk) * (sc0 * (a0.x + a0.y + a0.z + a0.w) + sc1 * (a1.x + a1.y + a1.z + a1.w))
         - half_at(W + blk + 2) * (m0 * (t0.x + t0.y + t0.z + t0.w) + m1 * (t1.x + t1.y + t1.z + t1.w));
}

// 6 bits (Q6_K): 256 weights to a block: 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 scales of 8 bits,
// one half-precision number (210 bytes in the file; here each block has 2 bytes more, so that it begins on a
// word). 16 bytes of the high bits and 32 of the low hold four runs of 16 weights: this is such a four, `un`.
static inline float unit_q6k(const device uchar *W, const device uint *W4, const device float4 *x, uint row, uint un) {
    const uint lo = 0x0F0F0F0Fu, two = 0x03030303u;
    uint blk = row + (un / 4) * 212;
    uint n = (un >> 1) & 1, lh = un & 1;
    uint ql = (blk + n * 64 + lh * 16) / 4, qh = (blk + 128 + n * 32 + lh * 16) / 4;
    uint xb = (un / 4) * 64 + n * 32 + lh * 4;
    float4 a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f), a4 = float4(0.0f);
    for (uint i = 0; i < 4; i++) {
        uint a = W4[ql + i], b = W4[ql + 8 + i], h = W4[qh + i];
        a1 += (float4(as_type<uchar4>((a & lo) | ((h & two) << 4))) - 32.0f) * x[xb + i];
        a2 += (float4(as_type<uchar4>((b & lo) | (((h >> 2) & two) << 4))) - 32.0f) * x[xb + 8 + i];
        a3 += (float4(as_type<uchar4>(((a >> 4) & lo) | (((h >> 4) & two) << 4))) - 32.0f) * x[xb + 16 + i];
        a4 += (float4(as_type<uchar4>(((b >> 4) & lo) | (((h >> 6) & two) << 4))) - 32.0f) * x[xb + 24 + i];
    }
    const device uchar *sc = W + blk + 192 + n * 8 + lh;
    return half_at(W + blk + 208) * (float(as_type<char>(sc[0])) * (a1.x + a1.y + a1.z + a1.w) + float(as_type<char>(sc[2])) * (a2.x + a2.y + a2.z + a2.w)
         + float(as_type<char>(sc[4])) * (a3.x + a3.y + a3.z + a3.w) + float(as_type<char>(sc[6])) * (a4.x + a4.y + a4.z + a4.w));
}

// a row times x as one of the 32 threads that share the row sees it: every 32nd piece
static inline float row_part(uint ty, const device uchar *W, const device uint *W4, const device float4 *x, uint row, uint nsb, uint ti) {
    float s = 0.0f;
    if (ty == 0) {
        for (uint u = ti; u < nsb * 4; u += 32) s += unit_q4k(W, W4, x, row, u);
    } else {
        for (uint u = ti; u < nsb * 4; u += 32) s += unit_q6k(W, W4, x, row, u);
    }
    return s;
}

static inline uint row_bytes(uint ty, uint nsb) { return nsb * (ty == 0 ? 144 : 212); }

// the token's row of the token matrix (4 bits), as floats
kernel void embed(constant R &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *tok [[buffer(2)]],
                  device float *x [[buffer(3)]], const device float *pics [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.d) return;
    uint id = tok[p.tok];
    if (id & 0x80000000u) {
        // a cell of a picture: its vector as the picture's reader gave it
        x[i] = pics[(id & 0x7fffffffu) * p.d + i];
        return;
    }
    uint blk = id * p.nsb * 144 + (i / 256) * 144, j = (i % 256) / 32, l = i % 32;
    float sc, m;
    scale_min(W + blk + 4, j, sc, m);
    uint nib = (W[blk + 16 + (j / 2) * 32 + l] >> ((j & 1) * 4)) & 0xF;
    x[i] = half_at(W + blk) * sc * float(nib) - half_at(W + blk + 2) * m;
}

// h = x scaled to unit root-mean-square, times a norm's own weights (one group of 1024 threads, each with every
// 1024th number; the sum of squares gathered through the 32 smaller groups)
kernel void norm(constant R &p [[buffer(0)]], const device float *x [[buffer(1)]], const device float *F [[buffer(2)]],
                 device float *h [[buffer(3)]], uint i [[thread_index_in_threadgroup]], ushort ti [[thread_index_in_simdgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    float ss = 0.0f;
    for (uint k = i; k < p.d; k += 1024) ss += x[k] * x[k];
    ss = simd_sum(ss);
    if (ti == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint k = 0; k < 32; k++) ss += part[k];
    float s = 1.0f / sqrt(ss / float(p.d) + p.eps);
    for (uint k = i; k < p.d; k += 1024) h[k] = x[k] * s * F[p.f0 + k];
}

// out[r] = row r . x (+ what is there). With flag 8 (a state layer's q-k-v): the product is kept with those of
// the three tokens before, and what goes on is silu of the four through the layer's small convolution.
kernel void mv(constant R &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(2)]],
               const device float4 *x [[buffer(3)]], device float *out [[buffer(4)]], device float *hist [[buffer(5)]],
               const device float *F [[buffer(6)]],
               uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r0 = (tg.x * p.sgs + sg) * p.rps;
    for (uint k = 0; k < p.rps; k++) {
        uint r = r0 + k;
        if (r >= p.rows) return;
        float v = simd_sum(row_part(p.ty, W, W4, x, p.wbase + r * row_bytes(p.ty, p.nsb), p.nsb, ti));
        if (ti == 0) {
            if (p.flags & 8) {
                // (the token three back lies where this one's is about to be kept: read first)
                float c = F[p.f0 + r * 4 + 3] * v;
                for (uint back = 1; back <= 3; back++) {
                    if (p.pos >= back) c += F[p.f0 + r * 4 + 3 - back] * hist[p.lbase + ((p.pos - back) % 3) * p.rows + r];
                }
                hist[p.lbase + (p.pos % 3) * p.rows + r] = v;
                v = silu(c);
            }
            if (p.flags & 2) v += out[p.ooff + r];
            out[p.ooff + r] = v;
        }
    }
}

// Up to four matrices times the same vector, as one order (a state layer's q-k-v, gate, alpha and beta; an
// attention layer's q, k and v): their rows one after another, each matrix with its own kind and its own place
// for the result. With flag 8 the first one's products go through the convolution as in `mv`.
struct M4 {
    uint rows[4];
    uint ty[4];
    uint ooff[4];
    uint n, nsb, sgs, flags;
    uint pos, lbase, f0, pad;      // pad: rows 32 threads take in turn
};

kernel void mvn(constant M4 &p [[buffer(0)]],
                const device uchar *A [[buffer(1)]], const device uint *A4 [[buffer(2)]],
                const device uchar *B [[buffer(3)]], const device uint *B4 [[buffer(4)]],
                const device uchar *C [[buffer(5)]], const device uint *C4 [[buffer(6)]],
                const device uchar *D [[buffer(7)]], const device uint *D4 [[buffer(8)]],
                const device float4 *x [[buffer(9)]],
                device float *oa [[buffer(10)]], device float *ob [[buffer(11)]], device float *oc [[buffer(12)]], device float *od [[buffer(13)]],
                device float *hist [[buffer(14)]], const device float *F [[buffer(15)]],
                uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r0 = (tg.x * p.sgs + sg) * p.pad;
    for (uint step = 0; step < p.pad; step++) {
        uint r = r0 + step;
        uint k = 0;
        while (k < p.n && r >= p.rows[k]) { r -= p.rows[k]; k++; }
        if (k >= p.n) return;
        const device uchar *W = k == 0 ? A : k == 1 ? B : k == 2 ? C : D;
        const device uint *W4 = k == 0 ? A4 : k == 1 ? B4 : k == 2 ? C4 : D4;
        float v = simd_sum(row_part(p.ty[k], W, W4, x, r * row_bytes(p.ty[k], p.nsb), p.nsb, ti));
        if (ti == 0) {
            if (k == 0 && (p.flags & 8)) {
                // (the token three back lies where this one's is about to be kept: read first)
                float c = F[p.f0 + r * 4 + 3] * v;
                for (uint back = 1; back <= 3; back++) {
                    if (p.pos >= back) c += F[p.f0 + r * 4 + 3 - back] * hist[p.lbase + ((p.pos - back) % 3) * p.rows[0] + r];
                }
                hist[p.lbase + (p.pos % 3) * p.rows[0] + r] = v;
                v = silu(c);
            }
            device float *o = k == 0 ? oa : k == 1 ? ob : k == 2 ? oc : od;
            o[p.ooff[k] + r] = v;
        }
    }
}

// A state layer's heart, 32 threads to a row of a head's matrix (a thread has four of its 128 numbers): the
// head's question and key made unit length; the matrix let fade; what it already answers to the key taken from
// the value, and the rest written in along the key; then the matrix asked the question.
kernel void delta(constant R &p [[buffer(0)]], const device float4 *c4 [[buffer(1)]], const device float *c [[buffer(2)]],
                  const device float *ab [[buffer(3)]], const device float *F [[buffer(4)]], device float4 *st [[buffer(5)]],
                  device float *o [[buffer(6)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r = tg.x * p.sgs + sg;
    if (r >= p.nv * p.vd) return;
    uint h = r / p.vd, i = r % p.vd, kh = h % p.nk;
    float4 q = c4[(kh * p.kd) / 4 + ti], k = c4[((p.nk + kh) * p.kd) / 4 + ti];
    q *= 1.0f / sqrt(simd_sum(dot(q, q)) + p.eps) / sqrt(float(p.kd));
    k *= 1.0f / sqrt(simd_sum(dot(k, k)) + p.eps);
    float al = ab[h] + F[p.f1 + h];
    float decay = exp((al > 20.0f ? al : log(1.0f + exp(al))) * F[p.f0 + h]);
    float write = sigmoid(ab[p.nv + h]);
    uint at = (p.lbase + (h * p.vd + i) * p.kd) / 4 + ti;
    float4 s = st[at] * decay;
    float d = (c[2 * p.nk * p.kd + h * p.vd + i] - simd_sum(dot(s, k))) * write;
    s += k * d;
    st[at] = s;
    float out = simd_sum(dot(s, q));
    if (ti == 0) o[r] = out;
}

// a head's result through a norm of its own, times silu of the layer's gate (a group of threads to a head)
kernel void normgate(constant R &p [[buffer(0)]], const device float *o [[buffer(1)]], const device float *z [[buffer(2)]],
                     const device float *F [[buffer(3)]], device float *y [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint i [[thread_index_in_threadgroup]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    uint at = tg.x * p.vd + i;
    float v = o[at];
    float ss = simd_sum(v * v);
    if (ti == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint k = 0; k < p.vd / 32; k++) ss += part[k];
    y[at] = v * (1.0f / sqrt(ss / float(p.vd) + p.eps)) * F[p.f0 + i] * silu(z[at]);
}

// Before attention, a group of threads to a head: each question head and each key head through its norm and
// turned by the position (the first n_rot numbers: number i with number i + n_rot / 2); keys and values put with
// those of the tokens before.
kernel void aprep(constant R &p [[buffer(0)]], const device float *qg [[buffer(1)]], const device float *kv [[buffer(2)]],
                  const device float *F [[buffer(3)]], device float *qr [[buffer(4)]], device float *keys [[buffer(5)]],
                  device float *vals [[buffer(6)]], const device float *turn [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                  uint i [[thread_index_in_threadgroup]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    uint g = tg.x, hd = p.hd;
    bool isq = g < p.n_head;
    const device float *v = isq ? qg + g * 2 * hd : kv + (g - p.n_head) * hd;
    uint nw = isq ? p.f0 : p.f1;
    float x = v[i];
    float ss = simd_sum(x * x);
    if (ti == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint k = 0; k < hd / 32; k++) ss += part[k];
    float s = 1.0f / sqrt(ss / float(hd) + p.eps);
    float a = x * s * F[nw + i];
    uint hf = p.n_rot / 2;
    if (i < p.n_rot) {
        bool first = i < hf;
        uint pr = first ? i : i - hf, oi = first ? i + hf : i - hf;
        float b = v[oi] * s * F[nw + oi];
        float cs = turn[2 * pr], sn = turn[2 * pr + 1];
        a = first ? a * cs - b * sn : b * sn + a * cs;
    }
    if (isq) {
        qr[g * hd + i] = a;
    } else {
        uint kh = g - p.n_head;
        uint at = p.lbase + (kh * p.n_ctx + p.pos) * hd + i;
        keys[at] = a;
        vals[at] = kv[(p.n_kv + kh) * hd + i];
    }
}

// One head's attention, a group of 1024 threads to a head: how well each earlier token's key answers the head's
// question, those scores made shares that add up to one, the values mixed by the shares, and the head's gate.
kernel void attend(constant R &p [[buffer(0)]], const device float4 *qr [[buffer(1)]], const device float4 *keys [[buffer(2)]],
                   const device float *vals [[buffer(3)]], device float *out [[buffer(4)]], const device float *qg [[buffer(5)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                   ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[2048];
    threadgroup float part[1024];
    uint h = tg.x, hd = p.hd;
    uint q4 = h * hd / 4;
    uint kb = p.lbase + (h / p.group) * p.n_ctx * hd;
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
        out[h * hd + i] = o * sigmoid(qg[h * 2 * hd + hd + i]);
    }
}

// The feed-forward's norm and its router in one: every group of 32 threads works out the scaling of x to unit
// root-mean-square for itself; h = x through the norm is written (32 numbers a group, by the first groups); and
// the router gives a number an expert (row r of its matrix of floats times h), and after them the gate of the
// expert every token goes through.
kernel void route1(constant R &p [[buffer(0)]], const device float4 *F4 [[buffer(1)]], const device float4 *x [[buffer(2)]],
                   device float *rt [[buffer(3)]], device float *h [[buffer(4)]], const device float *F [[buffer(5)]],
                   const device float *xf [[buffer(6)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r = tg.x * p.sgs + sg;
    if (r > p.n_exp) return;
    float ss = 0.0f;
    for (uint k = ti; k < p.d / 4; k += 32) ss += dot(x[k], x[k]);
    float scale = 1.0f / sqrt(simd_sum(ss) / float(p.d) + p.eps);
    uint w = (r < p.n_exp ? p.f0 + r * p.d : p.f1) / 4, nw = p.f2 / 4;
    float s = 0.0f;
    for (uint k = ti; k < p.d / 4; k += 32) s += dot(F4[w + k], x[k] * F4[nw + k]);
    s = simd_sum(s) * scale;
    if (ti == 0) rt[r] = r < p.n_exp ? s : sigmoid(s);
    if (r < p.d / 32) {
        uint i = r * 32 + ti;
        h[i] = xf[i] * scale * F[p.f2 + i];
    }
}

// the experts with the largest numbers, and their shares (one group of 1024 threads: an expert's place among
// the others is counted by four threads, a quarter of the others each)
// (the others are looked at four at a time: a thread's long loop is what an order of one group costs)
kernel void route2(constant R &p [[buffer(0)]], const device float *rt [[buffer(1)]], device uint *sel [[buffer(2)]],
                   device float *sw [[buffer(3)]], const device float4 *rt4 [[buffer(4)]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint cnt[1024];
    threadgroup uint s8[16];
    threadgroup float l8[16];
    uint n = p.n_exp, i = t % n, k0 = (t / n) * (n / 16);
    float li = rt[i];
    float4 li4 = float4(li), one = float4(1.0f), none = float4(0.0f);
    float cf = 0.0f;
    for (uint j = k0; j < k0 + n / 16; j++) {
        float4 lj = rt4[j];
        uint4 at = uint4(j * 4) + uint4(0, 1, 2, 3);
        float4 m = max(select(none, one, lj > li4), select(none, one, lj == li4) * select(none, one, at < uint4(i)));
        cf += m.x + m.y + m.z + m.w;
    }
    uint c = uint(cf);
    cnt[t] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < n) {
        uint rank = cnt[t] + cnt[t + n] + cnt[t + 2 * n] + cnt[t + 3 * n];
        if (rank < p.n_used) { s8[rank] = t; l8[rank] = li; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < p.n_used) {
        float sum = 0.0f;
        for (uint k = 0; k < p.n_used; k++) sum += exp(l8[k] - l8[0]);
        sel[t] = s8[t];
        sw[t] = exp(l8[t] - l8[0]) / sum;
    }
}

// silu(gate row . h) * (up row . h) for every row of the experts picked and, after them, of the expert every
// token goes through (all 4 bits)
kernel void gateup(constant R &p [[buffer(0)]], const device uchar *GE [[buffer(1)]], const device uint *GE4 [[buffer(2)]],
                   const device uchar *UE [[buffer(3)]], const device uint *UE4 [[buffer(4)]],
                   const device uchar *GS [[buffer(5)]], const device uint *GS4 [[buffer(6)]],
                   const device uchar *US [[buffer(7)]], const device uint *US4 [[buffer(8)]],
                   const device float4 *h [[buffer(9)]], const device uint *sel [[buffer(10)]], device float *act [[buffer(11)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r0 = (tg.x * p.sgs + sg) * p.rps;
    for (uint step = 0; step < p.rps; step++) {
        uint r = r0 + step;
        if (r >= (p.n_used + 1) * p.ff) return;
        uint e = r / p.ff, rr = r % p.ff;
        float g, u;
        if (e < p.n_used) {
            uint row = (sel[e] * p.ff + rr) * p.nsb * 144;
            g = simd_sum(row_part(0, GE, GE4, h, row, p.nsb, ti));
            u = simd_sum(row_part(0, UE, UE4, h, row, p.nsb, ti));
        } else {
            uint row = rr * p.nsb * 144;
            g = simd_sum(row_part(0, GS, GS4, h, row, p.nsb, ti));
            u = simd_sum(row_part(0, US, US4, h, row, p.nsb, ti));
        }
        if (ti == 0) act[r] = silu(g) * u;
    }
}

// x[r] += the picked experts' down rows times their own results, by their shares, + the same of the expert
// every token goes through, by its gate; 32 threads share the nine products of a row
kernel void down(constant R &p [[buffer(0)]], const device uchar *DE [[buffer(1)]], const device uint *DE4 [[buffer(2)]],
                 const device uchar *DS [[buffer(3)]], const device uint *DS4 [[buffer(4)]],
                 const device float4 *act [[buffer(5)]], const device uint *sel [[buffer(6)]], const device float *sw [[buffer(7)]],
                 const device float *rt [[buffer(8)]], device float *x [[buffer(9)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r0 = (tg.x * p.sgs + sg) * p.rps;
    uint units = p.nsb * 4;
    for (uint step = 0; step < p.rps; step++) {
        uint r = r0 + step;
        if (r >= p.rows) return;
        float sum = 0.0f;
        for (uint idx = ti; idx < (p.n_used + 1) * units; idx += 32) {
            uint e = idx / units, u = idx % units;
            const device float4 *a = act + e * (p.ff / 4);
            if (e < p.n_used) {
                uint row = (sel[e] * p.rows + r) * row_bytes(p.ty, p.nsb);
                sum += sw[e] * (p.ty == 0 ? unit_q4k(DE, DE4, a, row, u) : unit_q6k(DE, DE4, a, row, u));
            } else {
                uint row = r * row_bytes(p.ty2, p.nsb);
                sum += rt[p.n_exp] * (p.ty2 == 0 ? unit_q4k(DS, DS4, a, row, u) : unit_q6k(DS, DS4, a, row, u));
            }
        }
        sum = simd_sum(sum);
        if (ti == 0) x[r] += sum;
    }
}

// the likeliest token, written where the next token is read from (one group of 1024 threads: each looks through
// its share, then the best of two is kept in ten halvings; of equals the earlier)
kernel void pick(constant R &p [[buffer(0)]], const device float *logits [[buffer(1)]], device uint *tok [[buffer(2)]],
                 uint i [[thread_index_in_threadgroup]]) {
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
struct M4 {
    rows: [u32; 4],
    ty: [u32; 4],
    ooff: [u32; 4],
    n: u32,
    nsb: u32,
    sgs: u32,
    flags: u32,
    pos: u32,
    lbase: u32,
    f0: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct R {
    ty: u32,
    rows: u32,
    nsb: u32,
    wbase: u32,
    sgs: u32,
    rps: u32,
    flags: u32,
    ooff: u32,
    pos: u32,
    n: u32,
    n_ctx: u32,
    lbase: u32,
    f0: u32,
    f1: u32,
    f2: u32,
    ty2: u32,
    d: u32,
    hd: u32,
    n_head: u32,
    group: u32,
    nk: u32,
    nv: u32,
    kd: u32,
    vd: u32,
    n_exp: u32,
    n_used: u32,
    ff: u32,
    tok: u32,
    n_rot: u32,
    n_kv: u32,
    pad0: u32,
    pad1: u32,
    eps: f32,
    scale: f32,
    pad2: f32,
    pad3: f32,
}

/// A tensor of weights on the graphics processor.
pub(crate) struct Wt {
    pub(crate) buf: Buffer,
    /// where the tensor begins in its buffer, in bytes: a 4-bit tensor is read where the file lies in memory,
    /// from the page it begins in on (an order that reads weights is given this place: `Ornith::at`)
    pub(crate) off: u64,
    /// 0: 4 bits, 1: 6 bits
    pub(crate) ty: u32,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

pub(crate) struct Layer {
    pub(crate) norm1: u32,
    pub(crate) norm2: u32,
    // a state layer
    pub(crate) qkv: Option<Wt>,
    pub(crate) z: Option<Wt>,
    pub(crate) alpha: Option<Wt>,
    pub(crate) beta: Option<Wt>,
    pub(crate) out: Wt,
    pub(crate) a: u32,
    pub(crate) dt: u32,
    pub(crate) conv: u32,
    pub(crate) snorm: u32,
    // an attention layer
    pub(crate) q: Option<Wt>,
    pub(crate) k: Option<Wt>,
    pub(crate) v: Option<Wt>,
    pub(crate) qn: u32,
    pub(crate) kn: u32,
    // the feed-forward
    pub(crate) router: u32,
    pub(crate) shgate: u32,
    pub(crate) ge: Wt,
    pub(crate) ue: Wt,
    pub(crate) de: Wt,
    pub(crate) gs: Wt,
    pub(crate) us: Wt,
    pub(crate) ds: Wt,
    /// which of the state layers (or of the attention layers) this is
    pub(crate) nth: usize,
}

/// The model's own head for guessing a token further ahead (its block is the layer after the model's last one,
/// an attention layer with a cache of its own): what joins a token's vector to the model's last hidden state.
pub(crate) struct Nextn {
    pub(crate) eh: Wt,
    pub(crate) enorm: u32,
    pub(crate) hnorm: u32,
    pub(crate) head_norm: u32,
}

/// Places a conversation has for copies of what its state layers keep (see `keep`).
pub const MARKS: usize = 2;

/// What the state layers keep of one conversation, copied out of the graphics processor's memory (see
/// `Ornith::take`).
pub struct Rung {
    hist: Vec<u8>,
    state: Vec<u8>,
}


pub struct Ornith {
    pub c: Cfg,
    pub n_ctx: usize,
    /// positions there is room for in all (conversations x tokens each, as loaded): see `relay`
    pub total: usize,
    pub(crate) queue: CommandQueue,
    pub(crate) k: HashMap<&'static str, ComputePipelineState>,
    pub(crate) embd: Wt,
    pub(crate) output: Wt,
    pub(crate) out_norm: u32,
    pub(crate) layers: Vec<Layer>,
    pub(crate) nextn: Option<Nextn>,
    /// rows of the vocabulary the head looks through for a guess
    pub(crate) head_rows: usize,
    /// a token's vector and the hidden state before it, each through its norm, one after the other (the head's input)
    pub(crate) eh: Buffer,
    pub(crate) f: Buffer,
    pub(crate) x: Buffer,
    pub(crate) h: Buffer,
    pub(crate) hist: Buffer,
    pub(crate) state: Buffer,
    /// copies of one conversation's stretch of the two, taken before the graphics processor writes several tokens by itself
    pub(crate) hist_was: Buffer,
    pub(crate) state_was: Buffer,
    /// what the last layer left at every token of every conversation, after the last norm (a row of noughts
    /// before each conversation's first): what the head for guessing ahead reads
    pub(crate) hid: Buffer,
    pub(crate) qkvc: Buffer,
    pub(crate) z: Buffer,
    pub(crate) ab: Buffer,
    pub(crate) o: Buffer,
    pub(crate) y: Buffer,
    pub(crate) qg: Buffer,
    pub(crate) kv: Buffer,
    pub(crate) qr: Buffer,
    pub(crate) keys: Buffer,
    pub(crate) vals: Buffer,
    pub(crate) mixed: Buffer,
    pub(crate) rt: Buffer,
    pub(crate) sel: Buffer,
    pub(crate) sw: Buffer,
    pub(crate) act: Buffer,
    pub(crate) logits: Buffer,
    pub(crate) tok: Buffer,
    pub(crate) sgs: u64,
    pub(crate) out_rps: u64,
    /// rows 32 threads take in turn: in the products of a layer's inputs, of the experts' gate and up, of their down, of a layer's way out
    pub(crate) rps: [u64; 4],
    pub bytes: usize,
    pub slots: usize,
    /// the batch product is made with Metal 4's matrix products; and as 16-bit numbers (KGPU_HALF=1)
    pub tensor: bool,
    pub half: bool,
    /// floats one conversation keeps: of the state layers' last q-k-v, of their matrices, of attention's keys (and values)
    pub(crate) hs: usize,
    pub(crate) ss: usize,
    pub(crate) ks: usize,
    /// working room for reading many tokens in one go
    pub(crate) batch: crate::ornith_batch::Bufs,
    /// the vectors of a conversation's pictures as their reader gave them, a row a cell (a cell's entry among
    /// the tokens is its row here, with the highest bit set)
    pub(crate) pics: Vec<Buffer>,
    /// the conversation's cells are not all where their count says (it has pictures): see `lay`
    pub(crate) laid: Vec<bool>,
}

fn size(n: u64) -> MTLSize {
    MTLSize { width: n, height: 1, depth: 1 }
}

/// The engine's buffers kept in the graphics processor's hands between requests. Left unused for a second or
/// so, macOS takes their memory out of its hands, and the next order waits until all of it is handed over
/// again: a fifth of a second for these 20 GiB (measured on the M3 Ultra: a question of 474 tokens read in
/// 0.46 s after a rest of four seconds, in 0.26 s without the rest). As llama.cpp has it: the buffers are put
/// in a residency set, and a thread asks for the set again ten times a second for as long as the engine was
/// used in the last three minutes (KGPU_KEEP=seconds, 0: never; KGPU_BEAT=milliseconds between askings:
/// llama.cpp's 5 and 100 and 500 read the same after a rest, 0.27-0.29 s).
struct Kept(*mut objc::runtime::Object);
// SAFETY: a residency set may be asked for from any thread
unsafe impl Send for Kept {}

static USED_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// The engine is being used now (its buffers are kept ready from now on, see `Kept`).
pub fn used() {
    USED_MS.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
}

/// The machine's memory, in bytes (0 if it does not say).
pub fn memory() -> u64 {
    extern "C" {
        fn sysctlbyname(name: *const std::ffi::c_char, old: *mut std::ffi::c_void, oldlen: *mut usize, new: *mut std::ffi::c_void, newlen: usize) -> i32;
    }
    let (mut n, mut len) = (0u64, 8usize);
    // SAFETY: a name that ends in a zero, and room for the eight bytes the system writes
    let rc = unsafe { sysctlbyname(c"hw.memsize".as_ptr(), &mut n as *mut u64 as *mut _, &mut len, std::ptr::null_mut(), 0) };
    if rc == 0 { n } else { 0 }
}

fn keep_ready(dev: &Device, bufs: &[&Buffer]) {
    use foreign_types::ForeignType;
    use objc::{msg_send, runtime::Object, sel, sel_impl};
    let env = |name: &str, or: f64| std::env::var(name).ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(or);
    let (keep, beat) = (env("KGPU_KEEP", 180.0), env("KGPU_BEAT", 100.0).max(1.0));
    // (the class is there from macOS 15 on)
    let Some(class) = objc::runtime::Class::get("MTLResidencySetDescriptor") else { return };
    if keep <= 0.0 {
        return;
    }
    // SAFETY: Metal's own messages, each with the arguments its header gives it
    unsafe {
        let desc: *mut Object = msg_send![class, new];
        let _: () = msg_send![desc, setInitialCapacity: bufs.len() as u64];
        let mut err: *mut Object = std::ptr::null_mut();
        let set: *mut Object = msg_send![dev.as_ptr() as *mut Object, newResidencySetWithDescriptor: desc error: &mut err];
        let _: () = msg_send![desc, release];
        if set.is_null() || !err.is_null() {
            eprintln!("kgpu: no residency set: the first question after a rest will wait for the memory");
            return;
        }
        for b in bufs {
            let _: () = msg_send![set, addAllocation: b.as_ptr() as *mut Object];
        }
        used();
        let kept = Kept(set);
        std::thread::spawn(move || {
            let kept = kept;
            // (the first asking here too: for weights read where the file lies it takes seconds, and the
            // first request need not wait for it: what it reads is brought in as it reads)
            let _: () = msg_send![kept.0, commit];
            let _: () = msg_send![kept.0, requestResidency];
            if std::env::var("KGPU_WHY").is_ok() {
                eprintln!("kinmetal: memory kept ready");
            }
            loop {
                std::thread::sleep(std::time::Duration::from_secs_f64(beat / 1e3));
                if (now_ms().saturating_sub(USED_MS.load(std::sync::atomic::Ordering::Relaxed)) as f64) < keep * 1e3 {
                    let _: () = msg_send![kept.0, requestResidency];
                }
            }
        });
    }
}

/// Whether the graphics processor may work on several orders of a batch at once (KGPU_CONC=0: one after another,
/// as before). Then a wall stands between any two of which one reads what the other writes. For reading a
/// question and for a few conversations writing together; a token written by itself goes as before.
pub fn together() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("KGPU_CONC").map_or(true, |v| v != "0"))
}

/// Where a command buffer's orders are written.
pub fn encoder(cb: &CommandBufferRef) -> &ComputeCommandEncoderRef {
    if together() { cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent) } else { cb.new_compute_command_encoder() }
}

/// The orders written after this wait for those written before it.
pub fn wall(enc: &ComputeCommandEncoderRef) {
    if together() {
        use objc::{sel, sel_impl};
        // SAFETY: a compute encoder's own message; 1 = the buffers
        unsafe { let _: () = objc::msg_send![enc, memoryBarrierWithScope: 1u64]; }
    }
}

impl Ornith {
    /// `slots`: how many conversations it can keep at once (each has its own state, keys and values, and tokens).
    /// Whether this build can run the file: a file of the family with weights of another kind (Ornith-397B at
    /// 5 bits), or one the machine's memory would not hold (every weight is kept resident), is refused before
    /// anything of it is loaded or read ahead. kinfer then reads the file with llama.cpp, as it would have.
    pub fn fits(g: &Gguf) -> Result<(), String> {
        if g.str("general.architecture") != Some("qwen35moe") {
            return Err(format!("this build runs the qwen35moe family: the file is {}", g.str("general.architecture").unwrap_or("of no family it names")));
        }
        if let Some(t) = g.tensors.iter().find(|t| t.dims.len() >= 2 && !matches!(t.ty, gguf::Q4_K | gguf::Q6_K | gguf::F32 | gguf::F16)) {
            return Err(format!("this build reads weights of 4 and 6 bits: {} is of another kind ({})", t.name, t.ty));
        }
        if !g.tensor("token_embd.weight").map_or(false, |t| t.ty == gguf::Q4_K) {
            return Err("the token matrix is not 4 bits".into());
        }
        let have = memory();
        if have > 0 && (g.len as u64) >= have / 10 * 7 {
            return Err(format!("the file is {} GB and the machine has {} GB of memory: it would not fit", g.len >> 30, have >> 30));
        }
        Ok(())
    }

    pub fn load(g: &Gguf, n_ctx: usize, slots: usize) -> Ornith {
        // Reading in batches goes over the tokens kept 32 and 64 at a time (attention's scores, the squares of a
        // product): a conversation's room is a whole number of those, or the last ones would be written past it.
        let n_ctx = n_ctx.next_multiple_of(64);
        let c = Cfg::read(g);
        // (KGPU_WHY: how long each part of getting ready takes)
        let (began, why) = (std::time::Instant::now(), std::env::var("KGPU_WHY").is_ok());
        let said = |what: &str| {
            if why {
                eprintln!("kinmetal: {:6.2} s  {what}", began.elapsed().as_secs_f64());
            }
        };
        assert!(c.k_dim == 128 && c.v_dim % 32 == 0 && c.v_dim <= 1024 && c.hd % 32 == 0 && 1024 % c.hd == 0 && c.n_exp == 256 && c.n_used <= 16 && c.d % 256 == 0 && c.ff_exp % 256 == 0 && c.d_conv == 4 && n_ctx <= 131072, "sizes this build cannot run");
        if let Err(why) = Self::fits(g) {
            panic!("{why}");
        }
        let dev = Device::system_default().expect("no graphics processor");
        let src = format!("#include <metal_simdgroup_matrix>\n{}\n{}", SRC, crate::ornith_batch::SRC);
        // With Metal 4's matrix products where the machine can build them (KGPU_TENSOR=0: without).
        let four = std::env::var("KGPU_TENSOR").map_or(true, |v| v != "0")
            .then(|| dev.new_library_with_source(&format!("#define KGPU_TENSOR 1\n{src}"), &crate::bench::metal4()).map_err(|e| if std::env::var("KGPU_WHY").is_ok() { eprintln!("{e}") }).ok())
            .flatten();
        let tensor = four.is_some();
        // The batch product as 16-bit numbers where the chip has units made for them: Apple's M5 and A19 on, known
        // by name as llama.cpp knows them (there a long question is read nearly twice as fast; on an M3 a tenth
        // faster). It moves the numbers after a layer by a hundredth and the words of a reply with them, as it
        // does for every engine that multiplies so. KGPU_HALF=1 or 0 says it outright.
        let made_for_half = ["M5", "M6", "A19", "A20"].iter().any(|n| dev.name().contains(n));
        let half = tensor && std::env::var("KGPU_HALF").map_or(made_for_half, |v| v == "1");
        let lib = four.unwrap_or_else(|| dev.new_library_with_source(&src, &CompileOptions::new()).expect("the graphics processor's program"));
        let mut k = HashMap::new();
        if tensor {
            for name in ["gemm_h", "gemmw", "gemmw_h", "gemm_d32_32", "gemm_d32_64", "gemm_d32_128", "gemm_d16_32", "gemm_d16_64", "gemm_d16_128", "gemm_l32_8", "gemm_l32_16", "gemm_l32_32", "gemm_l32_64", "gemm_l32_128", "gemm_l16_8", "gemm_l16_16", "gemm_l16_32", "gemm_l16_64", "gemm_l16_128"] {
                k.insert(name, dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap()).unwrap());
            }
        }
        for name in ["embed", "norm", "mv", "mvn", "delta", "normgate", "aprep", "attend", "route1", "route2", "gateup", "down", "pick"] {
            k.insert(name, dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap()).unwrap());
        }
        for name in crate::ornith_batch::KERNELS {
            k.insert(name, dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap()).unwrap());
        }
        said("the graphics processor's program built");
        let shared = MTLResourceOptions::StorageModeShared;
        let mut bytes = 0usize;
        extern "C" {
            fn getpagesize() -> i32;
        }
        // SAFETY: a call that takes nothing and gives the size of a page
        let page = unsafe { getpagesize() } as usize;
        let copy = std::env::var("KGPU_COPY").map_or(false, |v| v == "1");
        let workers = std::thread::available_parallelism().map_or(8, |n| n.get()).min(16);
        // a tensor of weights as the graphics processor reads it: the file's bytes (a 6-bit block given 2 more)
        let mut wt = |name: &str| -> Wt {
            let t: &Tensor = g.tensor(name).unwrap_or_else(|| panic!("no {name} in the file"));
            let (cols, rows) = (t.dims[0], t.dims[1..].iter().product::<usize>());
            let mut off = 0u64;
            let buf = match t.ty {
                // Read where the file lies in memory, nothing copied: the pages are the system's own copy of
                // the file, there at once when the file was read lately, and still the file's when this
                // program has gone (KGPU_COPY=1: a copy of our own, as before).
                gguf::Q4_K if !copy => {
                    let at = t.data.as_ptr() as usize;
                    let first = at & !(page - 1);
                    let len = (at - first + t.data.len()).next_multiple_of(page);
                    let b = dev.new_buffer_with_bytes_no_copy(first as *const _, len as u64, shared, None);
                    if b.length() == len as u64 {
                        off = (at - first) as u64;
                        b
                    } else {
                        dev.new_buffer_with_data(t.data.as_ptr() as *const _, t.data.len() as u64, shared)
                    }
                }
                gguf::Q4_K => dev.new_buffer_with_data(t.data.as_ptr() as *const _, t.data.len() as u64, shared),
                gguf::Q6_K => {
                    let blocks = t.data.len() / 210;
                    let b = dev.new_buffer((blocks * 212) as u64, shared);
                    // SAFETY: the buffer was made this long just above
                    let into = unsafe { std::slice::from_raw_parts_mut(b.contents() as *mut u8, blocks * 212) };
                    // (shared out among the processors: a quarter of the file is 6 bits)
                    let per = blocks.div_ceil(workers).max(1);
                    std::thread::scope(|s| {
                        for (dst, src) in into.chunks_mut(per * 212).zip(t.data.chunks(per * 210)) {
                            s.spawn(move || {
                                for (d, blk) in dst.chunks_exact_mut(212).zip(src.chunks_exact(210)) {
                                    d[..210].copy_from_slice(blk);
                                }
                            });
                        }
                    });
                    b
                }
                _ => panic!("{name} is neither 4 nor 6 bits"),
            };
            bytes += t.data.len();
            Wt { buf, off, ty: if t.ty == gguf::Q4_K { 0 } else { 1 }, rows, cols }
        };
        // every float of the model in one buffer, each tensor beginning on a multiple of four
        let mut fl: Vec<f32> = Vec::new();
        let mut ft = |name: &str| -> u32 {
            let at = fl.len();
            fl.extend(floats(g.tensor(name).unwrap_or_else(|| panic!("no {name} in the file"))));
            while fl.len() % 4 != 0 {
                fl.push(0.0);
            }
            at as u32
        };
        let (mut layers, mut n_state, mut n_attn) = (Vec::new(), 0, 0);
        // (the blocks after the model's layers are the head's: attention layers, loaded like the others)
        let n_blocks = g.uint("qwen35moe.block_count").map_or(c.n_layer, |v| v as usize);
        for il in 0..n_blocks {
            let n = |what: &str| format!("blk.{il}.{what}");
            let state = il < c.n_layer && c.keeps_state(il);
            let nth = if state { n_state } else { n_attn };
            if state {
                n_state += 1;
            } else {
                n_attn += 1;
            }
            let (norm1, norm2) = (ft(&n("attn_norm.weight")), ft(&n("post_attention_norm.weight")));
            let layer = Layer {
                norm1,
                norm2,
                qkv: state.then(|| wt(&n("attn_qkv.weight"))),
                z: state.then(|| wt(&n("attn_gate.weight"))),
                alpha: state.then(|| wt(&n("ssm_alpha.weight"))),
                beta: state.then(|| wt(&n("ssm_beta.weight"))),
                out: wt(&n(if state { "ssm_out.weight" } else { "attn_output.weight" })),
                a: if state { ft(&n("ssm_a")) } else { 0 },
                dt: if state { ft(&n("ssm_dt.bias")) } else { 0 },
                conv: if state { ft(&n("ssm_conv1d.weight")) } else { 0 },
                snorm: if state { ft(&n("ssm_norm.weight")) } else { 0 },
                q: (!state).then(|| wt(&n("attn_q.weight"))),
                k: (!state).then(|| wt(&n("attn_k.weight"))),
                v: (!state).then(|| wt(&n("attn_v.weight"))),
                qn: if state { 0 } else { ft(&n("attn_q_norm.weight")) },
                kn: if state { 0 } else { ft(&n("attn_k_norm.weight")) },
                router: ft(&n("ffn_gate_inp.weight")),
                shgate: ft(&n("ffn_gate_inp_shexp.weight")),
                ge: wt(&n("ffn_gate_exps.weight")),
                ue: wt(&n("ffn_up_exps.weight")),
                de: wt(&n("ffn_down_exps.weight")),
                gs: wt(&n("ffn_gate_shexp.weight")),
                us: wt(&n("ffn_up_shexp.weight")),
                ds: wt(&n("ffn_down_shexp.weight")),
                nth,
            };
            assert!(layer.ge.ty == 0 && layer.ue.ty == 0 && layer.gs.ty == 0 && layer.us.ty == 0, "layer {il}: an expert's gate or up is not 4 bits");
            layers.push(layer);
        }
        let nextn = (n_blocks == c.n_layer + 1).then(|| {
            let n = |what: &str| format!("blk.{}.nextn.{what}.weight", c.n_layer);
            Nextn { eh: wt(&n("eh_proj")), enorm: ft(&n("enorm")), hnorm: ft(&n("hnorm")), head_norm: ft(&n("shared_head_norm")) }
        });
        let out_norm = ft("output_norm.weight");
        said("weights in their buffers");
        let (embd, output) = (wt("token_embd.weight"), wt("output.weight"));
        assert!(embd.ty == 0, "the token matrix is not 4 bits");
        let room = |n: usize| dev.new_buffer((n * 4).next_multiple_of(16) as u64 + 64, shared);
        let f = dev.new_buffer_with_data(fl.as_ptr() as *const _, (fl.len() * 4) as u64, shared);
        let env = |name: &str, or: u64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let o = Ornith {
            queue: dev.new_command_queue(),
            k,
            embd,
            output,
            out_norm,
            f,
            x: room(c.d),
            h: room(c.d),
            hist: room(slots * n_state * 3 * c.conv_dim()),
            state: room(slots * n_state * c.v_heads * c.v_dim * c.k_dim),
            hist_was: room((1 + MARKS * slots) * n_state * 3 * c.conv_dim()),
            state_was: room((1 + MARKS * slots) * n_state * c.v_heads * c.v_dim * c.k_dim),
            qkvc: room(c.conv_dim()),
            z: room(c.d_inner),
            ab: room(2 * c.v_heads),
            o: room(c.d_inner),
            y: room(c.d_inner),
            qg: room(c.n_head * 2 * c.hd),
            kv: room(2 * c.n_kv * c.hd),
            qr: room(c.n_head * c.hd),
            keys: room(slots * n_attn * c.n_kv * n_ctx * c.hd),
            vals: room(slots * n_attn * c.n_kv * n_ctx * c.hd),
            mixed: room(c.n_head * c.hd),
            rt: room(c.n_exp + 4),
            sel: room(16),
            sw: room(16),
            act: room((c.n_used + 1) * c.ff_exp),
            logits: room(c.n_vocab),
            tok: room(slots * n_ctx),
            slots,
            tensor,
            half,
            hs: n_state * 3 * c.conv_dim(),
            ss: n_state * c.v_heads * c.v_dim * c.k_dim,
            ks: n_attn * c.n_kv * n_ctx * c.hd,
            batch: crate::ornith_batch::Bufs::new(&dev, &c, n_ctx, slots),
            pics: (0..slots).map(|_| dev.new_buffer((c.d * 4) as u64, shared)).collect(),
            laid: vec![false; slots],
            sgs: env("KGPU_ROWS", 2),
            out_rps: env("KGPU_OUT_RPS", 4),
            rps: [env("KGPU_RPS_IN", 1), env("KGPU_RPS_GU", 1), env("KGPU_RPS_DOWN", 1), env("KGPU_RPS_OUT", 1)],
            layers,
            nextn,
            head_rows: match env("KGPU_HEAD_ROWS", 65536) { 0 => usize::MAX, n => (n as usize).next_multiple_of(64) },
            eh: room(2 * c.d),
            hid: room(slots * (n_ctx + 1) * c.d),
            n_ctx,
            total: slots * n_ctx,
            bytes,
            c,
        };
        said("working buffers made");
        keep_ready(&dev, &o.buffers());
        said("memory asked to be kept ready");
        o
    }

    /// Every buffer the engine's orders read or write.
    fn buffers(&self) -> Vec<&Buffer> {
        let mut all = vec![&self.embd.buf, &self.output.buf, &self.f, &self.x, &self.h, &self.hist, &self.state, &self.hist_was, &self.state_was, &self.qkvc, &self.z, &self.ab, &self.o, &self.y, &self.qg, &self.kv, &self.qr, &self.mixed, &self.rt, &self.sel, &self.sw, &self.act, &self.logits, &self.tok];
        for l in &self.layers {
            all.extend([&l.qkv, &l.z, &l.alpha, &l.beta, &l.q, &l.k, &l.v].into_iter().flatten().map(|w| &w.buf));
            all.extend([&l.out, &l.ge, &l.ue, &l.de, &l.gs, &l.us, &l.ds].map(|w| &w.buf));
        }
        all.extend([&self.eh]);
        // What a conversation keeps position by position (keys, values, the hidden rows the head reads) is kept
        // resident with the rest. Left out, it saves nothing while the engine works (an order that uses a
        // buffer has all of it brought in), and the first question after a rest is read 0.1 s later: on an
        // M5 Max a 527-token one at 1,890 tokens a second against 2,800 (KGPU_KEEP_ALL=0: left out).
        if std::env::var("KGPU_KEEP_ALL").map_or(true, |v| v != "0") {
            all.extend([&self.keys, &self.vals, &self.hid]);
        }
        all.extend(self.nextn.iter().map(|n| &n.eh.buf));
        all.extend(self.batch.all());
        all
    }

    fn base(&self, pos: usize) -> R {
        let c = &self.c;
        R {
            pos: pos as u32,
            n: pos as u32 + 1,
            n_ctx: self.n_ctx as u32,
            d: c.d as u32,
            hd: c.hd as u32,
            n_head: c.n_head as u32,
            group: (c.n_head / c.n_kv) as u32,
            nk: c.k_heads as u32,
            nv: c.v_heads as u32,
            kd: c.k_dim as u32,
            vd: c.v_dim as u32,
            n_exp: c.n_exp as u32,
            n_used: c.n_used as u32,
            ff: c.ff_exp as u32,
            n_rot: c.n_rot as u32,
            n_kv: c.n_kv as u32,
            eps: c.eps,
            scale: 1.0 / (c.hd as f32).sqrt(),
            sgs: self.sgs as u32,
            rps: 1,
            ..R::default()
        }
    }

    /// A tensor of weights given to an order at `place` and the place after it (its bytes, and the same as
    /// 32-bit numbers), from where the tensor begins in its buffer.
    pub(crate) fn at(enc: &ComputeCommandEncoderRef, w: &Wt, place: u64) {
        enc.set_buffer(place, Some(&w.buf), w.off);
        enc.set_buffer(place + 1, Some(&w.buf), w.off);
    }

    fn set(&self, enc: &ComputeCommandEncoderRef, kernel: &str, p: &R, bufs: &[(u64, &Buffer)]) {
        enc.set_compute_pipeline_state(&self.k[kernel]);
        enc.set_bytes(0, std::mem::size_of::<R>() as u64, p as *const R as *const _);
        for (i, b) in bufs {
            enc.set_buffer(*i, Some(b), 0);
        }
    }

    /// One order that gives 32 threads to each of `n` rows (or to each `rps` of them).
    fn rows(&self, enc: &ComputeCommandEncoderRef, n: usize, rps: u64) {
        enc.dispatch_thread_groups(size((n as u64).div_ceil(self.sgs * rps)), size(32 * self.sgs));
    }

    /// out[ooff..] (+)= w . x
    fn mv(&self, enc: &ComputeCommandEncoderRef, b: &R, w: &Wt, x: (&Buffer, usize), out: &Buffer, ooff: usize, flags: u32, rps: u64) {
        let p = R { ty: w.ty, rows: w.rows as u32, nsb: (w.cols / 256) as u32, flags, ooff: ooff as u32, rps: rps as u32, ..*b };
        self.set(enc, "mv", &p, &[(1, &w.buf), (2, &w.buf), (3, x.0), (4, out), (5, &self.hist), (6, &self.f)]);
        Self::at(enc, w, 1);
        enc.set_buffer(3, Some(x.0), (x.1 * 4) as u64);
        self.rows(enc, w.rows, rps);
    }

    /// Several matrices times x in one order: each (weights, where its result goes, from which number on).
    fn mvn(&self, enc: &ComputeCommandEncoderRef, pos: usize, x: &Buffer, ms: &[(&Wt, &Buffer, usize)], conv: Option<(u32, u32)>) {
        let mut p = M4 { n: ms.len() as u32, nsb: (ms[0].0.cols / 256) as u32, sgs: self.sgs as u32, pos: pos as u32, pad: self.rps[0] as u32, ..M4::default() };
        if let Some((lbase, kern)) = conv {
            (p.flags, p.lbase, p.f0) = (8, lbase, kern);
        }
        enc.set_compute_pipeline_state(&self.k["mvn"]);
        let mut rows = 0;
        for i in 0..4 {
            // a place of the order that has no matrix is given the first one's (it is not read)
            let (w, out, off) = ms[i.min(ms.len() - 1)];
            if i < ms.len() {
                (p.rows[i], p.ty[i], p.ooff[i]) = (w.rows as u32, w.ty, off as u32);
                rows += w.rows;
            }
            enc.set_buffer(1 + 2 * i as u64, Some(&w.buf), w.off);
            enc.set_buffer(2 + 2 * i as u64, Some(&w.buf), w.off);
            enc.set_buffer(10 + i as u64, Some(out), 0);
        }
        enc.set_bytes(0, std::mem::size_of::<M4>() as u64, &p as *const M4 as *const _);
        enc.set_buffer(9, Some(x), 0);
        enc.set_buffer(14, Some(&self.hist), 0);
        enc.set_buffer(15, Some(&self.f), 0);
        self.rows(enc, rows, self.rps[0]);
    }

    fn norm(&self, enc: &ComputeCommandEncoderRef, b: &R, weights: u32) {
        self.set(enc, "norm", &R { f0: weights, ..*b }, &[(1, &self.x), (2, &self.f), (3, &self.h)]);
        enc.dispatch_thread_groups(size(1), size(1024));
    }

    /// The orders of layer `il` for the token at position `pos`.
    pub fn layer(&self, enc: &ComputeCommandEncoderRef, slot: usize, il: usize, pos: usize) {
        self.layer_only(enc, slot, il, pos, None)
    }

    /// The names of a layer's orders, in order (a state layer's, then an attention layer's where they differ).
    pub const ORDERS: [&'static str; 13] = ["norm", "q k v, gate, alpha, beta | q k v", "-", "-", "- | turn and keep", "state | attend", "norm and gate | -", "out", "-", "norm and router", "pick experts", "experts' gate and up", "experts' down"];

    /// The same, or with `only` just one of its orders (for timing each by itself).
    pub fn layer_only(&self, enc: &ComputeCommandEncoderRef, slot: usize, il: usize, pos: usize, only: Option<usize>) {
        let on = |k: usize| only.map_or(true, |o| o == k);
        let c = &self.c;
        let l = &self.layers[il];
        let b = self.base(pos);
        if on(0) {
            self.norm(enc, &b, l.norm1);
        }
        if let (Some(qkv), Some(z), Some(alpha), Some(beta)) = (&l.qkv, &l.z, &l.alpha, &l.beta) {
            let cd = c.conv_dim();
            let kept = R { lbase: (slot * self.hs + l.nth * 3 * cd) as u32, f0: l.conv, ..b };
            if on(1) {
                self.mvn(enc, pos, &self.h, &[(qkv, &self.qkvc, 0), (z, &self.z, 0), (alpha, &self.ab, 0), (beta, &self.ab, c.v_heads)], Some((kept.lbase, kept.f0)));
            }
            let p = R { lbase: (slot * self.ss + l.nth * c.v_heads * c.v_dim * c.k_dim) as u32, f0: l.a, f1: l.dt, ..b };
            if on(5) {
                self.set(enc, "delta", &p, &[(1, &self.qkvc), (2, &self.qkvc), (3, &self.ab), (4, &self.f), (5, &self.state), (6, &self.o)]);
                self.rows(enc, c.v_heads * c.v_dim, 1);
            }
            if on(6) {
                self.set(enc, "normgate", &R { f0: l.snorm, ..b }, &[(1, &self.o), (2, &self.z), (3, &self.f), (4, &self.y)]);
                enc.dispatch_thread_groups(size(c.v_heads as u64), size(c.v_dim as u64));
            }
            if on(7) {
                self.mv(enc, &b, &l.out, (&self.y, 0), &self.x, 0, 2, self.rps[3]);
            }
        } else {
            let (q, k, v) = (l.q.as_ref().unwrap(), l.k.as_ref().unwrap(), l.v.as_ref().unwrap());
            if on(1) {
                self.mvn(enc, pos, &self.h, &[(q, &self.qg, 0), (k, &self.kv, 0), (v, &self.kv, c.n_kv * c.hd)], None);
            }
            // the turning of each pair of numbers by the position, as llama.cpp builds it
            let mut turn = [0.0f32; 512];
            let theta_scale = c.rope_base.powf(-2.0 / c.n_rot as f32);
            let mut theta = pos as f32;
            for i in 0..c.n_rot / 2 {
                turn[2 * i] = theta.cos();
                turn[2 * i + 1] = theta.sin();
                theta *= theta_scale;
            }
            let at = R { lbase: (slot * self.ks + l.nth * c.n_kv * self.n_ctx * c.hd) as u32, f0: l.qn, f1: l.kn, ..b };
            if on(4) {
                self.set(enc, "aprep", &at, &[(1, &self.qg), (2, &self.kv), (3, &self.f), (4, &self.qr), (5, &self.keys), (6, &self.vals)]);
                if self.laid[slot] {
                    // a conversation with pictures: the turning is its own row for the place (`lay`)
                    enc.set_buffer(7, Some(&self.batch.turn), ((slot * self.n_ctx + pos) * c.n_rot * 4) as u64);
                } else {
                    enc.set_bytes(7, (c.n_rot * 4) as u64, turn.as_ptr() as *const _);
                }
                enc.dispatch_thread_groups(size((c.n_head + c.n_kv) as u64), size(c.hd as u64));
            }
            if on(5) && pos >= self.long_from() {
                // more tokens to look at than `attend` can: the orders that every core has a part of
                self.attend_long_one(enc, at.lbase, pos);
            } else if on(5) {
                self.set(enc, "attend", &at, &[(1, &self.qr), (2, &self.keys), (3, &self.vals), (4, &self.mixed), (5, &self.qg)]);
                enc.dispatch_thread_groups(size(c.n_head as u64), size(1024));
            }
            if on(7) {
                self.mv(enc, &b, &l.out, (&self.mixed, 0), &self.x, 0, 2, self.rps[3]);
            }
        }
        // the feed-forward
        if on(9) {
            self.set(enc, "route1", &R { f0: l.router, f1: l.shgate, f2: l.norm2, ..b }, &[(1, &self.f), (2, &self.x), (3, &self.rt), (4, &self.h), (5, &self.f), (6, &self.x)]);
            self.rows(enc, c.n_exp + 1, 1);
        }
        if on(10) {
            self.set(enc, "route2", &b, &[(1, &self.rt), (2, &self.sel), (3, &self.sw), (4, &self.rt)]);
            enc.dispatch_thread_groups(size(1), size(1024));
        }
        let p = R { nsb: (c.d / 256) as u32, rps: self.rps[1] as u32, ..b };
        if on(11) {
            self.set(enc, "gateup", &p, &[(1, &l.ge.buf), (2, &l.ge.buf), (3, &l.ue.buf), (4, &l.ue.buf), (5, &l.gs.buf), (6, &l.gs.buf), (7, &l.us.buf), (8, &l.us.buf), (9, &self.h), (10, &self.sel), (11, &self.act)]);
            for (i, w) in [&l.ge, &l.ue, &l.gs, &l.us].into_iter().enumerate() {
                Self::at(enc, w, 1 + 2 * i as u64);
            }
            self.rows(enc, (c.n_used + 1) * c.ff_exp, self.rps[1]);
        }
        let p = R { ty: l.de.ty, ty2: l.ds.ty, rows: c.d as u32, nsb: (c.ff_exp / 256) as u32, rps: self.rps[2] as u32, ..b };
        if on(12) {
            self.set(enc, "down", &p, &[(1, &l.de.buf), (2, &l.de.buf), (3, &l.ds.buf), (4, &l.ds.buf), (5, &self.act), (6, &self.sel), (7, &self.sw), (8, &self.rt), (9, &self.x)]);
            Self::at(enc, &l.de, 1);
            Self::at(enc, &l.ds, 3);
            self.rows(enc, c.d, self.rps[2]);
        }
    }

    pub fn embed(&self, enc: &ComputeCommandEncoderRef, slot: usize, pos: usize, tok: usize) {
        let p = R { tok: (slot * self.n_ctx + tok) as u32, nsb: (self.c.d / 256) as u32, ..self.base(pos) };
        self.set(enc, "embed", &p, &[(1, &self.embd.buf), (2, &self.tok), (3, &self.x), (4, &self.pics[slot])]);
        enc.set_buffer(1, Some(&self.embd.buf), self.embd.off);
        enc.dispatch_threads(size(self.c.d as u64), size(64));
    }

    /// What may follow, and with `pick` the likeliest of it written at place `into` of the tokens.
    pub fn head(&self, enc: &ComputeCommandEncoderRef, slot: usize, pos: usize, pick: Option<usize>) {
        let b = self.base(pos);
        // what the last layer left, through the last norm, goes to the conversation's row for the position
        // (the head for guessing ahead reads it there), and the product over the vocabulary reads it there
        let at = self.hrow(slot, pos);
        self.set(enc, "norm", &R { f0: self.out_norm, ..b }, &[(1, &self.x), (2, &self.f), (3, &self.hid)]);
        enc.set_buffer(3, Some(&self.hid), (at * 4) as u64);
        enc.dispatch_thread_groups(size(1), size(1024));
        self.mv(enc, &b, &self.output, (&self.hid, at), &self.logits, 0, 0, self.out_rps);
        if let Some(into) = pick {
            self.set(enc, "pick", &R { n: self.c.n_vocab as u32, tok: into as u32, ..b }, &[(1, &self.logits), (2, &self.tok)]);
            enc.dispatch_thread_groups(size(1), size(1024));
        }
    }

    /// Whether the file has the model's own head for guessing a token further ahead.
    pub fn guesses(&self) -> bool {
        self.nextn.is_some()
    }

    /// The orders of the model's own head at position `pos` of conversation `slot`: it reads the token there
    /// with what the model's last layer left at the token before (the row before in `hid`: noughts at a
    /// conversation's first token) and keeps its own keys and values for the position; it has to read every
    /// token the model reads, in turn. With `want`, what may follow the token AFTER this one is left in
    /// `logits`; with `pick` too, the likeliest of it is written among the tokens at position `pos + 1`: the
    /// guess, to be read beside the true token (`guess_pair`).
    pub fn guess(&self, enc: &ComputeCommandEncoderRef, slot: usize, pos: usize, want: bool, pick: bool, wide: bool) {
        let nx = self.nextn.as_ref().expect("the file has no head for guessing ahead");
        let (d, b) = (self.c.d, self.base(pos));
        self.embed(enc, slot, pos, pos);
        self.set(enc, "norm", &R { f0: nx.enorm, ..b }, &[(1, &self.x), (2, &self.f), (3, &self.eh)]);
        enc.dispatch_thread_groups(size(1), size(1024));
        self.set(enc, "norm", &R { f0: nx.hnorm, ..b }, &[(1, &self.hid), (2, &self.f), (3, &self.eh)]);
        enc.set_buffer(1, Some(&self.hid), ((self.hrow(slot, pos) - d) * 4) as u64);
        enc.set_buffer(3, Some(&self.eh), (d * 4) as u64);
        enc.dispatch_thread_groups(size(1), size(1024));
        self.mv(enc, &b, &nx.eh, (&self.eh, 0), &self.x, 0, 0, self.rps[3]);
        self.layer(enc, slot, self.c.n_layer, pos);
        if want {
            self.norm(enc, &b, nx.head_norm);
            // A guess is only ever a guess: the model reads it beside the true token and keeps what it would
            // have written itself. So the head need not look through the whole vocabulary for its likeliest
            // word: the first `short` rows hold nearly every word it is right about (measured: see the notes),
            // and a product over a quarter of the rows costs a quarter. KGPU_HEAD_ROWS=0: all of them.
            // (`wide`: all of them, for a conversation whose words lie further on: Chinese)
            let short = if pick && !wide { self.head_rows.min(self.c.n_vocab) } else { self.c.n_vocab };
            let out = Wt { buf: self.output.buf.clone(), off: self.output.off, ty: self.output.ty, rows: short, cols: self.output.cols };
            self.mv(enc, &b, &out, (&self.h, 0), &self.logits, 0, 0, self.out_rps);
            if pick {
                self.set(enc, "pick", &R { n: short as u32, tok: (slot * self.n_ctx + pos + 1) as u32, ..b }, &[(1, &self.logits), (2, &self.tok)]);
                enc.dispatch_thread_groups(size(1), size(1024));
            }
        }
    }

    /// Where conversation `slot`'s row for position `pos` begins in `hid`, in floats (pos + 1 rows in: row 0 is noughts).
    pub(crate) fn hrow(&self, slot: usize, pos: usize) -> usize {
        (slot * (self.n_ctx + 1) + pos + 1) * self.c.d
    }

    /// What the last layer left at position `pos` of conversation `slot` when `pair` read it.
    pub fn hidden_at(&self, slot: usize, pos: usize) -> &[f32] {
        // SAFETY: the buffer holds the row, and the graphics processor is not at work
        unsafe { std::slice::from_raw_parts((self.hid.contents() as *const f32).add(self.hrow(slot, pos)), self.c.d) }
    }

    /// The last token `pair` took in (at position `pos`) is taken back: the state layers of conversation `slot`
    /// are as after the token before it. (Attention's keys and values need no taking back: the token that
    /// comes there instead writes its own.)
    pub fn undo_last(&self, slot: usize, pos: usize) {
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            self.undo_blit(cb, slot, pos);
            cb.commit();
            cb.wait_until_completed();
        });
    }

    /// `undo_last`'s copying, written into a command buffer of the caller's.
    pub(crate) fn undo_blit(&self, cb: &CommandBufferRef, slot: usize, pos: usize) {
        let (c, cd) = (&self.c, self.c.conv_dim());
        let blit = cb.new_blit_command_encoder();
        blit.copy_from_buffer(&self.state_was, 0, &self.state, (slot * self.ss * 4) as u64, (self.ss * 4) as u64);
        for l in self.layers[..c.n_layer].iter().filter(|l| l.qkv.is_some()) {
            let at = l.nth * 3 * cd + (pos % 3) * cd;
            blit.copy_from_buffer(&self.hist_was, (at * 4) as u64, &self.hist, ((slot * self.hs + at) * 4) as u64, (cd * 4) as u64);
        }
        blit.end_encoding();
    }

    /// The orders for one token of conversation `slot`: the token at its place `tok` taken in at position `pos`.
    pub fn token(&self, enc: &ComputeCommandEncoderRef, slot: usize, pos: usize, tok: usize, want: bool, pick: bool) {
        self.embed(enc, slot, pos, tok);
        for il in 0..self.c.n_layer {
            self.layer(enc, slot, il, pos);
        }
        if want {
            self.head(enc, slot, pos, pick.then_some(slot * self.n_ctx + tok + 1));
        }
    }

    /// Everything conversation `slot` keeps forgotten: the state layers' matrices and their last q-k-v. (Keys and
    /// values need no forgetting: a token reads none past its own position.)
    pub fn reset(&self, slot: usize) {
        for (b, per) in [(&self.hist, self.hs), (&self.state, self.ss)] {
            // SAFETY: the buffer holds that stretch, and the graphics processor is not at work when this is called
            unsafe { std::ptr::write_bytes((b.contents() as *mut u8).add(slot * per * 4), 0, per * 4) };
        }
    }

    /// What the state layers have kept of conversation `slot`, copied to memory of our own: a place to go back
    /// to (`put`) that is not of the graphics processor's memory, so a long conversation can have one every
    /// few thousand tokens and a short one pays nothing.
    pub fn take(&self, slot: usize) -> Rung {
        assert!(slot < self.slots);
        self.settle();
        let part = |b: &Buffer, per: usize| {
            // SAFETY: the buffer holds that stretch, and every order sent has been waited for (`settle`)
            unsafe { std::slice::from_raw_parts((b.contents() as *const u8).add(slot * per * 4), per * 4) }.to_vec()
        };
        Rung { hist: part(&self.hist, self.hs), state: part(&self.state, self.ss) }
    }

    /// How many bytes one `take` keeps.
    pub fn rung_bytes(&self) -> usize {
        (self.hs + self.ss) * 4
    }

    /// The state layers of conversation `slot` as they were when `take` copied them. (As `back`: the tokens
    /// taken in since are forgotten, and attention's keys and values need no putting back.)
    pub fn put(&self, slot: usize, kept: &Rung) {
        assert!(slot < self.slots && kept.hist.len() == self.hs * 4 && kept.state.len() == self.ss * 4);
        self.settle();
        for (b, per, from) in [(&self.hist, self.hs, &kept.hist), (&self.state, self.ss, &kept.state)] {
            // SAFETY: the buffer holds that stretch, and every order sent has been waited for (`settle`)
            unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), (b.contents() as *mut u8).add(slot * per * 4), per * 4) };
        }
    }

    /// Every order sent so far has been carried out: the queue takes them in turn, and this waits for one
    /// sent last.
    fn settle(&self) {
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            cb.commit();
            cb.wait_until_completed();
        });
    }

    /// What the state layers have kept of conversation `slot` copied aside, to its place `mark` (fewer than MARKS).
    pub fn keep(&self, slot: usize, mark: usize) {
        assert!(slot < self.slots && mark < MARKS);
        let at = 1 + slot * MARKS + mark;
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(&self.hist, (slot * self.hs * 4) as u64, &self.hist_was, (at * self.hs * 4) as u64, (self.hs * 4) as u64);
            blit.copy_from_buffer(&self.state, (slot * self.ss * 4) as u64, &self.state_was, (at * self.ss * 4) as u64, (self.ss * 4) as u64);
            blit.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        });
    }

    /// The state layers of conversation `slot` as they were when `keep` copied them to `mark`. (The tokens
    /// taken in since are forgotten; attention's keys and values need no putting back, a token reads none
    /// past its own position.)
    pub fn back(&self, slot: usize, mark: usize) {
        assert!(slot < self.slots && mark < MARKS);
        let at = 1 + slot * MARKS + mark;
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(&self.hist_was, (at * self.hs * 4) as u64, &self.hist, (slot * self.hs * 4) as u64, (self.hs * 4) as u64);
            blit.copy_from_buffer(&self.state_was, (at * self.ss * 4) as u64, &self.state, (slot * self.ss * 4) as u64, (self.ss * 4) as u64);
            blit.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        });
    }

    /// As `run`, with what the state layers have kept of conversation `slot` copied aside first: if the orders
    /// take in tokens that turn out not to belong to the conversation (the graphics processor writing on past
    /// the reply's end), `restore` puts the engine back where it was before them.
    pub fn run_kept(&self, slot: usize, f: impl FnOnce(&ComputeCommandEncoderRef)) {
        used();
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(&self.hist, (slot * self.hs * 4) as u64, &self.hist_was, 0, (self.hs * 4) as u64);
            blit.copy_from_buffer(&self.state, (slot * self.ss * 4) as u64, &self.state_was, 0, (self.ss * 4) as u64);
            blit.end_encoding();
            // (a token written by itself: every order waits for the one before, so `encoder` has nothing to
            // give it, and its walls cost three in a hundred)
            let enc = cb.new_compute_command_encoder();
            f(enc);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert!(cb.status() == MTLCommandBufferStatus::Completed, "the graphics processor did not finish its orders");
        });
    }

    /// Conversation `slot`'s state layers as they were before the last `run_kept` (of the same conversation).
    pub fn restore(&self, slot: usize) {
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(&self.hist_was, 0, &self.hist, (slot * self.hs * 4) as u64, (self.hs * 4) as u64);
            blit.copy_from_buffer(&self.state_was, 0, &self.state, (slot * self.ss * 4) as u64, (self.ss * 4) as u64);
            blit.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        });
    }

    /// Orders written by `f`, sent, and waited for.
    pub fn run(&self, f: impl FnOnce(&ComputeCommandEncoderRef)) {
        used();
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            // (a token written by itself: every order waits for the one before, so `encoder` has nothing to
            // give it, and its walls cost three in a hundred)
            let enc = cb.new_compute_command_encoder();
            f(enc);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert!(cb.status() == MTLCommandBufferStatus::Completed, "the graphics processor did not finish its orders");
        });
    }

    /// The same room shared out anew: `slots` conversations of `n_ctx` tokens each, no more positions in all
    /// than at first (four of 16,384, or two of 32,768, or one of 65,536). What every conversation had kept is
    /// void after it: the caller begins them all again.
    pub fn relay(&mut self, slots: usize, n_ctx: usize) {
        assert!(slots >= 1 && slots <= self.pics.len() && n_ctx % 64 == 0 && slots * n_ctx <= self.total);
        self.ks = self.ks / self.n_ctx * n_ctx;
        (self.slots, self.n_ctx) = (slots, n_ctx);
        let nr = self.c.n_rot;
        // SAFETY: the buffer has a row for every position there is room for, and the graphics processor is not at work
        let rows = unsafe { std::slice::from_raw_parts_mut(self.batch.turn.contents() as *mut f32, self.total * nr) };
        for s in 0..slots {
            rows[s * n_ctx * nr..(s + 1) * n_ctx * nr].copy_from_slice(&self.batch.plain[..n_ctx * nr]);
        }
        self.laid.iter_mut().for_each(|l| *l = false);
    }

    /// The conversation's pictures: their cells' vectors, one after another (`d` floats a cell).
    pub fn show(&mut self, slot: usize, vectors: &[f32]) {
        assert!(slot < self.slots && !vectors.is_empty() && vectors.len() % self.c.d == 0);
        self.pics[slot] = self.queue.device().new_buffer_with_data(vectors.as_ptr() as *const _, (vectors.len() * 4) as u64, MTLResourceOptions::StorageModeShared);
    }

    /// The places of a conversation's cells from cell `from` on: each of `cells` where it is (a token: its
    /// position three times; a picture's cell: the picture's position, its row, its column), and every cell after
    /// them a position further than the one before, beginning with `next`. With no cells and `next` = `from`
    /// the conversation's cells are where their count says again. The turning of a pair of numbers by a place is
    /// the table's for the position the pair turns by (`Cfg::turns_by`): nothing is worked out anew.
    pub fn lay(&mut self, slot: usize, from: usize, cells: &[[u32; 3]], next: u32) {
        assert!(slot < self.slots && from + cells.len() <= self.n_ctx);
        let (nr, n_ctx) = (self.c.n_rot, self.n_ctx);
        let by: Vec<Option<usize>> = (0..nr / 2).map(|i| self.c.turns_by(i)).collect();
        let plain = &self.batch.plain;
        // SAFETY: the buffer has n_ctx rows a conversation, and the graphics processor is not at work when this is called
        let rows = unsafe { std::slice::from_raw_parts_mut((self.batch.turn.contents() as *mut f32).add(slot * n_ctx * nr), n_ctx * nr) };
        for cell in from..n_ctx {
            let place = cells.get(cell - from).copied().unwrap_or([next + (cell - from - cells.len()) as u32; 3]);
            let row = &mut rows[cell * nr..(cell + 1) * nr];
            if place[0] == place[1] && place[1] == place[2] {
                let p = (place[0] as usize).min(n_ctx - 1);
                row.copy_from_slice(&plain[p * nr..(p + 1) * nr]);
                continue;
            }
            for (i, k) in by.iter().enumerate() {
                // (a pair that turns by none: the table's row for position 0, no turning)
                let p = k.map_or(0, |k| (place[k] as usize).min(n_ctx - 1));
                row[2 * i] = plain[p * nr + 2 * i];
                row[2 * i + 1] = plain[p * nr + 2 * i + 1];
            }
        }
        self.laid[slot] = !(cells.is_empty() && next as usize == from);
    }

    /// A conversation's tokens.
    pub fn toks(&self, slot: usize) -> &mut [u32] {
        assert!(slot < self.slots);
        // SAFETY: the buffer is n_ctx tokens a conversation long, and the graphics processor is not at work when this is called
        unsafe { std::slice::from_raw_parts_mut((self.tok.contents() as *mut u32).add(slot * self.n_ctx), self.n_ctx) }
    }

    pub fn logits(&self) -> &[f32] {
        // SAFETY: as above
        unsafe { std::slice::from_raw_parts(self.logits.contents() as *const f32, self.c.n_vocab) }
    }

    /// The vector as it is now (after whatever orders were last run).
    pub fn x(&self) -> &[f32] {
        // SAFETY: as above
        unsafe { std::slice::from_raw_parts(self.x.contents() as *const f32, self.c.d) }
    }

    /// One of the working buffers as it is now.
    pub fn peek(&self, what: &str, n: usize) -> &[f32] {
        let b = match what {
            "after the convolution" => &self.qkvc,
            "gate" => &self.z,
            "alpha and beta" => &self.ab,
            "out of the state" => &self.o,
            "normed and gated" => &self.y,
            "through the second norm" => &self.h,
            "the router's numbers" => &self.rt,
            _ => panic!("no such buffer"),
        };
        // SAFETY: the caller asks for no more than the buffer was made for
        unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n) }
    }

    /// The experts last picked, with their shares.
    pub fn picked(&self) -> Vec<(usize, f32)> {
        // SAFETY: as above
        let (s, w) = unsafe { (std::slice::from_raw_parts(self.sel.contents() as *const u32, self.c.n_used), std::slice::from_raw_parts(self.sw.contents() as *const f32, self.c.n_used)) };
        s.iter().zip(w).map(|(s, w)| (*s as usize, *w)).collect()
    }
}
