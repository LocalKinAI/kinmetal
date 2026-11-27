//! Ornith reading many tokens in one go (a question, before the reply): every matrix is read once for the
//! whole batch instead of once a token. The same arithmetic as ornith_gpu.rs, token for token; what differs
//! is the shape of the orders. After a batch the engine is where it would be had it read the tokens one by one.
use crate::ornith_gpu::Ornith;
use metal::*;

/// Tokens to a batch at most (the working buffers are made for this many).
pub const BATCH: usize = 2048;

/// Tokens to a batch as the callers cut a question up (KGPU_NB, for trying sizes; never more than BATCH).
pub fn batch_max() -> usize {
    std::env::var("KGPU_NB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(BATCH, |n| n.clamp(1, BATCH))
}

pub const SRC: &str = r#"
#ifdef KGPU_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

struct Bp {
    uint ty, rows, cols, wbase;      // a matrix: its kind (0: 4 bits, 1: 6 bits, 2: floats), rows, numbers a row, where its first row begins
    uint nt, xs, ys, yoff;           // tokens in the batch; floats from one token's vector to the next (in, out); where a token's result begins in its stretch
    uint flags, pos0, n_ctx, lbase;  // 2: add to what is there; the first token's position; tokens kept; where the layer's kept numbers begin
    uint f0, f1, f2, sgs;            // places among the floats; rows to a group of threads
    uint d, hd, n_head, group;
    uint nk, nv, kd, vd;
    uint n_exp, n_used, ff, n_rot;
    uint n_kv, cd, tok0, ty2;
    float eps, scale;
    uint xss, yss;                   // floats from one of a token's experts to the next, within the token's stretch (in, out)
    uint hslot, sslot, kslot, pady;   // floats one conversation keeps: of the last q-k-v, of the state layers' matrices, of keys
    uint xoff, slot, cap, padz;      // where a token's vector begins in its stretch; which of its experts (without a list); a list's room; (kind 3) floats from one number of a row to the next
};

// eight weights of a row (numbers kk .. kk + 8, kk a multiple of 8) as floats
static inline void weights8(uint ty, const device uchar *W, const device uint *W4, const device float *WF, uint wbase, uint row, uint cols, uint kk,
                            uint stride, thread float4 &a, thread float4 &b) {
    if (ty == 0) {
        uint blk = wbase + (row * (cols / 256) + kk / 256) * 144;
        uint j = (kk % 256) / 32, l = kk % 32;
        float sc, m;
        scale_min(W + blk + 4, j, sc, m);
        float s = half_at(W + blk) * sc, o = half_at(W + blk + 2) * m;
        uint w4 = (blk + 16 + (j / 2) * 32 + l) / 4, sh = (j & 1) * 4;
        a = float4(as_type<uchar4>((W4[w4] >> sh) & 0x0F0F0F0Fu)) * s - o;
        b = float4(as_type<uchar4>((W4[w4 + 1] >> sh) & 0x0F0F0F0Fu)) * s - o;
    } else if (ty == 1) {
        uint blk = wbase + (row * (cols / 256) + kk / 256) * 212;
        uint w = kk % 256, n = w / 128, qtr = (w % 128) / 32, l = w % 32;
        uint ql = (blk + n * 64 + (qtr & 1) * 32 + l) / 4, qh = (blk + 128 + n * 32 + l) / 4;
        uint ls = (qtr >> 1) * 4, hs = qtr * 2;
        float s = half_at(W + blk + 208) * float(as_type<char>(W[blk + 192 + w / 16]));
        a = (float4(as_type<uchar4>(((W4[ql] >> ls) & 0x0F0F0F0Fu) | (((W4[qh] >> hs) & 0x03030303u) << 4))) - 32.0f) * s;
        b = (float4(as_type<uchar4>(((W4[ql + 1] >> ls) & 0x0F0F0F0Fu) | (((W4[qh + 1] >> hs) & 0x03030303u) << 4))) - 32.0f) * s;
    } else if (ty == 2) {
        const device float *f = WF + wbase + row * cols + kk;
        a = float4(f[0], f[1], f[2], f[3]);
        b = float4(f[4], f[5], f[6], f[7]);
    } else {
        // floats kept the other way about: number kk of row `row` is at kk * stride + row
        const device float *f = WF + wbase + kk * stride + row;
        a = float4(f[0], f[stride], f[2 * stride], f[3 * stride]);
        b = float4(f[4 * stride], f[5 * stride], f[6 * stride], f[7 * stride]);
    }
}

#ifdef KGPU_TENSOR
// A matrix times a batch of vectors, with Metal 4's matrix products (on the M3 Ultra four times the 8 x 8
// products of the version below at the multiplying itself, and what an M5 has units of its own for). A group of
// 128 threads has 64 rows and 32 of the vectors. The row is gone along 32 numbers at a time: the threads put
// their 64 x 32 weights and the vectors' 32 x 32 numbers where all of the group can read them, and the group
// multiplies them as two products of 64 x 16 (the second left out when the square has 16 vectors or fewer).
// T: the numbers the two are multiplied as (float, or half: quicker on an M5, and less exact); the sums are
// floats either way.
//
// The vectors are the batch's tokens, one each (and `slot` says which of a token's nine places is read and
// written, for the expert every token goes through). Or, with flag 4, the matrix is one of many experts' (the
// third number of the group's place says which) and its vectors are those of the tokens that picked that expert,
// from the list `group_b` made: an entry of it is token * 16 + which of the token's picks.
template <typename T>
static inline void gemm_t(constant Bp &p, const device uchar *W, const device uint *W4, const device float *WF,
                          const device float4 *x, device float *y, const device uint *cnt, const device uint *list,
                          const device uint *table, uint3 tg, ushort t,
                          threadgroup T *sa, threadgroup T *sb, threadgroup float *sc) {
    constexpr int NR0 = 64, NR1H = 16, NK = 32;
    bool listed = (p.flags & 4) != 0;
    // with lists, the group's place along the vectors is a place in the table `tiles_b` made: which expert, and
    // which 32 of the vectors on its list (the groups past the table's end have nothing to do)
    if (listed && tg.x >= cnt[256]) return;
    uint e = listed ? table[tg.x] / 64 : 0;
    uint col0 = (listed ? table[tg.x] % 64 : tg.x) * 32, row0 = tg.y * NR0;
    uint ncols = listed ? cnt[e] : p.nt;
    if (col0 >= ncols) return;
    uint rmine = t / 2, rpart = (t % 2) * 16;   // this thread's row of the 64, and its 16 of the 32 weights
    uint vmine = t / 4, vpart = (t % 4) * 8;    // its vector of the 32, and its 8 of the 32 numbers
    bool rlive = row0 + rmine < p.rows, vlive = col0 + vmine < ncols;
    uint ent = !vlive ? 0 : listed ? list[e * p.cap + col0 + vmine] : (col0 + vmine) * 16 + p.slot;
    uint xv = ((ent / 16) * p.xs + (ent % 16) * p.xss + p.xoff) / 4;
    uint row = e * p.rows + row0 + rmine;
    bool hi = col0 + NR1H < ncols;

    auto tA = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB0 = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NK, NR1H));
    auto tB1 = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(sb + NR1H * NK, dextents<int32_t, 2>(NK, NR1H));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1H, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();

    for (uint k0 = 0; k0 < p.cols; k0 += NK) {
        float4 w0 = float4(0.0f), w1 = w0, w2 = w0, w3 = w0;
        if (rlive) {
            weights8(p.ty, W, W4, WF, p.wbase, row, p.cols, k0 + rpart, p.padz, w0, w1);
            weights8(p.ty, W, W4, WF, p.wbase, row, p.cols, k0 + rpart + 8, p.padz, w2, w3);
        }
        float4 b0 = vlive ? x[xv + (k0 + vpart) / 4] : float4(0.0f), b1 = vlive ? x[xv + (k0 + vpart) / 4 + 1] : float4(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup T *a = sa + rmine * NK + rpart;
        a[0] = T(w0.x); a[1] = T(w0.y); a[2] = T(w0.z); a[3] = T(w0.w);
        a[4] = T(w1.x); a[5] = T(w1.y); a[6] = T(w1.z); a[7] = T(w1.w);
        a[8] = T(w2.x); a[9] = T(w2.y); a[10] = T(w2.z); a[11] = T(w2.w);
        a[12] = T(w3.x); a[13] = T(w3.y); a[14] = T(w3.z); a[15] = T(w3.w);
        threadgroup T *b = sb + vmine * NK + vpart;
        b[0] = T(b0.x); b[1] = T(b0.y); b[2] = T(b0.z); b[3] = T(b0.w);
        b[4] = T(b1.x); b[5] = T(b1.y); b[6] = T(b1.z); b[7] = T(b1.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);
        mm.run(sB0, sA, cT0);
        if (hi) {
            auto sB1 = tB1.slice(0, 0);
            mm.run(sB1, sA, cT1);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1H));
    cT0.store(tC0);
    if (hi) {
        auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + NR1H * NR0, dextents<int32_t, 2>(NR0, NR1H));
        cT1.store(tC1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!rlive) return;
    // the thread's row for 16 of the vectors
    for (uint i = 0; i < 16; i++) {
        uint col = col0 + rpart + i;
        if (col < ncols) {
            uint en = listed ? list[e * p.cap + col] : col * 16 + p.slot;
            uint o = (en / 16) * p.ys + (en % 16) * p.yss + p.yoff + row0 + rmine;
            float v = sc[(rpart + i) * NR0 + rmine];
            if (p.flags & 2) v += y[o];
            y[o] = v;
        }
    }
}

kernel void gemm(constant Bp &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(2)]],
                 const device float *WF [[buffer(3)]], const device float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                 const device uint *cnt [[buffer(6)]], const device uint *list [[buffer(7)]], const device uint *table [[buffer(8)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    threadgroup float sa[2048];
    threadgroup float sb[1024];
    threadgroup float sc[2048];
    gemm_t<float>(p, W, W4, WF, x, y, cnt, list, table, tg, t, sa, sb, sc);
}

kernel void gemm_h(constant Bp &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(2)]],
                   const device float *WF [[buffer(3)]], const device float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                   const device uint *cnt [[buffer(6)]], const device uint *list [[buffer(7)]], const device uint *table [[buffer(8)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    threadgroup half sa[2048];
    threadgroup half sb[1024];
    threadgroup float sc[2048];
    gemm_t<half>(p, W, W4, WF, x, y, cnt, list, table, tg, t, sa, sb, sc);
}
#else
// A matrix times a batch of vectors. A group of 128 threads has 32 rows and 32 of the vectors. The row is gone
// along 32 numbers at a time: the threads put their 32 x 32 weights (as floats) and the vectors' 32 x 32 numbers
// where all of the group can read them, and each of the group's four smaller groups multiplies a 16 x 16 quarter
// with the processor's own 8 x 8 matrix products.
//
// The vectors are the batch's tokens, one each (and `slot` says which of a token's nine places is read and
// written, for the expert every token goes through). Or, with flag 4, the matrix is one of many experts' (the
// third number of the group's place says which) and its vectors are those of the tokens that picked that expert,
// from the list `group_b` made: an entry of it is token * 16 + which of the token's picks.
kernel void gemm(constant Bp &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(2)]],
                 const device float *WF [[buffer(3)]], const device float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                 const device uint *cnt [[buffer(6)]], const device uint *list [[buffer(7)]], const device uint *table [[buffer(8)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sa[1024];
    threadgroup float sb[1024];
    threadgroup float sc[1024];
    bool listed = (p.flags & 4) != 0;
    // with lists, the group's place along the vectors is a place in the table `tiles_b` made: which expert, and
    // which 32 of the vectors on its list (the groups past the table's end have nothing to do)
    if (listed && tg.x >= cnt[256]) return;
    uint e = listed ? table[tg.x] / 64 : 0;
    uint col0 = (listed ? table[tg.x] % 64 : tg.x) * 32, row0 = tg.y * 32;
    uint ncols = listed ? cnt[e] : p.nt;
    if (col0 >= ncols) return;
    uint mine = t / 4, part = (t % 4) * 8;   // this thread's row (and vector) of the 32, and its 8 of the 32 numbers
    bool live = col0 + mine < ncols;
    uint ent = !live ? 0 : listed ? list[e * p.cap + col0 + mine] : (col0 + mine) * 16 + p.slot;
    uint xv = ((ent / 16) * p.xs + (ent % 16) * p.xss + p.xoff) / 4;
    uint row = e * p.rows + row0 + mine;
    uint sr = sg & 1, sq = sg >> 1;
    // this smaller group's 16 of the vectors: are there any in its first eight, in its second?
    bool left = col0 + 16 * sq < ncols, right = col0 + 16 * sq + 8 < ncols;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (uint k0 = 0; k0 < p.cols; k0 += 32) {
        float4 w0, w1;
        weights8(p.ty, W, W4, WF, p.wbase, row, p.cols, k0 + part, p.padz, w0, w1);
        float4 b0 = live ? x[xv + (k0 + part) / 4] : float4(0.0f), b1 = live ? x[xv + (k0 + part) / 4 + 1] : float4(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint at = mine * 32 + part;
        sa[at] = w0.x; sa[at + 1] = w0.y; sa[at + 2] = w0.z; sa[at + 3] = w0.w;
        sa[at + 4] = w1.x; sa[at + 5] = w1.y; sa[at + 6] = w1.z; sa[at + 7] = w1.w;
        // the vectors' numbers the other way about: number by number, a vector a column
        sb[(part + 0) * 32 + mine] = b0.x; sb[(part + 1) * 32 + mine] = b0.y; sb[(part + 2) * 32 + mine] = b0.z; sb[(part + 3) * 32 + mine] = b0.w;
        sb[(part + 4) * 32 + mine] = b1.x; sb[(part + 5) * 32 + mine] = b1.y; sb[(part + 6) * 32 + mine] = b1.z; sb[(part + 7) * 32 + mine] = b1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // (a square of fewer than 32 vectors: the eights of it that are empty are not multiplied)
        if (!left) continue;
        for (uint kb = 0; kb < 4; kb++) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sa + (16 * sr) * 32 + kb * 8, 32);
            simdgroup_load(ma1, sa + (16 * sr + 8) * 32 + kb * 8, 32);
            simdgroup_load(mb0, sb + (kb * 8) * 32 + 16 * sq, 32);
            simdgroup_multiply_accumulate(acc0, ma0, mb0, acc0);
            simdgroup_multiply_accumulate(acc2, ma1, mb0, acc2);
            if (right) {
                simdgroup_load(mb1, sb + (kb * 8) * 32 + 16 * sq + 8, 32);
                simdgroup_multiply_accumulate(acc1, ma0, mb1, acc1);
                simdgroup_multiply_accumulate(acc3, ma1, mb1, acc3);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc0, sc + (16 * sr) * 32 + 16 * sq, 32);
    simdgroup_store(acc1, sc + (16 * sr) * 32 + 16 * sq + 8, 32);
    simdgroup_store(acc2, sc + (16 * sr + 8) * 32 + 16 * sq, 32);
    simdgroup_store(acc3, sc + (16 * sr + 8) * 32 + 16 * sq + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 8; i++) {
        uint col = col0 + part + i;
        if (col < ncols) {
            uint en = listed ? list[e * p.cap + col] : col * 16 + p.slot;
            uint o = (en / 16) * p.ys + (en % 16) * p.yss + p.yoff + row0 + mine;
            float v = sc[mine * 32 + part + i];
            if (p.flags & 2) v += y[o];
            y[o] = v;
        }
    }
}
#endif

// A piece of a row (64 weights, as `unit_q4k` and `unit_q6k` take them) times NV vectors: the weights are read
// and made floats once, and each vector keeps one sum of four (more would not fit in a thread's registers). NV
// is known when the program is built, so that nothing here is a loop when it runs.
template <int NV>
static inline void unit_q4k_n(const device uchar *W, const device uint *W4, const device float4 *x, uint xs4,
                              uint row, uint pr, thread float4 *acc) {
    uint blk = row + (pr / 4) * 144;
    uint c = pr & 3;
    float sc0, m0, sc1, m1;
    scale_min(W + blk + 4, 2 * c, sc0, m0);
    scale_min(W + blk + 4, 2 * c + 1, sc1, m1);
    float d = half_at(W + blk), dm = half_at(W + blk + 2);
    float s0 = d * sc0, o0 = dm * m0, s1 = d * sc1, o1 = dm * m1;
    uint w4 = (blk + 16 + c * 32) / 4;
    float4 a[NV];
    for (int t = 0; t < NV; t++) a[t] = acc[t];
    for (uint l = 0; l < 8; l++) {
        uint v = W4[w4 + l];
        float4 lo = float4(as_type<uchar4>(v & 0x0F0F0F0Fu)) * s0 - o0, hi = float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)) * s1 - o1;
        for (int t = 0; t < NV; t++) a[t] += lo * x[t * xs4 + pr * 16 + l] + hi * x[t * xs4 + pr * 16 + 8 + l];
    }
    for (int t = 0; t < NV; t++) acc[t] = a[t];
}

template <int NV>
static inline void unit_q6k_n(const device uchar *W, const device uint *W4, const device float4 *x, uint xs4,
                              uint row, uint un, thread float4 *acc) {
    const uint lo = 0x0F0F0F0Fu, two = 0x03030303u;
    uint blk = row + (un / 4) * 212;
    uint n = (un >> 1) & 1, lh = un & 1;
    uint ql = (blk + n * 64 + lh * 16) / 4, qh = (blk + 128 + n * 32 + lh * 16) / 4;
    uint xb = (un / 4) * 64 + n * 32 + lh * 4;
    const device uchar *sc = W + blk + 192 + n * 8 + lh;
    float d = half_at(W + blk + 208);
    float s1 = d * float(as_type<char>(sc[0])), s2 = d * float(as_type<char>(sc[2])), s3 = d * float(as_type<char>(sc[4])), s4 = d * float(as_type<char>(sc[6]));
    float4 sum[NV];
    for (int t = 0; t < NV; t++) sum[t] = acc[t];
    for (uint i = 0; i < 4; i++) {
        uint a = W4[ql + i], b = W4[ql + 8 + i], h = W4[qh + i];
        float4 w1 = (float4(as_type<uchar4>((a & lo) | ((h & two) << 4))) - 32.0f) * s1;
        float4 w2 = (float4(as_type<uchar4>((b & lo) | (((h >> 2) & two) << 4))) - 32.0f) * s2;
        float4 w3 = (float4(as_type<uchar4>(((a >> 4) & lo) | (((h >> 4) & two) << 4))) - 32.0f) * s3;
        float4 w4 = (float4(as_type<uchar4>(((b >> 4) & lo) | (((h >> 6) & two) << 4))) - 32.0f) * s4;
        for (int t = 0; t < NV; t++) {
            const device float4 *xv = x + t * xs4 + xb + i;
            sum[t] += w1 * xv[0] + w2 * xv[8] + w3 * xv[16] + w4 * xv[24];
        }
    }
    for (int t = 0; t < NV; t++) acc[t] = sum[t];
}

// A matrix times a few vectors (the tokens of a few conversations): 32 threads to a row as in the single-token
// `mv`, a thread with every 32nd piece of the row. `pady`: rows the 32 take in turn. Built for NV vectors; of
// them the first nt are real (the others are worked out from whatever lies after them, and dropped).
template <int NV>
static inline void mvr_body(constant Bp &p, const device uchar *W, const device uint *W4, const device float4 *WF,
                            const device float4 *x, device float *y, uint3 tg, ushort ti, ushort sg) {
    uint r0 = (tg.x * p.sgs + sg) * p.pady;
    uint xs4 = p.xs / 4;
    const device float4 *xv = x + p.xoff / 4;
    for (uint k = 0; k < p.pady; k++) {
        uint r = r0 + k;
        if (r >= p.rows) return;
        float4 acc[NV];
        for (int t = 0; t < NV; t++) acc[t] = float4(0.0f);
        if (p.ty == 0) {
            uint row = p.wbase + r * (p.cols / 256) * 144;
            for (uint u = ti; u < p.cols / 64; u += 32) unit_q4k_n<NV>(W, W4, xv, xs4, row, u, acc);
        } else if (p.ty == 1) {
            uint row = p.wbase + r * (p.cols / 256) * 212;
            for (uint u = ti; u < p.cols / 64; u += 32) unit_q6k_n<NV>(W, W4, xv, xs4, row, u, acc);
        } else {
            uint w = (p.wbase + r * p.cols) / 4;
            for (uint j = ti; j < p.cols / 4; j += 32) {
                float4 wv = WF[w + j];
                for (int t = 0; t < NV; t++) acc[t] += wv * xv[t * xs4 + j];
            }
        }
        for (int t = 0; t < NV; t++) {
            float v = simd_sum(acc[t].x + acc[t].y + acc[t].z + acc[t].w);
            if (ti == 0 && uint(t) < p.nt) {
                uint o = t * p.ys + p.yoff + r;
                if (p.flags & 2) v += y[o];
                y[o] = v;
            }
        }
    }
}

#define MVR(NAME, NV) \
kernel void NAME(constant Bp &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(2)]], \
                 const device float4 *WF [[buffer(3)]], const device float4 *x [[buffer(4)]], device float *y [[buffer(5)]], \
                 uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    mvr_body<NV>(p, W, W4, WF, x, y, tg, ti, sg); \
}
MVR(mvr1, 1)
MVR(mvr2, 2)
MVR(mvr3, 3)
MVR(mvr4, 4)
MVR(mvr6, 6)
MVR(mvr8, 8)

// nothing: put in an order's place to time the order by its absence (KGPU_OFF=name,name)
kernel void nop_b(constant Bp &p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
}

// the lists of who picked which expert, emptied
kernel void clear_b(device atomic_uint *cnt [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < 256) atomic_store_explicit(&cnt[i], 0, memory_order_relaxed);
}

// every pick of every token put on its expert's list (the order within a list is as the threads come: it changes
// no result, each pick is worked out by itself)
kernel void group_b(constant Bp &p [[buffer(0)]], const device uint *sel [[buffer(1)]], device atomic_uint *cnt [[buffer(2)]],
                    device uint *list [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    uint s = g.x, t = g.y;
    if (s >= p.n_used || t >= p.nt) return;
    uint e = sel[t * 16 + s];
    uint at = atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed);
    list[e * p.cap + at] = t * 16 + s;
}

// The table of the experts' squares, after `group_b`: an expert with n tokens on its list has ceil(n / 32) squares
// of 32 vectors; the table names them one after another (expert * 64 + which square), and the place after the
// 256 counts holds how many there are. One group of 256 threads, a thread an expert.
kernel void tiles_b(device atomic_uint *cnt [[buffer(1)]], device uint *table [[buffer(2)]], uint e [[thread_index_in_threadgroup]]) {
    threadgroup uint n[256];
    uint mine = (atomic_load_explicit(&cnt[e], memory_order_relaxed) + 31) / 32;
    n[e] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0;
    for (uint j = 0; j < e; j++) base += n[j];
    for (uint j = 0; j < mine; j++) table[base + j] = e * 64 + j;
    if (e == 255) atomic_store_explicit(&cnt[256], base + mine, memory_order_relaxed);
}

// silu(gate) * up, number by number, for all the batch's experts' results
kernel void silu_mul_b(constant Bp &p [[buffer(0)]], const device float *g [[buffer(1)]], const device float *u [[buffer(2)]],
                       device float *act [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.nt * (p.n_used + 1) * p.ff) return;
    act[i] = silu(g[i]) * u[i];
}

// each token's vector += its experts' results by their shares + the result of the expert every token goes
// through, by its gate
kernel void slotsum_b(constant Bp &p [[buffer(0)]], const device float *dout [[buffer(1)]], const device float *sw [[buffer(2)]],
                      const device float *rt [[buffer(3)]], device float *x [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    uint r = g.x, t = g.y;
    if (r >= p.d || t >= p.nt) return;
    uint per = (p.n_used + 1) * p.d;
    float sum = rt[t * p.ys + p.n_exp] * dout[t * per + p.n_used * p.d + r];
    for (uint s = 0; s < p.n_used; s++) sum += sw[t * 16 + s] * dout[t * per + s * p.d + r];
    x[t * p.d + r] += sum;
}

// each token's row of the token matrix (4 bits), as floats
kernel void embed_b(constant Bp &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *tok [[buffer(2)]],
                    device float *x [[buffer(3)]], const device uint *ri [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    uint i = g.x, t = g.y;
    if (i >= p.d || t >= p.nt) return;
    // (flag 8, here and below: every row of the batch is a token of a conversation of its own; ri says which
    // conversation and at which position)
    uint place = (p.flags & 8) ? ri[2 * t] * p.n_ctx + ri[2 * t + 1] : p.tok0 + t;
    uint blk = tok[place] * (p.d / 256) * 144 + (i / 256) * 144, j = (i % 256) / 32, l = i % 32;
    float sc, m;
    scale_min(W + blk + 4, j, sc, m);
    uint nib = (W[blk + 16 + (j / 2) * 32 + l] >> ((j & 1) * 4)) & 0xF;
    x[t * p.xs + i] = half_at(W + blk) * sc * float(nib) - half_at(W + blk + 2) * m;
}

// h = x through a norm, token by token (a group of 1024 threads a token)
kernel void norm_b(constant Bp &p [[buffer(0)]], const device float *x [[buffer(1)]], const device float *F [[buffer(2)]],
                   device float *h [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                   ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    const device float *xv = x + tg.x * p.xs;
    float ss = 0.0f;
    for (uint k = i; k < p.d; k += 1024) ss += xv[k] * xv[k];
    ss = simd_sum(ss);
    if (ti == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint k = 0; k < 32; k++) ss += part[k];
    float s = 1.0f / sqrt(ss / float(p.d) + p.eps);
    for (uint k = i; k < p.d; k += 1024) h[tg.x * p.ys + k] = xv[k] * s * F[p.f0 + k];
}

// h = x through a norm for a few tokens: 32 threads a token, a thread with every 32nd four of its numbers, no
// waiting for one another. Tried in place of `norm_b` for a few conversations and SLOWER on the M3 Ultra (4
// together 232 tok/s against 248: a thread's loop of 16 is dearer than 1,024 threads and a barrier); used only
// with KGPU_NORM_R=1.
kernel void norm_r(constant Bp &p [[buffer(0)]], const device float4 *x [[buffer(1)]], const device float4 *F4 [[buffer(2)]],
                   device float4 *h [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                   ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint t = tg.x * p.sgs + sg;
    if (t >= p.nt) return;
    const device float4 *xv = x + t * (p.xs / 4);
    float ss = 0.0f;
    for (uint k = ti; k < p.d / 4; k += 32) ss += dot(xv[k], xv[k]);
    float s = 1.0f / sqrt(simd_sum(ss) / float(p.d) + p.eps);
    for (uint k = ti; k < p.d / 4; k += 32) h[t * (p.ys / 4) + k] = xv[k] * s * F4[p.f0 / 4 + k];
}

// a state layer's small convolution, for every token of the batch: this token's q-k-v and the three before it
// (from the batch, or kept from before the batch), then silu
kernel void conv_b(constant Bp &p [[buffer(0)]], const device float *raw [[buffer(1)]], const device float *hist [[buffer(2)]],
                   const device float *F [[buffer(3)]], device float *out [[buffer(4)]], const device uint *ri [[buffer(5)]],
                   uint2 g [[thread_position_in_grid]]) {
    uint c = g.x, t = g.y;
    if (c >= p.cd || t >= p.nt) return;
    bool own = (p.flags & 8) != 0;
    uint pos = own ? ri[2 * t + 1] : p.pos0 + t;
    uint hb = p.lbase + (own ? ri[2 * t] * p.hslot : 0);
    float s = F[p.f0 + c * 4 + 3] * raw[t * p.cd + c];
    for (uint back = 1; back <= 3; back++) {
        if (pos >= back) s += F[p.f0 + c * 4 + 3 - back] * ((!own && t >= back) ? raw[(t - back) * p.cd + c] : hist[hb + ((pos - back) % 3) * p.cd + c]);
    }
    out[t * p.cd + c] = silu(s);
}

// the batch's last three q-k-v kept for the tokens to come
kernel void keep_b(constant Bp &p [[buffer(0)]], const device float *raw [[buffer(1)]], device float *hist [[buffer(2)]],
                   const device uint *ri [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    uint c = g.x;
    if (c >= p.cd || g.y >= p.nt) return;
    if (p.flags & 8) {
        hist[p.lbase + ri[2 * g.y] * p.hslot + (ri[2 * g.y + 1] % 3) * p.cd + c] = raw[g.y * p.cd + c];
        return;
    }
    if (g.y >= 3) return;
    uint t = p.nt - 1 - g.y;
    hist[p.lbase + ((p.pos0 + t) % 3) * p.cd + c] = raw[t * p.cd + c];
}

// A state layer's heart for the batch: as `delta`, a row of a head's matrix to 32 threads, the tokens taken one
// after another (the row stays in the threads' own registers between tokens).
kernel void delta_b(constant Bp &p [[buffer(0)]], const device float4 *c4 [[buffer(1)]], const device float *c [[buffer(2)]],
                    const device float *ab [[buffer(3)]], const device float *F [[buffer(4)]], device float4 *st [[buffer(5)]],
                    device float *o [[buffer(6)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r = tg.x * p.sgs + sg;
    if (r >= p.nv * p.vd) return;
    uint h = r / p.vd, i = r % p.vd, kh = h % p.nk;
    uint at = (p.lbase + (h * p.vd + i) * p.kd) / 4 + ti;
    float4 s = st[at];
    float a = F[p.f0 + h], dt = F[p.f1 + h];
    for (uint t = 0; t < p.nt; t++) {
        uint cb = t * (p.cd / 4);
        float4 q = c4[cb + (kh * p.kd) / 4 + ti], k = c4[cb + ((p.nk + kh) * p.kd) / 4 + ti];
        q *= 1.0f / sqrt(simd_sum(dot(q, q)) + p.eps) / sqrt(float(p.kd));
        k *= 1.0f / sqrt(simd_sum(dot(k, k)) + p.eps);
        float al = ab[t * p.xs + h] + dt;
        float decay = exp((al > 20.0f ? al : log(1.0f + exp(al))) * a);
        float write = sigmoid(ab[t * p.xs + p.nv + h]);
        s *= decay;
        float d = (c[t * p.cd + 2 * p.nk * p.kd + h * p.vd + i] - simd_sum(dot(s, k))) * write;
        s += k * d;
        float out = simd_sum(dot(s, q));
        if (ti == 0) o[t * p.ys + r] = out;
    }
    st[at] = s;
}

// A state layer's heart when every row of the batch is a token of a conversation of its own (see `delta`): a row
// of a head's matrix of a conversation to 32 threads.
kernel void delta_r(constant Bp &p [[buffer(0)]], const device float4 *c4 [[buffer(1)]], const device float *c [[buffer(2)]],
                    const device float *ab [[buffer(3)]], const device float *F [[buffer(4)]], device float4 *st [[buffer(5)]],
                    device float *o [[buffer(6)]], const device uint *ri [[buffer(7)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r0 = tg.x * p.sgs + sg, per = p.nv * p.vd;
    if (r0 >= p.nt * per) return;
    uint t = r0 / per, r = r0 % per;
    uint h = r / p.vd, i = r % p.vd, kh = h % p.nk;
    uint cb = t * (p.cd / 4);
    float4 q = c4[cb + (kh * p.kd) / 4 + ti], k = c4[cb + ((p.nk + kh) * p.kd) / 4 + ti];
    q *= 1.0f / sqrt(simd_sum(dot(q, q)) + p.eps) / sqrt(float(p.kd));
    k *= 1.0f / sqrt(simd_sum(dot(k, k)) + p.eps);
    float al = ab[t * p.xs + h] + F[p.f1 + h];
    float decay = exp((al > 20.0f ? al : log(1.0f + exp(al))) * F[p.f0 + h]);
    float write = sigmoid(ab[t * p.xs + p.nv + h]);
    uint at = (p.lbase + ri[2 * t] * p.sslot + (h * p.vd + i) * p.kd) / 4 + ti;
    float4 s = st[at] * decay;
    float d = (c[t * p.cd + 2 * p.nk * p.kd + h * p.vd + i] - simd_sum(dot(s, k))) * write;
    s += k * d;
    st[at] = s;
    float out = simd_sum(dot(s, q));
    if (ti == 0) o[t * p.ys + r] = out;
}

// a head's result through its norm, times silu of the gate: a group of threads to a head of a token
kernel void normgate_b(constant Bp &p [[buffer(0)]], const device float *o [[buffer(1)]], const device float *z [[buffer(2)]],
                       const device float *F [[buffer(3)]], device float *y [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                       uint i [[thread_index_in_threadgroup]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    uint at = tg.y * p.xs + tg.x * p.vd + i;
    float v = o[at];
    float ss = simd_sum(v * v);
    if (ti == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint k = 0; k < p.vd / 32; k++) ss += part[k];
    y[at] = v * (1.0f / sqrt(ss / float(p.vd) + p.eps)) * F[p.f0 + i] * silu(z[at]);
}

// before attention, a group of threads to a head of a token (see `aprep`); the turning by position is read from
// a table made once (a token's cosines and sines)
kernel void aprep_b(constant Bp &p [[buffer(0)]], const device float *qg [[buffer(1)]], const device float *kv [[buffer(2)]],
                    const device float *F [[buffer(3)]], device float *qr [[buffer(4)]], device float *keys [[buffer(5)]],
                    device float *vals [[buffer(6)]], const device float *turn [[buffer(7)]], const device uint *ri [[buffer(8)]],
                    uint3 tg [[threadgroup_position_in_grid]],
                    uint i [[thread_index_in_threadgroup]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    bool own = (p.flags & 8) != 0;
    uint g = tg.x, t = tg.y, hd = p.hd, pos = own ? ri[2 * t + 1] : p.pos0 + t;
    bool isq = g < p.n_head;
    const device float *v = isq ? qg + t * (p.n_head * 2 * hd) + g * 2 * hd : kv + t * (2 * p.n_kv * hd) + (g - p.n_head) * hd;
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
        float cs = turn[pos * p.n_rot + 2 * pr], sn = turn[pos * p.n_rot + 2 * pr + 1];
        a = first ? a * cs - b * sn : b * sn + a * cs;
    }
    if (isq) {
        qr[t * (p.n_head * hd) + g * hd + i] = a;
    } else {
        uint kh = g - p.n_head;
        uint at = p.lbase + (own ? ri[2 * t] * p.kslot : 0) + (kh * p.n_ctx + pos) * hd + i;
        keys[at] = a;
        vals[at] = kv[t * (2 * p.n_kv * hd) + (p.n_kv + kh) * hd + i];
    }
}

// one head's attention for one token of the batch (see `attend`): the token looks back as far as itself
kernel void attend_b(constant Bp &p [[buffer(0)]], const device float4 *qr [[buffer(1)]], const device float4 *keys [[buffer(2)]],
                     const device float *vals [[buffer(3)]], device float *out [[buffer(4)]], const device float *qg [[buffer(5)]],
                     const device uint *ri [[buffer(6)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                     ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[2048];
    threadgroup float part[1024];
    bool own = (p.flags & 8) != 0;
    uint h = tg.x, tk = tg.y, hd = p.hd, n = (own ? ri[2 * tk + 1] : p.pos0 + tk) + 1;
    uint q4 = (tk * p.n_head * hd + h * hd) / 4;
    uint kb = p.lbase + (own ? ri[2 * tk] * p.kslot : 0) + (h / p.group) * p.n_ctx * hd;
    float m = -INFINITY;
    for (uint t = i; t < n; t += 1024) {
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
    for (uint t = i; t < n; t += 1024) { float e = exp(sh[t] - m); sh[t] = e; sum += e; }
    sum = simd_sum(sum);
    if (ti == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint k = 0; k < 32; k++) sum += part[k];
    float inv = 1.0f / sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint j = i % hd, stripe = i / hd, stripes = 1024 / hd;
    float acc = 0.0f;
    for (uint t = stripe; t < n; t += stripes) acc += sh[t] * vals[kb + t * hd + j];
    part[i] = acc * inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < hd) {
        float o = 0.0f;
        for (uint k = 0; k < stripes; k++) o += part[k * hd + i];
        out[tk * p.n_head * hd + h * hd + i] = o * sigmoid(qg[tk * p.n_head * 2 * hd + h * 2 * hd + hd + i]);
    }
}

// Attention for a batch as two products (see `batch`): between them, a token's scores for one head made shares.
// A group of 1024 threads a token; a key past the token's own position gets no share (the product before worked
// out a score for it all the same).
kernel void attsm_b(constant Bp &p [[buffer(0)]], device float *scb [[buffer(1)]], uint3 tg [[threadgroup_position_in_grid]],
                    uint i [[thread_index_in_threadgroup]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    device float *s = scb + tg.x * p.xs;
    uint n = p.pos0 + tg.x + 1;
    float m = -INFINITY;
    for (uint k = i; k < n; k += 1024) m = max(m, s[k] * p.scale);
    m = simd_max(m);
    if (ti == 0) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = part[0];
    for (uint k = 1; k < 32; k++) m = max(m, part[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint k = i; k < p.cols; k += 1024) {
        float e = k < n ? exp(s[k] * p.scale - m) : 0.0f;
        s[k] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (ti == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint k = 0; k < 32; k++) sum += part[k];
    float inv = 1.0f / sum;
    for (uint k = i; k < n; k += 1024) s[k] *= inv;
}

// every head's result times sigmoid of its gate, for every token of the batch
kernel void attgate_b(constant Bp &p [[buffer(0)]], device float *mixed [[buffer(1)]], const device float *qg [[buffer(2)]],
                      uint2 g [[thread_position_in_grid]]) {
    uint i = g.x, t = g.y, hd = p.hd;
    if (i >= p.n_head * hd || t >= p.nt) return;
    mixed[t * p.n_head * hd + i] *= sigmoid(qg[t * p.n_head * 2 * hd + (i / hd) * 2 * hd + hd + i % hd]);
}

// the gate of the expert every token goes through, for each token: 32 threads a token
kernel void shgate_b(constant Bp &p [[buffer(0)]], const device float4 *F4 [[buffer(1)]], const device float4 *h [[buffer(2)]],
                     device float *rt [[buffer(3)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint t = tg.x * p.sgs + sg;
    if (t >= p.nt) return;
    float s = 0.0f;
    for (uint k = ti; k < p.d / 4; k += 32) s += dot(F4[p.f1 / 4 + k], h[t * (p.d / 4) + k]);
    s = simd_sum(s);
    if (ti == 0) rt[t * p.ys + p.n_exp] = sigmoid(s);
}

// each token's experts and their shares (see `route2`): a group of 1024 threads a token
kernel void route2_b(constant Bp &p [[buffer(0)]], const device float *rtb [[buffer(1)]], device uint *sel [[buffer(2)]],
                     device float *sw [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint cnt[1024];
    threadgroup uint s8[16];
    threadgroup float l8[16];
    const device float *rt = rtb + tg.x * p.xs;
    uint n = p.n_exp, i = t % n, k0 = (t / n) * (n / 4);
    float li = rt[i];
    uint c = 0;
    for (uint j = k0; j < k0 + n / 4; j++) {
        float lj = rt[j];
        c += (lj > li || (lj == li && j < i)) ? 1 : 0;
    }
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
        sel[tg.x * 16 + t] = s8[t];
        sw[tg.x * 16 + t] = exp(l8[t] - l8[0]) / sum;
    }
}

// the experts' gate and up for every token of the batch (see `gateup`): each token with its own experts
kernel void gateup_b(constant Bp &p [[buffer(0)]], const device uchar *GE [[buffer(1)]], const device uint *GE4 [[buffer(2)]],
                     const device uchar *UE [[buffer(3)]], const device uint *UE4 [[buffer(4)]],
                     const device uchar *GS [[buffer(5)]], const device uint *GS4 [[buffer(6)]],
                     const device uchar *US [[buffer(7)]], const device uint *US4 [[buffer(8)]],
                     const device float4 *hb [[buffer(9)]], const device uint *sel [[buffer(10)]], device float *act [[buffer(11)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r = tg.x * p.sgs + sg;
    uint per = (p.n_used + 1) * p.ff, nsb = p.d / 256;
    if (r >= p.nt * per) return;
    uint t = r / per, e = (r % per) / p.ff, rr = r % p.ff;
    const device float4 *h = hb + t * (p.d / 4);
    float g, u;
    if (e < p.n_used) {
        uint row = (sel[t * 16 + e] * p.ff + rr) * nsb * 144;
        g = simd_sum(row_part(0, GE, GE4, h, row, nsb, ti));
        u = simd_sum(row_part(0, UE, UE4, h, row, nsb, ti));
    } else {
        uint row = rr * nsb * 144;
        g = simd_sum(row_part(0, GS, GS4, h, row, nsb, ti));
        u = simd_sum(row_part(0, US, US4, h, row, nsb, ti));
    }
    if (ti == 0) act[t * per + e * p.ff + rr] = silu(g) * u;
}

// the experts' down for every token of the batch (see `down`)
kernel void down_b(constant Bp &p [[buffer(0)]], const device uchar *DE [[buffer(1)]], const device uint *DE4 [[buffer(2)]],
                   const device uchar *DS [[buffer(3)]], const device uint *DS4 [[buffer(4)]],
                   const device float4 *actb [[buffer(5)]], const device uint *sel [[buffer(6)]], const device float *sw [[buffer(7)]],
                   const device float *rt [[buffer(8)]], device float *x [[buffer(9)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r0 = tg.x * p.sgs + sg;
    if (r0 >= p.nt * p.d) return;
    uint t = r0 / p.d, r = r0 % p.d;
    uint nsb = p.ff / 256, units = nsb * 4, per = (p.n_used + 1) * p.ff;
    float sum = 0.0f;
    for (uint idx = ti; idx < (p.n_used + 1) * units; idx += 32) {
        uint e = idx / units, u = idx % units;
        const device float4 *a = actb + (t * per + e * p.ff) / 4;
        if (e < p.n_used) {
            uint row = (sel[t * 16 + e] * p.d + r) * row_bytes(p.ty, nsb);
            sum += sw[t * 16 + e] * (p.ty == 0 ? unit_q4k(DE, DE4, a, row, u) : unit_q6k(DE, DE4, a, row, u));
        } else {
            uint row = r * row_bytes(p.ty2, nsb);
            sum += rt[t * p.ys + p.n_exp] * (p.ty2 == 0 ? unit_q4k(DS, DS4, a, row, u) : unit_q6k(DS, DS4, a, row, u));
        }
    }
    sum = simd_sum(sum);
    if (ti == 0) x[t * p.xs + r] += sum;
}
"#;

pub const KERNELS: [&str; 29] = ["nop_b", "delta_r", "norm_r", "mvr1", "mvr2", "mvr3", "mvr4", "mvr6", "mvr8", "attsm_b", "attgate_b", "tiles_b", "gemm", "clear_b", "group_b", "silu_mul_b", "slotsum_b", "embed_b", "norm_b", "conv_b", "keep_b", "delta_b", "normgate_b", "aprep_b", "attend_b", "shgate_b", "route2_b", "gateup_b", "down_b"];

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bp {
    ty: u32,
    rows: u32,
    cols: u32,
    wbase: u32,
    nt: u32,
    xs: u32,
    ys: u32,
    yoff: u32,
    flags: u32,
    pos0: u32,
    n_ctx: u32,
    lbase: u32,
    f0: u32,
    f1: u32,
    f2: u32,
    sgs: u32,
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
    n_rot: u32,
    n_kv: u32,
    cd: u32,
    tok0: u32,
    ty2: u32,
    eps: f32,
    scale: f32,
    xss: u32,
    yss: u32,
    hslot: u32,
    sslot: u32,
    kslot: u32,
    pady: u32,
    xoff: u32,
    slot: u32,
    cap: u32,
    padz: u32,
}

/// The working buffers of a batch: a stretch a token in each.
pub struct Bufs {
    x: Buffer,
    h: Buffer,
    raw: Buffer,
    conv: Buffer,
    z: Buffer,
    ab: Buffer,
    o: Buffer,
    y: Buffer,
    qg: Buffer,
    kv: Buffer,
    qr: Buffer,
    mixed: Buffer,
    /// one head's scores, a stretch of n_ctx a token (attention as two products)
    sc: Buffer,
    rt: Buffer,
    sel: Buffer,
    sw: Buffer,
    act: Buffer,
    /// the experts' gate and up results before they are multiplied, and their down results before they are added up
    g: Buffer,
    u: Buffer,
    dout: Buffer,
    /// how many tokens picked each expert, and which (token * 16 + which of its picks)
    cnt: Buffer,
    list: Buffer,
    /// the experts' squares of 32 vectors, one after another (see `tiles_b`)
    table: Buffer,
    /// a position's cosines and sines, for every position kept
    turn: Buffer,
    /// when every row is a token of a conversation of its own: each row's conversation and position
    ri: Buffer,
    /// and what may follow each row's token
    logits: Buffer,
}

/// Conversations that can take a step together at most.
pub const TOGETHER: usize = 8;

fn size(w: u64, h: u64) -> MTLSize {
    MTLSize { width: w, height: h, depth: 1 }
}

impl Bufs {
    pub fn new(dev: &Device, o: &crate::ornith::Cfg, n_ctx: usize) -> Bufs {
        let shared = MTLResourceOptions::StorageModeShared;
        let room = |per: usize| dev.new_buffer((BATCH * per * 4) as u64 + 64, shared);
        // the turning of each pair of numbers by the position, as llama.cpp builds it
        let mut turn = vec![0.0f32; n_ctx * o.n_rot];
        let theta_scale = o.rope_base.powf(-2.0 / o.n_rot as f32);
        for pos in 0..n_ctx {
            let mut theta = pos as f32;
            for i in 0..o.n_rot / 2 {
                turn[pos * o.n_rot + 2 * i] = theta.cos();
                turn[pos * o.n_rot + 2 * i + 1] = theta.sin();
                theta *= theta_scale;
            }
        }
        Bufs {
            x: room(o.d),
            h: room(o.d),
            raw: room(o.conv_dim()),
            conv: room(o.conv_dim()),
            z: room(o.d_inner),
            ab: room(2 * o.v_heads),
            o: room(o.d_inner),
            y: room(o.d_inner),
            qg: room(o.n_head * 2 * o.hd),
            kv: room(2 * o.n_kv * o.hd),
            qr: room(o.n_head * o.hd),
            mixed: room(o.n_head * o.hd),
            sc: room(n_ctx),
            rt: room(RT),
            sel: room(16),
            sw: room(16),
            act: room((o.n_used + 1) * o.ff_exp),
            g: room((o.n_used + 1) * o.ff_exp),
            u: room((o.n_used + 1) * o.ff_exp),
            dout: room((o.n_used + 1) * o.d),
            cnt: dev.new_buffer(257 * 4 + 64, shared),
            list: dev.new_buffer((256 * BATCH * 4) as u64 + 64, shared),
            table: dev.new_buffer(((BATCH * o.n_used / 32 + 256) * 4) as u64 + 64, shared),
            turn: dev.new_buffer_with_data(turn.as_ptr() as *const _, (turn.len() * 4) as u64, shared),
            ri: dev.new_buffer((BATCH * 2 * 4) as u64 + 64, shared),
            logits: dev.new_buffer((TOGETHER * o.n_vocab * 4) as u64 + 64, shared),
        }
    }
}

/// A token's stretch of the router's numbers: one an expert, then the shared expert's gate (rounded up).
const RT: usize = 260;

impl Ornith {
    fn bp(&self, pos0: usize, nt: usize) -> Bp {
        let c = &self.c;
        Bp {
            nt: nt as u32,
            pos0: pos0 as u32,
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
            cd: c.conv_dim() as u32,
            eps: c.eps,
            scale: 1.0 / (c.hd as f32).sqrt(),
            sgs: 2,
            cap: BATCH as u32,
            hslot: self.hs as u32,
            sslot: self.ss as u32,
            kslot: self.ks as u32,
            ..Bp::default()
        }
    }

    fn bset(&self, enc: &ComputeCommandEncoderRef, kernel: &str, p: &Bp, bufs: &[(u64, &Buffer)]) {
        // for timing only: an order named in KGPU_OFF does nothing (its threads are still started)
        let off = std::env::var("KGPU_OFF").map_or(false, |v| v.split(',').any(|n| n == kernel || n == "all"));
        enc.set_compute_pipeline_state(&self.k[if off { "nop_b" } else { kernel }]);
        enc.set_bytes(0, std::mem::size_of::<Bp>() as u64, p as *const Bp as *const _);
        for (i, b) in bufs {
            enc.set_buffer(*i, Some(b), 0);
        }
    }

    /// One order that gives 32 threads to each of `n` things.
    fn brows(&self, enc: &ComputeCommandEncoderRef, n: usize) {
        enc.dispatch_thread_groups(size((n as u64).div_ceil(2), 1), size(64, 1));
    }

    /// y[token][yoff + row] (+)= w . x[token], for every token of the batch: `w` a tensor of weights with its
    /// kind, rows and row length, or (kind 2) a matrix among the floats. x and y: (buffer, floats a token).
    fn gemm(&self, enc: &ComputeCommandEncoderRef, b: &Bp, w: Option<&crate::ornith_gpu::Wt>, floats: (u32, usize, usize), x: (&Buffer, usize), y: (&Buffer, usize, usize), add: bool) {
        let (ty, rows, cols, wbase, buf) = match w {
            Some(w) => (w.ty, w.rows, w.cols, 0, &w.buf),
            None => (2, floats.1, floats.2, floats.0, &self.f),
        };
        let p = Bp { ty, rows: rows as u32, cols: cols as u32, wbase, xs: x.1 as u32, ys: y.1 as u32, yoff: y.2 as u32, flags: if add { 2 } else { 0 }, ..*b };
        if b.flags & 8 != 0 {
            // a few conversations' tokens: a row to 32 threads, its weights read once for all of them
            assert!(p.nt as usize <= TOGETHER && cols % 256 == 0 && wbase % 4 == 0 && x.1 % 4 == 0);
            let env = |name: &str, or: u64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
            let rps = if rows > 100_000 { env("KGPU_MVR_OUT", self.out_rps) } else { env("KGPU_MVR_RPS", 1).min((rows as u64 / 64).max(1)) };
            let p = Bp { pady: rps as u32, sgs: 2, ..p };
            let kernel = ["mvr1", "mvr2", "mvr3", "mvr4", "mvr6", "mvr6", "mvr8", "mvr8"][p.nt as usize - 1];
            self.bset(enc, kernel, &p, &[(1, buf), (2, buf), (3, &self.f), (4, x.0), (5, y.0)]);
            enc.dispatch_thread_groups(size((rows as u64).div_ceil(2 * rps), 1), size(64, 1));
            return;
        }
        self.gemm_go(enc, &p, buf, &self.f, x.0, y.0, 1);
    }

    /// The same for the experts: `listed`, each expert's matrix (rows `rows` each) times the vectors of the
    /// tokens that picked it; else the one matrix of the expert every token goes through, read and written at
    /// that expert's place in a token's stretch. x and y: (buffer, floats a token, floats one of its experts).
    fn gemm_x(&self, enc: &ComputeCommandEncoderRef, b: &Bp, w: &crate::ornith_gpu::Wt, rows: usize, listed: bool, x: (&Buffer, usize, usize), y: (&Buffer, usize, usize)) {
        let p = Bp { ty: w.ty, rows: rows as u32, cols: w.cols as u32, xs: x.1 as u32, xss: x.2 as u32, ys: y.1 as u32, yss: y.2 as u32, slot: self.c.n_used as u32, flags: if listed { 4 } else { 0 }, ..*b };
        self.gemm_go(enc, &p, &w.buf, &self.f, x.0, y.0, if listed { self.c.n_exp } else { 1 });
    }

    fn gemm_go(&self, enc: &ComputeCommandEncoderRef, p: &Bp, w: &Buffer, wf: &Buffer, x: &Buffer, y: &Buffer, experts: usize) {
        // rows to a group of threads: 64 with Metal 4's products (a last group may have fewer), else 32
        let tall = if self.tensor { 64 } else { 32 };
        assert!((self.tensor || p.rows % 32 == 0) && p.cols % 32 == 0, "a matrix the batch product cannot cut into its squares");
        let kernel = if self.tensor && self.half { "gemm_h" } else { "gemm" };
        self.bset(enc, kernel, p, &[(1, w), (2, w), (3, wf), (4, x), (5, y), (6, &self.batch.cnt), (7, &self.batch.list), (8, &self.batch.table)]);
        // along the vectors: the batch's tokens in 32s, or (with lists) as many squares as the table can hold
        let across = if experts > 1 { (p.nt as u64 * self.c.n_used as u64) / 32 + experts as u64 } else { (p.nt as u64).div_ceil(32) };
        enc.dispatch_thread_groups(MTLSize { width: across, height: (p.rows as u64).div_ceil(tall), depth: 1 }, size(128, 1));
    }

    fn norm_b(&self, enc: &ComputeCommandEncoderRef, b: &Bp, weights: u32) {
        let (d, w) = (self.c.d as u32, &self.batch);
        if b.flags & 8 != 0 && weights % 4 == 0 && std::env::var("KGPU_NORM_R").map_or(false, |v| v == "1") {
            self.bset(enc, "norm_r", &Bp { f0: weights, xs: d, ys: d, ..*b }, &[(1, &w.x), (2, &self.f), (3, &w.h)]);
            self.brows(enc, b.nt as usize);
            return;
        }
        self.bset(enc, "norm_b", &Bp { f0: weights, xs: d, ys: d, ..*b }, &[(1, &w.x), (2, &self.f), (3, &w.h)]);
        enc.dispatch_thread_groups(size(b.nt as u64, 1), size(1024, 1));
    }

    /// The orders that take `nt` tokens (those at places `tok0..` of the token buffer, at positions `pos0..`)
    /// through every layer. Nothing is said about what follows them: the caller reads the batch's last token
    /// again by itself if it wants that — no: the last token is left out by the caller and read by `token`.
    /// Sent and waited for here. With `prof`, every order by itself, and how long each took (name, seconds).
    pub fn batch(&self, slot: usize, pos0: usize, tok0: usize, nt: usize, prof: bool) -> Vec<(&'static str, f64)> {
        objc::rc::autoreleasepool(|| self.batch_in(slot, pos0, tok0, nt, prof, None))
    }

    /// Several conversations take a token each, together: `rows` are (conversation, position), and each
    /// conversation's token is at that position among its tokens. Every matrix is read once for all of them.
    /// What may follow each is then in `logits_of(row)`. Sent and waited for here.
    pub fn step(&self, rows: &[(usize, usize)]) {
        self.step_timed(rows, false);
    }

    /// `step`, and with `prof` what each kind of order took by itself.
    pub fn step_timed(&self, rows: &[(usize, usize)], prof: bool) -> Vec<(&'static str, f64)> {
        assert!(!rows.is_empty() && rows.len() <= TOGETHER && rows.iter().all(|(s, p)| *s < self.slots && *p < self.n_ctx));
        // SAFETY: the buffer has room for BATCH rows, and the graphics processor is not at work
        let ri = unsafe { std::slice::from_raw_parts_mut(self.batch.ri.contents() as *mut u32, rows.len() * 2) };
        for (i, (slot, pos)) in rows.iter().enumerate() {
            (ri[2 * i], ri[2 * i + 1]) = (*slot as u32, *pos as u32);
        }
        objc::rc::autoreleasepool(|| self.batch_in(0, 0, 0, rows.len(), prof, Some(rows)))
    }

    /// What may follow the token of row `row` of the last `step`.
    pub fn logits_of(&self, row: usize) -> &[f32] {
        assert!(row < TOGETHER);
        // SAFETY: the buffer holds TOGETHER rows of the vocabulary, and the graphics processor is not at work
        unsafe { std::slice::from_raw_parts((self.batch.logits.contents() as *const f32).add(row * self.c.n_vocab), self.c.n_vocab) }
    }

    fn batch_in(&self, slot: usize, pos0: usize, tok0: usize, nt: usize, prof: bool, rows: Option<&[(usize, usize)]>) -> Vec<(&'static str, f64)> {
        assert!(nt >= 1 && nt <= BATCH && pos0 + nt <= self.n_ctx);
        let own = rows.is_some();
        let mut seg = Seg::new(&self.queue, prof);
        let mut enc = seg.enc;
        let (c, w) = (&self.c, &self.batch);
        let b = Bp { flags: if own { 8 } else { 0 }, ..self.bp(pos0, nt) };
        let (d, cd, di) = (c.d, c.conv_dim(), c.d_inner);
        // a few tokens: each one's experts by themselves; many: the experts' matrices once for all who picked them
        let grouped = !own && std::env::var("KGPU_GROUPED").ok().and_then(|v| v.parse::<usize>().ok()).map_or(nt >= 64, |v| nt >= v);
        let ntu = nt as u64;
        self.bset(enc, "embed_b", &Bp { tok0: (slot * self.n_ctx + tok0) as u32, xs: d as u32, ..b }, &[(1, &self.embd.buf), (2, &self.tok), (3, &w.x), (4, &w.ri)]);
        enc.dispatch_threads(size(d as u64, ntu), size(64, 1));
        enc = seg.mark("embed_b");
        for l in &self.layers {
            self.norm_b(enc, &b, l.norm1);
            enc = seg.mark("norm_b");
            if let (Some(qkv), Some(z), Some(alpha), Some(beta)) = (&l.qkv, &l.z, &l.alpha, &l.beta) {
                let none = (0, 0, 0);
                self.gemm(enc, &b, Some(qkv), none, (&w.h, d), (&w.raw, cd, 0), false);
                enc = seg.mark("products");
                self.gemm(enc, &b, Some(z), none, (&w.h, d), (&w.z, di, 0), false);
                enc = seg.mark("products");
                self.gemm(enc, &b, Some(alpha), none, (&w.h, d), (&w.ab, 2 * c.v_heads, 0), false);
                enc = seg.mark("products");
                self.gemm(enc, &b, Some(beta), none, (&w.h, d), (&w.ab, 2 * c.v_heads, c.v_heads), false);
                enc = seg.mark("products");
                let kept = Bp { lbase: (slot * self.hs + l.nth * 3 * cd) as u32, f0: l.conv, ..b };
                self.bset(enc, "conv_b", &kept, &[(1, &w.raw), (2, &self.hist), (3, &self.f), (4, &w.conv), (5, &w.ri)]);
                enc.dispatch_threads(size(cd as u64, ntu), size(64, 1));
                enc = seg.mark("conv_b");
                self.bset(enc, "keep_b", &kept, &[(1, &w.raw), (2, &self.hist), (3, &w.ri)]);
                enc.dispatch_threads(size(cd as u64, if own { ntu } else { ntu.min(3) }), size(64, 1));
                enc = seg.mark("keep_b");
                let p = Bp { lbase: (slot * self.ss + l.nth * c.v_heads * c.v_dim * c.k_dim) as u32, f0: l.a, f1: l.dt, xs: 2 * c.v_heads as u32, ys: di as u32, ..b };
                if own {
                    self.bset(enc, "delta_r", &p, &[(1, &w.conv), (2, &w.conv), (3, &w.ab), (4, &self.f), (5, &self.state), (6, &w.o), (7, &w.ri)]);
                    self.brows(enc, nt * c.v_heads * c.v_dim);
                } else {
                    self.bset(enc, "delta_b", &p, &[(1, &w.conv), (2, &w.conv), (3, &w.ab), (4, &self.f), (5, &self.state), (6, &w.o)]);
                    self.brows(enc, c.v_heads * c.v_dim);
                }
                enc = seg.mark("delta_b");
                self.bset(enc, "normgate_b", &Bp { f0: l.snorm, xs: di as u32, ..b }, &[(1, &w.o), (2, &w.z), (3, &self.f), (4, &w.y)]);
                enc.dispatch_thread_groups(size(c.v_heads as u64, ntu), size(c.v_dim as u64, 1));
                enc = seg.mark("normgate_b");
                self.gemm(enc, &b, Some(&l.out), none, (&w.y, di), (&w.x, d, 0), true);
                enc = seg.mark("products");
            } else {
                let (q, k, v) = (l.q.as_ref().unwrap(), l.k.as_ref().unwrap(), l.v.as_ref().unwrap());
                let (none, qgs, kvs, hs) = ((0, 0, 0), c.n_head * 2 * c.hd, 2 * c.n_kv * c.hd, c.n_head * c.hd);
                self.gemm(enc, &b, Some(q), none, (&w.h, d), (&w.qg, qgs, 0), false);
                enc = seg.mark("products");
                self.gemm(enc, &b, Some(k), none, (&w.h, d), (&w.kv, kvs, 0), false);
                enc = seg.mark("products");
                self.gemm(enc, &b, Some(v), none, (&w.h, d), (&w.kv, kvs, c.n_kv * c.hd), false);
                enc = seg.mark("products");
                let at = Bp { lbase: (slot * self.ks + l.nth * c.n_kv * self.n_ctx * c.hd) as u32, f0: l.qn, f1: l.kn, ..b };
                self.bset(enc, "aprep_b", &at, &[(1, &w.qg), (2, &w.kv), (3, &self.f), (4, &w.qr), (5, &self.keys), (6, &self.vals), (7, &w.turn), (8, &w.ri)]);
                enc.dispatch_thread_groups(size((c.n_head + c.n_kv) as u64, ntu), size(c.hd as u64, 1));
                enc = seg.mark("aprep_b");
                if grouped && std::env::var("KGPU_ATT").map_or(true, |v| v != "0") {
                    // Many tokens: a head's scores for all of them are one product (keys x questions), their
                    // mixing another (shares x values), with the shares made between the two. Keys past a token's
                    // own position are worked out and then given no share.
                    let seen = (pos0 + nt).next_multiple_of(32);
                    for h in 0..c.n_head {
                        let kv = at.lbase + ((h / (c.n_head / c.n_kv)) * self.n_ctx * c.hd) as u32;
                        let p = Bp { ty: 2, rows: seen as u32, cols: c.hd as u32, wbase: kv, xs: hs as u32, xoff: (h * c.hd) as u32, ys: self.n_ctx as u32, ..b };
                        self.gemm_go(enc, &p, &self.keys, &self.keys, &w.qr, &w.sc, 1);
                        enc = seg.mark("attention's products");
                        self.bset(enc, "attsm_b", &Bp { xs: self.n_ctx as u32, cols: seen as u32, ..b }, &[(1, &w.sc)]);
                        enc.dispatch_thread_groups(size(ntu, 1), size(1024, 1));
                        enc = seg.mark("attsm_b");
                        let p = Bp { ty: 3, rows: c.hd as u32, cols: seen as u32, wbase: kv, padz: c.hd as u32, xs: self.n_ctx as u32, ys: hs as u32, yoff: (h * c.hd) as u32, ..b };
                        self.gemm_go(enc, &p, &self.vals, &self.vals, &w.sc, &w.mixed, 1);
                        enc = seg.mark("attention's products");
                    }
                    self.bset(enc, "attgate_b", &b, &[(1, &w.mixed), (2, &w.qg)]);
                    enc.dispatch_threads(size(hs as u64, ntu), size(64, 1));
                    enc = seg.mark("attgate_b");
                } else {
                    self.bset(enc, "attend_b", &at, &[(1, &w.qr), (2, &self.keys), (3, &self.vals), (4, &w.mixed), (5, &w.qg), (6, &w.ri)]);
                    enc.dispatch_thread_groups(size(c.n_head as u64, ntu), size(1024, 1));
                    enc = seg.mark("attend_b");
                }
                self.gemm(enc, &b, Some(&l.out), none, (&w.mixed, hs), (&w.x, d, 0), true);
                enc = seg.mark("products");
            }
            // the feed-forward
            self.norm_b(enc, &b, l.norm2);
            enc = seg.mark("norm_b");
            self.gemm(enc, &b, None, (l.router, c.n_exp, d), (&w.h, d), (&w.rt, RT, 0), false);
            enc = seg.mark("products");
            self.bset(enc, "shgate_b", &Bp { f1: l.shgate, ys: RT as u32, ..b }, &[(1, &self.f), (2, &w.h), (3, &w.rt)]);
            self.brows(enc, nt);
            enc = seg.mark("shgate_b");
            self.bset(enc, "route2_b", &Bp { xs: RT as u32, ..b }, &[(1, &w.rt), (2, &w.sel), (3, &w.sw)]);
            enc.dispatch_thread_groups(size(ntu, 1), size(1024, 1));
            enc = seg.mark("route2_b");
            if grouped {
                // who picked which expert; then every expert's matrices once, for all who picked it
                let (ff, per) = (c.ff_exp, (c.n_used + 1) * c.ff_exp);
                enc.set_compute_pipeline_state(&self.k["clear_b"]);
                enc.set_buffer(1, Some(&w.cnt), 0);
                enc.dispatch_threads(size(256, 1), size(64, 1));
                enc = seg.mark("clear_b");
                self.bset(enc, "group_b", &b, &[(1, &w.sel), (2, &w.cnt), (3, &w.list)]);
                enc.dispatch_threads(size(c.n_used as u64, ntu), size(c.n_used as u64, 1));
                enc = seg.mark("group_b");
                enc.set_compute_pipeline_state(&self.k["tiles_b"]);
                enc.set_buffer(1, Some(&w.cnt), 0);
                enc.set_buffer(2, Some(&w.table), 0);
                enc.dispatch_thread_groups(size(1, 1), size(256, 1));
                enc = seg.mark("tiles_b");
                self.gemm_x(enc, &b, &l.ge, ff, true, (&w.h, d, 0), (&w.g, per, ff));
                enc = seg.mark("experts' products");
                self.gemm_x(enc, &b, &l.ue, ff, true, (&w.h, d, 0), (&w.u, per, ff));
                enc = seg.mark("experts' products");
                self.gemm_x(enc, &b, &l.gs, ff, false, (&w.h, d, 0), (&w.g, per, ff));
                enc = seg.mark("experts' products");
                self.gemm_x(enc, &b, &l.us, ff, false, (&w.h, d, 0), (&w.u, per, ff));
                enc = seg.mark("experts' products");
                self.bset(enc, "silu_mul_b", &b, &[(1, &w.g), (2, &w.u), (3, &w.act)]);
                enc.dispatch_threads(size((nt * per) as u64, 1), size(64, 1));
                enc = seg.mark("silu_mul_b");
                self.gemm_x(enc, &b, &l.de, d, true, (&w.act, per, ff), (&w.dout, (c.n_used + 1) * d, d));
                enc = seg.mark("experts' products");
                self.gemm_x(enc, &b, &l.ds, d, false, (&w.act, per, ff), (&w.dout, (c.n_used + 1) * d, d));
                enc = seg.mark("experts' products");
                self.bset(enc, "slotsum_b", &Bp { ys: RT as u32, ..b }, &[(1, &w.dout), (2, &w.sw), (3, &w.rt), (4, &w.x)]);
                enc.dispatch_threads(size(d as u64, ntu), size(64, 1));
                enc = seg.mark("slotsum_b");
            } else {
                // each token's experts by themselves, a row to 32 threads
                self.bset(enc, "gateup_b", &b, &[(1, &l.ge.buf), (2, &l.ge.buf), (3, &l.ue.buf), (4, &l.ue.buf), (5, &l.gs.buf), (6, &l.gs.buf), (7, &l.us.buf), (8, &l.us.buf), (9, &w.h), (10, &w.sel), (11, &w.act)]);
                self.brows(enc, nt * (c.n_used + 1) * c.ff_exp);
                enc = seg.mark("gateup_b");
                let p = Bp { ty: l.de.ty, ty2: l.ds.ty, xs: d as u32, ys: RT as u32, ..b };
                self.bset(enc, "down_b", &p, &[(1, &l.de.buf), (2, &l.de.buf), (3, &l.ds.buf), (4, &l.ds.buf), (5, &w.act), (6, &w.sel), (7, &w.sw), (8, &w.rt), (9, &w.x)]);
                self.brows(enc, nt * d);
                enc = seg.mark("down_b");
            }
        }
        if own {
            // what may follow each conversation's token
            self.norm_b(enc, &b, self.out_norm);
            enc = seg.mark("norm_b");
            self.gemm(enc, &b, Some(&self.output), (0, 0, 0), (&w.h, d), (&w.logits, c.n_vocab, 0), false);
            enc = seg.mark("products");
        }
        let _ = enc;
        seg.finish()
    }
}

/// The orders of a batch being written: all in one go, or (to time them) each sent and waited for by itself.
struct Seg<'a> {
    queue: &'a CommandQueue,
    cb: &'a CommandBufferRef,
    enc: &'a ComputeCommandEncoderRef,
    times: Option<Vec<(&'static str, f64)>>,
    t: std::time::Instant,
}

impl<'a> Seg<'a> {
    fn new(queue: &'a CommandQueue, prof: bool) -> Seg<'a> {
        let cb = queue.new_command_buffer();
        Seg { queue, cb, enc: cb.new_compute_command_encoder(), times: prof.then(Vec::new), t: std::time::Instant::now() }
    }

    fn send(&self) {
        self.enc.end_encoding();
        self.cb.commit();
        self.cb.wait_until_completed();
        assert!(self.cb.status() == MTLCommandBufferStatus::Completed, "the graphics processor did not finish its orders");
    }

    /// An order has been written; where the next one is to be written.
    fn mark(&mut self, name: &'static str) -> &'a ComputeCommandEncoderRef {
        if self.times.is_some() {
            self.send();
            let s = self.t.elapsed().as_secs_f64();
            self.times.as_mut().unwrap().push((name, s));
            self.cb = self.queue.new_command_buffer();
            self.enc = self.cb.new_compute_command_encoder();
            self.t = std::time::Instant::now();
        }
        self.enc
    }

    fn finish(self) -> Vec<(&'static str, f64)> {
        self.send();
        self.times.unwrap_or_default()
    }
}
