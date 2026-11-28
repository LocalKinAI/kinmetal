//! Ornith reading many tokens in one go (a question, before the reply): every matrix is read once for the
//! whole batch instead of once a token. The same arithmetic as ornith_gpu.rs, token for token; what differs
//! is the shape of the orders. After a batch the engine is where it would be had it read the tokens one by one.
use crate::ornith_gpu::Ornith;
use metal::*;

/// Tokens to a batch at most (the working buffers are made for this many).
pub const BATCH: usize = 2048;

/// A head's scores of a batch have room for BATCH tokens of a conversation this long; of a longer one, for
/// fewer tokens (see `Ornith::batch_most`).
pub const SCORES: usize = 16384;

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

// The same with 64 of the vectors to a group of 128 threads: the weights are made numbers once for twice as many
// vectors (making them is more than half of a square's work), and an expert picked by 33 to 64 tokens is read
// once, not twice. Four products of 64 x 16 a step; the results leave through `sc` 32 vectors at a time.
template <typename T>
static inline void gemm_w(constant Bp &p, const device uchar *W, const device uint *W4, const device float *WF,
                          const device float4 *x, device float *y, const device uint *cnt, const device uint *list,
                          const device uint *table, uint3 tg, ushort t,
                          threadgroup T *sa, threadgroup T *sb, threadgroup float *sc) {
    constexpr int NR0 = 64, NR1H = 16, NK = 32, NV = 64;
    bool listed = (p.flags & 4) != 0;
    if (listed && tg.x >= cnt[256]) return;
    uint e = listed ? table[tg.x] / 64 : 0;
    uint col0 = (listed ? table[tg.x] % 64 : tg.x) * NV, row0 = tg.y * NR0;
    uint ncols = listed ? cnt[e] : p.nt;
    if (col0 >= ncols) return;
    uint rmine = t / 2, rpart = (t % 2) * 16;   // this thread's row of the 64, and its 16 of the 32 weights
    uint vmine = t / 2, vpart = (t % 2) * 16;   // its vector of the 64, and its 16 of the 32 numbers
    bool rlive = row0 + rmine < p.rows, vlive = col0 + vmine < ncols;
    uint ent = !vlive ? 0 : listed ? list[e * p.cap + col0 + vmine] : (col0 + vmine) * 16 + p.slot;
    uint xv = ((ent / 16) * p.xs + (ent % 16) * p.xss + p.xoff) / 4;
    uint row = e * p.rows + row0 + rmine;
    uint blocks = min((ncols - col0 + 15) / 16, 4u);   // sixteens of vectors with any in them

    auto tA = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB0 = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NK, NR1H));
    auto tB1 = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(sb + NR1H * NK, dextents<int32_t, 2>(NK, NR1H));
    auto tB2 = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(sb + 2 * NR1H * NK, dextents<int32_t, 2>(NK, NR1H));
    auto tB3 = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(sb + 3 * NR1H * NK, dextents<int32_t, 2>(NK, NR1H));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1H, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
    auto cT2 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB2), float>();
    auto cT3 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB3), float>();

    for (uint k0 = 0; k0 < p.cols; k0 += NK) {
        float4 w0 = float4(0.0f), w1 = w0, w2 = w0, w3 = w0;
        if (rlive) {
            weights8(p.ty, W, W4, WF, p.wbase, row, p.cols, k0 + rpart, p.padz, w0, w1);
            weights8(p.ty, W, W4, WF, p.wbase, row, p.cols, k0 + rpart + 8, p.padz, w2, w3);
        }
        float4 b0 = float4(0.0f), b1 = b0, b2 = b0, b3 = b0;
        if (vlive) {
            uint at = xv + (k0 + vpart) / 4;
            b0 = x[at]; b1 = x[at + 1]; b2 = x[at + 2]; b3 = x[at + 3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup T *a = sa + rmine * NK + rpart;
        a[0] = T(w0.x); a[1] = T(w0.y); a[2] = T(w0.z); a[3] = T(w0.w);
        a[4] = T(w1.x); a[5] = T(w1.y); a[6] = T(w1.z); a[7] = T(w1.w);
        a[8] = T(w2.x); a[9] = T(w2.y); a[10] = T(w2.z); a[11] = T(w2.w);
        a[12] = T(w3.x); a[13] = T(w3.y); a[14] = T(w3.z); a[15] = T(w3.w);
        threadgroup T *b = sb + vmine * NK + vpart;
        b[0] = T(b0.x); b[1] = T(b0.y); b[2] = T(b0.z); b[3] = T(b0.w);
        b[4] = T(b1.x); b[5] = T(b1.y); b[6] = T(b1.z); b[7] = T(b1.w);
        b[8] = T(b2.x); b[9] = T(b2.y); b[10] = T(b2.z); b[11] = T(b2.w);
        b[12] = T(b3.x); b[13] = T(b3.y); b[14] = T(b3.z); b[15] = T(b3.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);
        mm.run(sB0, sA, cT0);
        if (blocks > 1) {
            auto sB1 = tB1.slice(0, 0);
            mm.run(sB1, sA, cT1);
        }
        if (blocks > 2) {
            auto sB2 = tB2.slice(0, 0);
            mm.run(sB2, sA, cT2);
        }
        if (blocks > 3) {
            auto sB3 = tB3.slice(0, 0);
            mm.run(sB3, sA, cT3);
        }
    }
    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1H));
    auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + NR1H * NR0, dextents<int32_t, 2>(NR0, NR1H));
    // the first 32 vectors' results, then the other 32's: the thread's row for 16 of them each time
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cT0.store(tC0);
    if (blocks > 1) cT1.store(tC1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rlive) {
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
    if (blocks > 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cT2.store(tC0);
        if (blocks > 3) cT3.store(tC1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rlive) {
            for (uint i = 0; i < 16; i++) {
                uint col = col0 + 32 + rpart + i;
                if (col < ncols) {
                    uint en = listed ? list[e * p.cap + col] : col * 16 + p.slot;
                    uint o = (en / 16) * p.ys + (en % 16) * p.yss + p.yoff + row0 + rmine;
                    float v = sc[(rpart + i) * NR0 + rmine];
                    if (p.flags & 2) v += y[o];
                    y[o] = v;
                }
            }
        }
    }
}

kernel void gemmw(constant Bp &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(2)]],
                  const device float *WF [[buffer(3)]], const device float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                  const device uint *cnt [[buffer(6)]], const device uint *list [[buffer(7)]], const device uint *table [[buffer(8)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    threadgroup float sa[2048];
    threadgroup float sb[2048];
    threadgroup float sc[2048];
    gemm_w<float>(p, W, W4, WF, x, y, cnt, list, table, tg, t, sa, sb, sc);
}

kernel void gemmw_h(constant Bp &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(2)]],
                    const device float *WF [[buffer(3)]], const device float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                    const device uint *cnt [[buffer(6)]], const device uint *list [[buffer(7)]], const device uint *table [[buffer(8)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    threadgroup half sa[2048];
    threadgroup half sb[2048];
    threadgroup float sc[2048];
    gemm_w<half>(p, W, W4, WF, x, y, cnt, list, table, tg, t, sa, sb, sc);
}

// A matrix times the batch's tokens when the vectors lie one after another at even steps (every product but the
// experts' lists), laid out as llama.cpp's own Metal 4 product: a group of 128 threads has 64 rows and 128 of the
// vectors. Only the weights go through the group's memory (made numbers once for 128 vectors, not for 32); the
// vectors are read where they lie and the results written where they belong, by the product itself. NRB: the
// vectors to a group, fewer when the product is small (a few big groups leave the graphics processor idle).
// T: what the weights are multiplied as; XT: what the vectors are kept as where they lie. An M5's 16-bit units
// are used only when both are half, so there the vectors have a 16-bit copy (`half_b`). (The product's own
// "may round as it likes" also brings those units in for 32-bit vectors, as llama.cpp has it; it was 7 times
// further from the reference: 1.2e-1 of the largest number after 110 tokens against 1.6e-2. Not used.)
template <typename T, int NRB, typename XT>
static inline void gemm_d(constant Bp &p, const device uchar *W, const device uint *W4, const device float *WF,
                          device XT *x, device float *y, uint3 tg, ushort t, threadgroup T *sa) {
    constexpr int NRA = 64, NK = 32;
    uint col0 = tg.x * NRB, row0 = tg.y * NRA;
    if (col0 >= p.nt || row0 >= p.rows) return;
    uint rmine = t / 2, rpart = (t % 2) * 16;   // this thread's row of the 64, and its 16 of the 32 weights
    bool rlive = row0 + rmine < p.rows;
    uint row = row0 + rmine;
    int tileM = min(NRA, int(p.rows - row0)), tileN = min(NRB, int(p.nt - col0));
    device XT *xb = x + col0 * p.xs + p.slot * p.xss + p.xoff;
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA));
    auto tB0 = tensor(xb, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, int(p.xs)}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    for (uint k0 = 0; k0 < p.cols; k0 += NK) {
        float4 w0 = float4(0.0f), w1 = w0, w2 = w0, w3 = w0;
        if (rlive) {
            weights8(p.ty, W, W4, WF, p.wbase, row, p.cols, k0 + rpart, p.padz, w0, w1);
            weights8(p.ty, W, W4, WF, p.wbase, row, p.cols, k0 + rpart + 8, p.padz, w2, w3);
        }
        threadgroup T *a = sa + rmine * NK + rpart;
        a[0] = T(w0.x); a[1] = T(w0.y); a[2] = T(w0.z); a[3] = T(w0.w);
        a[4] = T(w1.x); a[5] = T(w1.y); a[6] = T(w1.z); a[7] = T(w1.w);
        a[8] = T(w2.x); a[9] = T(w2.y); a[10] = T(w2.z); a[11] = T(w2.w);
        a[12] = T(w3.x); a[13] = T(w3.y); a[14] = T(w3.z); a[15] = T(w3.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBv = tensor(xb + k0, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, int(p.xs)}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *yb = y + col0 * p.ys + p.slot * p.yss + p.yoff + row0;
    auto tD = tensor(yb, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, int(p.ys)}));
    cT.store(tD);
}

#define GEMM_D(NAME, T, NRB) \
kernel void NAME(constant Bp &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(2)]], \
                 const device float *WF [[buffer(3)]], device T *x [[buffer(4)]], device float *y [[buffer(5)]], \
                 uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) { \
    threadgroup T sa[2048]; \
    gemm_d<T, NRB, T>(p, W, W4, WF, x, y, tg, t, sa); \
}
GEMM_D(gemm_d32_32, float, 32)
GEMM_D(gemm_d32_64, float, 64)
GEMM_D(gemm_d32_128, float, 128)
GEMM_D(gemm_d16_32, half, 32)
GEMM_D(gemm_d16_64, half, 64)
GEMM_D(gemm_d16_128, half, 128)

// The same for the experts: a group's place along the vectors is a place in the table `runs_b` made for runs of
// this width (which expert, and where among the tokens that picked it the run begins; `pady` says which table). The picks stand in the order of the experts, one
// expert's after another's (`fill_b`), their vectors gathered in that order (`gather_b`) and their results left
// in it: so an expert's vectors lie one after another and the product reads and writes them in place.
template <typename T, int NRB, typename XT>
static inline void gemm_l(constant Bp &p, const device uchar *W, const device uint *W4, const device float *WF,
                          device XT *x, device float *y, const device uint *cnt, const device uint *runs,
                          const device uint *base, uint3 tg, ushort t, threadgroup T *sa) {
    constexpr int NRA = 64, NK = 32;
    if (tg.x >= runs[p.pady]) return;
    uint run = runs[8 + p.pady * 2048 + tg.x];
    uint e = run / 4096, col0 = run % 4096, row0 = tg.y * NRA;
    uint ncols = cnt[e];
    if (col0 >= ncols || row0 >= p.rows) return;
    uint rmine = t / 2, rpart = (t % 2) * 16;
    bool rlive = row0 + rmine < p.rows;
    uint row = e * p.rows + row0 + rmine;
    int tileM = min(NRA, int(p.rows - row0)), tileN = min(NRB, int(ncols - col0));
    uint q0 = base[e] + col0;
    device XT *xb = x + q0 * p.xs;
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA));
    auto tB0 = tensor(xb, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, int(p.xs)}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    for (uint k0 = 0; k0 < p.cols; k0 += NK) {
        float4 w0 = float4(0.0f), w1 = w0, w2 = w0, w3 = w0;
        if (rlive) {
            weights8(p.ty, W, W4, WF, p.wbase, row, p.cols, k0 + rpart, p.padz, w0, w1);
            weights8(p.ty, W, W4, WF, p.wbase, row, p.cols, k0 + rpart + 8, p.padz, w2, w3);
        }
        threadgroup T *a = sa + rmine * NK + rpart;
        a[0] = T(w0.x); a[1] = T(w0.y); a[2] = T(w0.z); a[3] = T(w0.w);
        a[4] = T(w1.x); a[5] = T(w1.y); a[6] = T(w1.z); a[7] = T(w1.w);
        a[8] = T(w2.x); a[9] = T(w2.y); a[10] = T(w2.z); a[11] = T(w2.w);
        a[12] = T(w3.x); a[13] = T(w3.y); a[14] = T(w3.z); a[15] = T(w3.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBv = tensor(xb + k0, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, int(p.xs)}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *yb = y + q0 * p.ys + row0;
    auto tD = tensor(yb, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, int(p.ys)}));
    cT.store(tD);
}

#define GEMM_L(NAME, T, NRB) \
kernel void NAME(constant Bp &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(2)]], \
                 const device float *WF [[buffer(3)]], device T *x [[buffer(4)]], device float *y [[buffer(5)]], \
                 const device uint *cnt [[buffer(6)]], const device uint *runs [[buffer(7)]], const device uint *base [[buffer(8)]], \
                 uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) { \
    threadgroup T sa[2048]; \
    gemm_l<T, NRB, T>(p, W, W4, WF, x, y, cnt, runs, base, tg, t, sa); \
}
GEMM_L(gemm_l32_8, float, 8)
GEMM_L(gemm_l32_16, float, 16)
GEMM_L(gemm_l32_32, float, 32)
GEMM_L(gemm_l32_64, float, 64)
GEMM_L(gemm_l32_128, float, 128)
GEMM_L(gemm_l16_8, half, 8)
GEMM_L(gemm_l16_16, half, 16)
GEMM_L(gemm_l16_32, half, 32)
GEMM_L(gemm_l16_64, half, 64)
GEMM_L(gemm_l16_128, half, 128)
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

// Attention for a token (or a few) with more than 2,048 tokens before it, where `attend_b` stops (its scores stand
// in a group's own memory, and one group looks at every key): four orders that every core has a part of.
// `attl_score`: a thread a key, for the eight heads that share it (the key read once): the scores, as
// `attend_b` works them out, left at `sc` (a stretch of `ys` a head of a token).
kernel void attl_score(constant Bp &p [[buffer(0)]], const device float4 *qr [[buffer(1)]], const device float4 *keys [[buffer(2)]],
                       device float *sc [[buffer(3)]], const device uint *ri [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    uint t = g.x, r = g.y / p.n_kv, kvh = g.y % p.n_kv, hd = p.hd;
    if (r >= p.nt) return;
    bool own = (p.flags & 8) != 0;
    uint n = (own ? ri[2 * r + 1] : p.pos0 + r) + 1;
    if (t >= n) return;
    uint kb = p.lbase + (own ? ri[2 * r] * p.kslot : 0) + kvh * p.n_ctx * hd;
    uint k4 = (kb + t * hd) / 4, q4 = (r * p.n_head * hd + kvh * p.group * hd) / 4;
    float4 a[8];
    for (uint e = 0; e < 8; e++) a[e] = float4(0.0f);
    for (uint j = 0; j < hd / 4; j++) {
        float4 k = keys[k4 + j];
        for (uint e = 0; e < 8; e++) a[e] += qr[q4 + e * (hd / 4) + j] * k;
    }
    for (uint e = 0; e < 8; e++) sc[(r * p.n_head + kvh * p.group + e) * p.ys + t] = (a[e].x + a[e].y + a[e].z + a[e].w) * p.scale;
}

// `attl_soft`: a head's scores of a token made shares short of their sum (a group of 1,024 threads a head of a
// token); one over the sum is left in `inv`.
kernel void attl_soft(constant Bp &p [[buffer(0)]], device float *sc [[buffer(1)]], device float *inv [[buffer(2)]],
                      const device uint *ri [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                      uint i [[thread_index_in_threadgroup]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    uint r = tg.x / p.n_head;
    bool own = (p.flags & 8) != 0;
    uint n = (own ? ri[2 * r + 1] : p.pos0 + r) + 1;
    device float *s = sc + tg.x * p.ys;
    float m = -INFINITY;
    for (uint t = i; t < n; t += 1024) m = max(m, s[t]);
    m = simd_max(m);
    if (ti == 0) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = part[0];
    for (uint k = 1; k < 32; k++) m = max(m, part[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint t = i; t < n; t += 1024) { float e = exp(s[t] - m); s[t] = e; sum += e; }
    sum = simd_sum(sum);
    if (ti == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == 0) {
        sum = 0.0f;
        for (uint k = 0; k < 32; k++) sum += part[k];
        inv[tg.x] = 1.0f / sum;
    }
}

// `attl_mix`: the values by their shares, 256 tokens to a pair of groups (each 32 of a value's 64 fours; a
// thread with every 32nd token of the 256, for the eight heads that share the value): a sum for each 256.
kernel void attl_mix(constant Bp &p [[buffer(0)]], const device float *sc [[buffer(1)]], const device float4 *vals [[buffer(2)]],
                     device float4 *ap [[buffer(3)]], const device uint *ri [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint chunk = tg.x / 2, j4 = (tg.x % 2) * 32 + sg, r = tg.y / p.n_kv, kvh = tg.y % p.n_kv, hd = p.hd;
    bool own = (p.flags & 8) != 0;
    uint n = (own ? ri[2 * r + 1] : p.pos0 + r) + 1;
    if (chunk * 256 >= n) return;
    uint kb = p.lbase + (own ? ri[2 * r] * p.kslot : 0) + kvh * p.n_ctx * hd;
    uint h0 = r * p.n_head + kvh * p.group;
    float4 acc[8];
    for (uint e = 0; e < 8; e++) acc[e] = float4(0.0f);
    for (uint k = 0; k < 8; k++) {
        uint t = chunk * 256 + ti + 32 * k;
        if (t >= n) break;
        float4 v = vals[(kb + t * hd) / 4 + j4];
        for (uint e = 0; e < 8; e++) acc[e] += sc[(h0 + e) * p.ys + t] * v;
    }
    for (uint e = 0; e < 8; e++) {
        float4 s = float4(simd_sum(acc[e].x), simd_sum(acc[e].y), simd_sum(acc[e].z), simd_sum(acc[e].w));
        if (ti == 0) ap[((chunk * p.nt * p.n_head) + h0 + e) * (hd / 4) + j4] = s;
    }
}

// `attl_sum`: the sums of the 256s added, by one over the shares' sum, times sigmoid of the head's gate: what
// `attend_b` leaves.
kernel void attl_sum(constant Bp &p [[buffer(0)]], const device float4 *ap [[buffer(1)]], const device float *inv [[buffer(2)]],
                     const device float4 *qg [[buffer(3)]], device float4 *out [[buffer(4)]], const device uint *ri [[buffer(5)]],
                     uint2 g [[thread_position_in_grid]]) {
    uint j4 = g.x, hd = p.hd, r = g.y / p.n_head, h = g.y % p.n_head;
    if (j4 >= hd / 4 || r >= p.nt) return;
    bool own = (p.flags & 8) != 0;
    uint n = (own ? ri[2 * r + 1] : p.pos0 + r) + 1, chunks = (n + 255) / 256;
    float4 o = float4(0.0f);
    for (uint c = 0; c < chunks; c++) o += ap[(c * p.nt * p.n_head + g.y) * (hd / 4) + j4];
    float4 gate = qg[(r * p.n_head * 2 * hd + h * 2 * hd + hd) / 4 + j4];
    out[(r * p.n_head * hd + h * hd) / 4 + j4] = o * inv[g.y] * (1.0f / (1.0f + exp(-gate)));
}

// what the last layer left at each conversation's token (the rows of h), copied to the conversation's own row for
// its position: `rows` floats before a conversation's first row, `cols` rows to a conversation
kernel void hkeep_b(constant Bp &p [[buffer(0)]], const device float *h [[buffer(1)]], device float *hid [[buffer(2)]],
                    const device uint *ri [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    uint k = g.x, t = g.y;
    if (k >= p.d || t >= p.nt) return;
    hid[(ri[2 * t] * p.cols + ri[2 * t + 1] + 1) * p.d + k] = h[t * p.d + k];
}

// nothing: put in an order's place to time the order by its absence (KGPU_OFF=name,name)
kernel void nop_b(constant Bp &p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
}

// The picks put in the order of the experts, in three orders. `count_b`: how many tokens picked each expert.
kernel void count_b(constant Bp &p [[buffer(0)]], const device uint *sel [[buffer(1)]], device atomic_uint *cnt [[buffer(2)]],
                    uint2 g [[thread_position_in_grid]]) {
    uint s = g.x, t = g.y;
    if (s >= p.n_used || t >= p.nt) return;
    atomic_fetch_add_explicit(&cnt[sel[t * 16 + s]], 1, memory_order_relaxed);
}

// `runs_b`: where each expert's picks begin (one expert's after another's); the counters `fill_b` hands places
// out with, at nought; and each expert's picks cut into runs for the products. A run costs nearly the same full
// or not, and less the narrower it is, so there are products of several widths (up to four; `cover` names them
// at 200.., how many at 210): an expert's picks are runs of the widest while they fill one, and what is left is
// cut as `cover` says for that many (a count, then which widths, four bits each). Each width has its table of
// runs (expert * 4096 + where the run begins among the expert's picks), 2048 places from 8 + width * 2048 on,
// and the first numbers of `runs` say how many each table holds. One group of 256 threads, a thread an expert.
kernel void runs_b(constant Bp &p [[buffer(0)]], device atomic_uint *cnt [[buffer(1)]], device uint *runs [[buffer(2)]],
                   device uint *base [[buffer(3)]], device atomic_uint *fill [[buffer(4)]], const device uint *cover [[buffer(5)]],
                   uint e [[thread_index_in_threadgroup]]) {
    threadgroup uint n[256];
    threadgroup uint nk[1024];
    uint wmax = cover[200];
    uint mine = atomic_load_explicit(&cnt[e], memory_order_relaxed);
    uint full = mine / wmax, code = cover[mine % wmax], cn = code & 15;
    uint my[4] = {full, 0, 0, 0};
    for (uint i = 0; i < cn; i++) my[(code >> (4 + 4 * i)) & 15] += 1;
    n[e] = mine;
    for (uint k = 0; k < 4; k++) nk[e * 4 + k] = my[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint b = 0;
    uint at[4] = {0, 0, 0, 0};
    for (uint j = 0; j < e; j++) {
        b += n[j];
        for (uint k = 0; k < 4; k++) at[k] += nk[j * 4 + k];
    }
    base[e] = b;
    atomic_store_explicit(&fill[e], 0, memory_order_relaxed);
    uint col = 0;
    for (uint i = 0; i < full; i++) {
        runs[8 + at[0]] = e * 4096 + col;
        at[0] += 1;
        col += wmax;
    }
    for (uint i = 0; i < cn; i++) {
        uint k = (code >> (4 + 4 * i)) & 15;
        runs[8 + k * 2048 + at[k]] = e * 4096 + col;
        at[k] += 1;
        col += cover[200 + k];
    }
    if (e == 255) {
        base[256] = b + mine;
        for (uint k = 0; k < 4; k++) runs[k] = at[k];
    }
}

// `fill_b`: every pick given its place (the order within an expert is as the threads come: it changes no result,
// each pick is worked out by itself); `ent` says which pick stands at a place (token * 16 + which of its picks),
// `pos` at which place a pick stands.
kernel void fill_b(constant Bp &p [[buffer(0)]], const device uint *sel [[buffer(1)]], device atomic_uint *fill [[buffer(2)]],
                   const device uint *base [[buffer(3)]], device uint *ent [[buffer(4)]], device uint *pos [[buffer(5)]],
                   uint2 g [[thread_position_in_grid]]) {
    uint s = g.x, t = g.y;
    if (s >= p.n_used || t >= p.nt) return;
    uint e = sel[t * 16 + s];
    uint q = base[e] + atomic_fetch_add_explicit(&fill[e], 1, memory_order_relaxed);
    ent[q] = t * 16 + s;
    pos[t * 16 + s] = q;
}

// each pick's token's vector, copied to the pick's place
kernel void gather_b(constant Bp &p [[buffer(0)]], const device uint *ent [[buffer(1)]], const device float4 *h [[buffer(2)]],
                     device float4 *hx [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    uint i = g.x, q = g.y, d4 = p.d / 4;
    if (i >= d4 || q >= p.nt * p.n_used) return;
    hx[q * d4 + i] = h[(ent[q] / 16) * d4 + i];
}

// The 16-bit copies of what the products read (where the products are 16-bit). `half_b`: `rows` numbers copied.
kernel void half_b(constant Bp &p [[buffer(0)]], const device float *x [[buffer(1)]], device half *xh [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < p.rows) xh[i] = half(x[i]);
}

// `gather_b` for the copies (two 16-bit numbers at a time)
kernel void gather_h(constant Bp &p [[buffer(0)]], const device uint *ent [[buffer(1)]], const device uint *h [[buffer(2)]],
                     device uint *hx [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    uint i = g.x, q = g.y, d2 = p.d / 2;
    if (i >= d2 || q >= p.nt * p.n_used) return;
    hx[q * d2 + i] = h[(ent[q] / 16) * d2 + i];
}

// `silu_mul_x` and `silu_mul_s` leaving 16-bit numbers
kernel void silu_mul_xh(constant Bp &p [[buffer(0)]], const device float *g [[buffer(1)]], const device float *u [[buffer(2)]],
                        device half *act [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.nt * p.n_used * p.ff) return;
    act[i] = half(silu(g[i]) * u[i]);
}

kernel void silu_mul_sh(constant Bp &p [[buffer(0)]], const device float *g [[buffer(1)]], const device float *u [[buffer(2)]],
                        device half *act [[buffer(3)]], uint2 gr [[thread_position_in_grid]]) {
    uint i = gr.x, t = gr.y;
    if (i >= p.ff || t >= p.nt) return;
    uint at = t * (p.n_used + 1) * p.ff + p.n_used * p.ff + i;
    act[at] = half(silu(g[at]) * u[at]);
}

// silu(gate) * up, number by number: for the picks in their places, and for the expert every token goes through
kernel void silu_mul_x(constant Bp &p [[buffer(0)]], const device float *g [[buffer(1)]], const device float *u [[buffer(2)]],
                       device float *act [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.nt * p.n_used * p.ff) return;
    act[i] = silu(g[i]) * u[i];
}

kernel void silu_mul_s(constant Bp &p [[buffer(0)]], const device float *g [[buffer(1)]], const device float *u [[buffer(2)]],
                       device float *act [[buffer(3)]], uint2 gr [[thread_position_in_grid]]) {
    uint i = gr.x, t = gr.y;
    if (i >= p.ff || t >= p.nt) return;
    uint at = t * (p.n_used + 1) * p.ff + p.n_used * p.ff + i;
    act[at] = silu(g[at]) * u[at];
}

// `slotsum_b` when the picks' results stand in their places (`pos`)
kernel void slotsum_x(constant Bp &p [[buffer(0)]], const device float *dout [[buffer(1)]], const device float *sw [[buffer(2)]],
                      const device float *rt [[buffer(3)]], device float *x [[buffer(4)]], const device float *doutx [[buffer(5)]],
                      const device uint *pos [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    uint r = g.x, t = g.y;
    if (r >= p.d || t >= p.nt) return;
    uint per = (p.n_used + 1) * p.d;
    float sum = rt[t * p.ys + p.n_exp] * dout[t * per + p.n_used * p.d + r];
    for (uint s = 0; s < p.n_used; s++) sum += sw[t * 16 + s] * doutx[pos[t * 16 + s] * p.d + r];
    x[t * p.d + r] += sum;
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
kernel void tiles_b(constant Bp &p [[buffer(0)]], device atomic_uint *cnt [[buffer(1)]], device uint *table [[buffer(2)]], uint e [[thread_index_in_threadgroup]]) {
    threadgroup uint n[256];
    uint wide = p.pady == 64 ? 64 : 32;   // vectors to a square
    uint mine = (atomic_load_explicit(&cnt[e], memory_order_relaxed) + wide - 1) / wide;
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
                    device float *x [[buffer(3)]], const device uint *ri [[buffer(4)]], const device float *pics [[buffer(5)]],
                    uint2 g [[thread_position_in_grid]]) {
    uint i = g.x, t = g.y;
    if (i >= p.d || t >= p.nt) return;
    // (flag 8, here and below: every row of the batch is a token of a conversation of its own; ri says which
    // conversation and at which position)
    uint place = (p.flags & 8) ? ri[2 * t] * p.n_ctx + ri[2 * t + 1] : p.tok0 + t;
    uint id = tok[place];
    if (id & 0x80000000u) {
        // a cell of a picture: its vector as the picture's reader gave it (the row of the conversation's pictures)
        x[t * p.xs + i] = pics[(id & 0x7fffffffu) * p.d + i];
        return;
    }
    uint blk = id * (p.d / 256) * 144 + (i / 256) * 144, j = (i % 256) / 32, l = i % 32;
    float sc, m;
    scale_min(W + blk + 4, j, sc, m);
    uint nib = (W[blk + 16 + (j / 2) * 32 + l] >> ((j & 1) * 4)) & 0xF;
    x[t * p.xs + i] = half_at(W + blk) * sc * float(nib) - half_at(W + blk + 2) * m;
}

// h = x through a norm, token by token (a group of 1024 threads a token)
// (flags 16: first x += h, a layer's way out added in)
kernel void norm_b(constant Bp &p [[buffer(0)]], device float *x [[buffer(1)]], const device float *F [[buffer(2)]],
                   device float *h [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                   ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    device float *xv = x + tg.x * p.xs;
    float ss = 0.0f;
    if (p.flags & 16) {
        for (uint k = i; k < p.d; k += 1024) {
            float v = xv[k] + h[tg.x * p.ys + k];
            xv[k] = v;
            ss += v * v;
        }
    } else {
        for (uint k = i; k < p.d; k += 1024) ss += xv[k] * xv[k];
    }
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
                   const device uint *ri [[buffer(3)]], device float *was [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    uint c = g.x;
    if (c >= p.cd || g.y >= p.nt) return;
    if (p.flags & 8) {
        hist[p.lbase + ri[2 * g.y] * p.hslot + (ri[2 * g.y + 1] % 3) * p.cd + c] = raw[g.y * p.cd + c];
        return;
    }
    if (g.y >= 3) return;
    uint t = p.nt - 1 - g.y;
    // (flag 64: what the batch's last token writes over is put aside first, so that the token can be taken back)
    if ((p.flags & 64) && g.y == 0) was[p.f2 + ((p.pos0 + t) % 3) * p.cd + c] = hist[p.lbase + ((p.pos0 + t) % 3) * p.cd + c];
    hist[p.lbase + ((p.pos0 + t) % 3) * p.cd + c] = raw[t * p.cd + c];
}

// A state layer's heart for the batch, in three orders. What is the same for every row of a head is worked out
// once: `dprep_b`, a token's questions and keys made unit length where they lie (32 threads a vector); `dab_b`,
// a token's fading and writing for each head, left where alpha and beta were. Then `delta_p`: as `delta`, a row
// of a head's matrix to 32 threads, the tokens taken one after another (the row stays in the threads' own
// registers between tokens, and only its own arithmetic stands between one token and the next).
kernel void dprep_b(constant Bp &p [[buffer(0)]], device float4 *c4 [[buffer(1)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    uint j = tg.x, t = tg.y;
    if (j >= 2 * p.nk || t >= p.nt) return;
    uint at = t * (p.cd / 4) + (j * p.kd) / 4 + ti;
    float4 v = c4[at];
    if (j < p.nk) v *= 1.0f / sqrt(simd_sum(dot(v, v)) + p.eps) / sqrt(float(p.kd));
    else v *= 1.0f / sqrt(simd_sum(dot(v, v)) + p.eps);
    c4[at] = v;
}

kernel void dab_b(constant Bp &p [[buffer(0)]], device float *ab [[buffer(1)]], const device float *F [[buffer(2)]],
                  uint2 g [[thread_position_in_grid]]) {
    uint h = g.x, t = g.y;
    if (h >= p.nv || t >= p.nt) return;
    float al = ab[t * p.xs + h] + F[p.f1 + h];
    ab[t * p.xs + h] = exp((al > 20.0f ? al : log(1.0f + exp(al))) * F[p.f0 + h]);
    ab[t * p.xs + p.nv + h] = sigmoid(ab[t * p.xs + p.nv + h]);
}

kernel void delta_p(constant Bp &p [[buffer(0)]], const device float4 *c4 [[buffer(1)]], const device float *c [[buffer(2)]],
                    const device float *ab [[buffer(3)]], const device float *F [[buffer(4)]], device float4 *st [[buffer(5)]],
                    device float *o [[buffer(6)]],
                    device float4 *was [[buffer(7)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r = tg.x * p.sgs + sg;
    if (r >= p.nv * p.vd) return;
    uint h = r / p.vd, i = r % p.vd, kh = h % p.nk;
    uint at = (p.lbase + (h * p.vd + i) * p.kd) / 4 + ti;
    float4 s = st[at];
    uint qo = (kh * p.kd) / 4 + ti, ko = ((p.nk + kh) * p.kd) / 4 + ti, vo = 2 * p.nk * p.kd + h * p.vd + i;
    for (uint t = 0; t < p.nt; t++) {
        uint cb = t * (p.cd / 4);
        float4 q = c4[cb + qo], k = c4[cb + ko];
        s *= ab[t * p.xs + h];
        float d = (c[t * p.cd + vo] - simd_sum(dot(s, k))) * ab[t * p.xs + p.nv + h];
        s += k * d;
        float out = simd_sum(dot(s, q));
        if (ti == 0) o[t * p.ys + r] = out;
        // (flag 64: the matrix as it is before the batch's last token is put aside, see `keep_b`)
        if ((p.flags & 64) && t + 2 == p.nt) was[(p.f2 + (h * p.vd + i) * p.kd) / 4 + ti] = s;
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
// the conversation's table (a place's cosines and sines: `Ornith::lay`; the buffer begins at the conversation's
// rows unless every row of the batch is of a conversation of its own)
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
        uint row = (own ? ri[2 * t] * p.n_ctx + pos : pos) * p.n_rot;
        float cs = turn[row + 2 * pr], sn = turn[row + 2 * pr + 1];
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
    device float *s = scb + tg.y * p.ys + tg.x * p.xs;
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

pub const KERNELS: [&str; 47] = ["attl_score", "attl_soft", "attl_mix", "attl_sum", "hkeep_b", "dprep_b", "dab_b", "delta_p", "half_b", "gather_h", "silu_mul_xh", "silu_mul_sh", "count_b", "runs_b", "fill_b", "gather_b", "silu_mul_x", "silu_mul_s", "slotsum_x", "nop_b", "delta_r", "norm_r", "mvr1", "mvr2", "mvr3", "mvr4", "mvr6", "mvr8", "attsm_b", "attgate_b", "tiles_b", "gemm", "clear_b", "group_b", "silu_mul_b", "slotsum_b", "embed_b", "norm_b", "conv_b", "keep_b", "normgate_b", "aprep_b", "attend_b", "shgate_b", "route2_b", "gateup_b", "down_b"];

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
    /// long attention: the values by their shares summed 256 tokens at a time, and one over each head's sum of shares
    ap: Buffer,
    ainv: Buffer,
    /// the head's way in for a batch: a token's vector and the hidden state before it, side by side
    ehb: Buffer,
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
    /// the picks in the order of the experts (see `base_b`, `fill_b`): where an expert's begin, the counters that
    /// hand places out, which pick stands at a place and at which place a pick stands
    base: Buffer,
    fill: Buffer,
    /// the experts' runs by width (see `runs_b`), and how what is left of an expert's picks is cut into runs
    runs: Buffer,
    cover: Buffer,
    /// the widths, and how many groups of threads each width's product is given along the vectors
    widths: std::sync::OnceLock<Vec<(u64, u64)>>,
    ent: Buffer,
    pos: Buffer,
    /// in that order: the picks' vectors, their gate and up results, those multiplied, their down results
    hx: Buffer,
    gx: Buffer,
    ux: Buffer,
    actx: Buffer,
    doutx: Buffer,
    /// 16-bit copies of what the products read, each laid out as the buffer it copies (h, y, mixed, act, hx, actx)
    hh: Buffer,
    yh: Buffer,
    mixedh: Buffer,
    acth: Buffer,
    hxh: Buffer,
    actxh: Buffer,
    /// a place's cosines and sines, for every place a conversation keeps, conversation after conversation (a
    /// token's place is its position; a picture's cells have rows and columns: `Ornith::lay`)
    pub(crate) turn: Buffer,
    /// the same for a position, as every conversation's rows are at first
    pub(crate) plain: Vec<f32>,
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
    /// Every one of them (to be kept ready for the graphics processor).
    pub fn all(&self) -> Vec<&Buffer> {
        vec![&self.ehb, &self.ap, &self.ainv, &self.x, &self.h, &self.raw, &self.conv, &self.z, &self.ab, &self.o, &self.y, &self.qg, &self.kv, &self.qr, &self.mixed, &self.sc, &self.rt, &self.sel, &self.sw, &self.act, &self.g, &self.u, &self.dout, &self.cnt, &self.list, &self.table, &self.base, &self.fill, &self.runs, &self.cover, &self.ent, &self.pos, &self.hx, &self.gx, &self.ux, &self.actx, &self.doutx, &self.hh, &self.yh, &self.mixedh, &self.acth, &self.hxh, &self.actxh, &self.turn, &self.ri, &self.logits]
    }

    pub fn new(dev: &Device, o: &crate::ornith::Cfg, n_ctx: usize, slots: usize) -> Bufs {
        let shared = MTLResourceOptions::StorageModeShared;
        let room = |per: usize| dev.new_buffer((BATCH * per * 4) as u64 + 64, shared);
        // the turning of each pair of numbers by the position, as llama.cpp builds it
        // (for every position there is room for in all: the conversations' room can be shared out anew, fewer
        // and longer: `Ornith::relay`)
        let total = n_ctx * slots;
        let mut turn = vec![0.0f32; total * o.n_rot];
        let theta_scale = o.rope_base.powf(-2.0 / o.n_rot as f32);
        for pos in 0..total {
            let mut theta = pos as f32;
            for i in 0..o.n_rot / 2 {
                turn[pos * o.n_rot + 2 * i] = theta.cos();
                turn[pos * o.n_rot + 2 * i + 1] = theta.sin();
                theta *= theta_scale;
            }
        }
        // every conversation begins with the table of positions; where one has pictures its rows are laid
        // out again from these (`Ornith::lay`)
        let plain = turn;
        let turn: Vec<f32> = (0..slots).flat_map(|_| plain[..n_ctx * o.n_rot].iter().copied()).collect();
        Bufs {
            x: room(o.d),
            h: room(o.d),
            ehb: room(2 * o.d),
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
            // (a head's scores for a batch: a stretch of the conversation's length a token, for as many tokens
            // as `batch_most` lets a batch have)
            sc: room(total.min(SCORES) * o.n_head),
            ap: dev.new_buffer((total.div_ceil(256) * 64 * o.n_head * o.hd * 4) as u64 + 64, shared),
            ainv: dev.new_buffer((64 * o.n_head * 4) as u64 + 64, shared),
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
            base: dev.new_buffer(257 * 4 + 64, shared),
            fill: dev.new_buffer(257 * 4 + 64, shared),
            runs: dev.new_buffer((8 + 4 * 2048) * 4 + 64, shared),
            cover: dev.new_buffer(256 * 4, shared),
            widths: std::sync::OnceLock::new(),
            ent: room(16),
            pos: room(16),
            hx: room(o.n_used * o.d),
            gx: room(o.n_used * o.ff_exp),
            ux: room(o.n_used * o.ff_exp),
            actx: room(o.n_used * o.ff_exp),
            doutx: room(o.n_used * o.d),
            hh: dev.new_buffer((BATCH * o.d * 2) as u64 + 64, shared),
            yh: dev.new_buffer((BATCH * o.d_inner * 2) as u64 + 64, shared),
            mixedh: dev.new_buffer((BATCH * o.n_head * o.hd * 2) as u64 + 64, shared),
            acth: dev.new_buffer((BATCH * (o.n_used + 1) * o.ff_exp * 2) as u64 + 64, shared),
            hxh: dev.new_buffer((BATCH * o.n_used * o.d * 2) as u64 + 64, shared),
            actxh: dev.new_buffer((BATCH * o.n_used * o.ff_exp * 2) as u64 + 64, shared),
            turn: dev.new_buffer_with_data(turn.as_ptr() as *const _, (turn.len() * 4) as u64, shared),
            plain,
            ri: dev.new_buffer((BATCH * 2 * 4) as u64 + 64, shared),
            logits: dev.new_buffer((TOGETHER * o.n_vocab * 4) as u64 + 64, shared),
        }
    }
}

/// A token's stretch of the router's numbers: one an expert, then the shared expert's gate (rounded up).
const RT: usize = 260;

impl Ornith {
    /// Tokens a batch may have at the most: BATCH, or fewer where the conversation's room is so long that
    /// BATCH tokens' scores would not fit their buffer.
    pub fn batch_most(&self, pos0: usize) -> usize {
        // a head's scores of a batch: for every token a stretch as long as the tokens seen by the batch's end
        let (room, mut n) = (BATCH * self.n_ctx.min(SCORES), batch_max().min(self.n_ctx - pos0));
        while n > 64 && n * (pos0 + n).next_multiple_of(64) > room {
            n -= 64;
        }
        n
    }

    /// From how many tokens to look at on a token's attention is worked out by the orders for long
    /// conversations (KGPU_ATT_LONG; the older order cannot beyond 2,048).
    pub(crate) fn long_from(&self) -> usize {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| std::env::var("KGPU_ATT_LONG").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0).min(2048))
    }

    /// Attention for `at.nt` tokens of which one has `most` or more tokens to look at (more than `attend_b`
    /// can): `qr`, `mixed`, `qg` as `attend_b` has them. `walls`: the orders are written where orders are
    /// worked on together, so each waits for the one before.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_long(&self, enc: &ComputeCommandEncoderRef, at: &Bp, most: usize, qr: &Buffer, mixed: &Buffer, qg: &Buffer, walls: bool) {
        let (c, w) = (&self.c, &self.batch);
        assert!(c.n_head / c.n_kv == 8 && c.hd == 256 && at.nt as usize <= 64 && most <= self.n_ctx);
        let wall = |enc: &ComputeCommandEncoderRef| if walls { crate::ornith_gpu::wall(enc) };
        let (rows, p) = (at.nt as u64, Bp { ys: self.n_ctx as u32, ..*at });
        self.bset(enc, "attl_score", &p, &[(1, qr), (2, &self.keys), (3, &w.sc), (4, &w.ri)]);
        enc.dispatch_threads(size((most as u64).next_multiple_of(64), rows * c.n_kv as u64), size(64, 1));
        wall(enc);
        self.bset(enc, "attl_soft", &p, &[(1, &w.sc), (2, &w.ainv), (3, &w.ri)]);
        enc.dispatch_thread_groups(size(rows * c.n_head as u64, 1), size(1024, 1));
        wall(enc);
        self.bset(enc, "attl_mix", &p, &[(1, &w.sc), (2, &self.vals), (3, &w.ap), (4, &w.ri)]);
        enc.dispatch_thread_groups(size(most.div_ceil(256) as u64 * 2, rows * c.n_kv as u64), size(1024, 1));
        wall(enc);
        self.bset(enc, "attl_sum", &p, &[(1, &w.ap), (2, &w.ainv), (3, qg), (4, mixed), (5, &w.ri)]);
        enc.dispatch_threads(size(c.hd as u64 / 4, rows * c.n_head as u64), size(64, 1));
    }

    /// `attend_long` for the one token of conversation `slot` at position `pos` that the one-token path is
    /// taking in (`lbase`: where the layer's keys begin for the conversation).
    pub(crate) fn attend_long_one(&self, enc: &ComputeCommandEncoderRef, lbase: u32, pos: usize) {
        let at = Bp { lbase, ..self.bp(pos, 1) };
        self.attend_long(enc, &at, pos + 1, &self.qr, &self.mixed, &self.qg, false);
    }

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
        let (ty, rows, cols, wbase, buf, wo) = match w {
            Some(w) => (w.ty, w.rows, w.cols, 0, &w.buf, w.off),
            None => (2, floats.1, floats.2, floats.0, &self.f, 0),
        };
        let p = Bp { ty, rows: rows as u32, cols: cols as u32, wbase, xs: x.1 as u32, ys: y.1 as u32, yoff: y.2 as u32, flags: if add { 2 } else { 0 }, ..*b };
        if b.flags & (8 | 32) != 0 {
            // a few conversations' tokens (or a conversation's next few): a row to 32 threads, its weights read once for all of them
            assert!(p.nt as usize <= TOGETHER && cols % 256 == 0 && wbase % 4 == 0 && x.1 % 4 == 0);
            let env = |name: &str, or: u64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
            let rps = if rows > 100_000 { env("KGPU_MVR_OUT", self.out_rps) } else { env("KGPU_MVR_RPS", 1).min((rows as u64 / 64).max(1)) };
            let p = Bp { pady: rps as u32, sgs: 2, ..p };
            let kernel = ["mvr1", "mvr2", "mvr3", "mvr4", "mvr6", "mvr6", "mvr8", "mvr8"][p.nt as usize - 1];
            self.bset(enc, kernel, &p, &[(1, buf), (2, buf), (3, &self.f), (4, x.0), (5, y.0)]);
            enc.set_buffer(1, Some(buf), wo);
            enc.set_buffer(2, Some(buf), wo);
            enc.dispatch_thread_groups(size((rows as u64).div_ceil(2 * rps), 1), size(64, 1));
            return;
        }
        self.gemm_go(enc, &p, (buf, wo), &self.f, x.0, y.0, 1);
    }

    /// The same for the experts: `listed`, each expert's matrix (rows `rows` each) times the vectors of the
    /// tokens that picked it; else the one matrix of the expert every token goes through, read and written at
    /// that expert's place in a token's stretch. x and y: (buffer, floats a token, floats one of its experts).
    fn gemm_x(&self, enc: &ComputeCommandEncoderRef, b: &Bp, w: &crate::ornith_gpu::Wt, rows: usize, listed: bool, x: (&Buffer, usize, usize), y: (&Buffer, usize, usize)) {
        let p = Bp { ty: w.ty, rows: rows as u32, cols: w.cols as u32, xs: x.1 as u32, xss: x.2 as u32, ys: y.1 as u32, yss: y.2 as u32, slot: self.c.n_used as u32, flags: if listed { 4 } else { 0 }, ..*b };
        self.gemm_go(enc, &p, (&w.buf, w.off), &self.f, x.0, y.0, if listed { self.c.n_exp } else { 1 });
    }

    /// Vectors to a square of the batch product: 32, or 64 (KGPU_WIDE=1, with Metal 4's products only).
    fn across(&self) -> u64 {
        if self.tensor && std::env::var("KGPU_WIDE").map_or(false, |v| v == "1") { 64 } else { 32 }
    }

    /// The products whose vectors lie at even steps are made 128 vectors at a time, read and written where
    /// they lie (KGPU_DIRECT=0: as before; needs Metal 4's products).
    fn direct(&self) -> bool {
        self.tensor && std::env::var("KGPU_DIRECT").map_or(true, |v| v != "0")
    }

    /// The widths of the experts' products read in place, widest first (at most four), and for each how many
    /// groups of threads its order is given along the vectors. Made once, with the table `runs_b` cuts what is
    /// left of an expert's picks by: the cheapest runs that cover it, by what a run of each width costs
    /// (microseconds, measured: nearly the same full or not). KGPU_LWS=64,32 and KGPU_LCOST=8.9,5.3 to try others.
    fn widths(&self) -> &[(u64, u64)] {
        self.batch.widths.get_or_init(|| {
            let list = |name: &str| std::env::var(name).ok().map(|v| v.split(',').filter_map(|x| x.trim().parse::<f64>().ok()).collect::<Vec<f64>>());
            // (measured, a run of 8 / 16 / 32 / 64 / 128: M3 Ultra, 32-bit 2.8 / 3.6 / 5.2 / 8.8 / 17; M5 Max, 16-bit
            // 2.3 / 2.4 / 2.6 / 3.4 / 5.4. But every width is an order more, and an order takes a fifth of a
            // millisecond at the least: more than two widths lost what the better cover won.)
            // (With the orders worked on together a width more costs nothing: four on both machines. Measured,
            // tok/s reading 474 and 1,602 tokens: M3 Ultra 64/32 1,590 and 2,130, 64/32/16/8 1,820 and 2,220;
            // M5 Max 64 alone 3,040 and 4,270, 128/64/32/16 3,390 and 4,440.)
            let four = crate::ornith_gpu::together() && !self.half;
            let (dw, dc): (&[f64], &[f64]) = if self.half && crate::ornith_gpu::together() { (&[128.0, 64.0, 32.0, 16.0], &[5.4, 3.4, 2.6, 2.4]) } else if self.half { (&[64.0], &[3.4]) } else if four { (&[64.0, 32.0, 16.0, 8.0], &[8.8, 5.2, 3.6, 2.8]) } else { (&[64.0, 32.0], &[8.8, 5.2]) };
            let w: Vec<u64> = list("KGPU_LWS").unwrap_or(dw.to_vec()).iter().map(|x| *x as u64).collect();
            let cost = list("KGPU_LCOST").unwrap_or(dc.to_vec());
            assert!(!w.is_empty() && w.len() <= 4 && cost.len() >= w.len() && w.windows(2).all(|p| p[0] > p[1]) && w.iter().all(|x| [8, 16, 32, 64, 128].contains(x)), "widths: at most four of 128, 64, 32, 16, 8, widest first, and a cost for each");
            let wmax = w[0] as usize;
            // best[r]: the cheapest runs covering r picks, as (cost, the widths' numbers)
            let mut best: Vec<(f64, Vec<usize>)> = vec![(0.0, vec![])];
            for r in 1..wmax {
                let mut pick = (f64::MAX, vec![]);
                for (k, wk) in w.iter().enumerate() {
                    let left = r.saturating_sub(*wk as usize);
                    if best[left].1.len() < 4 && cost[k] + best[left].0 < pick.0 {
                        pick = (cost[k] + best[left].0, [vec![k], best[left].1.clone()].concat());
                    }
                }
                best.push(pick);
            }
            // SAFETY: the buffer holds 256 numbers, and the graphics processor is not at work
            let cover = unsafe { std::slice::from_raw_parts_mut(self.batch.cover.contents() as *mut u32, 256) };
            let mut most = vec![0u64; w.len()];
            for (r, (_, ks)) in best.iter().enumerate() {
                cover[r] = ks.len() as u32 | ks.iter().enumerate().fold(0, |c, (i, k)| c | (*k as u32) << (4 + 4 * i));
                for k in 0..w.len() {
                    most[k] = most[k].max(ks.iter().filter(|x| **x == k).count() as u64);
                }
            }
            for (k, wk) in w.iter().enumerate() {
                cover[200 + k] = *wk as u32;
            }
            cover[210] = w.len() as u32;
            let picks = (BATCH * self.c.n_used) as u64;
            w.iter().enumerate().map(|(k, wk)| (*wk, (most[k] * 256 + if k == 0 { picks / wk } else { 0 }).min(2048))).collect()
        })
    }

    /// The 16-bit copy of a buffer the products read, where they are 16-bit and it has one.
    fn twin<'a>(&'a self, x: &Buffer) -> Option<&'a Buffer> {
        let w = &self.batch;
        let id = |b: &Buffer| foreign_types::ForeignType::as_ptr(b) as usize;
        [(&w.h, &w.hh), (&w.y, &w.yh), (&w.mixed, &w.mixedh), (&w.act, &w.acth), (&w.hx, &w.hxh), (&w.actx, &w.actxh)].into_iter().find(|(f, _)| id(f) == id(x)).map(|(_, h)| h)
    }

    /// Where the products are 16-bit: the order that copies `n` numbers of `x` to its 16-bit copy.
    fn halve(&self, enc: &ComputeCommandEncoderRef, x: &Buffer, n: usize) -> bool {
        if !(self.half && self.direct()) {
            return false;
        }
        let xh = self.twin(x).expect("a buffer with a 16-bit copy");
        self.bset(enc, "half_b", &Bp { rows: n as u32, ..Bp::default() }, &[(1, x), (2, xh)]);
        enc.dispatch_threads(size(n as u64, 1), size(64, 1));
        true
    }

    /// The order that copies each pick's token's vector to the pick's place (the 16-bit copies, where the
    /// products are 16-bit).
    fn gather(&self, enc: &ComputeCommandEncoderRef, b: &Bp) {
        let (w, d, picks) = (&self.batch, self.c.d as u64, b.nt as u64 * self.c.n_used as u64);
        if self.half {
            self.bset(enc, "gather_h", b, &[(1, &w.ent), (2, &w.hh), (3, &w.hxh)]);
            enc.dispatch_threads(size(d / 2, picks), size(64, 1));
        } else {
            self.bset(enc, "gather_b", b, &[(1, &w.ent), (2, &w.h), (3, &w.hx)]);
            enc.dispatch_threads(size(d / 4, picks), size(64, 1));
        }
    }

    /// The orders that put the batch's picks in the order of the experts (after `route2_b`).
    fn lists_x(&self, enc: &ComputeCommandEncoderRef, b: &Bp) {
        let (c, w) = (&self.c, &self.batch);
        self.widths();
        enc.set_compute_pipeline_state(&self.k["clear_b"]);
        enc.set_buffer(1, Some(&w.cnt), 0);
        enc.dispatch_threads(size(256, 1), size(64, 1));
        crate::ornith_gpu::wall(enc);
        self.bset(enc, "count_b", b, &[(1, &w.sel), (2, &w.cnt)]);
        enc.dispatch_threads(size(c.n_used as u64, b.nt as u64), size(c.n_used as u64, 1));
        crate::ornith_gpu::wall(enc);
        self.bset(enc, "runs_b", b, &[(1, &w.cnt), (2, &w.runs), (3, &w.base), (4, &w.fill), (5, &w.cover)]);
        enc.dispatch_thread_groups(size(1, 1), size(256, 1));
        crate::ornith_gpu::wall(enc);
        self.bset(enc, "fill_b", b, &[(1, &w.sel), (2, &w.fill), (3, &w.base), (4, &w.ent), (5, &w.pos)]);
        enc.dispatch_threads(size(c.n_used as u64, b.nt as u64), size(c.n_used as u64, 1));
    }

    /// Each expert's matrix (`rows` rows) times the vectors of the tokens that picked it, the picks standing in
    /// the experts' order: x and y are (buffer, floats a pick). An order for each width of run.
    fn listed(&self, enc: &ComputeCommandEncoderRef, b: &Bp, w: &crate::ornith_gpu::Wt, rows: usize, x: (&Buffer, usize), y: (&Buffer, usize)) {
        let bt = &self.batch;
        for (k, (wide, most)) in self.widths().iter().enumerate() {
            let p = Bp { ty: w.ty, rows: rows as u32, cols: w.cols as u32, xs: x.1 as u32, ys: y.1 as u32, pady: k as u32, ..*b };
            let kernel = match (self.half, wide) {
                (true, 128) => "gemm_l16_128", (true, 64) => "gemm_l16_64", (true, 32) => "gemm_l16_32", (true, 16) => "gemm_l16_16", (true, _) => "gemm_l16_8",
                (false, 128) => "gemm_l32_128", (false, 64) => "gemm_l32_64", (false, 32) => "gemm_l32_32", (false, 16) => "gemm_l32_16", _ => "gemm_l32_8",
            };
            let xb = if self.half { self.twin(x.0).expect("a buffer with a 16-bit copy") } else { x.0 };
            self.bset(enc, kernel, &p, &[(1, &w.buf), (2, &w.buf), (3, &self.f), (4, xb), (5, y.0), (6, &bt.cnt), (7, &bt.runs), (8, &bt.base)]);
            crate::ornith_gpu::Ornith::at(enc, w, 1);
            // along the vectors: no more groups than this batch can have runs of this width
            let across = (*most).min(if k == 0 { (b.nt as u64 * self.c.n_used as u64) / wide + self.c.n_exp as u64 } else { *most });
            enc.dispatch_thread_groups(MTLSize { width: across, height: (rows as u64).div_ceil(64), depth: 1 }, size(128, 1));
        }
    }

    fn gemm_go(&self, enc: &ComputeCommandEncoderRef, p: &Bp, w: (&Buffer, u64), wf: &Buffer, x: &Buffer, y: &Buffer, experts: usize) {
        // (the matrix: its buffer, and where it begins there)
        let (w, wo) = w;
        // rows to a group of threads: 64 with Metal 4's products (a last group may have fewer), else 32
        let tall = if self.tensor { 64 } else { 32 };
        assert!((self.tensor || p.rows % 32 == 0) && p.cols % 32 == 0, "a matrix the batch product cannot cut into its squares");
        let xh = if self.half { self.twin(x) } else { None };
        if self.direct() && experts == 1 && p.flags & 2 == 0 && (!self.half || xh.is_some()) {
            let half = self.half;
            let x = xh.unwrap_or(x);
            // as many vectors to a group as leaves the graphics processor enough groups to be busy with
            let tall = (p.rows as u64).div_ceil(64);
            let env = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<u64>().ok());
            // (measured: 64 on the M3 Ultra, 128 where the product is 16-bit, each only while it leaves ~200 groups)
            let enough = env("KGPU_G").unwrap_or(200);
            let widths: &[u64] = if half { &[128, 64] } else { &[64] };
            let nrb = env("KGPU_NRB").unwrap_or_else(|| widths.iter().copied().find(|n| tall * (p.nt as u64).div_ceil(*n) >= enough).unwrap_or(32));
            let kernel = match (half, nrb) {
                (true, 128) => "gemm_d16_128", (true, 64) => "gemm_d16_64", (true, _) => "gemm_d16_32",
                (false, 128) => "gemm_d32_128", (false, 64) => "gemm_d32_64", _ => "gemm_d32_32",
            };
            self.bset(enc, kernel, p, &[(1, w), (2, w), (3, wf), (4, x), (5, y)]);
            enc.set_buffer(1, Some(w), wo);
            enc.set_buffer(2, Some(w), wo);
            enc.dispatch_thread_groups(MTLSize { width: (p.nt as u64).div_ceil(nrb), height: tall, depth: 1 }, size(128, 1));
            return;
        }
        let wide = self.across() == 64;
        let kernel = match (wide, self.tensor && self.half) { (true, true) => "gemmw_h", (true, false) => "gemmw", (false, true) => "gemm_h", _ => "gemm" };
        self.bset(enc, kernel, p, &[(1, w), (2, w), (3, wf), (4, x), (5, y), (6, &self.batch.cnt), (7, &self.batch.list), (8, &self.batch.table)]);
        enc.set_buffer(1, Some(w), wo);
        enc.set_buffer(2, Some(w), wo);
        // along the vectors: the batch's tokens in 32s, or (with lists) as many squares as the table can hold
        let v = self.across();
        let across = if experts > 1 { (p.nt as u64 * self.c.n_used as u64) / v + experts as u64 } else { (p.nt as u64).div_ceil(v) };
        enc.dispatch_thread_groups(MTLSize { width: across, height: (p.rows as u64).div_ceil(tall), depth: 1 }, size(128, 1));
    }

    /// h = x through a norm; with `add`, x += h first (a layer's way out, left in h by its product).
    fn norm_b(&self, enc: &ComputeCommandEncoderRef, b: &Bp, weights: u32, add: bool) {
        let (d, w) = (self.c.d as u32, &self.batch);
        let b = &Bp { flags: b.flags | if add { 16 } else { 0 }, ..*b };
        if !add && b.flags & 8 != 0 && weights % 4 == 0 && std::env::var("KGPU_NORM_R").map_or(false, |v| v == "1") {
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
        objc::rc::autoreleasepool(|| self.batch_in(slot, pos0, tok0, nt, prof, None, false, false, None))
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
        objc::rc::autoreleasepool(|| self.batch_in(0, 0, 0, rows.len(), prof, Some(rows), false, false, None))
    }

    /// What may follow the token of row `row` of the last `step`.
    pub fn logits_of(&self, row: usize) -> &[f32] {
        assert!(row < TOGETHER);
        // SAFETY: the buffer holds TOGETHER rows of the vocabulary, and the graphics processor is not at work
        unsafe { std::slice::from_raw_parts((self.batch.logits.contents() as *const f32).add(row * self.c.n_vocab), self.c.n_vocab) }
    }

    /// The token at position `pos0` of conversation `slot` and the one after it (both already among its tokens),
    /// taken in together: the weights the two share are read once. What may follow each is in `logits_of(0)`
    /// and `logits_of(1)`, what the last layer left at each in `hidden_at`; and the second can be taken back
    /// (`undo_last`), which is what a guessed token needs when the guess was wrong. The arithmetic is the
    /// one-token path's, number for number.
    /// A few tokens of one conversation (eight at most) read as `pair` reads its two: a row of a matrix to 32
    /// threads, its weights read once for all of them. For a short stretch this is half the time of `batch`,
    /// whose orders are laid out for hundreds of tokens.
    pub fn few(&self, slot: usize, pos0: usize, nt: usize) {
        objc::rc::autoreleasepool(|| self.batch_in(slot, pos0, pos0, nt, false, None, true, false, None));
    }

    pub fn pair(&self, slot: usize, pos0: usize) {
        objc::rc::autoreleasepool(|| self.batch_in(slot, pos0, pos0, 2, false, None, true, false, None));
    }

    /// A go of writing with a guess, all of it one command buffer: the head reads the token at `pos` (and
    /// first, with `caught`, the one before it, which it has not read because the last guess was right) and
    /// writes its guess at `pos + 1`; then `pair` reads the two. With `undo` the token last read at `pos`, a
    /// wrong guess, is taken back first. Afterwards: the guess is among the tokens at `pos + 1`, what may
    /// follow the token at `pos` in `logits_of(0)`, and if that is the guess, what follows it in `logits_of(1)`.
    pub fn guess_pair(&self, slot: usize, pos: usize, undo: bool, caught: bool, wide: bool) {
        let pre = |cb: &CommandBufferRef| {
            if undo {
                self.undo_blit(cb, slot, pos);
            }
            let enc = cb.new_compute_command_encoder();
            if caught {
                self.guess(enc, slot, pos - 1, false, false, wide);
            }
            self.guess(enc, slot, pos, true, true, wide);
            enc.end_encoding();
        };
        objc::rc::autoreleasepool(|| self.batch_in(slot, pos, pos, 2, false, None, true, false, Some(&pre)));
    }

    /// The head for guessing ahead reads `nt` tokens of conversation `slot` from position `pos0` on in one go
    /// (a question the model has read: the head has to read every token the model reads).
    pub fn head_batch(&self, slot: usize, pos0: usize, nt: usize) {
        objc::rc::autoreleasepool(|| self.batch_in(slot, pos0, pos0, nt, false, None, false, true, None));
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_in(&self, slot: usize, pos0: usize, tok0: usize, nt: usize, prof: bool, rows: Option<&[(usize, usize)]>, few: bool, head: bool, pre: Option<&dyn Fn(&CommandBufferRef)>) -> Vec<(&'static str, f64)> {
        assert!(!few || (rows.is_none() && nt <= TOGETHER));
        assert!(nt >= 1 && nt <= BATCH && pos0 + nt <= self.n_ctx);
        let own = rows.is_some();
        let mut seg = Seg::new(&self.queue, prof, pre);
        let mut enc = seg.enc;
        let (c, w) = (&self.c, &self.batch);
        // (32: a few tokens of one conversation, the products made as for a few conversations)
        let b = Bp { flags: if own { 8 } else if few || (head && nt <= 8) { 32 } else { 0 }, ..self.bp(pos0, nt) };
        let aside = if few { 64 } else { 0 };
        let (d, cd, di) = (c.d, c.conv_dim(), c.d_inner);
        // a few tokens: each one's experts by themselves; many: the experts' matrices once for all who picked them
        let grouped = !own && std::env::var("KGPU_GROUPED").ok().and_then(|v| v.parse::<usize>().ok()).map_or(nt >= 64, |v| nt >= v);
        let ntu = nt as u64;
        self.bset(enc, "embed_b", &Bp { tok0: (slot * self.n_ctx + tok0) as u32, xs: d as u32, ..b }, &[(1, &self.embd.buf), (2, &self.tok), (3, &w.x), (4, &w.ri), (5, &self.pics[if own { 0 } else { slot }])]);
        enc.set_buffer(1, Some(&self.embd.buf), self.embd.off);
        enc.dispatch_threads(size(d as u64, ntu), size(64, 1));
        enc = seg.mark("embed_b");
        if head {
            // the head's way in: the tokens' vectors through one norm, the hidden states before them through
            // another, side by side; then the matrix that makes one vector of the two
            let nx = self.nextn.as_ref().expect("the file has no head for guessing ahead");
            let p = Bp { xs: d as u32, ys: 2 * d as u32, ..b };
            self.bset(enc, "norm_b", &Bp { f0: nx.enorm, ..p }, &[(1, &w.x), (2, &self.f), (3, &w.ehb)]);
            enc.dispatch_thread_groups(size(ntu, 1), size(1024, 1));
            enc = seg.join("norm_b");
            self.bset(enc, "norm_b", &Bp { f0: nx.hnorm, ..p }, &[(1, &self.hid), (2, &self.f), (3, &w.ehb)]);
            enc.set_buffer(1, Some(&self.hid), ((self.hrow(slot, pos0) - d) * 4) as u64);
            enc.set_buffer(3, Some(&w.ehb), (d * 4) as u64);
            enc.dispatch_thread_groups(size(ntu, 1), size(1024, 1));
            enc = seg.mark("norm_b");
            self.gemm(enc, &b, Some(&nx.eh), (0, 0, 0), (&w.ehb, 2 * d), (&w.x, d, 0), false);
            enc = seg.mark("products");
        }
        for l in if head { &self.layers[c.n_layer..] } else { &self.layers[..c.n_layer] } {
            self.norm_b(enc, &b, l.norm1, false);
            enc = seg.mark("norm_b");
            if self.halve(enc, &w.h, nt * d) {
                enc = seg.mark("half_b");
            }
            if let (Some(qkv), Some(z), Some(alpha), Some(beta)) = (&l.qkv, &l.z, &l.alpha, &l.beta) {
                let none = (0, 0, 0);
                self.gemm(enc, &b, Some(qkv), none, (&w.h, d), (&w.raw, cd, 0), false);
                enc = seg.join("products");
                self.gemm(enc, &b, Some(alpha), none, (&w.h, d), (&w.ab, 2 * c.v_heads, 0), false);
                enc = seg.join("products");
                self.gemm(enc, &b, Some(beta), none, (&w.h, d), (&w.ab, 2 * c.v_heads, c.v_heads), false);
                enc = seg.mark("products");
                let kept = Bp { lbase: (slot * self.hs + l.nth * 3 * cd) as u32, f0: l.conv, f2: (l.nth * 3 * cd) as u32, flags: b.flags | aside, ..b };
                self.bset(enc, "conv_b", &kept, &[(1, &w.raw), (2, &self.hist), (3, &self.f), (4, &w.conv), (5, &w.ri)]);
                enc.dispatch_threads(size(cd as u64, ntu), size(64, 1));
                enc = seg.mark("conv_b");
                if !own {
                    assert!(c.k_dim == 128);
                    let p = Bp { f0: l.a, f1: l.dt, xs: 2 * c.v_heads as u32, ..b };
                    self.bset(enc, "dprep_b", &p, &[(1, &w.conv)]);
                    enc.dispatch_thread_groups(size(2 * c.k_heads as u64, ntu), size(32, 1));
                    enc = seg.join("conv_b");
                    self.bset(enc, "dab_b", &p, &[(1, &w.ab), (2, &self.f)]);
                    enc.dispatch_threads(size(c.v_heads as u64, ntu), size(c.v_heads as u64, 1));
                    enc = seg.mark("conv_b");
                }
                self.bset(enc, "keep_b", &kept, &[(1, &w.raw), (2, &self.hist), (3, &w.ri), (4, &self.hist_was)]);
                enc.dispatch_threads(size(cd as u64, if own { ntu } else { ntu.min(3) }), size(64, 1));
                // (the state's order neither reads nor writes what this one does)
                enc = seg.join("keep_b");
                let p = Bp { lbase: (slot * self.ss + l.nth * c.v_heads * c.v_dim * c.k_dim) as u32, f0: l.a, f1: l.dt, f2: (l.nth * c.v_heads * c.v_dim * c.k_dim) as u32, flags: b.flags | aside, xs: 2 * c.v_heads as u32, ys: di as u32, ..b };
                if own {
                    self.bset(enc, "delta_r", &p, &[(1, &w.conv), (2, &w.conv), (3, &w.ab), (4, &self.f), (5, &self.state), (6, &w.o), (7, &w.ri)]);
                    self.brows(enc, nt * c.v_heads * c.v_dim);
                } else {
                    self.bset(enc, "delta_p", &p, &[(1, &w.conv), (2, &w.conv), (3, &w.ab), (4, &self.f), (5, &self.state), (6, &w.o), (7, &self.state_was)]);
                    self.brows(enc, c.v_heads * c.v_dim);
                }
                // z is wanted only after the state's order, which goes token by token and leaves the graphics
                // processor room: z is worked out beside it
                enc = seg.join("delta_b");
                self.gemm(enc, &b, Some(z), none, (&w.h, d), (&w.z, di, 0), false);
                enc = seg.mark("products");
                self.bset(enc, "normgate_b", &Bp { f0: l.snorm, xs: di as u32, ..b }, &[(1, &w.o), (2, &w.z), (3, &self.f), (4, &w.y)]);
                enc.dispatch_thread_groups(size(c.v_heads as u64, ntu), size(c.v_dim as u64, 1));
                enc = seg.mark("normgate_b");
                if self.halve(enc, &w.y, nt * di) {
                    enc = seg.mark("half_b");
                }
                if self.direct() {
                    self.gemm(enc, &b, Some(&l.out), none, (&w.y, di), (&w.h, d, 0), false);
                    enc = seg.mark("products");
                } else {
                    self.gemm(enc, &b, Some(&l.out), none, (&w.y, di), (&w.x, d, 0), true);
                    enc = seg.mark("products");
                }
            } else {
                let (q, k, v) = (l.q.as_ref().unwrap(), l.k.as_ref().unwrap(), l.v.as_ref().unwrap());
                let (none, qgs, kvs, hs) = ((0, 0, 0), c.n_head * 2 * c.hd, 2 * c.n_kv * c.hd, c.n_head * c.hd);
                self.gemm(enc, &b, Some(q), none, (&w.h, d), (&w.qg, qgs, 0), false);
                enc = seg.join("products");
                self.gemm(enc, &b, Some(k), none, (&w.h, d), (&w.kv, kvs, 0), false);
                enc = seg.join("products");
                self.gemm(enc, &b, Some(v), none, (&w.h, d), (&w.kv, kvs, c.n_kv * c.hd), false);
                enc = seg.mark("products");
                let at = Bp { lbase: (slot * self.ks + l.nth * c.n_kv * self.n_ctx * c.hd) as u32, f0: l.qn, f1: l.kn, ..b };
                self.bset(enc, "aprep_b", &at, &[(1, &w.qg), (2, &w.kv), (3, &self.f), (4, &w.qr), (5, &self.keys), (6, &self.vals), (7, &w.turn), (8, &w.ri)]);
                if !own {
                    enc.set_buffer(7, Some(&w.turn), (slot * self.n_ctx * c.n_rot * 4) as u64);
                }
                enc.dispatch_thread_groups(size((c.n_head + c.n_kv) as u64, ntu), size(c.hd as u64, 1));
                enc = seg.mark("aprep_b");
                if grouped && std::env::var("KGPU_ATT").map_or(true, |v| v != "0") {
                    // Many tokens: a head's scores for all of them are one product (keys x questions), their
                    // mixing another (shares x values), with the shares made between the two. Keys past a token's
                    // own position are worked out and then given no share.
                    // Every head has its own stretch of the scores (BATCH tokens' worth), so the heads' orders
                    // do not wait for each other.
                    let seen = (pos0 + nt).next_multiple_of(32);
                    let per = BATCH * self.n_ctx.min(SCORES);
                    // (a token's stretch of a head's scores is as long as the tokens the batch sees)
                    let stride = seen.next_multiple_of(64);
                    assert!(c.n_head * per <= u32::MAX as usize && nt * stride <= per, "a batch of more tokens than `batch_most`");
                    let kv = |h: usize| at.lbase + ((h / (c.n_head / c.n_kv)) * self.n_ctx * c.hd) as u32;
                    for h in 0..c.n_head {
                        let p = Bp { ty: 2, rows: seen as u32, cols: c.hd as u32, wbase: kv(h), xs: hs as u32, xoff: (h * c.hd) as u32, ys: stride as u32, yoff: (h * per) as u32, ..b };
                        self.gemm_go(enc, &p, (&self.keys, 0), &self.keys, &w.qr, &w.sc, 1);
                        enc = if h + 1 < c.n_head { seg.join("attention's products") } else { seg.mark("attention's products") };
                    }
                    self.bset(enc, "attsm_b", &Bp { xs: stride as u32, ys: per as u32, cols: seen as u32, ..b }, &[(1, &w.sc)]);
                    enc.dispatch_thread_groups(size(ntu, c.n_head as u64), size(1024, 1));
                    enc = seg.mark("attsm_b");
                    for h in 0..c.n_head {
                        let p = Bp { ty: 3, rows: c.hd as u32, cols: seen as u32, wbase: kv(h), padz: c.hd as u32, xs: stride as u32, xoff: (h * per) as u32, ys: hs as u32, yoff: (h * c.hd) as u32, ..b };
                        self.gemm_go(enc, &p, (&self.vals, 0), &self.vals, &w.sc, &w.mixed, 1);
                        enc = if h + 1 < c.n_head { seg.join("attention's products") } else { seg.mark("attention's products") };
                    }
                    self.bset(enc, "attgate_b", &b, &[(1, &w.mixed), (2, &w.qg)]);
                    enc.dispatch_threads(size(hs as u64, ntu), size(64, 1));
                    enc = seg.mark("attgate_b");
                } else if rows.map_or(pos0 + nt, |r| r.iter().map(|x| x.1 + 1).max().unwrap()) > self.long_from() {
                    let most = rows.map_or(pos0 + nt, |r| r.iter().map(|x| x.1 + 1).max().unwrap());
                    self.attend_long(enc, &at, most, &w.qr, &w.mixed, &w.qg, true);
                    enc = seg.mark("attend_b");
                } else {
                    self.bset(enc, "attend_b", &at, &[(1, &w.qr), (2, &self.keys), (3, &self.vals), (4, &w.mixed), (5, &w.qg), (6, &w.ri)]);
                    enc.dispatch_thread_groups(size(c.n_head as u64, ntu), size(1024, 1));
                    enc = seg.mark("attend_b");
                }
                if self.halve(enc, &w.mixed, nt * hs) {
                    enc = seg.mark("half_b");
                }
                if self.direct() {
                    self.gemm(enc, &b, Some(&l.out), none, (&w.mixed, hs), (&w.h, d, 0), false);
                    enc = seg.mark("products");
                } else {
                    self.gemm(enc, &b, Some(&l.out), none, (&w.mixed, hs), (&w.x, d, 0), true);
                    enc = seg.mark("products");
                }
            }
            // the feed-forward
            // (where the way out was left in h, it is added to x here)
            self.norm_b(enc, &b, l.norm2, self.direct());
            enc = seg.mark("norm_b");
            if self.halve(enc, &w.h, nt * d) {
                enc = seg.mark("half_b");
            }
            let early = grouped && self.direct();
            self.gemm(enc, &b, None, (l.router, c.n_exp, d), (&w.h, d), (&w.rt, RT, 0), false);
            enc = seg.join("products");
            self.bset(enc, "shgate_b", &Bp { f1: l.shgate, ys: RT as u32, ..b }, &[(1, &self.f), (2, &w.h), (3, &w.rt)]);
            self.brows(enc, nt);
            if early {
                let (ff, per) = (c.ff_exp, (c.n_used + 1) * c.ff_exp);
                enc = seg.join("shgate_b");
                self.gemm_x(enc, &b, &l.gs, ff, false, (&w.h, d, 0), (&w.g, per, ff));
                enc = seg.join("experts: gate, shared");
                self.gemm_x(enc, &b, &l.us, ff, false, (&w.h, d, 0), (&w.u, per, ff));
                enc = seg.mark("experts: up, shared");
            } else {
                enc = seg.mark("shgate_b");
            }
            self.bset(enc, "route2_b", &Bp { xs: RT as u32, ..b }, &[(1, &w.rt), (2, &w.sel), (3, &w.sw)]);
            enc.dispatch_thread_groups(size(ntu, 1), size(1024, 1));
            enc = seg.mark("route2_b");
            if grouped && self.direct() {
                // the picks in the experts' order, their vectors gathered so; then every expert's matrices once,
                // for all who picked it, read and written in place
                let (ff, per, picks) = (c.ff_exp, (c.n_used + 1) * c.ff_exp, (nt * c.n_used) as u64);
                self.lists_x(enc, &b);
                enc = seg.mark("lists_x");
                self.gather(enc, &b);
                enc = seg.mark("gather_b");
                self.listed(enc, &b, &l.ge, ff, (&w.hx, d), (&w.gx, ff));
                enc = seg.join("experts: gate, listed");
                self.listed(enc, &b, &l.ue, ff, (&w.hx, d), (&w.ux, ff));
                enc = seg.mark("experts: up, listed");
                let (kx, ks, ax, a_s) = if self.half { ("silu_mul_xh", "silu_mul_sh", &w.actxh, &w.acth) } else { ("silu_mul_x", "silu_mul_s", &w.actx, &w.act) };
                self.bset(enc, kx, &b, &[(1, &w.gx), (2, &w.ux), (3, ax)]);
                enc.dispatch_threads(size(picks * ff as u64, 1), size(64, 1));
                enc = seg.join("silu_mul_b");
                self.bset(enc, ks, &b, &[(1, &w.g), (2, &w.u), (3, a_s)]);
                enc.dispatch_threads(size(ff as u64, ntu), size(64, 1));
                enc = seg.mark("silu_mul_b");
                self.listed(enc, &b, &l.de, d, (&w.actx, ff), (&w.doutx, d));
                enc = seg.join("experts: down, listed");
                self.gemm_x(enc, &b, &l.ds, d, false, (&w.act, per, ff), (&w.dout, (c.n_used + 1) * d, d));
                enc = seg.mark("experts: down, shared");
                self.bset(enc, "slotsum_x", &Bp { ys: RT as u32, ..b }, &[(1, &w.dout), (2, &w.sw), (3, &w.rt), (4, &w.x), (5, &w.doutx), (6, &w.pos)]);
                enc.dispatch_threads(size(d as u64, ntu), size(64, 1));
                enc = seg.mark("slotsum_b");
            } else if grouped {
                // who picked which expert; then every expert's matrices once, for all who picked it
                let (ff, per) = (c.ff_exp, (c.n_used + 1) * c.ff_exp);
                enc.set_compute_pipeline_state(&self.k["clear_b"]);
                enc.set_buffer(1, Some(&w.cnt), 0);
                enc.dispatch_threads(size(256, 1), size(64, 1));
                enc = seg.mark("clear_b");
                self.bset(enc, "group_b", &b, &[(1, &w.sel), (2, &w.cnt), (3, &w.list)]);
                enc.dispatch_threads(size(c.n_used as u64, ntu), size(c.n_used as u64, 1));
                enc = seg.mark("group_b");
                self.bset(enc, "tiles_b", &Bp { pady: self.across() as u32, ..b }, &[(1, &w.cnt), (2, &w.table)]);
                enc.dispatch_thread_groups(size(1, 1), size(256, 1));
                enc = seg.mark("tiles_b");
                if prof && std::env::var("KGPU_FILL").is_ok() {
                    // how full the experts' squares are (the lists are made by now: each order was waited for)
                    let cnt = unsafe { std::slice::from_raw_parts(w.cnt.contents() as *const u32, 257) };
                    let mut n = [0usize; 6]; // squares; with 1-3, 4-8, 9-16, 17-31, 32 vectors
                    for e in 0..256 {
                        let mut left = cnt[e] as usize;
                        while left > 0 {
                            let v = left.min(32);
                            n[0] += 1;
                            n[match v { 1..=3 => 1, 4..=8 => 2, 9..=16 => 3, 17..=31 => 4, _ => 5 }] += 1;
                            left -= v;
                        }
                    }
                    eprintln!("   squares {:4} (table says {:4}): with 1-3 vectors {:3}, 4-8 {:3}, 9-16 {:3}, 17-31 {:3}, full {:3}; experts picked {:3}", n[0], cnt[256], n[1], n[2], n[3], n[4], n[5], (0..256).filter(|e| cnt[*e] > 0).count());
                }
                self.gemm_x(enc, &b, &l.ge, ff, true, (&w.h, d, 0), (&w.g, per, ff));
                enc = seg.mark("experts: gate, listed");
                self.gemm_x(enc, &b, &l.ue, ff, true, (&w.h, d, 0), (&w.u, per, ff));
                enc = seg.mark("experts: up, listed");
                self.gemm_x(enc, &b, &l.gs, ff, false, (&w.h, d, 0), (&w.g, per, ff));
                enc = seg.mark("experts: gate, shared");
                self.gemm_x(enc, &b, &l.us, ff, false, (&w.h, d, 0), (&w.u, per, ff));
                enc = seg.mark("experts: up, shared");
                self.bset(enc, "silu_mul_b", &b, &[(1, &w.g), (2, &w.u), (3, &w.act)]);
                enc.dispatch_threads(size((nt * per) as u64, 1), size(64, 1));
                enc = seg.mark("silu_mul_b");
                self.gemm_x(enc, &b, &l.de, d, true, (&w.act, per, ff), (&w.dout, (c.n_used + 1) * d, d));
                enc = seg.mark("experts: down, listed");
                self.gemm_x(enc, &b, &l.ds, d, false, (&w.act, per, ff), (&w.dout, (c.n_used + 1) * d, d));
                enc = seg.mark("experts: down, shared");
                self.bset(enc, "slotsum_b", &Bp { ys: RT as u32, ..b }, &[(1, &w.dout), (2, &w.sw), (3, &w.rt), (4, &w.x)]);
                enc.dispatch_threads(size(d as u64, ntu), size(64, 1));
                enc = seg.mark("slotsum_b");
            } else {
                // each token's experts by themselves, a row to 32 threads
                self.bset(enc, "gateup_b", &b, &[(1, &l.ge.buf), (2, &l.ge.buf), (3, &l.ue.buf), (4, &l.ue.buf), (5, &l.gs.buf), (6, &l.gs.buf), (7, &l.us.buf), (8, &l.us.buf), (9, &w.h), (10, &w.sel), (11, &w.act)]);
                for (i, t) in [&l.ge, &l.ue, &l.gs, &l.us].into_iter().enumerate() {
                    crate::ornith_gpu::Ornith::at(enc, t, 1 + 2 * i as u64);
                }
                self.brows(enc, nt * (c.n_used + 1) * c.ff_exp);
                enc = seg.mark("gateup_b");
                let p = Bp { ty: l.de.ty, ty2: l.ds.ty, xs: d as u32, ys: RT as u32, ..b };
                self.bset(enc, "down_b", &p, &[(1, &l.de.buf), (2, &l.de.buf), (3, &l.ds.buf), (4, &l.ds.buf), (5, &w.act), (6, &w.sel), (7, &w.sw), (8, &w.rt), (9, &w.x)]);
                crate::ornith_gpu::Ornith::at(enc, &l.de, 1);
                crate::ornith_gpu::Ornith::at(enc, &l.ds, 3);
                self.brows(enc, nt * d);
                enc = seg.mark("down_b");
            }
        }
        if !own && !few && !head && self.nextn.is_some() {
            // what the last layer left at each of the tokens, kept in its row for the head that guesses ahead
            self.bset(enc, "norm_b", &Bp { f0: self.out_norm, xs: d as u32, ys: d as u32, ..b }, &[(1, &w.x), (2, &self.f), (3, &self.hid)]);
            enc.set_buffer(3, Some(&self.hid), (self.hrow(slot, pos0) * 4) as u64);
            enc.dispatch_thread_groups(size(ntu, 1), size(1024, 1));
            enc = seg.mark("norm_b");
        }
        if few {
            // what the last layer left at each of the tokens, kept in its row; then what may follow each
            let at = self.hrow(slot, pos0);
            self.bset(enc, "norm_b", &Bp { f0: self.out_norm, xs: d as u32, ys: d as u32, ..b }, &[(1, &w.x), (2, &self.f), (3, &self.hid)]);
            enc.set_buffer(3, Some(&self.hid), (at * 4) as u64);
            enc.dispatch_thread_groups(size(ntu, 1), size(1024, 1));
            enc = seg.mark("norm_b");
            self.gemm(enc, &Bp { xoff: at as u32, ..b }, Some(&self.output), (0, 0, 0), (&self.hid, d), (&w.logits, c.n_vocab, 0), false);
            enc = seg.mark("products");
        }
        if own {
            // what may follow each conversation's token
            self.norm_b(enc, &b, self.out_norm, false);
            enc = seg.mark("norm_b");
            if self.nextn.is_some() {
                self.bset(enc, "hkeep_b", &Bp { cols: (self.n_ctx + 1) as u32, ..b }, &[(1, &w.h), (2, &self.hid), (3, &w.ri)]);
                enc.dispatch_threads(size(d as u64, ntu), size(64, 1));
                enc = seg.join("norm_b");
            }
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
    /// `pre`: orders of the caller's own, written into the same command buffer before the batch's.
    fn new(queue: &'a CommandQueue, prof: bool, pre: Option<&dyn Fn(&CommandBufferRef)>) -> Seg<'a> {
        crate::ornith_gpu::used();
        let cb = queue.new_command_buffer();
        if let Some(f) = pre {
            f(cb);
        }
        Seg { queue, cb, enc: crate::ornith_gpu::encoder(cb), times: prof.then(Vec::new), t: std::time::Instant::now() }
    }

    fn send(&self) {
        self.enc.end_encoding();
        self.cb.commit();
        self.cb.wait_until_completed();
        assert!(self.cb.status() == MTLCommandBufferStatus::Completed, "the graphics processor did not finish its orders");
    }

    /// An order has been written that the next one does not wait for: neither reads what the other writes.
    fn join(&mut self, name: &'static str) -> &'a ComputeCommandEncoderRef {
        if self.times.is_some() {
            return self.mark(name);
        }
        self.enc
    }

    /// An order has been written; where the next one is to be written.
    fn mark(&mut self, name: &'static str) -> &'a ComputeCommandEncoderRef {
        crate::ornith_gpu::wall(self.enc);
        if self.times.is_some() {
            self.send();
            let s = self.t.elapsed().as_secs_f64();
            self.times.as_mut().unwrap().push((name, s));
            self.cb = self.queue.new_command_buffer();
            self.enc = crate::ornith_gpu::encoder(self.cb);
            self.t = std::time::Instant::now();
        }
        self.enc
    }

    fn finish(self) -> Vec<(&'static str, f64)> {
        self.send();
        self.times.unwrap_or_default()
    }
}

impl Ornith {
    /// For timing only (`kgpu <gguf> xbench`): the first layer's experts' gate matrices times made-up vectors,
    /// as one plain matrix and through lists of several shapes, each five times in one go, the best of three.
    pub fn bench_experts(&self) {
        let (c, w) = (&self.c, &self.batch);
        let l = &self.layers[0];
        let (d, ff, per) = (c.d, c.ff_exp, (c.n_used + 1) * c.ff_exp);
        // SAFETY: the buffers have room for BATCH tokens, and the graphics processor is not at work
        let h = unsafe { std::slice::from_raw_parts_mut(w.h.contents() as *mut f32, BATCH * d) };
        for (i, v) in h.iter_mut().enumerate() {
            *v = (i.wrapping_mul(2654435761) % 1000) as f32 / 1000.0 - 0.5;
        }
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.halve(enc, &w.h, BATCH * d);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        });
        let time = |name: &str, madds: f64, f: &dyn Fn(&ComputeCommandEncoderRef)| {
            let mut best = f64::MAX;
            for _ in 0..3 {
                objc::rc::autoreleasepool(|| {
                    let cb = self.queue.new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    for _ in 0..5 {
                        f(enc);
                    }
                    enc.end_encoding();
                    let t = std::time::Instant::now();
                    cb.commit();
                    cb.wait_until_completed();
                    best = best.min(t.elapsed().as_secs_f64() / 5.0);
                });
            }
            println!("{:74} {:7.2} ms {:6.0} thousand million multiply-adds a second", name, best * 1e3, madds / best / 1e9);
        };
        let per_pick = (ff * d) as f64;
        // one plain matrix: the first eight experts' rows, every token through all of them (full squares, each
        // row read by every 32 tokens)
        for (ex, nt) in [(8usize, 1024usize), (8, 1602), (8, 474), (8, 200), (1, 1602), (1, 474), (1, 200), (1, 100)] {
            let p = Bp { ty: l.ge.ty, rows: (ex * ff) as u32, cols: d as u32, xs: d as u32, ys: per as u32, ..self.bp(0, nt) };
            time(&format!("plain, {ex} experts' rows as one matrix, {nt} tokens"), nt as f64 * ex as f64 * per_pick, &|enc| self.gemm_go(enc, &p, (&l.ge.buf, l.ge.off), &self.f, &w.h, &w.g, 1));
        }
        if std::env::var("KGPU_PLAIN").is_ok() {
            return;
        }
        let lists = |nt: usize, pick: &dyn Fn(usize, usize) -> u32| -> (usize, usize) {
            let sel = unsafe { std::slice::from_raw_parts_mut(w.sel.contents() as *mut u32, BATCH * 16) };
            for t in 0..nt {
                for s in 0..c.n_used {
                    sel[t * 16 + s] = pick(t, s);
                }
            }
            let b = self.bp(0, nt);
            objc::rc::autoreleasepool(|| {
                let cb = self.queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&self.k["clear_b"]);
                enc.set_buffer(1, Some(&w.cnt), 0);
                enc.dispatch_threads(size(256, 1), size(64, 1));
                self.bset(enc, "group_b", &b, &[(1, &w.sel), (2, &w.cnt), (3, &w.list)]);
                enc.dispatch_threads(size(c.n_used as u64, nt as u64), size(c.n_used as u64, 1));
                self.bset(enc, "tiles_b", &Bp { pady: self.across() as u32, ..b }, &[(1, &w.cnt), (2, &w.table)]);
                enc.dispatch_thread_groups(size(1, 1), size(256, 1));
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            });
            let cnt = unsafe { std::slice::from_raw_parts(w.cnt.contents() as *const u32, 257) };
            (cnt[256] as usize, (0..256).filter(|e| cnt[*e] > 0).count())
        };
        let listed = |what: &str, nt: usize, pick: &dyn Fn(usize, usize) -> u32| {
            let (squares, experts) = lists(nt, pick);
            let b = self.bp(0, nt);
            time(&format!("lists, {what}: {nt} tokens, {squares} squares of {experts} experts"), (nt * c.n_used) as f64 * per_pick, &|enc| self.gemm_x(enc, &b, &l.ge, ff, true, (&w.h, d, 0), (&w.g, per, ff)));
        };
        let n = c.n_used;
        listed("every expert 32 vectors", 1024, &|t, s| ((t * n + s) % 256) as u32);
        listed("every expert 64 vectors", 2048, &|t, s| ((t * n + s) % 256) as u32);
        listed("every expert 16 vectors", 512, &|t, s| ((t * n + s) % 256) as u32);
        listed("every expert 8 vectors", 256, &|t, s| ((t * n + s) % 256) as u32);
        listed("every expert 3 vectors", 96, &|t, s| ((t * n + s) % 256) as u32);
        listed("every expert 1 vector", 32, &|t, s| ((t * n + s) % 256) as u32);
        listed("32 experts only, 400 vectors each", 1600, &|t, s| ((t * n + s) % 32) as u32);
        // picks as a real question's fall: unevenly (a token's eight among 256, some experts liked more)
        let uneven = |t: usize, s: usize| -> u32 {
            let r = (t as u64 * 8 + s as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15) >> 40;
            let u = (r % 65536) as f64 / 65536.0;
            (((u * u) * 31.0) as u32 * 8 + s as u32) % 256
        };
        listed("unevenly, as a question's", 1602, &uneven);
        if !self.direct() {
            return;
        }
        let in_place = |what: &str, nt: usize, pick: &dyn Fn(usize, usize) -> u32| {
            let sel = unsafe { std::slice::from_raw_parts_mut(w.sel.contents() as *mut u32, BATCH * 16) };
            for t in 0..nt {
                for s in 0..c.n_used {
                    sel[t * 16 + s] = pick(t, s);
                }
            }
            let b = self.bp(0, nt);
            objc::rc::autoreleasepool(|| {
                let cb = self.queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                self.lists_x(enc, &b);
                self.gather(enc, &b);
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            });
            let runs = unsafe { std::slice::from_raw_parts(w.runs.contents() as *const u32, 4) };
            let said: Vec<String> = self.widths().iter().enumerate().map(|(k, (wide, _))| format!("{} of {wide}", runs[k])).collect();
            time(&format!("in place, {what}: {nt} tokens, runs: {}", said.join(", ")), (nt * c.n_used) as f64 * per_pick, &|enc| self.listed(enc, &b, &l.ge, ff, (&w.hx, d), (&w.gx, ff)));
        };
        in_place("every expert 32 vectors", 1024, &|t, s| ((t * n + s) % 256) as u32);
        in_place("every expert 64 vectors", 2048, &|t, s| ((t * n + s) % 256) as u32);
        in_place("every expert 16 vectors", 512, &|t, s| ((t * n + s) % 256) as u32);
        in_place("every expert 3 vectors", 96, &|t, s| ((t * n + s) % 256) as u32);
        in_place("every expert 1 vector", 32, &|t, s| ((t * n + s) % 256) as u32);
        in_place("32 experts only, 400 vectors each", 1600, &|t, s| ((t * n + s) % 32) as u32);
        in_place("unevenly, as a question's", 1602, &uneven);
    }
}
