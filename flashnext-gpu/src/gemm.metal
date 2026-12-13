// ---- a prompt's dense products with Metal 4's matrix products (what an M5 has units of its own for; the way is
// kinMetal's gemm_d, after llama.cpp's Metal 4 product): a matrix times the vectors of many tokens. A group of
// 128 threads has 64 rows and NRB of the tokens. The row is gone along 32 numbers at a time: each thread makes 16
// of its row's weights numbers and puts them where all of the group can read them, and the group multiplies the
// 64 x 32 weights with the tokens' 32 numbers each, read where they lie; the results are written where they
// belong by the product itself. The sums are 32-bit floats and so are the numbers multiplied: a result is the
// one `mvnb` gives but for the order of its sums (the last bits).
// Compiled by itself (gpu.rs), after kernels.metal, and only where the system has these products.

// A kernel made for one kind of weight (gpu.rs builds one for each kind it meets, the kind given as this
// constant): the kind is then known where the program is built, and `w16` is that kind's few lines with nothing
// to decide in the loop. // (0xFFFF: no one kind, the order's own.)
constant uint KIND_C [[function_constant(0)]];
#define KIND_OF(k) (KIND_C != 0xFFFFu ? KIND_C : (k))

struct GD {
    uint kind, rows, rowb, cols;     // the matrix: its kind, rows, bytes to a row, numbers to a row (a multiple of 32)
    uint nt, xoff, xs, ooff;         // tokens; where the first one's vector begins and how far apart they lie; where the first result begins
    uint os, kper, pad1, pad2;       // how far apart the tokens' results lie (all in floats); kper: a row's numbers each group of a split takes (0: no split)
};

// 16 weights of a row, from its number k (a multiple of 16), as the numbers they stand for: what kernels.metal's
// `unit` multiplies by, a weight at a time (the same bytes read the same way).
static inline void w16(uint kind, const device uchar *W, ulong row, uint k, thread float4 *w) {
    switch (kind) {
        case 12: case 13: {
            ulong blk = row + (k / 256) * (kind == 12 ? 144u : 176u);
            uint j = k & 255u, run = j / 32, l0 = j & 31u;
            float sc, m;
            scale_min(W + blk + 4, run, sc, m);
            float d = half_at(W, blk) * sc, mn = half_at(W, blk + 2) * m;
            ulong qs = blk + (kind == 12 ? 16 : 48) + (run / 2) * 32 + l0;
            for (uint i = 0; i < 4; i++) {
                uint v = rd32(W, qs + 4 * i);
                uint q = ((run & 1u) ? (v >> 4) : v) & 0x0F0F0F0Fu;
                if (kind == 13) q |= ((rd32(W, blk + 16 + l0 + 4 * i) >> run) & 0x01010101u) << 4;
                w[i] = d * float4(as_type<uchar4>(q)) - mn;
            }
            return;
        }
        case 14: {
            ulong blk = row + (k / 256) * 210;
            uint j = k & 255u, n = j / 128, p0 = j & 127u, qd = p0 / 32, lh = (p0 & 31u) / 16;
            ulong ql = blk + n * 64 + (qd & 1u) * 32 + lh * 16, qh = blk + 128 + n * 32 + lh * 16;
            float s = half_at(W, blk + 208) * float(as_type<char>(W[blk + 192 + n * 8 + lh + 2 * qd]));
            for (uint i = 0; i < 4; i++) {
                uint a = rd32(W, ql + 4 * i), h = rd32(W, qh + 4 * i);
                uint q = (((qd & 2u) ? (a >> 4) : a) & 0x0F0F0F0Fu) | (((h >> (2 * qd)) & 0x03030303u) << 4);
                w[i] = s * (float4(as_type<uchar4>(q)) - 32.0f);
            }
            return;
        }
        case 23: case 20: {
            ulong qs;
            float s;
            if (kind == 23) {
                ulong blk = row + (k / 256) * 136;
                uint ib = (k & 255u) / 32;
                uint sh = uint(*(const device ushort *)(W + blk + 2)), sl = W[blk + 4 + ib / 2];
                uint ls = ((sl >> (4 * (ib & 1u))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
                s = half_at(W, blk) * float(int(ls) - 32);
                qs = blk + 8 + 16 * ib;
            } else {
                ulong blk = row + ulong(k / 32) * 18;
                s = half_at(W, blk);
                qs = blk + 2;
            }
            bool hi = (k & 16u) != 0u;
            for (uint i = 0; i < 4; i++) {
                uint v = rd32(W, qs + 4 * i);
                w[i] = s * kv4((hi ? (v >> 4) : v) & 0x0F0F0F0Fu);
            }
            return;
        }
        case 18: {
            // (the experts' kinds, as kernels.metal's unit_iq3xxs / unit_iq3s / unit_iq2s / unit_q2 read them)
            ulong blk = row + (k / 256) * 98;
            uint ib = (k & 255u) / 32, l0 = (k & 16u) ? 2u : 0u;
            uint aux = rd32(W, blk + 66 + 4 * ib);
            const device uchar *qs = W + blk + 2 + 8 * ib;
            float s = half_at(W, blk) * (0.5f + float(aux >> 28)) * 0.5f;
            for (uint j = 0; j < 2; j++) {
                uint l = l0 + j, s7 = (aux >> (7 * l)) & 127u;
                uint sg = s7 | ((popcount(s7) & 1u) << 7);
                w[2 * j] = s * float4(as_type<uchar4>(G3XXS[qs[2 * l]])) * sgn4(sg);
                w[2 * j + 1] = s * float4(as_type<uchar4>(G3XXS[qs[2 * l + 1]])) * sgn4(sg >> 4);
            }
            return;
        }
        case 21: {
            ulong blk = row + (k / 256) * 110;
            uint ib = (k & 255u) / 32, l0 = (k & 16u) ? 2u : 0u;
            const device uchar *qs = W + blk + 2 + 8 * ib;
            const device uchar *sgs = W + blk + 74 + 4 * ib;
            uint qh = W[blk + 66 + ib], scb = W[blk + 106 + ib / 2];
            uint sc = (ib & 1u) ? (scb >> 4) : (scb & 0xFu);
            float s = half_at(W, blk) * float(1 + 2 * int(sc));
            for (uint j = 0; j < 2; j++) {
                uint l = l0 + j;
                uint i1 = uint(qs[2 * l]) | ((qh << (8 - 2 * l)) & 256u), i2 = uint(qs[2 * l + 1]) | ((qh << (7 - 2 * l)) & 256u);
                uint sg = sgs[l];
                w[2 * j] = s * float4(as_type<uchar4>(G3S[i1])) * sgn4(sg);
                w[2 * j + 1] = s * float4(as_type<uchar4>(G3S[i2])) * sgn4(sg >> 4);
            }
            return;
        }
        case 22: {
            ulong blk = row + (k / 256) * 82;
            uint ib = (k & 255u) / 32, l0 = (k & 16u) ? 2u : 0u;
            const device uchar *qs = W + blk + 2 + 4 * ib;
            const device uchar *sgs = W + blk + 34 + 4 * ib;
            uint qh = W[blk + 66 + ib], scb = W[blk + 74 + ib];
            float s = half_at(W, blk) * 0.25f * (0.5f + float(l0 ? (scb >> 4) : (scb & 0xFu)));
            for (uint j = 0; j < 2; j++) {
                uint l = l0 + j;
                uint at = uint(qs[l]) | ((qh << (8 - 2 * l)) & 0x300u);
                uint sg = sgs[l];
                w[2 * j] = s * float4(as_type<uchar4>(G2S[2 * at])) * sgn4(sg);
                w[2 * j + 1] = s * float4(as_type<uchar4>(G2S[2 * at + 1])) * sgn4(sg >> 4);
            }
            return;
        }
        case 16: {
            ulong blk = row + (k / 256) * 66;
            uint ib = (k & 255u) / 32, l0 = (k & 16u) ? 2u : 0u;
            uint a0 = rd32(W, blk + 2 + 8 * ib), a1 = rd32(W, blk + 6 + 8 * ib);
            float s = half_at(W, blk) * (0.5f + float(a1 >> 28)) * 0.25f;
            for (uint j = 0; j < 2; j++) {
                uint l = l0 + j, at = (a0 >> (8 * l)) & 255u, s7 = (a1 >> (7 * l)) & 127u;
                uint sg = s7 | ((popcount(s7) & 1u) << 7);
                w[2 * j] = s * float4(as_type<uchar4>(G2XXS[2 * at])) * sgn4(sg);
                w[2 * j + 1] = s * float4(as_type<uchar4>(G2XXS[2 * at + 1])) * sgn4(sg >> 4);
            }
            return;
        }
        case 17: {
            ulong blk = row + (k / 256) * 74;
            uint ib = (k & 255u) / 32, l0 = (k & 16u) ? 2u : 0u;
            const device ushort *qs = (const device ushort *)(W + blk + 2 + 8 * ib);
            uint scb = W[blk + 66 + ib];
            float s = half_at(W, blk) * 0.25f * (0.5f + float(l0 ? (scb >> 4) : (scb & 0xFu)));
            for (uint j = 0; j < 2; j++) {
                uint q = qs[l0 + j], at = q & 511u, s7 = q >> 9;
                uint sg = s7 | ((popcount(s7) & 1u) << 7);
                w[2 * j] = s * float4(as_type<uchar4>(G2XS[2 * at])) * sgn4(sg);
                w[2 * j + 1] = s * float4(as_type<uchar4>(G2XS[2 * at + 1])) * sgn4(sg >> 4);
            }
            return;
        }
        case 29: {
            ulong blk = row + (k / 256) * 56;
            uint ib = (k & 255u) / 32, l0 = (k & 16u) ? 2u : 0u;
            uint h = W[blk + 32 + 2 * ib + (l0 ? 1u : 0u)];
            uint sc = uint(*(const device ushort *)(W + blk + 48 + 2 * (ib / 2))) >> (6 * (ib & 1u) + (l0 ? 3u : 0u));
            float s = iq1m_d(W, blk) * float(2 * (sc & 7u) + 1);
            const device uchar *qs = W + blk + 4 * ib + l0;
            for (uint j = 0; j < 2; j++) {
                uint at = uint(qs[j]) | ((h << (j == 0 ? 8u : 4u)) & 0x700u);
                float dl = (h & (j == 0 ? 0x08u : 0x80u)) ? -0.125f : 0.125f;
                w[2 * j] = s * (float4(as_type<char4>(G1S[2 * at])) + dl);
                w[2 * j + 1] = s * (float4(as_type<char4>(G1S[2 * at + 1])) + dl);
            }
            return;
        }
        case 42: {
            ulong blk = row + ulong(k / 64) * 18;
            float s = half_at(W, blk);
            uint v = rd32(W, blk + 2 + (k & 63u) / 4);
            for (uint i = 0; i < 4; i++) {
                uint by = (v >> (8 * i)) & 0xFFu;
                w[i] = s * (float4((uint4(by) >> uint4(0u, 2u, 4u, 6u)) & uint4(3u)) - 1.0f);
            }
            return;
        }
        case 8: {
            ulong blk = row + ulong(k / 32) * 34;
            float s = half_at(W, blk);
            ulong q = blk + 2 + (k & 16u);
            for (uint i = 0; i < 4; i++) w[i] = s * float4(as_type<char4>(rd32(W, q + 4 * i)));
            return;
        }
        default: {
            const device ushort *p = (const device ushort *)(W + row + ulong(k) * 2);
            for (uint i = 0; i < 4; i++) w[i] = as_type<float4>(uint4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]) << 16);
            return;
        }
    }
}

// T: what the weights and the vectors are multiplied as. float, or half: an M5 has units of its own for 16-bit
// products (used only when both sides are half, so the vectors are given as a 16-bit copy, `tohalf`), several
// times quicker and less exact: a result moves by a hundredth or so, as it does in every engine that multiplies
// so on these chips (llama.cpp's Metal 4 product, kinMetal's for ornith). The sums are 32-bit either way.
template <typename T, int NRB>
static inline void gemm_d(constant GD &p, const device uchar *W, device T *x, device float *y, uint3 tg, ushort t, threadgroup T *sa) {
    constexpr int NRA = 64, NK = 32;
    uint col0 = tg.x * NRB, row0 = tg.y * NRA;
    if (col0 >= p.nt || row0 >= p.rows) return;
    uint rmine = t / 2, rpart = (t % 2) * 16;   // this thread's row of the 64, and its 16 of the 32 weights
    bool rlive = row0 + rmine < p.rows;
    ulong row = ulong(row0 + rmine) * p.rowb;
    int tileM = min(NRA, int(p.rows - row0)), tileN = min(NRB, int(p.nt - col0));
    device T *xb = x + p.xoff + col0 * p.xs;
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA));
    auto tB0 = tensor(xb, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, int(p.xs)}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    // (a split: this group's part of the row, tg.z of them; its sums to the parts' room, where `ksum` adds them)
    uint kb = p.kper != 0u ? tg.z * p.kper : 0u, ke = p.kper != 0u ? min(p.cols, kb + p.kper) : p.cols;
    for (uint k0 = kb; k0 < ke; k0 += NK) {
        float4 w[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        if (rlive) w16(KIND_OF(p.kind), W, row, k0 + rpart, w);
        threadgroup T *a = sa + rmine * NK + rpart;
        for (uint i = 0; i < 4; i++) {
            a[4 * i] = T(w[i].x); a[4 * i + 1] = T(w[i].y); a[4 * i + 2] = T(w[i].z); a[4 * i + 3] = T(w[i].w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBv = tensor(xb + k0, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, int(p.xs)}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.kper != 0u) {
        device float *yp = y + (ulong(tg.z) * p.nt + col0) * p.rows + row0;
        auto tP = tensor(yp, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, int(p.rows)}));
        cT.store(tP);
        return;
    }
    device float *yb = y + p.ooff + col0 * p.os + row0;
    auto tD = tensor(yb, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, int(p.os)}));
    cT.store(tD);
}

#define GEMM_D(NAME, T, NRB) \
kernel void NAME(constant GD &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *W [[buffer(1)]], \
                 device T *x [[buffer(2)]], device float *y [[buffer(3)]], \
                 uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) { \
    threadgroup T sa[2048]; \
    if (flag[0] != 0u) return; \
    gemm_d<T, NRB>(p, W, x, y, tg, t, sa); \
}
GEMM_D(gemm_d32, float, 32)
GEMM_D(gemm_d64, float, 64)
GEMM_D(gemm_d32h, half, 32)
GEMM_D(gemm_d64h, half, 64)
GEMM_D(gemm_d128h, half, 128)

// a split product's parts added: for each token and row, the sum of its `splits` parts, where the product's result belongs
struct KS { uint rows, nt, splits, ooff, os, pad0, pad1, pad2; };
kernel void ksum(constant KS &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *part [[buffer(1)]], device float *y [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u || i >= p.rows * p.nt) return;
    uint tk = i / p.rows, r = i % p.rows;
    float s = 0.0f;
    for (uint z = 0; z < p.splits; z++) s += part[(ulong(z) * p.nt + tk) * p.rows + r];
    y[p.ooff + ulong(tk) * p.os + r] = s;
}

// the 16-bit copy of floats that a 16-bit product reads: n of them, from xoff on
struct TH { uint n, xoff, pad0, pad1; };
kernel void tohalf(constant TH &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *x [[buffer(1)]], device half *xh [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;
    if (i < p.n) xh[p.xoff + i] = half(x[p.xoff + i]);
}

// ---- the routed experts of a prompt, all of a layer's in one order: a tile is up to NRB of the tokens that picked
// one expert (their vectors laid side by side by `egather`), and says where that expert's three matrices lie in
// the arena. A group of threads takes a tile and 64 rows, as `gemm_d` takes NRB tokens and 64 rows. (That the
// experts' products are best laid out as tiles of one expert each is how kinMetal's batch and Strata's moe_mm
// have it; the code is this file's own gemm_d with the matrix found by the tile.)
struct GE {
    uint kind, rows, rowb, cols;     // the part's kind, rows, bytes to a row, numbers to a row
    uint xs, os, ooff, part;         // floats from one entry's vector to the next (in, out); where in an entry's room the result begins; 0 gate, 1 up, 2 down
};
struct Tile {
    ulong off[3];                    // where the expert's gate, up and down begin in the arena
    uint start, cnt;                 // its entries: the first, and how many (NRB at most)
};
template <typename T, int NRB>
static inline void gemm_e(constant GE &p, const device uchar *A, const device Tile *tiles, device T *x, device float *y, uint3 tg, ushort t, threadgroup T *sa) {
    constexpr int NRA = 64, NK = 32;
    Tile tl = tiles[tg.x];
    uint row0 = tg.y * NRA;
    if (row0 >= p.rows || tl.cnt == 0u) return;
    const device uchar *W = A + tl.off[p.part];
    uint rmine = t / 2, rpart = (t % 2) * 16;
    bool rlive = row0 + rmine < p.rows;
    ulong row = ulong(row0 + rmine) * p.rowb;
    int tileM = min(NRA, int(p.rows - row0)), tileN = min(NRB, int(tl.cnt));
    device T *xb = x + tl.start * p.xs;
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA));
    auto tB0 = tensor(xb, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, int(p.xs)}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    for (uint k0 = 0; k0 < p.cols; k0 += NK) {
        float4 w[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        if (rlive) w16(KIND_OF(p.kind), W, row, k0 + rpart, w);
        threadgroup T *a = sa + rmine * NK + rpart;
        for (uint i = 0; i < 4; i++) {
            a[4 * i] = T(w[i].x); a[4 * i + 1] = T(w[i].y); a[4 * i + 2] = T(w[i].z); a[4 * i + 3] = T(w[i].w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBv = tensor(xb + k0, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, int(p.xs)}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *yb = y + tl.start * p.os + p.ooff + row0;
    auto tD = tensor(yb, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, int(p.os)}));
    cT.store(tD);
}
#define GEMM_E(NAME, T, NRB) \
kernel void NAME(constant GE &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *A [[buffer(1)]], \
                 const device Tile *tiles [[buffer(2)]], device T *x [[buffer(3)]], device float *y [[buffer(4)]], \
                 uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) { \
    threadgroup T sa[2048]; \
    if (flag[0] != 0u) return; \
    gemm_e<T, NRB>(p, A, tiles, x, y, tg, t, sa); \
}
GEMM_E(gemm_e8, float, 8)
GEMM_E(gemm_e16, float, 16)
GEMM_E(gemm_e32, float, 32)
GEMM_E(gemm_e8h, half, 8)
GEMM_E(gemm_e16h, half, 16)
GEMM_E(gemm_e32h, half, 32)
GEMM_E(gemm_e64h, half, 64)

// ---- attention over a token's list of cells as two matrix products (one token and key head at a time: its
// twelve query heads are the "vectors"). Scores (u10 = 0): the rows are the token's cells, a row's numbers the
// cell's key, found through the list; times the heads' queries. Mix (u10 = 1): the rows are the 256 numbers of a
// value, a row's numbers that number of every cell's value in the list's order (zero past the token's cells, up
// to a whole 32); times the heads' shares. The results lie where the plain kernels (`asl`, `amixt`) leave theirs.
// u0 the head's length, u1 query heads, u2 key heads, u4 a token's room in the list and a head's in the scores,
// u9 a token's queries' room.
struct S16 {
    uint u[16];
    float f[4];
};
template <typename T>
static inline void att_mm(constant S16 &p, const device float *KV, const device uint *list, const device uint *cnt, device T *x, device float *y,
                          uint3 tg, ushort t, threadgroup T *sa) {
    constexpr int NRA = 64, NK = 32, NRB = 16;
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2], maxc = p.u[4], qh = p.u[9], mode = p.u[10];
    uint tok = tg.z / nkv, g = tg.z % nkv, hpg = nh / nkv, cells = cnt[tok];
    uint rows = mode == 0u ? cells : hd, cols = mode == 0u ? hd : ((cells + 31u) / 32u) * 32u;
    uint row0 = tg.y * NRA;
    if (row0 >= rows) return;
    uint rmine = t / 2, rpart = (t % 2) * 16, row = row0 + rmine;
    bool rlive = row < rows;
    const device uint *l = list + tok * maxc;
    int tileM = min(NRA, int(rows - row0)), tileN = int(hpg);
    uint xs = mode == 0u ? hd : maxc;
    device T *xb = x + (mode == 0u ? tok * qh + g * hpg * hd : (tok * nh + g * hpg) * maxc);
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA));
    auto tB0 = tensor(xb, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, int(xs)}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    ulong krow = (mode == 0u && rlive) ? (ulong(l[row]) * nkv + g) * hd : 0ul;
    for (uint k0 = 0; k0 < cols; k0 += NK) {
        threadgroup T *a = sa + rmine * NK + rpart;
        if (!rlive) {
            for (uint j = 0; j < 16; j++) a[j] = T(0.0f);
        } else if (mode == 0u) {
            const device float *w = KV + krow + k0 + rpart;
            for (uint j = 0; j < 16; j++) a[j] = T(w[j]);
        } else {
            for (uint j = 0; j < 16; j++) {
                uint c = k0 + rpart + j;
                a[j] = c < cells ? T(KV[(ulong(l[c]) * nkv + g) * hd + row]) : T(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBv = tensor(xb + k0, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, int(xs)}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *yb = y + (mode == 0u ? (tok * nh + g * hpg) * maxc : tok * qh + g * hpg * hd) + row0;
    auto tD = tensor(yb, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, int(mode == 0u ? maxc : hd)}));
    cT.store(tD);
}
#define ATT_MM(NAME, T) \
kernel void NAME(constant S16 &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *KV [[buffer(1)]], \
                 const device uint *list [[buffer(2)]], const device uint *cnt [[buffer(3)]], device T *x [[buffer(4)]], device float *y [[buffer(5)]], \
                 uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) { \
    threadgroup T sa[2048]; \
    if (flag[0] != 0u) return; \
    att_mm<T>(p, KV, list, cnt, x, y, tg, t, sa); \
}
ATT_MM(att_mm32, float)
ATT_MM(att_mm16, half)
