// The products one token of Flash-Next needs, for every kind of weight its file holds. A weight is read where
// the file's bytes lie (a tensor mapped from the file, or an expert's bytes in the arena): nothing is unpacked
// first. A row's product is shared out among the 32 threads of one group: a row is so many "units" (the weights
// one thread decodes in one go: 32 or 64 of them, with the scale they share), thread t takes units t, t + 32, ...
// and the group sums up. Blocks of most kinds begin at even places that are not multiples of four (98, 82, 110,
// 210, 18 and 34 bytes to a block), so anything wider than a byte is read as 16-bit halves. (That a format is
// best cut into units a lane decodes whole is how Strata's quant.metal has it too, MIT; the code here is ours,
// after kinMetal's unit_q4k / unit_q6k and flashnext's decoders, which follow llama.cpp's.)

struct P {
    uint kind, rows, rowb, units;     // the weights' kind (its number in the file), rows, bytes and units to a row
    uint flags, ooff, sgs, rps;       // 1: added to what is there; 2: gate and up apart. Where the result goes;
                                      // groups of 32 to a threadgroup; rows a group takes in turn
    uint n_used, ff, kind2, rowb2;    // experts: how many, their width; `down`: its kind and bytes to a row
    uint units2, pad0, pad1, pad2;
};


// A pass of several tokens (a token with the drafts after it): each order is run for every token at once, the
// grid's depth a token, and token tk's rows of a buffer lie ts[slot] bytes after the one before's (ts bound at
// 29; 0 for weights, kept keys and the like). With one token tk is 0 and nothing moves.
// A pass of several tokens (the drafting's token and guess): the orders that run a token the grid deep are each two
// kernels of one template, NAME (D false: a token at a time, not a word of the pass in it) and NAME_deep (D true:
// the grid's depth the token, its rows `ts` (buffer 29) bytes on per token). Not one kernel for both: the token's
// place found in it, or even its shift behind a function constant that is false, every token took longer (mvn's
// alone 0.1 ms). The two give the same sums bit for bit (fngpu's FN_DRAFT: "the logits bit for bit").
template <typename T> static inline const device T *tk_at(const device T *b, uint tk, uint s) { return (const device T *)((const device uchar *)b + ulong(tk) * s); }
template <typename T> static inline device T *tk_at(device T *b, uint tk, uint s) { return (device T *)((device uchar *)b + ulong(tk) * s); }

static inline uint rd32(const device uchar *W, ulong o) {
    const device ushort *p = (const device ushort *)(W + o);
    return uint(p[0]) | (uint(p[1]) << 16);
}
static inline float half_at(const device uchar *W, ulong o) {
    return float(as_type<half>(*(const device ushort *)(W + o)));
}
static inline float sum4(float4 v) { return v.x + v.y + v.z + v.w; }
static inline float silu(float x) { return x / (1.0f + exp(-x)); }
// the signs of four weights: bit j set, weight j negative
static inline float4 sgn4(uint s) {
    return select(float4(1.0f), float4(-1.0f), (uint4(s) & uint4(1u, 2u, 4u, 8u)) != uint4(0u));
}
static inline float4 kv4(uint v) {
    uchar4 n = as_type<uchar4>(v);
    return float4(KV[n.x], KV[n.y], KV[n.z], KV[n.w]);
}

// the scale and the offset (6 bits each) of run j of a 4- or 5-bit block; q: the block's 12 bytes of them
static inline void scale_min(const device uchar *q, uint j, thread float &sc, thread float &m) {
    if (j < 4) {
        sc = float(q[j] & 63);
        m = float(q[j + 4] & 63);
    } else {
        sc = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Q4_K: 256 weights in 144 bytes. Unit: 64 weights (32 bytes: their low halves one run, their high another).
static inline float unit_q4k(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + (u / 4) * 144;
    uint c = u & 3;
    float sc0, m0, sc1, m1;
    scale_min(W + blk + 4, 2 * c, sc0, m0);
    scale_min(W + blk + 4, 2 * c + 1, sc1, m1);
    ulong q = blk + 16 + c * 32;
    uint xb = u * 16;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), t0 = float4(0.0f), t1 = float4(0.0f);
    for (uint l = 0; l < 8; l++) {
        uint v = rd32(W, q + 4 * l);
        float4 x0 = x[xb + l], x1 = x[xb + 8 + l];
        a0 += float4(as_type<uchar4>(v & 0x0F0F0F0Fu)) * x0;
        a1 += float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)) * x1;
        t0 += x0;
        t1 += x1;
    }
    return half_at(W, blk) * (sc0 * sum4(a0) + sc1 * sum4(a1)) - half_at(W, blk + 2) * (m0 * sum4(t0) + m1 * sum4(t1));
}

// Q5_K: 176 bytes: as Q4_K, with 32 bytes before the weights holding a fifth bit for each (bit 2g and 2g + 1 of
// byte l for the two runs of unit g).
static inline float unit_q5k(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + (u / 4) * 176;
    uint c = u & 3;
    float sc0, m0, sc1, m1;
    scale_min(W + blk + 4, 2 * c, sc0, m0);
    scale_min(W + blk + 4, 2 * c + 1, sc1, m1);
    ulong q = blk + 48 + c * 32, qh = blk + 16;
    uint xb = u * 16;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), t0 = float4(0.0f), t1 = float4(0.0f);
    for (uint l = 0; l < 8; l++) {
        uint v = rd32(W, q + 4 * l), h = rd32(W, qh + 4 * l);
        float4 x0 = x[xb + l], x1 = x[xb + 8 + l];
        a0 += float4(as_type<uchar4>((v & 0x0F0F0F0Fu) | (((h >> (2 * c)) & 0x01010101u) << 4))) * x0;
        a1 += float4(as_type<uchar4>(((v >> 4) & 0x0F0F0F0Fu) | (((h >> (2 * c + 1)) & 0x01010101u) << 4))) * x1;
        t0 += x0;
        t1 += x1;
    }
    return half_at(W, blk) * (sc0 * sum4(a0) + sc1 * sum4(a1)) - half_at(W, blk + 2) * (m0 * sum4(t0) + m1 * sum4(t1));
}

// Q6_K: 210 bytes: 128 of low 4 bits, 64 of high 2 bits, 16 scales of 8 bits, a half. Unit: 64 weights (four
// runs of 16, each with its own scale).
static inline float unit_q6k(const device uchar *W, ulong row, const device float4 *x, uint u) {
    const uint lo = 0x0F0F0F0Fu, two = 0x03030303u;
    ulong blk = row + (u / 4) * 210;
    uint n = (u >> 1) & 1, lh = u & 1;
    ulong ql = blk + n * 64 + lh * 16, qh = blk + 128 + n * 32 + lh * 16;
    uint xb = (u / 4) * 64 + n * 32 + lh * 4;
    float4 a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f), a4 = float4(0.0f);
    for (uint i = 0; i < 4; i++) {
        uint a = rd32(W, ql + 4 * i), b = rd32(W, ql + 32 + 4 * i), h = rd32(W, qh + 4 * i);
        a1 += (float4(as_type<uchar4>((a & lo) | ((h & two) << 4))) - 32.0f) * x[xb + i];
        a2 += (float4(as_type<uchar4>((b & lo) | (((h >> 2) & two) << 4))) - 32.0f) * x[xb + 8 + i];
        a3 += (float4(as_type<uchar4>(((a >> 4) & lo) | (((h >> 4) & two) << 4))) - 32.0f) * x[xb + 16 + i];
        a4 += (float4(as_type<uchar4>(((b >> 4) & lo) | (((h >> 6) & two) << 4))) - 32.0f) * x[xb + 24 + i];
    }
    const device uchar *sc = W + blk + 192 + n * 8 + lh;
    return half_at(W, blk + 208) * (float(as_type<char>(sc[0])) * sum4(a1) + float(as_type<char>(sc[2])) * sum4(a2)
         + float(as_type<char>(sc[4])) * sum4(a3) + float(as_type<char>(sc[6])) * sum4(a4));
}

// unit_q6k for two vectors at once (a pass of two tokens' head): the weights read and unpacked once, each
// vector's sums as unit_q6k makes them (the same to the bit).
static inline void unit_q6k2(const device uchar *W, ulong row, const device float4 *x, const device float4 *y, uint u, thread float &rx, thread float &ry) {
    const uint lo = 0x0F0F0F0Fu, two = 0x03030303u;
    ulong blk = row + (u / 4) * 210;
    uint n = (u >> 1) & 1, lh = u & 1;
    ulong ql = blk + n * 64 + lh * 16, qh = blk + 128 + n * 32 + lh * 16;
    uint xb = (u / 4) * 64 + n * 32 + lh * 4;
    float4 a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f), a4 = float4(0.0f);
    float4 b1 = float4(0.0f), b2 = float4(0.0f), b3 = float4(0.0f), b4 = float4(0.0f);
    for (uint i = 0; i < 4; i++) {
        uint a = rd32(W, ql + 4 * i), b = rd32(W, ql + 32 + 4 * i), h = rd32(W, qh + 4 * i);
        float4 w1 = float4(as_type<uchar4>((a & lo) | ((h & two) << 4))) - 32.0f;
        float4 w2 = float4(as_type<uchar4>((b & lo) | (((h >> 2) & two) << 4))) - 32.0f;
        float4 w3 = float4(as_type<uchar4>(((a >> 4) & lo) | (((h >> 4) & two) << 4))) - 32.0f;
        float4 w4 = float4(as_type<uchar4>(((b >> 4) & lo) | (((h >> 6) & two) << 4))) - 32.0f;
        a1 += w1 * x[xb + i];
        a2 += w2 * x[xb + 8 + i];
        a3 += w3 * x[xb + 16 + i];
        a4 += w4 * x[xb + 24 + i];
        b1 += w1 * y[xb + i];
        b2 += w2 * y[xb + 8 + i];
        b3 += w3 * y[xb + 16 + i];
        b4 += w4 * y[xb + 24 + i];
    }
    const device uchar *sc = W + blk + 192 + n * 8 + lh;
    float d = half_at(W, blk + 208), s0 = float(as_type<char>(sc[0])), s2 = float(as_type<char>(sc[2])), s4 = float(as_type<char>(sc[4])), s6 = float(as_type<char>(sc[6]));
    rx = d * (s0 * sum4(a1) + s2 * sum4(a2) + s4 * sum4(a3) + s6 * sum4(a4));
    ry = d * (s0 * sum4(b1) + s2 * sum4(b2) + s4 * sum4(b3) + s6 * sum4(b4));
}

// IQ4_XS: 136 bytes: a half, 16 bits of the eight scales' high parts, 4 bytes of their low parts, 128 bytes of
// places in a table of 16 values. Unit: 32 weights (16 bytes: low halves the first 16, high halves the next).
static inline float unit_iq4xs(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + (u / 8) * 136;
    uint ib = u & 7;
    uint sh = uint(*(const device ushort *)(W + blk + 2)), sl = W[blk + 4 + ib / 2];
    uint ls = ((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
    ulong q = blk + 8 + 16 * ib;
    uint xb = u * 8;
    float4 acc = float4(0.0f);
    for (uint i = 0; i < 4; i++) {
        uint v = rd32(W, q + 4 * i);
        acc += kv4(v & 0x0F0F0F0Fu) * x[xb + i] + kv4((v >> 4) & 0x0F0F0F0Fu) * x[xb + 4 + i];
    }
    return half_at(W, blk) * float(int(ls) - 32) * sum4(acc);
}

// IQ4_NL: 32 weights in 18 bytes: a half and 16 bytes of places in the same table. Unit: the block.
static inline float unit_iq4nl(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + ulong(u) * 18;
    uint xb = u * 8;
    float4 acc = float4(0.0f);
    for (uint i = 0; i < 4; i++) {
        uint v = rd32(W, blk + 2 + 4 * i);
        acc += kv4(v & 0x0F0F0F0Fu) * x[xb + i] + kv4((v >> 4) & 0x0F0F0F0Fu) * x[xb + 4 + i];
    }
    return half_at(W, blk) * sum4(acc);
}

// Q8_0: 32 weights in 34 bytes: a half and 32 signed bytes. Unit: the block.
static inline float unit_q8(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + ulong(u) * 34;
    uint xb = u * 8;
    float4 acc = float4(0.0f);
    for (uint i = 0; i < 8; i++) acc += float4(as_type<char4>(rd32(W, blk + 2 + 4 * i))) * x[xb + i];
    return half_at(W, blk) * sum4(acc);
}

// Q2_0 (kind 42): 64 weights in 18 bytes: a half and 16 bytes, four weights of 2 bits to a byte, the first in
// the low bits: 0, 1, 2, 3 are -1, 0, +1, +2 times the scale. Unit: the block.
static inline float unit_q2(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + ulong(u) * 18;
    uint xb = u * 16;
    float4 acc = float4(0.0f), t = float4(0.0f);
    for (uint i = 0; i < 4; i++) {
        uint v = rd32(W, blk + 2 + 4 * i);
        for (uint b = 0; b < 4; b++) {
            uint by = (v >> (8 * b)) & 0xFFu;
            float4 xv = x[xb + 4 * i + b];
            acc += float4((uint4(by) >> uint4(0u, 2u, 4u, 6u)) & uint4(3u)) * xv;
            t += xv;
        }
    }
    return half_at(W, blk) * (sum4(acc) - sum4(t));
}

// IQ3_XXS: 256 weights in 98 bytes: a half, 64 places in a table of 256 fours, then eight words: 4 x 7 bits of
// signs (the eighth sign makes the count of minus signs even) and 4 bits of scale. Unit: 32 weights.
static inline float unit_iq3xxs(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + (u / 8) * 98;
    uint ib = u & 7;
    uint aux = rd32(W, blk + 66 + 4 * ib);
    const device uchar *qs = W + blk + 2 + 8 * ib;
    uint xb = u * 8;
    float4 acc = float4(0.0f);
    for (uint l = 0; l < 4; l++) {
        uint s7 = (aux >> (7 * l)) & 127u;
        uint s = s7 | ((popcount(s7) & 1u) << 7);
        acc += float4(as_type<uchar4>(G3XXS[qs[2 * l]])) * sgn4(s) * x[xb + 2 * l];
        acc += float4(as_type<uchar4>(G3XXS[qs[2 * l + 1]])) * sgn4(s >> 4) * x[xb + 2 * l + 1];
    }
    return half_at(W, blk) * (0.5f + float(aux >> 28)) * 0.5f * sum4(acc);
}

// IQ3_S: 110 bytes: a half, 64 places (8 bits) and 8 bytes of their ninth bits, in a table of 512 fours; 32
// bytes of signs; 4 bytes of scales, two to a byte. Unit: 32 weights.
static inline float unit_iq3s(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + (u / 8) * 110;
    uint ib = u & 7;
    const device uchar *qs = W + blk + 2 + 8 * ib;
    const device uchar *sg = W + blk + 74 + 4 * ib;
    uint qh = W[blk + 66 + ib], scb = W[blk + 106 + ib / 2];
    uint sc = (ib & 1) ? (scb >> 4) : (scb & 0xFu);
    uint xb = u * 8;
    float4 acc = float4(0.0f);
    for (uint l = 0; l < 4; l++) {
        uint i1 = uint(qs[2 * l]) | ((qh << (8 - 2 * l)) & 256u), i2 = uint(qs[2 * l + 1]) | ((qh << (7 - 2 * l)) & 256u);
        uint s = sg[l];
        acc += float4(as_type<uchar4>(G3S[i1])) * sgn4(s) * x[xb + 2 * l];
        acc += float4(as_type<uchar4>(G3S[i2])) * sgn4(s >> 4) * x[xb + 2 * l + 1];
    }
    return half_at(W, blk) * float(1 + 2 * int(sc)) * sum4(acc);
}

// IQ2_S: 82 bytes: a half, 32 places (8 bits), 32 bytes of signs, 8 bytes of the places' two high bits, 8 of
// scales (two to a byte), in a table of 1024 eights. Unit: 32 weights (four eights, two to a scale).
static inline float unit_iq2s(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + (u / 8) * 82;
    uint ib = u & 7;
    const device uchar *qs = W + blk + 2 + 4 * ib;
    const device uchar *sg = W + blk + 34 + 4 * ib;
    uint qh = W[blk + 66 + ib], scb = W[blk + 74 + ib];
    uint xb = u * 8;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    for (uint l = 0; l < 4; l++) {
        uint at = uint(qs[l]) | ((qh << (8 - 2 * l)) & 0x300u);
        uint s = sg[l];
        float4 t = float4(as_type<uchar4>(G2S[2 * at])) * sgn4(s) * x[xb + 2 * l]
                 + float4(as_type<uchar4>(G2S[2 * at + 1])) * sgn4(s >> 4) * x[xb + 2 * l + 1];
        if (l < 2) a0 += t; else a1 += t;
    }
    return half_at(W, blk) * 0.25f * ((0.5f + float(scb & 0xFu)) * sum4(a0) + (0.5f + float(scb >> 4)) * sum4(a1));
}

// IQ2_XXS: 66 bytes: a half, then two words for each 32 weights: four places (8 bits) in a table of 256 eights,
// and 4 x 7 bits of signs (the eighth makes the minus signs even) with 4 bits of scale. Unit: 32 weights.
static inline float unit_iq2xxs(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + (u / 8) * 66;
    uint ib = u & 7;
    uint a0 = rd32(W, blk + 2 + 8 * ib), a1 = rd32(W, blk + 6 + 8 * ib);
    uint xb = u * 8;
    float4 acc = float4(0.0f);
    for (uint l = 0; l < 4; l++) {
        uint at = (a0 >> (8 * l)) & 255u;
        uint s7 = (a1 >> (7 * l)) & 127u;
        uint s = s7 | ((popcount(s7) & 1u) << 7);
        acc += float4(as_type<uchar4>(G2XXS[2 * at])) * sgn4(s) * x[xb + 2 * l]
             + float4(as_type<uchar4>(G2XXS[2 * at + 1])) * sgn4(s >> 4) * x[xb + 2 * l + 1];
    }
    return half_at(W, blk) * (0.5f + float(a1 >> 28)) * 0.25f * sum4(acc);
}

// IQ2_XS: 74 bytes: a half, 32 halves (9 bits of place in a table of 512 eights, 7 of signs), 8 bytes of scales
// (two to a byte). Unit: 32 weights (four eights, two to a scale).
static inline float unit_iq2xs(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + (u / 8) * 74;
    uint ib = u & 7;
    const device ushort *qs = (const device ushort *)(W + blk + 2 + 8 * ib);
    uint scb = W[blk + 66 + ib];
    uint xb = u * 8;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    for (uint l = 0; l < 4; l++) {
        uint q = qs[l], at = q & 511u, s7 = q >> 9;
        uint s = s7 | ((popcount(s7) & 1u) << 7);
        float4 t = float4(as_type<uchar4>(G2XS[2 * at])) * sgn4(s) * x[xb + 2 * l]
                 + float4(as_type<uchar4>(G2XS[2 * at + 1])) * sgn4(s >> 4) * x[xb + 2 * l + 1];
        if (l < 2) a0 += t; else a1 += t;
    }
    return half_at(W, blk) * 0.25f * ((0.5f + float(scb & 0xFu)) * sum4(a0) + (0.5f + float(scb >> 4)) * sum4(a1));
}

// IQ1_M: 56 bytes: 32 bytes of places' low 8 bits, 16 of their high 3 bits and a shift's sign (two eights to a
// byte), 8 of scales (3 bits to 16 weights) whose top nibbles together are the block's half. The table's eights
// are -1, 0, +1, each moved by an eighth up or down. Unit: 32 weights (four eights, two to a scale).
static inline float iq1m_d(const device uchar *W, ulong blk) {
    const device ushort *sc = (const device ushort *)(W + blk + 48);
    ushort bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    return float(as_type<half>(bits));
}
static inline float unit_iq1m(const device uchar *W, ulong row, const device float4 *x, uint u) {
    ulong blk = row + (u / 8) * 56;
    uint ib = u & 7;
    const device uchar *qs = W + blk + 4 * ib;
    uint h0 = W[blk + 32 + 2 * ib], h1 = W[blk + 33 + 2 * ib];
    uint s = uint(*(const device ushort *)(W + blk + 48 + 2 * (ib / 2))) >> (6 * (ib & 1));
    uint at[4] = {uint(qs[0]) | ((h0 << 8) & 0x700u), uint(qs[1]) | ((h0 << 4) & 0x700u), uint(qs[2]) | ((h1 << 8) & 0x700u), uint(qs[3]) | ((h1 << 4) & 0x700u)};
    float dl[4] = {(h0 & 0x08u) ? -0.125f : 0.125f, (h0 & 0x80u) ? -0.125f : 0.125f, (h1 & 0x08u) ? -0.125f : 0.125f, (h1 & 0x80u) ? -0.125f : 0.125f};
    uint xb = u * 8;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint l = 0; l < 4; l++) {
        float4 xa = x[xb + 2 * l], xc = x[xb + 2 * l + 1];
        float t = sum4(float4(as_type<char4>(G1S[2 * at[l]])) * xa + float4(as_type<char4>(G1S[2 * at[l] + 1])) * xc) + dl[l] * sum4(xa + xc);
        if (l < 2) a0 += t; else a1 += t;
    }
    return iq1m_d(W, blk) * (float(2 * (s & 7u) + 1) * a0 + float(2 * ((s >> 3) & 7u) + 1) * a1);
}

// BF16: a float's upper 16 bits. F16: a half. F32. Unit: 32 weights.
static inline float unit_bf16(const device uchar *W, ulong row, const device float4 *x, uint u) {
    const device ushort *p = (const device ushort *)(W + row + ulong(u) * 64);
    uint xb = u * 8;
    float4 acc = float4(0.0f);
    for (uint i = 0; i < 8; i++) {
        acc += as_type<float4>(uint4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]) << 16) * x[xb + i];
    }
    return sum4(acc);
}
static inline float unit_f16(const device uchar *W, ulong row, const device float4 *x, uint u) {
    const device ushort *p = (const device ushort *)(W + row + ulong(u) * 64);
    uint xb = u * 8;
    float4 acc = float4(0.0f);
    for (uint i = 0; i < 8; i++) {
        acc += float4(as_type<half>(p[4 * i]), as_type<half>(p[4 * i + 1]), as_type<half>(p[4 * i + 2]), as_type<half>(p[4 * i + 3])) * x[xb + i];
    }
    return sum4(acc);
}
static inline float unit_f32(const device uchar *W, ulong row, const device float4 *x, uint u) {
    const device ushort *p = (const device ushort *)(W + row + ulong(u) * 128);
    uint xb = u * 8;
    float4 acc = float4(0.0f);
    for (uint i = 0; i < 8; i++) {
        uint4 w = uint4(uint(p[8 * i]) | (uint(p[8 * i + 1]) << 16), uint(p[8 * i + 2]) | (uint(p[8 * i + 3]) << 16),
                        uint(p[8 * i + 4]) | (uint(p[8 * i + 5]) << 16), uint(p[8 * i + 6]) | (uint(p[8 * i + 7]) << 16));
        acc += as_type<float4>(w) * x[xb + i];
    }
    return sum4(acc);
}

static inline float unit(uint kind, const device uchar *W, ulong row, const device float4 *x, uint u) {
    switch (kind) {
        case 12: return unit_q4k(W, row, x, u);
        case 13: return unit_q5k(W, row, x, u);
        case 14: return unit_q6k(W, row, x, u);
        case 23: return unit_iq4xs(W, row, x, u);
        case 20: return unit_iq4nl(W, row, x, u);
        case 8: return unit_q8(W, row, x, u);
        case 42: return unit_q2(W, row, x, u);
        case 18: return unit_iq3xxs(W, row, x, u);
        case 21: return unit_iq3s(W, row, x, u);
        case 22: return unit_iq2s(W, row, x, u);
        case 16: return unit_iq2xxs(W, row, x, u);
        case 17: return unit_iq2xs(W, row, x, u);
        case 29: return unit_iq1m(W, row, x, u);
        case 30: return unit_bf16(W, row, x, u);
        case 1: return unit_f16(W, row, x, u);
        default: return unit_f32(W, row, x, u);
    }
}

// a row times x as one of the 32 threads that share the row sees it: every 32nd unit
static inline float row_part(uint kind, const device uchar *W, ulong row, const device float4 *x, uint units, uint ti) {
    float s = 0.0f;
    for (uint u = ti; u < units; u += 32) s += unit(kind, W, row, x, u);
    return s;
}

// out[ooff + r] (+)= W's row r . x, 32 threads to a row
template <bool D>
kernel void mv_k(constant P &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *W [[buffer(1)]], const device float4 *x [[buffer(2)]],
               device float *out [[buffer(3)]], constant uint *ts [[buffer(29)]],
               uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    // (a pass of several tokens: a token the grid deep. Laid out instead a token's threadgroups beside the
    // other's, the threadgroup's token found by a division, every token took 0.55 ms longer, the pass no less)
    if (D && tg.z) { x = tk_at(x, tg.z, ts[2]); out = tk_at(out, tg.z, ts[3]); }
    uint r0 = (tg.x * p.sgs + sg) * p.rps;
    for (uint k = 0; k < p.rps; k++) {
        uint r = r0 + k;
        if (r >= p.rows) return;
        float v = simd_sum(row_part(p.kind, W, ulong(r) * p.rowb, x, p.units, ti));
        if (ti == 0) {
            if (p.flags & 1) v += out[p.ooff + r];
            out[p.ooff + r] = v;
        }
    }
}
typedef decltype(mv_k<false>) mv_t;
template [[host_name("mv")]] kernel mv_t mv_k<false>;
template [[host_name("mv_deep")]] kernel mv_t mv_k<true>;

// `mv` of a Q6_K matrix for a pass of two tokens (the head's): each row read once for both, each token's sum made
// as mv_deep makes it. x: the first token's vector, the second's ts[2] bytes on; out likewise by ts[3].
kernel void mvq6two(constant P &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *W [[buffer(1)]], const device float4 *x [[buffer(2)]],
               device float *out [[buffer(3)]], constant uint *ts [[buffer(29)]],
               uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    const device float4 *y = tk_at(x, 1, ts[2]);
    device float *out2 = tk_at(out, 1, ts[3]);
    uint r0 = (tg.x * p.sgs + sg) * p.rps;
    for (uint k = 0; k < p.rps; k++) {
        uint r = r0 + k;
        if (r >= p.rows) return;
        float s = 0.0f, t = 0.0f;
        for (uint u = ti; u < p.units; u += 32) {
            float a, b;
            unit_q6k2(W, ulong(r) * p.rowb, x, y, u, a, b);
            s += a;
            t += b;
        }
        float v = simd_sum(s), w = simd_sum(t);
        if (ti == 0) {
            if (p.flags & 1) { v += out[p.ooff + r]; w += out2[p.ooff + r]; }
            out[p.ooff + r] = v;
            out2[p.ooff + r] = w;
        }
    }
}

// the same with a thread to a row: for many short rows (a row of fewer units than a group has threads)
kernel void mvt(constant P &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *W [[buffer(1)]], const device float4 *x [[buffer(2)]],
                device float *out [[buffer(3)]], uint r [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    if (r >= p.rows) return;
    float v = 0.0f;
    for (uint u = 0; u < p.units; u++) v += unit(p.kind, W, ulong(r) * p.rowb, x, u);
    if (p.flags & 1) v += out[p.ooff + r];
    out[p.ooff + r] = v;
}

// The picked experts' gate and up rows times h: act[k * ff + r] = silu(gate . h) * (up . h) for the k-th picked
// expert (flag 2: the two products apart, act[2 (k ff + r)] and the next). off[2 k], off[2 k + 1]: where expert
// k's gate and up begin, in bytes from the places GE and UE are bound at (a tensor of the file, or the arena).
kernel void gateup(constant P &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *GE [[buffer(1)]], const device uchar *UE [[buffer(2)]],
                   const device ulong *off [[buffer(3)]], const device float4 *h [[buffer(4)]], device float *act [[buffer(5)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint r0 = (tg.x * p.sgs + sg) * p.rps;
    for (uint k = 0; k < p.rps; k++) {
        uint r = r0 + k;
        if (r >= p.n_used * p.ff) return;
        uint e = r / p.ff, rr = r % p.ff;
        float g = simd_sum(row_part(p.kind, GE, off[2 * e] + ulong(rr) * p.rowb, h, p.units, ti));
        float up = simd_sum(row_part(p.kind, UE, off[2 * e + 1] + ulong(rr) * p.rowb, h, p.units, ti));
        if (ti == 0) {
            if (p.flags & 2) {
                act[2 * r] = g;
                act[2 * r + 1] = up;
            } else {
                act[r] = silu(g) * up;
            }
        }
    }
}

// out[ooff + r] (+)= sum over the picked experts k of sw[k] * (down_k's row r . act_k): 32 threads share the
// experts' units of a row. off[k]: where expert k's down begins, from the place DE is bound at.
kernel void down(constant P &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *DE [[buffer(1)]], const device ulong *off [[buffer(2)]],
                 const device float4 *act [[buffer(3)]], const device float *sw [[buffer(4)]], device float *out [[buffer(5)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint r0 = (tg.x * p.sgs + sg) * p.rps;
    for (uint k = 0; k < p.rps; k++) {
        uint r = r0 + k;
        if (r >= p.rows) return;
        float sum = 0.0f;
        for (uint idx = ti; idx < p.n_used * p.units2; idx += 32) {
            uint e = idx / p.units2, u = idx % p.units2;
            sum += sw[e] * unit(p.kind2, DE, off[e] + ulong(r) * p.rowb2, act + e * (p.ff / 4), u);
        }
        sum = simd_sum(sum);
        if (ti == 0) {
            if (p.flags & 1) sum += out[p.ooff + r];
            out[p.ooff + r] = sum;
        }
    }
}

// ---- fewer orders a token: the same products, several to an order. Every row is worked out exactly as `mv`,
// `gateup` and `down` work it out (the same 32 threads, the same units in the same turn, the same sums), so a
// result is the same to the bit; only the orders are fewer.

// Up to eight matrices, each times its own stretch of x, as one order: their rows one after another, each matrix
// with its own kind and its own place for the result (a block's mix with its inject rows; a state layer's q-k-v,
// gate, alpha and beta; an attention layer's q, k, v and the indexer's two; the router with the shared expert's gate).
struct MN {
    uint n, sgs, rps, flags;
    uint rows[8], kind[8], rowb[8], units[8], ooff[8], xoff[8];   // xoff: where the matrix's vector begins, in fours of floats
    uint tsx, tso;   // a pass of several tokens: the bytes between tokens' x, and between their out (here, not at 29: with
                     // a 13th buffer the order took longer, a token's 0.12 ms, even where the pipeline never reads it)
};
template <bool D>
kernel void mvn_k(constant MN &p [[buffer(0)]], const device uint *flag [[buffer(30)]],
                const device uchar *W0 [[buffer(1)]], const device uchar *W1 [[buffer(2)]], const device uchar *W2 [[buffer(3)]],
                const device uchar *W3 [[buffer(4)]], const device uchar *W4 [[buffer(5)]], const device uchar *W5 [[buffer(6)]],
                const device uchar *W6 [[buffer(7)]], const device uchar *W7 [[buffer(8)]],
                const device float4 *x [[buffer(9)]], device float *out [[buffer(10)]],
                uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    if (D && tg.z) { x = tk_at(x, tg.z, p.tsx); out = tk_at(out, tg.z, p.tso); }
    uint r0 = (tg.x * p.sgs + sg) * p.rps;
    for (uint k = 0; k < p.rps; k++) {
        uint r = r0 + k, j = 0;
        while (j < p.n && r >= p.rows[j]) {
            r -= p.rows[j];
            j++;
        }
        if (j >= p.n) return;
        const device uchar *W = j == 0 ? W0 : j == 1 ? W1 : j == 2 ? W2 : j == 3 ? W3 : j == 4 ? W4 : j == 5 ? W5 : j == 6 ? W6 : W7;
        float v = simd_sum(row_part(p.kind[j], W, ulong(r) * p.rowb[j], x + p.xoff[j], p.units[j], ti));
        if (ti == 0) {
            if (p.flags & 1) v += out[p.ooff[j] + r];
            // (flags & 4: the first matrix's results through the mix's middle as model.metal's mixmid has it,
            // silu(v / hc) with hc in flags >> 8: one order less a mix)
            if ((p.flags & 4) && j == 0) {
                v = v / float(p.flags >> 8);
                v = v / (1.0f + exp(-v));
            }
            out[p.ooff[j] + r] = v;
        }
    }
}
typedef decltype(mvn_k<false>) mvn_t;
template [[host_name("mvn")]] kernel mvn_t mvn_k<false>;
template [[host_name("mvn_deep")]] kernel mvn_t mvn_k<true>;

// `mvn` for matrices of few long rows (a mix's down and inject, a router): a threadgroup of p.sgs groups of 32 to
// a row, the groups working out the row's units in turn (thread ti's m-th unit, ti + 32 m, by group m % sgs) into
// the group's memory, and the first group adding each thread's units in mvn's order and the 32 threads' sums as
// mvn does: the same to the bit, with sgs times the threads at work. A thread's units: 32 at most.
template <bool D>
kernel void mvns_k(constant MN &p [[buffer(0)]], const device uint *flag [[buffer(30)]],
                const device uchar *W0 [[buffer(1)]], const device uchar *W1 [[buffer(2)]], const device uchar *W2 [[buffer(3)]],
                const device uchar *W3 [[buffer(4)]], const device uchar *W4 [[buffer(5)]], const device uchar *W5 [[buffer(6)]],
                const device uchar *W6 [[buffer(7)]], const device uchar *W7 [[buffer(8)]],
                const device float4 *x [[buffer(9)]], device float *out [[buffer(10)]],
                uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    if (D && tg.z) { x = tk_at(x, tg.z, p.tsx); out = tk_at(out, tg.z, p.tso); }
    threadgroup float part[32 * 32];
    uint r = tg.x, j = 0;
    while (j < p.n && r >= p.rows[j]) {
        r -= p.rows[j];
        j++;
    }
    if (j >= p.n) return;
    const device uchar *W = j == 0 ? W0 : j == 1 ? W1 : j == 2 ? W2 : j == 3 ? W3 : j == 4 ? W4 : j == 5 ? W5 : j == 6 ? W6 : W7;
    uint units = p.units[j], m_all = (units + 31) / 32;
    for (uint m = sg; m < m_all; m += p.sgs) {
        uint u = ti + 32 * m;
        if (u < units) part[m * 32 + ti] = unit(p.kind[j], W, ulong(r) * p.rowb[j], x + p.xoff[j], u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float s = 0.0f;
    for (uint m = 0; m < m_all; m++) {
        if (ti + 32 * m < units) s += part[m * 32 + ti];
    }
    float v = simd_sum(s);
    if (ti == 0) {
        if (p.flags & 1) v += out[p.ooff[j] + r];
        if ((p.flags & 4) && j == 0) {
            v = v / float(p.flags >> 8);
            v = v / (1.0f + exp(-v));
        }
        out[p.ooff[j] + r] = v;
    }
}
typedef decltype(mvns_k<false>) mvns_t;
template [[host_name("mvns")]] kernel mvns_t mvns_k<false>;
template [[host_name("mvns_deep")]] kernel mvns_t mvns_k<true>;

// `gateup` with the expert every token goes through as one more after the picked ones: its gate (GS: kind2,
// rowb2, units2) and its up (US: pad0, pad1, pad2 are its kind, bytes and units to a row) are tensors of their own.
template <bool D>
kernel void gateup2_k(constant P &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *GE [[buffer(1)]], const device uchar *UE [[buffer(2)]],
                    const device ulong *off [[buffer(3)]], const device float4 *h [[buffer(4)]], device float *act [[buffer(5)]],
                    const device uchar *GS [[buffer(6)]], const device uchar *US [[buffer(7)]], constant uint *ts [[buffer(29)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    if (D && tg.z) { off = tk_at(off, tg.z, ts[3]); h = tk_at(h, tg.z, ts[4]); act = tk_at(act, tg.z, ts[5]); }
    uint r0 = (tg.x * p.sgs + sg) * p.rps;
    for (uint k = 0; k < p.rps; k++) {
        uint r = r0 + k;
        if (r >= (p.n_used + 1) * p.ff) return;
        uint e = r / p.ff, rr = r % p.ff;
        float g, up;
        if (e < p.n_used) {
            g = simd_sum(row_part(p.kind, GE, off[2 * e] + ulong(rr) * p.rowb, h, p.units, ti));
            up = simd_sum(row_part(p.kind, UE, off[2 * e + 1] + ulong(rr) * p.rowb, h, p.units, ti));
        } else {
            g = simd_sum(row_part(p.kind2, GS, ulong(rr) * p.rowb2, h, p.units2, ti));
            up = simd_sum(row_part(p.pad0, US, ulong(rr) * p.pad1, h, p.pad2, ti));
        }
        if (ti == 0) {
            if (p.flags & 2) {
                act[2 * r] = g;
                act[2 * r + 1] = up;
            } else {
                act[r] = silu(g) * up;
            }
        }
    }
}
typedef decltype(gateup2_k<false>) gateup2_t;
template [[host_name("gateup2")]] kernel gateup2_t gateup2_k<false>;
template [[host_name("gateup2_deep")]] kernel gateup2_t gateup2_k<true>;

// `down` with the shared expert's down rows (DS: kind, rowb, units) times its own result (after the picked
// experts' in act) added: the picked experts' sum first, as `down` leaves it, then the shared one's as `mv` adds it.
template <bool D>
kernel void down2_k(constant P &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *DE [[buffer(1)]], const device ulong *off [[buffer(2)]],
                  const device float4 *act [[buffer(3)]], const device float *sw [[buffer(4)]], device float *out [[buffer(5)]],
                  const device uchar *DS [[buffer(6)]], constant uint *ts [[buffer(29)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    if (D && tg.z) { off = tk_at(off, tg.z, ts[2]); act = tk_at(act, tg.z, ts[3]); sw = tk_at(sw, tg.z, ts[4]); out = tk_at(out, tg.z, ts[5]); }
    uint r0 = (tg.x * p.sgs + sg) * p.rps;
    for (uint k = 0; k < p.rps; k++) {
        uint r = r0 + k;
        if (r >= p.rows) return;
        float sum = 0.0f;
        for (uint idx = ti; idx < p.n_used * p.units2; idx += 32) {
            uint e = idx / p.units2, u = idx % p.units2;
            sum += sw[e] * unit(p.kind2, DE, off[e] + ulong(r) * p.rowb2, act + e * (p.ff / 4), u);
        }
        sum = simd_sum(sum);
        // (by the shared expert's own gate, which lies after the picked experts' shares)
        float sh = sw[p.n_used] * simd_sum(row_part(p.kind, DS, ulong(r) * p.rowb, act + p.n_used * (p.ff / 4), p.units, ti));
        if (ti == 0) {
            if (p.flags & 1) sum += out[p.ooff + r];
            sh += sum;
            out[p.ooff + r] = sh;
        }
    }
}
typedef decltype(down2_k<false>) down2_t;
template [[host_name("down2")]] kernel down2_t down2_k<false>;
template [[host_name("down2_deep")]] kernel down2_t down2_k<true>;
