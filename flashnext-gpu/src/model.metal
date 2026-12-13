// ---- the rest of a token of Flash-Next (after kernels.metal's products): the hyper-connection mix and its
// combine, the state layer (convolution, delta rule, norms, gate), attention with its kept keys and values, the
// n-gram block. Plain 32-bit floats throughout; the rules are flashnext/src/refmodel.rs and whole.rs (llama.cpp's
// qwen4exp.cpp and delta-net-base.cpp), which these are checked against stage by stage (`fngpu check`).
// What an order is told: sixteen whole numbers and four floats, their meaning said at each kernel.
struct S {
    uint u[16];
    float f[4];
};

static inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

// Groups of n numbers, each group divided by the root of its mean square (u2 = 1: of its sum of squares) plus
// eps, then each number times a weight (u3 = 1: the weight at its place in the group; 2: at its place among all)
// and (u6 = 1) times the sigmoid of z at its place among all. A group of 32 threads to a group of numbers.
// u0 n, u1 groups, u4 where x begins, u5 where the result goes, u7 where z begins, u8 where the weights begin; f0 eps
template <bool D>
kernel void gnorm_k(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *x [[buffer(1)]], const device float *w [[buffer(2)]],
                  device float *out [[buffer(3)]], const device float *z [[buffer(4)]], constant uint *ts [[buffer(29)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    if (D && tg.z) { x = tk_at(x, tg.z, ts[1]); out = tk_at(out, tg.z, ts[3]); z = tk_at(z, tg.z, ts[4]); }
    uint n = p.u[0], g = tg.x;
    float ss = 0.0f;
    for (uint i = ti; i < n; i += 32) {
        float v = x[p.u[4] + g * n + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    float s = 1.0f / sqrt((p.u[2] == 0 ? ss / float(n) : ss) + p.f[0]);
    for (uint i = ti; i < n; i += 32) {
        float v = x[p.u[4] + g * n + i] * s;
        if (p.u[3] == 1) v *= w[p.u[8] + i];
        else if (p.u[3] == 2) v *= w[p.u[8] + (p.u[9] ? g % p.u[9] : g) * n + i];   // (u9: groups to a row, where rows of several tokens lie one after another)
        if (p.u[6] == 1) v *= sigmoid(z[p.u[7] + g * n + i]);
        out[p.u[5] + g * n + i] = v;
    }
}
typedef decltype(gnorm_k<false>) gnorm_t;
template [[host_name("gnorm")]] kernel gnorm_t gnorm_k<false>;
template [[host_name("gnorm_deep")]] kernel gnorm_t gnorm_k<true>;

// The same for long groups (the streams: 2,560 numbers each): a threadgroup of 1024 threads to a group, each
// thread two or three numbers, the 32 groups of threads' sums added up in turn. (With `gnorm`'s one group of 32
// threads to a stream the 97 mixes of a token cost 4 ms beside their products.) The sum's order is another than
// `gnorm`'s: the last bit of a result may differ.
template <bool D>
kernel void gnormw_k(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *x [[buffer(1)]], const device float *w [[buffer(2)]],
                   device float *out [[buffer(3)]], const device float *z [[buffer(4)]], constant uint *ts [[buffer(29)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    if (D && tg.z) { x = tk_at(x, tg.z, ts[1]); out = tk_at(out, tg.z, ts[3]); z = tk_at(z, tg.z, ts[4]); }
    threadgroup float part[32];
    uint n = p.u[0], g = tg.x;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 1024) {
        float v = x[p.u[4] + g * n + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint k = 0; k < 32; k++) tot += part[k];
    float s = 1.0f / sqrt((p.u[2] == 0 ? tot / float(n) : tot) + p.f[0]);
    for (uint i = tid; i < n; i += 1024) {
        float v = x[p.u[4] + g * n + i] * s;
        if (p.u[3] == 1) v *= w[p.u[8] + i];
        else if (p.u[3] == 2) v *= w[p.u[8] + (p.u[9] ? g % p.u[9] : g) * n + i];   // (u9: groups to a row, where rows of several tokens lie one after another)
        if (p.u[6] == 1) v *= sigmoid(z[p.u[7] + g * n + i]);
        out[p.u[5] + g * n + i] = v;
    }
}
typedef decltype(gnormw_k<false>) gnormw_t;
template [[host_name("gnormw")]] kernel gnormw_t gnormw_k<false>;
template [[host_name("gnormw_deep")]] kernel gnormw_t gnormw_k<true>;

// x[u1 + i] = silu(x[u1 + i] / f0), i < u0 (the mix's narrow middle)
kernel void mixmid(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], device float *x [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    if (i >= p.u[0]) return;
    float v = x[p.u[1] + i] / p.f[0];
    x[p.u[1] + i] = v / (1.0f + exp(-v));
}

// The one stream a block reads: out[u2 + i] = sum over the u1 streams of xn * sigmoid(gate), over u1. u0 n.
kernel void mixout(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *xn [[buffer(1)]], const device float *gate [[buffer(2)]],
                   device float *out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    // (u3: rows of several tokens one after another, or 0 for one)
    uint n = p.u[0], row = i / n, c = i % n, hc = p.u[1];
    if (row >= max(p.u[3], 1u)) return;
    float a = 0.0f;
    for (uint s = 0; s < hc; s++) a += xn[(row * hc + s) * n + c] * sigmoid(gate[(row * hc + s) * n + c]);
    out[p.u[2] + row * n + c] = a / float(hc);
}

// Every stream takes the block's output by its own weight: R[s n + i] += o[u3 + i] * 2 sigmoid(inj[u2 + s] / hc).
// u0 n, u1 hc
template <bool D>
kernel void combine_k(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], device float *R [[buffer(1)]], const device float *o [[buffer(2)]],
                    const device float *inj [[buffer(3)]], constant uint *ts [[buffer(29)]], uint3 gid [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint i = gid.x;
    if (D && gid.z) { R = tk_at(R, gid.z, ts[1]); o = tk_at(o, gid.z, ts[2]); inj = tk_at(inj, gid.z, ts[3]); }
    // (u4: rows of several tokens one after another, or 0 for one: a row's result is n numbers, its inject hc)
    uint n = p.u[0], hc = p.u[1], row = i / (n * hc), rem = i % (n * hc);
    if (row >= max(p.u[4], 1u)) return;
    R[i] += o[p.u[3] + row * n + rem % n] * (2.0f * sigmoid(inj[p.u[2] + row * hc + rem / n] / float(hc)));
}
typedef decltype(combine_k<false>) combine_t;
template [[host_name("combine")]] kernel combine_t combine_k<false>;
template [[host_name("combine_deep")]] kernel combine_t combine_k<true>;

// A mix's up product with its end (`mixout`) in one order: a group of 32 threads to a number c of
// the one stream, working out the hc rows s n + c (each as `mv` works a row out) and then the stream's number as
// mixout has it, sum over s of xn[s n + c] sigmoid(row), over hc. u: n_used hc, ff n. The same to the bit as mv +
// mixout; one order less a mix, and the gates never written.
template <bool D>
kernel void mvmix_k(constant P &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *W [[buffer(1)]], const device float4 *x [[buffer(2)]],
                  const device float *xn [[buffer(3)]], device float *out [[buffer(4)]], constant uint *ts [[buffer(29)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    if (D && tg.z) { x = tk_at(x, tg.z, ts[2]); xn = tk_at(xn, tg.z, ts[3]); out = tk_at(out, tg.z, ts[4]); }
    uint c = tg.x * p.sgs + sg, n = p.ff, hc = p.n_used;
    if (c >= n) return;
    float a = 0.0f;
    for (uint s = 0; s < hc; s++) {
        float g = simd_sum(row_part(p.kind, W, ulong(s * n + c) * p.rowb, x, p.units, ti));
        a += xn[s * n + c] * sigmoid(g);
    }
    if (ti == 0) out[c] = a / float(hc);
}
typedef decltype(mvmix_k<false>) mvmix_t;
template [[host_name("mvmix")]] kernel mvmix_t mvmix_k<false>;
template [[host_name("mvmix_deep")]] kernel mvmix_t mvmix_k<true>;

// `mvmix` with a group of 32 threads to each of a number's hc rows (each row worked out as mvmix works it out),
// the rows' gates met in the group's memory and the number made by the first group in mvmix's order: the same
// to the bit, hc times the groups at work (mvmix: hc rows one after another, 24 of a group's 32 threads idle on a
// row of 256). A threadgroup: p.rps numbers, hc groups each.
template <bool D>
kernel void mvmixs_k(constant P &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *W [[buffer(1)]], const device float4 *x [[buffer(2)]],
                  const device float *xn [[buffer(3)]], device float *out [[buffer(4)]], constant uint *ts [[buffer(29)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    if (D && tg.z) { x = tk_at(x, tg.z, ts[2]); xn = tk_at(xn, tg.z, ts[3]); out = tk_at(out, tg.z, ts[4]); }
    threadgroup float gs[32];
    uint n = p.ff, hc = p.n_used, q = sg / hc, s = sg % hc;
    uint c = tg.x * p.rps + q;
    float g = 0.0f;
    if (c < n) g = simd_sum(row_part(p.kind, W, ulong(s * n + c) * p.rowb, x, p.units, ti));
    if (ti == 0) gs[sg] = g;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s != 0 || ti != 0 || c >= n) return;
    float a = 0.0f;
    for (uint k = 0; k < hc; k++) a += xn[k * n + c] * sigmoid(gs[q * hc + k]);
    out[c] = a / float(hc);
}
typedef decltype(mvmixs_k<false>) mvmixs_t;
template [[host_name("mvmixs")]] kernel mvmixs_t mvmixs_k<false>;
template [[host_name("mvmixs_deep")]] kernel mvmixs_t mvmixs_k<true>;

// `mvmix` for rows of 8 units or fewer (a mix's up, 256 numbers a row): a group of 32 threads to a number, 8 threads
// to each of its hc ≤ 4 rows, each thread the unit mvmix's thread of its place works out; a row's 8 sums met as
// simd_sum meets them, neighbours first (lane ^ 1, ^ 2, ^ 4: measured the same to the bit on the M3 Ultra, halves
// first not; the 24 idle threads' zeros change nothing); the number then made as mvmix makes it. A row's work in 8
// threads instead of 32: a mix's up 16.0 → 11.4 µs.
template <bool D>
kernel void mvmix8_k(constant P &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uchar *W [[buffer(1)]], const device float4 *x [[buffer(2)]],
                  const device float *xn [[buffer(3)]], device float *out [[buffer(4)]], constant uint *ts [[buffer(29)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    if (D && tg.z) { x = tk_at(x, tg.z, ts[2]); xn = tk_at(xn, tg.z, ts[3]); out = tk_at(out, tg.z, ts[4]); }
    uint n = p.ff, hc = p.n_used, c = tg.x * p.sgs + sg;
    if (c >= n) return;
    uint s = ti / 8, l = ti % 8;
    float v = 0.0f;
    if (s < hc && l < p.units) v += unit(p.kind, W, ulong(s * n + c) * p.rowb, x, l);
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    float g0 = simd_shuffle(v, 0), g1 = simd_shuffle(v, 8), g2 = simd_shuffle(v, 16), g3 = simd_shuffle(v, 24);
    if (ti != 0) return;
    float a = 0.0f;
    for (uint k = 0; k < hc; k++) a += xn[k * n + c] * sigmoid(k == 0 ? g0 : k == 1 ? g1 : k == 2 ? g2 : g3);
    out[c] = a / float(hc);
}
typedef decltype(mvmix8_k<false>) mvmix8_t;
template [[host_name("mvmix8")]] kernel mvmix8_t mvmix8_k<false>;
template [[host_name("mvmix8_deep")]] kernel mvmix8_t mvmix8_k<true>;

// `combine` and then the next mix's norm (`gnormw` with a weight per stream) in one order, a threadgroup of 1024
// to a stream: the stream's numbers take the block's output as combine has it, are written, and are normed in
// gnormw's order. The same to the bit as the two. u0 n, u1 hc, u2 where the inject numbers begin; f0 eps.
template <bool D>
kernel void combnorm_k(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], device float *R [[buffer(1)]], const device float *o [[buffer(2)]],
                     const device float *inj [[buffer(3)]], const device float *w [[buffer(4)]], device float *out [[buffer(5)]], constant uint *ts [[buffer(29)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    if (D && tg.z) { R = tk_at(R, tg.z, ts[1]); o = tk_at(o, tg.z, ts[2]); inj = tk_at(inj, tg.z, ts[3]); out = tk_at(out, tg.z, ts[5]); }
    threadgroup float part[32];
    uint n = p.u[0], hc = p.u[1], g = tg.x;
    float take = 2.0f * sigmoid(inj[p.u[2] + g] / float(hc));
    float v[3];
    float ss = 0.0f;
    for (uint k = 0, i = tid; i < n; i += 1024, k++) {
        float r = R[g * n + i] + o[i] * take;
        R[g * n + i] = r;
        v[k] = r;
        ss += r * r;
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint k = 0; k < 32; k++) tot += part[k];
    float s = 1.0f / sqrt(tot / float(n) + p.f[0]);
    for (uint k = 0, i = tid; i < n; i += 1024, k++) out[g * n + i] = v[k] * s * w[g * n + i];
}
typedef decltype(combnorm_k<false>) combnorm_t;
template [[host_name("combnorm")]] kernel combnorm_t combnorm_k<false>;
template [[host_name("combnorm_deep")]] kernel combnorm_t combnorm_k<true>;

// out[u1 + i] = x[u0 + i], i < u2
kernel void copyf(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *x [[buffer(1)]], device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    if (i < p.u[2]) out[p.u[1] + i] = x[p.u[0] + i];
}

// A state layer's convolution over this token and the three before it, a channel by itself, then silu; the
// token's own projection takes the oldest one's place in the history (three tokens of u0 channels, from u2).
// u0 channels, u1 the token's position, u3 where the kernel's taps begin (four a channel, the newest last)
kernel void conv(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *qkv [[buffer(1)]], const device float *kern [[buffer(2)]],
                 device float *hist [[buffer(3)]], device float *act [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint ch = p.u[0], pos = p.u[1];
    if (i >= ch) return;
    float v = qkv[i];
    float c = 0.0f;
    for (uint back = 3; back >= 1; back--) {
        if (pos >= back) c += kern[p.u[3] + i * 4 + 3 - back] * hist[p.u[2] + ((pos - back) % 3) * ch + i];
    }
    c += kern[p.u[3] + i * 4 + 3] * v;
    hist[p.u[2] + (pos % 3) * ch + i] = v;
    act[i] = c / (1.0f + exp(-c));
}

// The delta rule: value head h keeps 128 rows of 128 (row j = what value j has learned of the keys); each row
// decays, takes the key by how far its answer to it is from the value, and answers the query. A group of 32
// threads to a row (four numbers a thread). u0 d (128), u1 key heads, u4..u7 where alpha, dt, a and beta begin;
// f0 1 / sqrt(d). qk: the normed queries then keys; act: the values after them. (`deltao`, for a pass of several
// tokens: the state taken from `from` and left in `st`, another buffer, so that the state as a token found it
// stays where it was, without a copy; a row's numbers are read and written by the same thread.)
template <bool O>
kernel void delta_k(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], device float *st [[buffer(1)]], const device float *qk [[buffer(2)]],
                  const device float *act [[buffer(3)]], const device float *alpha [[buffer(4)]], const device float *dt [[buffer(5)]],
                  const device float *aa [[buffer(6)]], const device float *beta [[buffer(7)]], device float *attn [[buffer(8)]],
                  const device float *from [[buffer(9)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint d = p.u[0], hk = p.u[1], g = tg.x, h = g / d, j = g % d, kh = h % hk;
    float decay = exp(softplus(alpha[p.u[4] + h] + dt[p.u[5] + h]) * aa[p.u[6] + h]);
    float b = sigmoid(beta[p.u[7] + h]);
    device float *col = st + (ulong(h) * d + j) * d;
    const device float *src = O ? from + (ulong(h) * d + j) * d : col;
    const device float *k = qk + (hk + kh) * d;
    const device float *q = qk + kh * d;
    float c[4];
    float sk = 0.0f;
    for (uint m = 0; m < 4; m++) {
        uint i = ti + 32 * m;
        c[m] = src[i] * decay;
        sk += c[m] * k[i];
    }
    sk = simd_sum(sk);
    float dj = (act[2 * hk * d + h * d + j] - sk) * b;
    float at = 0.0f;
    for (uint m = 0; m < 4; m++) {
        uint i = ti + 32 * m;
        c[m] += k[i] * dj;
        col[i] = c[m];
        at += c[m] * q[i] * p.f[0];
    }
    at = simd_sum(at);
    if (ti == 0) attn[h * d + j] = at;
}
typedef decltype(delta_k<false>) delta_t;
template [[host_name("delta")]] kernel delta_t delta_k<false>;
template [[host_name("deltao")]] kernel delta_t delta_k<true>;

// ---- a pass of several tokens through the decode path's orders (a token and the drafts after it), where the
// state layers' recurrences go from one token to the next: the same arithmetic as `conv` and `delta` token after
// token, in one order each.
// `conv` for u4 tokens in turn: token t's row of qkv u5 floats after the one before's, its result `ch` after. u6 = 1:
// before the second token writes its place in the history, what was there is kept in `save` (from u7), to go back
// to the history as the first token left it.
kernel void convk(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *qkv [[buffer(1)]], const device float *kern [[buffer(2)]],
                  device float *hist [[buffer(3)]], device float *act [[buffer(4)]], device float *save [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;
    uint ch = p.u[0];
    if (i >= ch) return;
    for (uint t = 0; t < p.u[4]; t++) {
        uint pos = p.u[1] + t;
        float v = qkv[t * p.u[5] + i];
        float c = 0.0f;
        for (uint back = 3; back >= 1; back--) {
            if (pos >= back) c += kern[p.u[3] + i * 4 + 3 - back] * hist[p.u[2] + ((pos - back) % 3) * ch + i];
        }
        c += kern[p.u[3] + i * 4 + 3] * v;
        if (t == 1 && p.u[6] == 1) save[p.u[7] + i] = hist[p.u[2] + (pos % 3) * ch + i];
        hist[p.u[2] + (pos % 3) * ch + i] = v;
        act[t * ch + i] = c / (1.0f + exp(-c));
    }
}
// ---- the drafting block's input (llama.cpp's qwen4exp graph_mtp): for a row t, its token's own row normed by
// enorm, and the streams the model left after the token before (h) each normed by its own row of hnorm, side by
// side, a stream's 2n numbers (what eh_proj then takes to the block's n). A threadgroup of 1024 a stream and half:
// tg.x = 2 (t hc + s) + which (0: the token's row, the same for every stream; 1: stream s of h). Row t's token
// row at e + t n; its streams at h + (t - u2) n hc, and with u2 = 1 row 0's at h0 (the rows before lie elsewhere).
// u0 n, u1 hc, u2 shift; f0 eps.
kernel void mtpin(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *e [[buffer(1)]], const device float *h0 [[buffer(2)]],
                  const device float *h [[buffer(3)]], const device float *en [[buffer(4)]], const device float *hn [[buffer(5)]], device float *X [[buffer(6)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    threadgroup float part[32];
    uint n = p.u[0], hc = p.u[1], shift = p.u[2], which = tg.x % 2, ts = tg.x / 2, t = ts / hc, s = ts % hc;
    const device float *hrow = (shift == 1 && t == 0) ? h0 : h + ulong(t - shift) * hc * n;
    const device float *src = which == 0 ? e + ulong(t) * n : hrow + s * n;
    const device float *w = which == 0 ? en : hn + s * n;
    device float *dst = X + ulong(ts) * 2 * n + which * n;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 1024) ss += src[i] * src[i];
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint k = 0; k < 32; k++) tot += part[k];
    float sc = 1.0f / sqrt(tot / float(n) + p.f[0]);
    for (uint i = tid; i < n; i += 1024) dst[i] = src[i] * sc * w[i];
}

// An attention layer's query heads (out of `full`, where a head's query and its gate lie side by side), key heads
// and value heads made ready: query and key normed (root mean square, a weight a place), turned by the token's
// place (pairs j, j + 32 of a head's first 64: cs holds a cosine and a sine a pair), the key and the value kept at
// the token's cell. A group of 32 threads to a head (eight numbers a thread).
// u0 the head's length (256), u1 query heads, u2 key heads, u3 the cell, u5 where the raw keys begin, u6 the raw values; f0 eps
kernel void aprep(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *full [[buffer(1)]], const device float *raw [[buffer(2)]],
                  const device float *qn [[buffer(3)]], const device float *kn [[buffer(4)]], const device float *cs [[buffer(5)]],
                  device float *q [[buffer(6)]], device float *K [[buffer(7)]], device float *V [[buffer(8)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2], g = tg.x;
    if (g >= nh + nkv) {
        uint h = g - nh - nkv;
        for (uint i = ti; i < hd; i += 32) V[(ulong(p.u[3]) * nkv + h) * hd + i] = raw[p.u[6] + h * hd + i];
        return;
    }
    bool isq = g < nh;
    uint h = isq ? g : g - nh;
    const device float *src = isq ? full + h * 2 * hd : raw + p.u[5] + h * hd;
    const device float *wn = isq ? qn : kn;
    float v[8];
    float ss = 0.0f;
    for (uint m = 0; m < 8; m++) {
        v[m] = src[ti + 32 * m];
        ss += v[m] * v[m];
    }
    ss = simd_sum(ss);
    float s = 1.0f / sqrt(ss / float(hd) + p.f[0]);
    for (uint m = 0; m < 8; m++) v[m] *= s * wn[ti + 32 * m];
    float c = cs[2 * ti], sn = cs[2 * ti + 1], x0 = v[0], x1 = v[1];
    v[0] = x0 * c - x1 * sn;
    v[1] = x0 * sn + x1 * c;
    device float *dst = isq ? q + h * hd : K + (ulong(p.u[3]) * nkv + h) * hd;
    for (uint m = 0; m < 8; m++) dst[ti + 32 * m] = v[m];
}

// A query head's score for a cell: its product with the cell's key (of the key head it reads), over the root of
// the head's length. A group of 32 threads to a (head, cell). u0 hd, u1 query heads, u2 key heads, u3 cells, u4 room for cells; f0 the scale
kernel void ascore(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *q [[buffer(1)]], const device float *K [[buffer(2)]],
                   device float *sc [[buffer(3)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2], cells = p.u[3];
    uint h = tg.x / cells, cell = tg.x % cells, kvh = h / (nh / nkv);
    float s = 0.0f;
    for (uint i = ti; i < hd; i += 32) s += K[(ulong(cell) * nkv + kvh) * hd + i] * q[h * hd + i];
    s = simd_sum(s) * p.f[0];
    if (ti == 0) sc[h * p.u[4] + cell] = s;
}

// A head's scores made shares that sum to one (u5 = 1: a cell's mask added first: 0, or minus infinity for a cell
// the token may not look at). A group of 32 threads to a head.
kernel void asoft(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], device float *sc [[buffer(1)]], const device float *mask [[buffer(2)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint cells = p.u[3], h = tg.x;
    device float *s = sc + h * p.u[4];
    float top = -INFINITY;
    for (uint c = ti; c < cells; c += 32) {
        float v = s[c] + (p.u[5] == 1 ? mask[c] : 0.0f);
        s[c] = v;
        top = max(top, v);
    }
    top = simd_max(top);
    float sum = 0.0f;
    for (uint c = ti; c < cells; c += 32) {
        float e = exp(s[c] - top);
        s[c] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    for (uint c = ti; c < cells; c += 32) s[c] /= sum;
}

// What a head takes of the values by its shares, and that let through by the head's gate (the sigmoid of the
// gate beside its query in `full`). A group of 32 threads to a number of a head.
kernel void amix(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *sc [[buffer(1)]], const device float *V [[buffer(2)]],
                 const device float *full [[buffer(3)]], device float *gated [[buffer(4)]], device float *pre [[buffer(5)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2], cells = p.u[3];
    uint h = tg.x / hd, i = tg.x % hd, kvh = h / (nh / nkv);
    float a = 0.0f;
    for (uint c = ti; c < cells; c += 32) a += sc[h * p.u[4] + c] * V[(ulong(c) * nkv + kvh) * hd + i];
    a = simd_sum(a);
    if (ti == 0) {
        pre[tg.x] = a;
        gated[tg.x] = a * sigmoid(full[h * 2 * hd + hd + i]);
    }
}

// The n-gram block's gate: each stream takes the table's value by how well its own content answers the table's
// key. A group of 32 threads to a stream. u0 n, u1 streams
kernel void plegate(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *key [[buffer(1)]], const device float *query [[buffer(2)]],
                    const device float *value [[buffer(3)]], device float *gated [[buffer(4)]], device float *gates [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint n = p.u[0], s = tg.x;
    float dot = 0.0f;
    for (uint i = ti; i < n; i += 32) dot += key[s * n + i] * query[s * n + i];
    dot = simd_sum(dot) / sqrt(float(n));
    float g = sigmoid(dot == 0.0f ? 0.0f : sign(dot) * sqrt(max(fabs(dot), 1e-6f)));
    for (uint i = ti; i < n; i += 32) gated[s * n + i] = value[i] * g;
    if (ti == 0) gates[s] = g;
}

// The n-gram block's end: every number of the streams takes its gated value and a convolution over the normed
// gated values of this token and those 3, 6 and 9 back (a ring of u4 tokens). u0 numbers, u1 the token's position, u2 taps, u3 tokens between taps
kernel void pleconv(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], device float *R [[buffer(1)]], const device float *gated [[buffer(2)]],
                    const device float *ring [[buffer(3)]], const device float *kern [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint n = p.u[0], pos = p.u[1], taps = p.u[2];
    if (i >= n) return;
    float acc = 0.0f;
    for (uint kk = 0; kk < taps; kk++) {
        uint back = (taps - 1 - kk) * p.u[3];
        if (pos >= back) acc += ring[((pos - back) % p.u[4]) * n + i] * kern[i * taps + kk];
    }
    R[i] += gated[i] + acc / (1.0f + exp(-acc));
}

// `plegate` for a stretch's tokens at once: a group of 32 threads to a stream of a token (tg.x = token * u1 +
// stream); the token's value u2 + token * u3 into `value`, its gates at token * 8 + stream.
kernel void plegateb(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *key [[buffer(1)]], const device float *query [[buffer(2)]],
                     const device float *value [[buffer(3)]], device float *gated [[buffer(4)]], device float *gates [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint n = p.u[0], s = tg.x, t = s / p.u[1];
    float dot = 0.0f;
    for (uint i = ti; i < n; i += 32) dot += key[s * n + i] * query[s * n + i];
    dot = simd_sum(dot) / sqrt(float(n));
    float g = sigmoid(dot == 0.0f ? 0.0f : sign(dot) * sqrt(max(fabs(dot), 1e-6f)));
    const device float *v = value + p.u[2] + t * p.u[3];
    for (uint i = ti; i < n; i += 32) gated[s * n + i] = v[i] * g;
    if (ti == 0) gates[t * 8 + s % p.u[1]] = g;
}

// `pleconv` for a stretch's tokens at once (u5 of them, the first at position u1): a token's normed gated values
// and those of the stretch's tokens before it are in `now` (u0 numbers a token), of the tokens before the stretch
// in the ring; the sums in `pleconv`'s order.
kernel void pleconvb(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], device float *R [[buffer(1)]], const device float *gated [[buffer(2)]],
                     const device float *ring [[buffer(3)]], const device float *kern [[buffer(4)]], const device float *now [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;   // an order after a layer whose experts are not all in the arena does nothing
    uint n = p.u[0], pos0 = p.u[1], taps = p.u[2];
    if (i >= n * p.u[5]) return;
    uint t = i / n, c = i % n, pos = pos0 + t;
    float acc = 0.0f;
    for (uint kk = 0; kk < taps; kk++) {
        uint back = (taps - 1 - kk) * p.u[3];
        if (pos >= back) {
            uint q = pos - back;
            acc += (q >= pos0 ? now[(q - pos0) * n + c] : ring[(q % p.u[4]) * n + c]) * kern[c * taps + kk];
        }
    }
    R[i] += gated[i] + acc / (1.0f + exp(-acc));
}

// After `pleconvb`: the stretch's last tokens' normed gated values into the ring (u0 numbers a token, u1 the
// stretch's first position, u2 its tokens, u4 the ring's tokens), as the tokens one at a time would leave it.
kernel void plering(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *now [[buffer(1)]], device float *ring [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;
    uint n = p.u[0], nt = p.u[2], keep = min(nt, p.u[4]);
    if (i >= keep * n) return;
    uint t = nt - keep + i / n, c = i % n;
    ring[((p.u[1] + t) % p.u[4]) * n + c] = now[t * n + c];
}

// Where an arena layer's experts lie (engine.rs writes one of these a block, from arena.rs's plan).
struct Lay {
    ulong base, slot;        // where the layer's size of slot begins in the arena, and a slot's bytes
    ulong first;             // that size's first slot's number
    ulong at[3], per[3];     // gate, up, down: where the tensor begins in its file, the bytes of one expert
    ulong pages[3];          // each part's room in a slot, in pages
};

// The router's turn on the graphics processor: the ten likeliest experts (of equal ones the lower-numbered
// first), their shares made to sum to one, the shared expert's gate; and for each of the ten where it lies in
// the arena, by the map (layer, expert) -> slot that the host keeps. An expert that is not there: the flag is
// set to the layer's number plus one, and every order after this one does nothing until the host has brought
// the expert in and cleared it. One threadgroup, a thread an expert.
// u0 layer, u1 experts, u2 used, u3 a page's bytes
kernel void route(constant S &p [[buffer(0)]], device uint *flag [[buffer(30)]], const device float *lg [[buffer(1)]],
                  device uint *sel [[buffer(2)]], device float *sw [[buffer(3)]], const device uint *smap [[buffer(4)]],
                  const device Lay *lay [[buffer(5)]], device ulong *offs [[buffer(6)]], device ulong *doff [[buffer(7)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort i [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    // (a prompt's tokens: a threadgroup a token, token t's numbers u5 after the one before's, its shares u6;
    // u4 = 1: the host finds the places itself, nothing is looked up here)
    uint il = p.u[0], ne = p.u[1], used = p.u[2], t = tg.x;
    lg += t * p.u[5];
    sel += t * (p.u[7] ? p.u[7] : used);   // (u7: a pass of several tokens writing, a token's picks of every block that far apart)
    sw += t * p.u[6];
    offs += t * 2 * used;
    doff += t * used;
    // One group of 32 threads (ne <= 512, used < 32): thread i holds the numbers i, i + 32, ...; the likeliest
    // are taken one at a time, the largest number and of equal ones the lower-numbered, which is the order the
    // ranks gave (a thread an expert counting the numbers above its own: 25 us a block, 512 threads on one core).
    float v[16];
    uint per = (ne + 31) / 32;
    for (uint k = 0; k < 16; k++) v[k] = (k < per && i + 32 * k < ne) ? lg[i + 32 * k] : -INFINITY;
    uint picks[32];
    for (uint r = 0; r < used; r++) {
        float b = -INFINITY;
        uint bk = 16;
        for (uint k = 0; k < per; k++) {
            if (i + 32 * k < ne && (bk == 16 || v[k] > b)) { b = v[k]; bk = k; }
        }
        float m = simd_max(b);
        uint idx = (bk < 16 && b == m) ? i + 32 * bk : 0xFFFFFFFFu;
        uint w = simd_min(idx);
        picks[r] = w;
        if (w == idx) v[bk] = -INFINITY;
    }
    if (i < used) {
        sel[il * used + i] = picks[i];
        float top = lg[picks[0]];
        float sum = 0.0f;
        for (uint k = 0; k < used; k++) sum += exp(lg[picks[k]] - top);
        uint e = picks[i];
        sw[i] = exp(lg[e] - top) / sum;
        if (p.u[4] == 1) return;
        uint s = smap[il * ne + e];
        if (s == 0xFFFFFFFFu) {
            flag[0] = il + 1;
        } else {
            ulong pg = ulong(p.u[3]);
            ulong part0 = lay[il].base + ulong(s - uint(lay[il].first)) * lay[il].slot;
            ulong o[3];
            for (uint part = 0; part < 3; part++) {
                ulong off = lay[il].at[part] + ulong(e) * lay[il].per[part];
                o[part] = part0 + (off & (pg - 1));
                part0 += lay[il].pages[part] * pg;
            }
            offs[2 * i] = o[0];
            offs[2 * i + 1] = o[1];
            doff[i] = o[2];
        }
    } else if (i == used) {
        sw[used] = sigmoid(lg[ne]);
    }
}

// ---- a prompt's experts grouped on the graphics processor, where every expert is in the arena: a block's router
// and its experts then follow each other with no turn of the host's between (a 385-token prompt was 97 command
// buffers, two a block). One threadgroup of 512, a thread an expert: it counts its entries (the tokens' ten picks
// in `sel`), the starts are summed in turn, and it writes its entries in the tokens' order as the host's grouping
// does (`ent` the entry's row of the vectors, `pos` where each pick's result lands), its tiles as b_experts_g cuts
// them (32 entries from the first on, what is left in a tile of 32, 16 or 8) into three runs of `u4` tiles, and
// the runs' sizes as the grids of the experts' orders (three numbers a part and run). Its three parts' places are
// found as the router finds them. u0 entries, u1 block, u2 a page's bytes, u3 the first entry's row, u4 a run's
// room, u5 row groups of gate and up, u6 of down, u7 1: tiles of 8, u8 picks a token, u9 experts a block (512 or
// fewer: the threads past them count nothing)
struct ETile {
    ulong off[3];
    uint start, cnt;
};
kernel void egroup(constant S &p [[buffer(0)]], device uint *flag [[buffer(30)]], const device uint *sel [[buffer(1)]],
                   const device uint *smap [[buffer(2)]], const device Lay *lay [[buffer(3)]], device uint *ent [[buffer(4)]],
                   device uint *pos [[buffer(5)]], device ETile *tiles [[buffer(6)]], device uint *grid [[buffer(7)]],
                   uint e [[thread_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;
    threadgroup uint cnt[512], tw[512], t16[512], t8[512], st[512];
    // (the picks read a piece at a time into the group's memory, where every thread goes through them)
    threadgroup ushort part[4096];
    uint n = p.u[0], il = p.u[1], eight = p.u[7];
    uint c = 0;
    for (uint j0 = 0; j0 < n; j0 += 4096) {
        uint m = min(n - j0, 4096u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = e; j < m; j += 512) part[j] = ushort(sel[j0 + j]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < m; j++) c += uint(part[j]) == e ? 1u : 0u;
    }
    uint rem = c % 32u;
    cnt[e] = c;
    tw[e] = c / 32u + (rem > 16u ? 1u : 0u);
    t16[e] = (rem > 0u && rem <= 16u && !(eight == 1u && rem <= 8u)) ? 1u : 0u;
    t8[e] = (eight == 1u && rem > 0u && rem <= 8u) ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        uint a = 0, b = 0, d = 0, f = 0;
        for (uint k = 0; k < 512; k++) {
            uint x0 = cnt[k], x1 = tw[k], x2 = t16[k], x3 = t8[k];
            st[k] = a; tw[k] = b; t16[k] = d; t8[k] = f;
            a += x0; b += x1; d += x2; f += x3;
        }
        uint tot[3] = {b, d, f};
        for (uint q = 0; q < 3; q++) {
            for (uint k = 0; k < 3; k++) {
                uint at = (q * 3 + k) * 3;
                grid[at] = tot[k];
                grid[at + 1] = q < 2 ? p.u[5] : p.u[6];
                grid[at + 2] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint start = st[e], k = 0;
    for (uint j0 = 0; j0 < n; j0 += 4096) {
        uint m = min(n - j0, 4096u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = e; j < m; j += 512) part[j] = ushort(sel[j0 + j]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) continue;
        for (uint j = 0; j < m; j++) {
            if (uint(part[j]) == e) {
                ent[start + k] = p.u[3] + (j0 + j) / p.u[8];
                pos[j0 + j] = start + k;
                k++;
            }
        }
    }
    if (c == 0u) return;
    uint s = smap[il * p.u[9] + e];
    if (s == 0xFFFFFFFFu) {
        flag[0] = il + 1;
        return;
    }
    ulong pg = ulong(p.u[2]);
    ulong part0 = lay[il].base + ulong(s - uint(lay[il].first)) * lay[il].slot;
    ulong o[3];
    for (uint q = 0; q < 3; q++) {
        ulong off = lay[il].at[q] + ulong(e) * lay[il].per[q];
        o[q] = part0 + (off & (pg - 1));
        part0 += lay[il].pages[q] * pg;
    }
    uint room = p.u[4], iw = tw[e], i16 = t16[e], i8 = t8[e];
    for (uint at = 0; at < c; at += 32u) {
        uint m = min(c - at, 32u);
        uint run = m > 16u ? 0u : (eight == 1u && m <= 8u) ? 2u : 1u;
        uint idx = run == 0u ? iw++ : run == 1u ? i16++ : i8++;
        device ETile &t = tiles[run * room + idx];
        t.off[0] = o[0];
        t.off[1] = o[1];
        t.off[2] = o[2];
        t.start = start + at;
        t.cnt = m;
    }
}

// out[u1 + i] = x[u0 + i], i < u2, as whole numbers
kernel void copyu(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device uint *x [[buffer(1)]], device uint *out [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    if (i < p.u[2]) out[p.u[1] + i] = x[p.u[0] + i];
}

// ---- a prompt read in chunks: the same products for several tokens at once. A row of weights is gone through
// once for a tile of 16 tokens (its bytes are read from memory once, not once a token), each token's product
// summed exactly as `mvn` sums it (the same thread takes the same units in the same turn), so a result is the
// same to the bit as the token's own order would give.
// A unit's weights made ready once (`ready`), then multiplied by as many tokens' vectors as there are (`dotq`):
// the same numbers in the same order as kernels.metal's `unit` (whose two halves these are), so the same bits.
// q: the unit's weights as they enter the products (whole numbers, or the weights themselves); c: its scales.
// False: a kind these are not written for (the i-quants with signs, the 2-bit kind): `unit` is used.
static inline bool ready(uint kind, const device uchar *W, ulong row, uint u, thread float4 *q, thread float *c) {
    switch (kind) {
        case 12: case 13: {
            uint bb = kind == 12 ? 144u : 176u;
            ulong blk = row + (u / 4) * bb;
            uint g = u & 3;
            scale_min(W + blk + 4, 2 * g, c[1], c[4]);
            scale_min(W + blk + 4, 2 * g + 1, c[2], c[5]);
            c[0] = half_at(W, blk);
            c[3] = half_at(W, blk + 2);
            ulong qs = blk + (kind == 12 ? 16 : 48) + g * 32, qh = blk + 16;
            for (uint l = 0; l < 8; l++) {
                uint v = rd32(W, qs + 4 * l);
                if (kind == 12) {
                    q[l] = float4(as_type<uchar4>(v & 0x0F0F0F0Fu));
                    q[8 + l] = float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu));
                } else {
                    uint h = rd32(W, qh + 4 * l);
                    q[l] = float4(as_type<uchar4>((v & 0x0F0F0F0Fu) | (((h >> (2 * g)) & 0x01010101u) << 4)));
                    q[8 + l] = float4(as_type<uchar4>(((v >> 4) & 0x0F0F0F0Fu) | (((h >> (2 * g + 1)) & 0x01010101u) << 4)));
                }
            }
            return true;
        }
        case 14: {
            const uint lo = 0x0F0F0F0Fu, two = 0x03030303u;
            ulong blk = row + (u / 4) * 210;
            uint n = (u >> 1) & 1, lh = u & 1;
            ulong ql = blk + n * 64 + lh * 16, qh = blk + 128 + n * 32 + lh * 16;
            for (uint i = 0; i < 4; i++) {
                uint a = rd32(W, ql + 4 * i), b = rd32(W, ql + 32 + 4 * i), h = rd32(W, qh + 4 * i);
                q[i] = float4(as_type<uchar4>((a & lo) | ((h & two) << 4))) - 32.0f;
                q[4 + i] = float4(as_type<uchar4>((b & lo) | (((h >> 2) & two) << 4))) - 32.0f;
                q[8 + i] = float4(as_type<uchar4>(((a >> 4) & lo) | (((h >> 4) & two) << 4))) - 32.0f;
                q[12 + i] = float4(as_type<uchar4>(((b >> 4) & lo) | (((h >> 6) & two) << 4))) - 32.0f;
            }
            const device uchar *sc = W + blk + 192 + n * 8 + lh;
            c[0] = half_at(W, blk + 208);
            c[1] = float(as_type<char>(sc[0]));
            c[2] = float(as_type<char>(sc[2]));
            c[3] = float(as_type<char>(sc[4]));
            c[4] = float(as_type<char>(sc[6]));
            return true;
        }
        case 23: case 20: {
            ulong qs;
            if (kind == 23) {
                ulong blk = row + (u / 8) * 136;
                uint ib = u & 7;
                uint sh = uint(*(const device ushort *)(W + blk + 2)), sl = W[blk + 4 + ib / 2];
                uint ls = ((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4);
                c[0] = half_at(W, blk) * float(int(ls) - 32);
                qs = blk + 8 + 16 * ib;
            } else {
                ulong blk = row + ulong(u) * 18;
                c[0] = half_at(W, blk);
                qs = blk + 2;
            }
            for (uint i = 0; i < 4; i++) {
                uint v = rd32(W, qs + 4 * i);
                q[i] = kv4(v & 0x0F0F0F0Fu);
                q[4 + i] = kv4((v >> 4) & 0x0F0F0F0Fu);
            }
            return true;
        }
        case 8: {
            ulong blk = row + ulong(u) * 34;
            c[0] = half_at(W, blk);
            for (uint i = 0; i < 8; i++) q[i] = float4(as_type<char4>(rd32(W, blk + 2 + 4 * i)));
            return true;
        }
        case 30: {
            const device ushort *p = (const device ushort *)(W + row + ulong(u) * 64);
            for (uint i = 0; i < 8; i++) q[i] = as_type<float4>(uint4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]) << 16);
            return true;
        }
        default:
            return false;
    }
}
static inline float dotq(uint kind, const thread float4 *q, const thread float *c, const device float4 *x, uint u) {
    switch (kind) {
        case 12: case 13: {
            uint xb = u * 16;
            float4 a0 = float4(0.0f), a1 = float4(0.0f), t0 = float4(0.0f), t1 = float4(0.0f);
            for (uint l = 0; l < 8; l++) {
                float4 x0 = x[xb + l], x1 = x[xb + 8 + l];
                a0 += q[l] * x0;
                a1 += q[8 + l] * x1;
                t0 += x0;
                t1 += x1;
            }
            return c[0] * (c[1] * sum4(a0) + c[2] * sum4(a1)) - c[3] * (c[4] * sum4(t0) + c[5] * sum4(t1));
        }
        case 14: {
            uint xb = (u / 4) * 64 + ((u >> 1) & 1) * 32 + (u & 1) * 4;
            float4 a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f), a4 = float4(0.0f);
            for (uint i = 0; i < 4; i++) {
                a1 += q[i] * x[xb + i];
                a2 += q[4 + i] * x[xb + 8 + i];
                a3 += q[8 + i] * x[xb + 16 + i];
                a4 += q[12 + i] * x[xb + 24 + i];
            }
            return c[0] * (c[1] * sum4(a1) + c[2] * sum4(a2) + c[3] * sum4(a3) + c[4] * sum4(a4));
        }
        case 23: case 20: {
            uint xb = u * 8;
            float4 acc = float4(0.0f);
            for (uint i = 0; i < 4; i++) acc += q[i] * x[xb + i] + q[4 + i] * x[xb + 4 + i];
            return c[0] * sum4(acc);
        }
        case 8: {
            uint xb = u * 8;
            float4 acc = float4(0.0f);
            for (uint i = 0; i < 8; i++) acc += q[i] * x[xb + i];
            return c[0] * sum4(acc);
        }
        default: {
            uint xb = u * 8;
            float4 acc = float4(0.0f);
            for (uint i = 0; i < 8; i++) acc += q[i] * x[xb + i];
            return sum4(acc);
        }
    }
}

struct MNB {
    uint n, sgs, rps, flags;
    uint nt, xoff, xstride, pad;          // tokens; where the first token's vector begins and how far apart the tokens' lie, in floats
    uint rows[8], kind[8], rowb[8], units[8], ooff[8], ostride[8];
};
kernel void mvnb(constant MNB &p [[buffer(0)]], const device uint *flag [[buffer(30)]],
                 const device uchar *W0 [[buffer(1)]], const device uchar *W1 [[buffer(2)]], const device uchar *W2 [[buffer(3)]],
                 const device uchar *W3 [[buffer(4)]], const device uchar *W4 [[buffer(5)]], const device uchar *W5 [[buffer(6)]],
                 const device uchar *W6 [[buffer(7)]], const device uchar *W7 [[buffer(8)]],
                 const device float4 *x [[buffer(9)]], device float *out [[buffer(10)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (flag[0] != 0u) return;
    uint r0 = (tg.x * p.sgs + sg) * p.rps, t0 = tg.y * 16;
    uint nt = min(16u, p.nt - t0);
    for (uint k = 0; k < p.rps; k++) {
        uint r = r0 + k, j = 0;
        while (j < p.n && r >= p.rows[j]) {
            r -= p.rows[j];
            j++;
        }
        if (j >= p.n) return;
        const device uchar *W = j == 0 ? W0 : j == 1 ? W1 : j == 2 ? W2 : j == 3 ? W3 : j == 4 ? W4 : j == 5 ? W5 : j == 6 ? W6 : W7;
        float s[16];
        for (uint t = 0; t < 16; t++) s[t] = 0.0f;
        ulong row = ulong(r) * p.rowb[j];
        uint kind = p.kind[j];
        float4 q[16];
        float c[6];
        for (uint u = ti; u < p.units[j]; u += 32) {
            if (p.flags != 2 && ready(kind, W, row, u, q, c)) {
                for (uint t = 0; t < nt; t++) s[t] += dotq(kind, q, c, x + (p.xoff + (t0 + t) * p.xstride) / 4, u);
            } else {
                // (flags = 2: every token through `unit` itself, as the first chunked reading had it)
                for (uint t = 0; t < nt; t++) s[t] += unit(kind, W, row, x + (p.xoff + (t0 + t) * p.xstride) / 4, u);
            }
        }
        for (uint t = 0; t < nt; t++) {
            float v = simd_sum(s[t]);
            if (ti == 0) out[p.ooff[j] + (t0 + t) * p.ostride[j] + r] = v;
        }
    }
}

// act[u1 + i] = silu(g[u2 + i]) * up[u3 + i], i < u0 (the shared expert's middle for a prompt's tokens)
kernel void shact(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *gu [[buffer(1)]],
                  device float *act [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;
    // u0 tokens, u1 the middle's width (640), u2 a token's room in gu (gate then up), u3 a token's room in act, u4 where in it
    uint row = i / p.u[1], c = i % p.u[1];
    if (row >= p.u[0]) return;
    float g = gu[row * p.u[2] + c], up = gu[row * p.u[2] + p.u[1] + c];
    act[row * p.u[3] + p.u[4] + c] = g / (1.0f + exp(-g)) * up;
}

// ---- a prompt's routed experts by groups: the tokens that picked an expert have their vectors laid side by
// side (`egather`), the expert's matrices are multiplied with all of them at once (gemm.metal), and a token's
// ten results are found again and added up by its shares, with the shared expert's by its gate (`eadd`).
// xg[j n + c] = x[ent[j] n + c]: entry j is of token ent[j]. u0 n, u1 entries
kernel void egather(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *x [[buffer(1)]], const device uint *ent [[buffer(2)]],
                    device float *xg [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;
    uint n = p.u[0], j = i / n;
    if (j >= p.u[1]) return;
    xg[i] = x[ent[j] * n + i % n];
}
// out[t n + r] = sum over a token's u1 picks k of sw[t u2 + k] * ye[pos[t u1 + k] n + r], and the shared expert's
// osh[t n + r] by sw[t u2 + u1]. u0 n, u3 tokens
kernel void eadd(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *ye [[buffer(1)]], const device uint *pos [[buffer(2)]],
                 const device float *sw [[buffer(3)]], const device float *osh [[buffer(4)]], device float *out [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;
    uint n = p.u[0], t = i / n, r = i % n, used = p.u[1];
    if (t >= p.u[3]) return;
    float a = 0.0f;
    for (uint k = 0; k < used; k++) a += sw[t * p.u[2] + k] * ye[pos[t * used + k] * n + r];
    out[t * n + r] = a + sw[t * p.u[2] + used] * osh[t * n + r];
}

// ---- a state layer for a stretch of a prompt's tokens in four orders (and one for the history), where the
// decode path's kernels take four a token: the same arithmetic in the same order for every token, the tokens'
// rows found by how far apart they lie.
// `conv` for u4 tokens: a token's row of qkv is u5 floats after the one before's, its result u0. The three
// tokens before a token are the stretch's own, or (for its first three) the history's. The history is not
// written here (`histb` after it): a token's reading and another's writing of one place would cross.
kernel void convb(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *qkv [[buffer(1)]], const device float *kern [[buffer(2)]],
                  const device float *hist [[buffer(3)]], device float *act [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;
    uint ch = p.u[0], t = id / ch, i = id % ch;
    if (t >= p.u[4]) return;
    uint pos = p.u[1] + t;
    float v = qkv[t * p.u[5] + i];
    float c = 0.0f;
    for (uint back = 3; back >= 1; back--) {
        if (pos >= back) {
            float was = t >= back ? qkv[(t - back) * p.u[5] + i] : hist[p.u[2] + ((pos - back) % 3) * ch + i];
            c += kern[p.u[3] + i * 4 + 3 - back] * was;
        }
    }
    c += kern[p.u[3] + i * 4 + 3] * v;
    act[t * ch + i] = c / (1.0f + exp(-c));
}
// the history after the stretch: its last three tokens' rows, each at its place's turn of the three
kernel void histb(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *qkv [[buffer(1)]], device float *hist [[buffer(2)]],
                  uint id [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;
    uint ch = p.u[0], k = id / ch, i = id % ch, nt = p.u[4];
    uint n = min(nt, 3u);
    if (k >= n) return;
    uint t = nt - n + k;
    hist[p.u[2] + ((p.u[1] + t) % 3) * ch + i] = qkv[t * p.u[5] + i];
}
// `gnorm` for many tokens: token t's groups begin u4 floats after the one before's in x (from u10 on in a
// token's row), u5 in out; its z (u6 = 1) u9 after, from u7 on. u0 n, u1 groups a token, u2, u3, u8 as gnorm's.
kernel void gnormb(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *x [[buffer(1)]], const device float *w [[buffer(2)]],
                   device float *out [[buffer(3)]], const device float *z [[buffer(4)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint n = p.u[0], t = tg.x / p.u[1], g = tg.x % p.u[1];
    const device float *xr = x + t * p.u[4] + p.u[10] + g * n;
    float ss = 0.0f;
    for (uint i = ti; i < n; i += 32) {
        float v = xr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    float s = 1.0f / sqrt((p.u[2] == 0 ? ss / float(n) : ss) + p.f[0]);
    for (uint i = ti; i < n; i += 32) {
        float v = xr[i] * s;
        if (p.u[3] == 1) v *= w[p.u[8] + i];
        else if (p.u[3] == 2) v *= w[p.u[8] + g * n + i];
        if (p.u[6] == 1) v *= sigmoid(z[t * p.u[9] + p.u[7] + g * n + i]);
        out[t * p.u[5] + g * n + i] = v;
    }
}
// `delta` for u2 tokens in their turn: a row of a head's state is a group's own (no other group reads it), so a
// group goes through all the tokens by itself, its four numbers a thread kept between them. qk: a token's normed
// queries and keys, u3 floats after the one before's; act (the values after them): u9; alpha and beta in a
// token's row of `proj`, u8 after the one before's, at u4 and u7; the answers: u10 after the one before's.
kernel void deltab(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], device float *st [[buffer(1)]], const device float *qk [[buffer(2)]],
                   const device float *act [[buffer(3)]], const device float *proj [[buffer(4)]], const device float *dt [[buffer(5)]],
                   const device float *aa [[buffer(6)]], device float *attn [[buffer(7)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint d = p.u[0], hk = p.u[1], g = tg.x, h = g / d, j = g % d, kh = h % hk;
    device float *col = st + (ulong(h) * d + j) * d;
    float c[4];
    for (uint m = 0; m < 4; m++) c[m] = col[ti + 32 * m];
    for (uint t = 0; t < p.u[2]; t++) {
        const device float *pr = proj + t * p.u[8];
        float decay = exp(softplus(pr[p.u[4] + h] + dt[p.u[5] + h]) * aa[p.u[6] + h]);
        float b = sigmoid(pr[p.u[7] + h]);
        const device float *k = qk + t * p.u[3] + (hk + kh) * d;
        const device float *q = qk + t * p.u[3] + kh * d;
        float sk = 0.0f;
        for (uint m = 0; m < 4; m++) {
            uint i = ti + 32 * m;
            c[m] = c[m] * decay;
            sk += c[m] * k[i];
        }
        sk = simd_sum(sk);
        float dj = (act[t * p.u[9] + 2 * hk * d + h * d + j] - sk) * b;
        float at = 0.0f;
        for (uint m = 0; m < 4; m++) {
            uint i = ti + 32 * m;
            c[m] += k[i] * dj;
            at += c[m] * q[i] * p.f[0];
        }
        at = simd_sum(at);
        if (ti == 0) attn[t * p.u[10] + h * d + j] = at;
    }
    for (uint m = 0; m < 4; m++) col[ti + 32 * m] = c[m];
}

// ---- an attention layer for a stretch of a prompt's tokens in four orders, where the decode path's kernels take
// four a token: every token's keys and values are kept first (they wait for no other token), then every token
// looks at the cells up to its own. The same arithmetic in the same order for each token.
// `aprep` for u7 tokens: token t's row of `full` (and of the raw keys and values) is u8 floats after the one
// before's, its cell u3 + t, its turns 64 floats after the one before's, its queries u9 after.
kernel void aprepb(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *full [[buffer(1)]], const device float *raw [[buffer(2)]],
                   const device float *qn [[buffer(3)]], const device float *kn [[buffer(4)]], const device float *cs [[buffer(5)]],
                   device float *q [[buffer(6)]], device float *K [[buffer(7)]], device float *V [[buffer(8)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2], per = nh + 2 * nkv, t = tg.x / per, g = tg.x % per;
    ulong cell = ulong(p.u[3] + t);
    full += t * p.u[8];
    raw += t * p.u[8];
    cs += t * 64;
    if (g >= nh + nkv) {
        uint h = g - nh - nkv;
        for (uint i = ti; i < hd; i += 32) V[(cell * nkv + h) * hd + i] = raw[p.u[6] + h * hd + i];
        return;
    }
    bool isq = g < nh;
    uint h = isq ? g : g - nh;
    const device float *src = isq ? full + h * 2 * hd : raw + p.u[5] + h * hd;
    const device float *wn = isq ? qn : kn;
    float v[8];
    float ss = 0.0f;
    for (uint m = 0; m < 8; m++) {
        v[m] = src[ti + 32 * m];
        ss += v[m] * v[m];
    }
    ss = simd_sum(ss);
    float s = 1.0f / sqrt(ss / float(hd) + p.f[0]);
    for (uint m = 0; m < 8; m++) v[m] *= s * wn[ti + 32 * m];
    float c = cs[2 * ti], sn = cs[2 * ti + 1], x0 = v[0], x1 = v[1];
    v[0] = x0 * c - x1 * sn;
    v[1] = x0 * sn + x1 * c;
    device float *dst = isq ? q + t * p.u[9] + h * hd : K + (cell * nkv + h) * hd;
    for (uint m = 0; m < 8; m++) dst[ti + 32 * m] = v[m];
}
// `ascore` for the stretch: a group to a (cell, head, token); token t looks at cells 0 .. u3 + t (u3: the cells
// before the stretch). Its scores: head h's row begins (t nh + h) u4 floats into sc.
kernel void ascoreb(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *q [[buffer(1)]], const device float *K [[buffer(2)]],
                    device float *sc [[buffer(3)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2];
    uint cell = tg.x, h = tg.y, t = tg.z, kvh = h / (nh / nkv);
    if (cell > p.u[3] + t) return;
    float s = 0.0f;
    for (uint i = ti; i < hd; i += 32) s += K[(ulong(cell) * nkv + kvh) * hd + i] * q[t * p.u[9] + h * hd + i];
    s = simd_sum(s) * p.f[0];
    if (ti == 0) sc[ulong(t * nh + h) * p.u[4] + cell] = s;
}
// `asoft` for the stretch: a group to a (head, token), over the token's own cells
kernel void asoftb(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], device float *sc [[buffer(1)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint nh = p.u[1], h = tg.x % nh, t = tg.x / nh, cells = p.u[3] + t + 1;
    device float *s = sc + ulong(t * nh + h) * p.u[4];
    float top = -INFINITY;
    for (uint c = ti; c < cells; c += 32) top = max(top, s[c] + 0.0f);
    top = simd_max(top);
    float sum = 0.0f;
    for (uint c = ti; c < cells; c += 32) {
        float e = exp(s[c] - top);
        s[c] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    for (uint c = ti; c < cells; c += 32) s[c] /= sum;
}
// `amix` for the stretch: a group to a (number of a head, token)
kernel void amixb(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *sc [[buffer(1)]], const device float *V [[buffer(2)]],
                  const device float *full [[buffer(3)]], device float *gated [[buffer(4)]], device float *pre [[buffer(5)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2], t = tg.y, cells = p.u[3] + t + 1;
    uint h = tg.x / hd, i = tg.x % hd, kvh = h / (nh / nkv);
    const device float *s = sc + ulong(t * nh + h) * p.u[4];
    float a = 0.0f;
    for (uint c = ti; c < cells; c += 32) a += s[c] * V[(ulong(c) * nkv + kvh) * hd + i];
    a = simd_sum(a);
    if (ti == 0) {
        pre[t * p.u[9] + tg.x] = a;
        gated[t * p.u[9] + tg.x] = a * sigmoid(full[t * p.u[8] + h * 2 * hd + hd + i]);
    }
}

// ---- attention for a stretch whose tokens look at chosen cells only (a prompt longer than the indexer keeps
// whole: a token looks at the blocks its query answers best and at its own). A token's cells are a list (u4
// numbers of room a token; cnt[t] of them used), and the scores, the shares and the mix go over the list, not over
// every cell there is with most of them masked out.
kernel void ascorel(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *q [[buffer(1)]], const device float *K [[buffer(2)]],
                    device float *sc [[buffer(3)]], const device uint *list [[buffer(4)]], const device uint *cnt [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2];
    uint j = tg.x, h = tg.y, t = tg.z, kvh = h / (nh / nkv);
    if (j >= cnt[t]) return;
    ulong cell = ulong(list[t * p.u[4] + j]);
    float s = 0.0f;
    for (uint i = ti; i < hd; i += 32) s += K[(cell * nkv + kvh) * hd + i] * q[t * p.u[9] + h * hd + i];
    s = simd_sum(s) * p.f[0];
    if (ti == 0) sc[ulong(t * nh + h) * p.u[4] + j] = s;
}
kernel void asoftl(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], device float *sc [[buffer(1)]], const device uint *cnt [[buffer(2)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint nh = p.u[1], h = tg.x % nh, t = tg.x / nh, cells = cnt[t];
    device float *s = sc + ulong(t * nh + h) * p.u[4];
    float top = -INFINITY;
    for (uint c = ti; c < cells; c += 32) top = max(top, s[c]);
    top = simd_max(top);
    float sum = 0.0f;
    for (uint c = ti; c < cells; c += 32) {
        float e = exp(s[c] - top);
        s[c] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    for (uint c = ti; c < cells; c += 32) s[c] /= sum;
}
kernel void amixl(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *sc [[buffer(1)]], const device float *V [[buffer(2)]],
                  const device float *full [[buffer(3)]], device float *gated [[buffer(4)]], device float *pre [[buffer(5)]],
                  const device uint *list [[buffer(6)]], const device uint *cnt [[buffer(7)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2], t = tg.y, cells = cnt[t];
    uint h = tg.x / hd, i = tg.x % hd, kvh = h / (nh / nkv);
    const device float *s = sc + ulong(t * nh + h) * p.u[4];
    const device uint *l = list + t * p.u[4];
    float a = 0.0f;
    for (uint c = ti; c < cells; c += 32) a += s[c] * V[(ulong(l[c]) * nkv + kvh) * hd + i];
    a = simd_sum(a);
    if (ti == 0) {
        pre[t * p.u[9] + tg.x] = a;
        gated[t * p.u[9] + tg.x] = a * sigmoid(full[t * p.u[8] + h * 2 * hd + hd + i]);
    }
}

// The same over the lists with fewer, larger pieces of work (a group of threads for every (cell, head, token) had
// 256 products to do and the graphics processor spent its time handing groups out: a prompt's chosen-cell
// attention cost 2.7 ms a token). `asl`: a group of 32 threads to a (head, token); a thread takes every 32nd of
// the token's cells, works out the head's score for each by itself, and the group turns the scores into shares.
kernel void asl(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float4 *q [[buffer(1)]], const device float4 *K [[buffer(2)]],
                device float *sc [[buffer(3)]], const device uint *list [[buffer(4)]], const device uint *cnt [[buffer(5)]],
                uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2], h = tg.x % nh, t = tg.x / nh, kvh = h / (nh / nkv), cells = cnt[t];
    const device float4 *qv = q + (t * p.u[9] + h * hd) / 4;
    const device uint *l = list + t * p.u[4];
    device float *s = sc + ulong(t * nh + h) * p.u[4];
    float top = -INFINITY;
    for (uint c = ti; c < cells; c += 32) {
        const device float4 *kv = K + ((ulong(l[c]) * nkv + kvh) * hd) / 4;
        float4 a = float4(0.0f);
        for (uint i = 0; i < hd / 4; i++) a += kv[i] * qv[i];
        float v = (a.x + a.y + a.z + a.w) * p.f[0];
        s[c] = v;
        top = max(top, v);
    }
    top = simd_max(top);
    float sum = 0.0f;
    for (uint c = ti; c < cells; c += 32) {
        float e = exp(s[c] - top);
        s[c] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    for (uint c = ti; c < cells; c += 32) s[c] /= sum;
}
// `amixt`: a thread to a number of a head of a token, going through the token's cells by itself
kernel void amixt(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *sc [[buffer(1)]], const device float *V [[buffer(2)]],
                  const device float *full [[buffer(3)]], device float *gated [[buffer(4)]], device float *pre [[buffer(5)]],
                  const device uint *list [[buffer(6)]], const device uint *cnt [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2], qh = p.u[9], t = id / qh, x = id % qh;
    if (t >= p.u[7]) return;
    uint h = x / hd, i = x % hd, kvh = h / (nh / nkv), cells = cnt[t];
    const device float *s = sc + ulong(t * nh + h) * p.u[4];
    const device uint *l = list + t * p.u[4];
    float a = 0.0f;
    for (uint c = 0; c < cells; c++) a += s[c] * V[(ulong(l[c]) * nkv + kvh) * hd + i];
    pre[t * qh + x] = a;
    gated[t * qh + x] = a * sigmoid(full[t * p.u[8] + h * 2 * hd + hd + i]);
}

// For the attention worked out as matrix products (gemm.metal's att_mm): a head's raw scores over its token's
// list made shares (each times f0 first), the places after the token's cells up to a whole 32 set to zero (the
// mix's product goes over them); and the mix let through by the head's gate.
kernel void asoftz(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], device float *sc [[buffer(1)]], const device uint *cnt [[buffer(2)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint nh = p.u[1], h = tg.x % nh, t = tg.x / nh, cells = cnt[t];
    device float *s = sc + ulong(t * nh + h) * p.u[4];
    float top = -INFINITY;
    for (uint c = ti; c < cells; c += 32) {
        float v = s[c] * p.f[0];
        s[c] = v;
        top = max(top, v);
    }
    top = simd_max(top);
    float sum = 0.0f;
    for (uint c = ti; c < cells; c += 32) {
        float e = exp(s[c] - top);
        s[c] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    for (uint c = ti; c < cells; c += 32) s[c] /= sum;
    uint pad = ((cells + 31u) / 32u) * 32u;
    if (cells + ti < pad) s[cells + ti] = 0.0f;
}
kernel void agate(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *pre [[buffer(1)]], const device float *full [[buffer(2)]],
                  device float *gated [[buffer(3)]], uint id [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;
    uint hd = p.u[0], qh = p.u[9], t = id / qh, x = id % qh;
    if (t >= p.u[7]) return;
    uint h = x / hd, i = x % hd;
    gated[id] = pre[id] * sigmoid(full[t * p.u[8] + h * 2 * hd + hd + i]);
}

// ---- the indexer's choice on the graphics processor, for a token written (no hand-over to the host).
// `ipool`: the pooled key of blocks u2, u2 + 1, ... (a group of 32 threads to a block): the mean of the block's
// u0 raw keys, normed (root mean square, f0 eps), times the norm's weight, turned by the block's first place
// (pcs: a row of 32 cosines and sines a block, from the host). u1 the key's length (128).
kernel void ipool(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *ikc [[buffer(1)]], const device float *kn [[buffer(2)]],
                  const device float *pcs [[buffer(3)]], device float *pk [[buffer(4)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint ratio = p.u[0], d = p.u[1], b = p.u[2] + tg.x;
    float v[4];
    float ss = 0.0f;
    for (uint m = 0; m < 4; m++) {
        uint i = ti + 32 * m;
        float a = 0.0f;
        for (uint j = 0; j < ratio; j++) a += ikc[(ulong(b) * ratio + j) * d + i];
        v[m] = a / float(ratio);
        ss += v[m] * v[m];
    }
    ss = simd_sum(ss);
    float s = 1.0f / sqrt(ss / float(d) + p.f[0]);
    for (uint m = 0; m < 4; m++) v[m] = v[m] * s * kn[ti + 32 * m];
    float c = pcs[ulong(b) * 64 + 2 * ti], sn = pcs[ulong(b) * 64 + 2 * ti + 1], x0 = v[0], x1 = v[1];
    v[0] = x0 * c - x1 * sn;
    v[1] = x0 * sn + x1 * c;
    for (uint m = 0; m < 4; m++) pk[ulong(b) * d + ti + 32 * m] = v[m];
}

// an exclusive sum over the 1,024 threads of a threadgroup (32 groups of 32)
static inline uint scan1024(uint v, ushort sg, ushort lane, threadgroup uint *part) {
    uint x = simd_prefix_exclusive_sum(v);
    if (lane == 31) part[sg] = x + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0;
    for (uint k = 0; k < sg; k++) base += part[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return base + x;
}
static inline uint pos_bits(float x) { return as_type<uint>(x) & 0x7FFFFFFFu; }

// `ichoose`: the cells the token at u0 looks at, in order, into `list` (and how many into cnt[0]): the u2 blocks
// of u1 tokens whose pooled keys its indexer query answers best (of equal scores the lower-numbered first, as
// the host's sort has it), each block's cells, then the cells of its own unfinished block. Scores: the sum over
// the u3 heads of max(q . k, 0), over the root of the key's length u4. The u2-th best score is found on its
// bits, a byte at a time (the scores are not negative: their bits are in their order). One threadgroup of 1,024
// threads; a thread takes a run of blocks. u5: where the indexer query begins in `proj`; f0 eps.
kernel void ichoose(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *proj [[buffer(1)]],
                    const device float *qn [[buffer(2)]], const device float *cs [[buffer(3)]], const device float4 *pk [[buffer(4)]],
                    device float *sc [[buffer(5)]], device uint *list [[buffer(6)]], device uint *cnt [[buffer(7)]],
                    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (flag[0] != 0u) return;
    uint pos = p.u[0], ratio = p.u[1], top = p.u[2], heads = p.u[3], d = p.u[4];
    uint visible = (pos + 1) / ratio, own0 = visible * ratio;
    threadgroup float qf[512];
    threadgroup atomic_uint hist[256];
    threadgroup uint part[32];
    threadgroup uint bin_s, need_s;
    if (visible <= top) {
        for (uint c = tid; c <= pos; c += 1024) list[c] = c;
        if (tid == 0) cnt[0] = pos + 1;
        return;
    }
    // the query: each head normed, times the norm's weight, turned by the token's place
    if (sg < heads) {
        const device float *q = proj + p.u[5] + sg * d;
        float v[4];
        float ss = 0.0f;
        for (uint m = 0; m < 4; m++) {
            v[m] = q[lane + 32 * m];
            ss += v[m] * v[m];
        }
        ss = simd_sum(ss);
        float s = 1.0f / sqrt(ss / float(d) + p.f[0]);
        for (uint m = 0; m < 4; m++) v[m] = v[m] * s * qn[lane + 32 * m];
        float c = cs[2 * lane], sn = cs[2 * lane + 1], x0 = v[0], x1 = v[1];
        v[0] = x0 * c - x1 * sn;
        v[1] = x0 * sn + x1 * c;
        for (uint m = 0; m < 4; m++) qf[sg * d + lane + 32 * m] = v[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint per = (visible + 1023) / 1024, b0 = min(uint(tid) * per, visible), b1 = min(b0 + per, visible);
    float inv = 1.0f / sqrt(float(d));
    const threadgroup float4 *q4 = (const threadgroup float4 *)qf;
    for (uint b = b0; b < b1; b++) {
        const device float4 *k = pk + ulong(b) * (d / 4);
        float tot = 0.0f;
        for (uint h = 0; h < heads; h++) {
            float4 a = float4(0.0f);
            for (uint i = 0; i < d / 4; i++) a += q4[h * (d / 4) + i] * k[i];
            tot += max(a.x + a.y + a.z + a.w, 0.0f);
        }
        sc[b] = as_type<float>(pos_bits(tot * inv));
    }
    // the u2-th best score's bits, a byte at a time
    uint want = top, prefix = 0, mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = tid; i < 256; i += 1024) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = b0; b < b1; b++) {
            uint v = pos_bits(sc[b]);
            if ((v & mask) == prefix) atomic_fetch_add_explicit(&hist[(v >> uint(shift)) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint cum = 0, bin = 0;
            for (int k = 255; k >= 0; k--) {
                uint h = atomic_load_explicit(&hist[k], memory_order_relaxed);
                if (cum + h >= want) {
                    bin = uint(k);
                    break;
                }
                cum += h;
            }
            bin_s = bin;
            need_s = want - cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= bin_s << uint(shift);
        mask |= 255u << uint(shift);
        want = need_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the blocks: every one above that score, and of those with it the lowest-numbered `want`
    uint eq = 0;
    for (uint b = b0; b < b1; b++) eq += pos_bits(sc[b]) == prefix ? 1u : 0u;
    uint eq0 = scan1024(eq, sg, lane, part);
    uint taken = 0, e = eq0;
    for (uint b = b0; b < b1; b++) {
        uint v = pos_bits(sc[b]);
        bool sel = v > prefix || (v == prefix && e < want);
        e += v == prefix ? 1u : 0u;
        taken += sel ? 1u : 0u;
    }
    uint r = scan1024(taken, sg, lane, part);
    e = eq0;
    for (uint b = b0; b < b1; b++) {
        uint v = pos_bits(sc[b]);
        bool sel = v > prefix || (v == prefix && e < want);
        e += v == prefix ? 1u : 0u;
        if (sel) {
            for (uint j = 0; j < ratio; j++) list[r * ratio + j] = b * ratio + j;
            r++;
        }
    }
    for (uint c = own0 + tid; c <= pos; c += 1024) list[top * ratio + (c - own0)] = c;
    if (tid == 0) cnt[0] = top * ratio + (pos + 1 - own0);
}

// ---- a written token's attention in pieces of 64 cells (each cell's key and value read once for the twelve
// query heads that share it, where a group a head and cell read them twelve times over): a threadgroup of 256
// threads takes a piece and a key head, works out its twelve heads' scores, their shares within the piece (with
// the piece's largest score and the shares' sum kept), and what the heads take of the piece's values; `dcomb`
// then puts the pieces together, each by how its largest score stands to the largest of all. The sum's order is
// not `ascore` / `amix`'s: the last bits of a result differ.
// u0 the head's length (256), u1 query heads, u2 key heads, u3 cells a piece (64), u4 = 1: the cells are 0, 1,
// ... u5 - 1 (else the list's, cnt[0] of them); f0 1 / root of the head's length.
// (PC: cells a piece, 64, 32 or 16 — fewer cells a piece give more threadgroups to a short conversation: 876
// cells are 28 threadgroups in pieces of 64)
template <uint PC>
static inline void dattn_k(constant S &p, const device float *q, const device float *K, const device float *V, const device uint *list, const device uint *cnt,
                           device float *po, device float *pml, uint3 tg, ushort tid, ushort sg, ushort lane,
                           threadgroup float (*P)[PC], threadgroup uint *cell, threadgroup float *ms, threadgroup float *ls) {
    constexpr uint HG = 12;
    uint hd = p.u[0], nh = p.u[1], nkv = p.u[2], g = tg.y, piece = tg.x, hpg = nh / nkv;
    uint count = p.u[4] == 1u ? p.u[5] : cnt[0];
    uint c0 = piece * PC;
    if (tid < PC) cell[tid] = c0 + tid < count ? (p.u[4] == 1u ? c0 + tid : list[c0 + tid]) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // scores: a group of 32 threads to a cell in turn, a thread eight numbers of the key
    float4 qa[HG], qb[HG];
    for (uint h = 0; h < hpg; h++) {
        const device float4 *qh = (const device float4 *)(q + (g * hpg + h) * hd) + lane * 2;
        qa[h] = qh[0];
        qb[h] = qh[1];
    }
    for (uint c = sg; c < PC; c += 8) {
        bool live = c0 + c < count;
        float4 ka = float4(0.0f), kb = float4(0.0f);
        if (live) {
            const device float4 *kr = (const device float4 *)(K + (ulong(cell[c]) * nkv + g) * hd) + lane * 2;
            ka = kr[0];
            kb = kr[1];
        }
        for (uint h = 0; h < hpg; h++) {
            float4 t = qa[h] * ka + qb[h] * kb;
            float s = simd_sum(t.x + t.y + t.z + t.w);
            if (lane == 0) P[h][c] = live ? s * p.f[0] : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // the shares within the piece, a group of 32 threads to a head
    for (uint h = sg; h < hpg; h += 8) {
        if (PC == 64) {
            float a = P[h][lane], b = P[h][lane + 32];
            float m = simd_max(max(a, b));
            float ea = m == -INFINITY ? 0.0f : exp(a - m), eb = m == -INFINITY ? 0.0f : exp(b - m);
            P[h][lane] = ea;
            P[h][lane + 32] = eb;
            float l = simd_sum(ea + eb);
            if (lane == 0) {
                ms[h] = m;
                ls[h] = l;
            }
        } else {
            float a = lane < PC ? P[h][lane % PC] : -INFINITY;
            float m = simd_max(a);
            float ea = (m == -INFINITY || lane >= PC) ? 0.0f : exp(a - m);
            if (lane < PC) P[h][lane] = ea;
            float l = simd_sum(ea);
            if (lane == 0) {
                ms[h] = m;
                ls[h] = l;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // what the heads take of the piece's values: a thread to a number of the value
    float acc[HG];
    for (uint h = 0; h < hpg; h++) acc[h] = 0.0f;
    uint n = min(PC, count > c0 ? count - c0 : 0u);
    for (uint c = 0; c < n; c++) {
        float v = V[(ulong(cell[c]) * nkv + g) * hd + tid];
        for (uint h = 0; h < hpg; h++) acc[h] += P[h][c] * v;
    }
    for (uint h = 0; h < hpg; h++) po[(ulong(piece) * nh + g * hpg + h) * hd + tid] = acc[h];
    if (tid < hpg) {
        pml[(piece * nh + g * hpg + tid) * 2] = ms[tid];
        pml[(piece * nh + g * hpg + tid) * 2 + 1] = ls[tid];
    }
}
#define DATTN(NAME, PC) \
kernel void NAME(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *q [[buffer(1)]], const device float *K [[buffer(2)]], \
                 const device float *V [[buffer(3)]], const device uint *list [[buffer(4)]], const device uint *cnt [[buffer(5)]], \
                 device float *po [[buffer(6)]], device float *pml [[buffer(7)]], \
                 uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], \
                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float P[12][PC]; \
    threadgroup uint cell[PC]; \
    threadgroup float ms[12], ls[12]; \
    if (flag[0] != 0u) return; \
    dattn_k<PC>(p, q, K, V, list, cnt, po, pml, tg, tid, sg, lane, P, cell, ms, ls); \
}
DATTN(dattn, 64)
DATTN(dattn32, 32)
DATTN(dattn16, 16)
// The pieces put together, a thread to a number of a head: what the head takes of all the cells, and that let
// through by its gate. u0 the head's length, u6 pieces, u9 query numbers (heads x length).
kernel void dcomb(constant S &p [[buffer(0)]], const device uint *flag [[buffer(30)]], const device float *po [[buffer(1)]], const device float *pml [[buffer(2)]],
                  const device float *full [[buffer(3)]], device float *gated [[buffer(4)]], device float *pre [[buffer(5)]], uint id [[thread_position_in_grid]]) {
    if (flag[0] != 0u) return;
    uint hd = p.u[0], qh = p.u[9], pieces = p.u[6];
    if (id >= qh) return;
    uint h = id / hd, i = id % hd, nh = qh / hd;
    float M = -INFINITY;
    for (uint s = 0; s < pieces; s++) M = max(M, pml[(s * nh + h) * 2]);
    float o = 0.0f, l = 0.0f;
    for (uint s = 0; s < pieces; s++) {
        float m = pml[(s * nh + h) * 2];
        float w = m == -INFINITY ? 0.0f : exp(m - M);
        o += w * po[(ulong(s) * nh + h) * hd + i];
        l += w * pml[(s * nh + h) * 2 + 1];
    }
    float a = o / l;
    pre[id] = a;
    gated[id] = a * sigmoid(full[h * 2 * hd + hd + i]);
}
