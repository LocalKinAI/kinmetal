//! A model part in plain arithmetic, to be checked against what llama.cpp computed (tools/llama_dump.c): the
//! token's embedding, the rows of the per-layer n-gram table, and the first block (a state layer between two
//! hyper-connection mixes, then the experts). One token after another, nothing kept for speed.
//! The rules are those of llama.cpp's src/models/qwen4exp.cpp and delta-net-base.cpp (b11998).
use crate::gguf::{block, Model};
use crate::quant::{decode, half};

pub struct Cfg {
    /// activations rounded before a product as llama.cpp's processor path rounds them (see `as_seen`)
    pub like: bool,
    /// 32 tokens or more are read at once: llama.cpp then hands a product whose sides are 32 or more to BLAS,
    /// weights decoded to floats and the activations as they are - no rounding there (ggml-blas, min_batch)
    pub wide: bool,
    pub n_embd: usize,
    pub hc: usize,
    pub eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub state: usize,   // a head's width in a state layer (128)
    pub k_heads: usize, // 16
    pub v_heads: usize, // 48
    pub conv: usize,    // 4
    pub ple_heads: usize,
    pub ple_dim: usize,
    pub ple_gram: usize,
    pub ple_per_gram: usize,
    pub ple_eos: i64,
    pub ple_mult: Vec<i64>,
    pub ple_sizes: Vec<i64>,
    pub ple_offsets: Vec<i64>,
    /// the token a picture's cell stands as in the n-gram table (llama.cpp's ple.image_token_id; else the end's)
    pub ple_image: i64,
}

impl Cfg {
    pub fn of(m: &Model) -> Cfg {
        let u = |k: &str| m.uint(&format!("qwen4exp.{k}")).unwrap_or_else(|| panic!("the file has no qwen4exp.{k}")) as usize;
        let a = |k: &str| m.ints(&format!("qwen4exp.{k}")).unwrap_or_else(|| panic!("the file has no qwen4exp.{k}")).to_vec();
        let sizes = a("ple.head_vocab_sizes");
        Cfg {
            like: false,
            wide: false,
            n_embd: u("embedding_length"),
            hc: u("hyper_connection.count"),
            eps: m.float("qwen4exp.attention.layer_norm_rms_epsilon").unwrap() as f32,
            n_expert: u("expert_count"),
            n_used: u("expert_used_count"),
            state: u("ssm.state_size"),
            k_heads: u("ssm.group_count"),
            v_heads: u("ssm.time_step_rank"),
            conv: u("ssm.conv_kernel"),
            ple_heads: sizes.len(),
            ple_dim: u("embedding_length_per_layer_input"),
            ple_gram: u("ple.ngram_size"),
            ple_per_gram: u("ple.heads_per_ngram"),
            ple_eos: u("ple.eos_token_id") as i64,
            ple_mult: a("ple.layer_multipliers"),
            ple_sizes: sizes,
            ple_offsets: a("ple.head_offsets"),
            ple_image: m.uint("qwen4exp.ple.image_token_id").map_or(u("ple.eos_token_id") as i64, |v| v as i64),
        }
    }
}

/// The blocks a token goes through: the file's, but for the drafting blocks after them (Qwen4's one MTP block).
pub fn n_layer(m: &Model) -> usize {
    (m.uint("qwen4exp.block_count").expect("the model's layers") - m.uint("qwen4exp.nextn_predict_layers").unwrap_or(0)) as usize
}

/// A whole tensor as numbers.
pub fn whole(m: &Model, name: &str) -> Vec<f32> {
    let t = m.tensor(name).unwrap_or_else(|| panic!("the file has no tensor {name}"));
    let mut out = vec![0f32; t.values()];
    decode(t.kind, m.data(t), &mut out);
    out
}

/// Rows `first..first + n` of a tensor whose first dimension is a row's length.
pub fn rows(m: &Model, name: &str, first: usize, n: usize) -> Vec<f32> {
    let t = m.tensor(name).unwrap_or_else(|| panic!("the file has no tensor {name}"));
    let (bw, bb) = block(t.kind).unwrap();
    let w = t.dims[0];
    assert!(w % bw == 0, "{name}: a row is not whole blocks");
    let mut out = vec![0f32; n * w];
    decode(t.kind, &m.data(t)[first * w / bw * bb..(first + n) * w / bw * bb], &mut out);
    out
}

/// y = W x, W given as its rows (each `n_in` long); a large one on several threads.
pub fn mul(w: &[f32], n_in: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), n_in);
    let row = |r: &[f32]| r.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
    let n_out = w.len() / n_in;
    if w.len() < 4_000_000 || n_out < 16 {
        return w.chunks_exact(n_in).map(row).collect();
    }
    let threads = 8.min(n_out);
    let per = n_out.div_ceil(threads);
    let mut out = vec![0f32; n_out];
    std::thread::scope(|s| {
        for (o, rows) in out.chunks_mut(per).zip(w.chunks(per * n_in)) {
            s.spawn(move || {
                for (y, r) in o.iter_mut().zip(rows.chunks_exact(n_in)) {
                    *y = row(r);
                }
            });
        }
    });
    out
}

/// A float as the nearest half (ties to the even one), as bits.
pub fn to_half(x: f32) -> u16 {
    let b = x.to_bits();
    let (sign, exp, man) = (((b >> 16) & 0x8000) as u16, ((b >> 23) & 0xff) as i32, b & 0x7f_ffff);
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - e);
        return sign | ((m + 0xfff + ((m >> 13) & 1)) >> 13) as u16;
    }
    let h = ((e as u32) << 10) | (man >> 13);
    let rest = man & 0x1fff;
    sign | (h + u32::from(rest > 0x1000 || (rest == 0x1000 && h & 1 == 1))) as u16
}

/// Round to the nearest whole number, ties to the even one (what the library's rounding does).
fn near(x: f32) -> f32 {
    x.round_ties_even()
}

/// Activations as llama.cpp's processor path sees them in a product with weights of `kind`: it rounds them to a
/// 16-bit or an 8-bit form first (each kind of weight has the form its products are written for), so its numbers
/// are not those of a product in plain floats. To compare stage by stage with a run of it, ours rounds alike.
///   BF16 weights: activations as BF16;  F16: as halves;  F32: as they are
///   IQ4_NL, Q8_0, Q2_0: 8 bits in blocks of 32 (scale: largest / 127, kept as a half)
///   the K kinds and the other i-quants: 8 bits in blocks of 256 (scale: the largest in size, signed, / -127)
pub fn as_seen(kind: u32, x: &[f32]) -> Vec<f32> {
    match kind {
        0 => x.to_vec(),
        1 => x.iter().map(|v| half(to_half(*v))).collect(),
        30 => x
            .iter()
            .map(|v| {
                let b = v.to_bits();
                f32::from_bits(((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) << 16)
            })
            .collect(),
        20 | 8 | 42 => {
            assert!(x.len() % 32 == 0);
            let mut out = Vec::with_capacity(x.len());
            for blk in x.chunks_exact(32) {
                let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let dh = half(to_half(d));
                out.extend(blk.iter().map(|v| dh * near(v * id)));
            }
            out
        }
        _ => {
            assert!(x.len() % 256 == 0);
            let mut out = Vec::with_capacity(x.len());
            for blk in x.chunks_exact(256) {
                let (mut max, mut amax) = (0f32, 0f32);
                for v in blk {
                    if v.abs() > amax {
                        (amax, max) = (v.abs(), *v);
                    }
                }
                if amax == 0.0 {
                    out.extend(std::iter::repeat(0f32).take(256));
                    continue;
                }
                let iscale = -127.0 / max;
                let d = 1.0 / iscale;
                out.extend(blk.iter().map(|v| d * near(iscale * v).min(127.0)));
            }
            out
        }
    }
}

/// A matrix of the file with the kind it is kept in.
pub struct Mat {
    pub w: Vec<f32>,
    pub kind: u32,
}

impl Mat {
    pub fn of(m: &Model, name: &str) -> Mat {
        Mat { w: whole(m, name), kind: m.tensor(name).unwrap().kind }
    }
    /// W x; x rounded first as llama.cpp's processor path rounds it for this kind, where it does (`Cfg::rounds`).
    pub fn mul(&self, c: &Cfg, n_in: usize, x: &[f32]) -> Vec<f32> {
        if c.rounds(n_in, self.w.len() / n_in) {
            mul(&self.w, n_in, &as_seen(self.kind, x))
        } else {
            mul(&self.w, n_in, x)
        }
    }
}

impl Cfg {
    /// Does llama.cpp's processor path round the activations before a plain product of these sides? (An expert's
    /// product is another operation: always rounded there.)
    pub fn rounds(&self, n_in: usize, n_out: usize) -> bool {
        self.like && !(self.wide && n_in >= 32 && n_out >= 32)
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}
/// x / sqrt(mean(x^2) + eps)
pub fn rms(x: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + eps as f64).sqrt();
    x.iter().map(|v| (*v as f64 * s) as f32).collect()
}

/// The rows of the per-layer table a token takes, given the tokens before it (the nearest last; None before the
/// conversation's start): for 2-grams and 3-grams, eight rows each.
pub fn ple_rows(c: &Cfg, tok: i64, before: &[Option<i64>]) -> Vec<usize> {
    let mut ctx = vec![tok; c.ple_gram];
    let mut cut = false;
    for s in 1..c.ple_gram {
        let t = if cut { None } else { before.get(s - 1).copied().flatten() };
        cut = cut || t.is_none() || t == Some(c.ple_eos);
        ctx[s] = if cut { c.ple_eos } else { t.unwrap() };
    }
    let mut out = vec![0usize; c.ple_heads];
    for n in 2..=c.ple_gram {
        let mut mixed = (ctx[0] as u64).wrapping_mul(c.ple_mult[0] as u64);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(c.ple_mult[j] as u64);
        }
        for g in 0..c.ple_per_gram {
            let h = (n - 2) * c.ple_per_gram + g;
            out[h] = (mixed % c.ple_sizes[h] as u64) as usize + c.ple_offsets[h] as usize;
        }
    }
    out
}

/// What a hyper-connection mix hands on: the one stream the block reads, and how much of the block's output each
/// of the streams then takes.
pub struct Mix {
    pub norm: Vec<f32>,   // hc * n_embd
    pub gate: Vec<f32>,   // hc * n_embd
    pub mixed: Vec<f32>,  // n_embd
    pub inject: Vec<f32>, // hc
}

pub struct MixW {
    pub norm: Vec<f32>,
    pub down: Mat,
    pub up: Mat,
    pub inject: Mat,
}

impl MixW {
    pub fn of(m: &Model, prefix: &str) -> MixW {
        MixW { norm: whole(m, &format!("{prefix}_norm.weight")), down: Mat::of(m, &format!("{prefix}_down.weight")), up: Mat::of(m, &format!("{prefix}_up.weight")), inject: Mat::of(m, &format!("{prefix}_inject.weight")) }
    }
}

/// `res`: the hc streams of one token, one after another.
pub fn hc_mix(c: &Cfg, w: &MixW, res: &[f32]) -> Mix {
    let (n, hc) = (c.n_embd, c.hc);
    // each stream normed by itself, then every number scaled by its own weight
    let mut xn = Vec::with_capacity(n * hc);
    for s in 0..hc {
        xn.extend(rms(&res[s * n..(s + 1) * n], c.eps));
    }
    for (x, g) in xn.iter_mut().zip(&w.norm) {
        *x *= g;
    }
    let lo: Vec<f32> = w.down.mul(c, n * hc, &xn).iter().map(|v| silu(v / hc as f32)).collect();
    let gate = w.up.mul(c, lo.len(), &lo);
    let mut mixed = vec![0f32; n];
    for s in 0..hc {
        for i in 0..n {
            mixed[i] += xn[s * n + i] * sigmoid(gate[s * n + i]);
        }
    }
    for v in &mut mixed {
        *v /= hc as f32;
    }
    // (the head's mix injects nothing: it has no such matrix)
    // (a product of 4 rows: never BLAS's, so always rounded on llama.cpp's processor path; the head's mix has none)
    let inject = if w.inject.w.is_empty() { Vec::new() } else { w.inject.mul(c, n * hc, &xn).iter().map(|v| v / hc as f32).collect() };
    Mix { norm: xn, gate, mixed, inject }
}

/// Every stream takes the block's output, each by its own weight (2 sigmoid: a zero is a plain addition).
pub fn hc_combine(c: &Cfg, res: &mut [f32], out: &[f32], inject: &[f32]) {
    for s in 0..c.hc {
        let w = 2.0 * sigmoid(inject[s]);
        for i in 0..c.n_embd {
            res[s * c.n_embd + i] += out[i] * w;
        }
    }
}

/// A state layer's weights and what it keeps between tokens.
pub struct StateLayer {
    pub qkv: Mat,
    pub gate: Mat,
    pub alpha: Mat,
    pub beta: Mat,
    pub dt: Vec<f32>,
    pub a: Vec<f32>,
    pub kernel: Vec<f32>,
    pub norm: Vec<f32>,
    pub out: Mat,
    /// the last conv - 1 tokens' projections (oldest first), channels long each
    pub hist: Vec<Vec<f32>>,
    /// v_heads matrices of state x state: [h][j * state + i], i the key's place
    pub s: Vec<f32>,
}

pub struct StateOut {
    pub qkv: Vec<f32>,
    pub z: Vec<f32>,
    pub conv: Vec<f32>,
    pub softplus: Vec<f32>,
    pub g: Vec<f32>,
    pub beta: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn: Vec<f32>,
    pub fin: Vec<f32>,
    pub out: Vec<f32>,
}

impl StateLayer {
    pub fn of(m: &Model, c: &Cfg, il: usize) -> StateLayer {
        let t = |n: &str| whole(m, &format!("blk.{il}.{n}"));
        let mt = |n: &str| Mat::of(m, &format!("blk.{il}.{n}"));
        let ch = 2 * c.state * c.k_heads + c.state * c.v_heads;
        StateLayer {
            qkv: mt("attn_qkv.weight"),
            gate: mt("attn_gate.weight"),
            alpha: mt("ssm_alpha.weight"),
            beta: mt("ssm_beta.weight"),
            dt: t("ssm_dt.bias"),
            a: t("ssm_a"),
            kernel: t("ssm_conv1d.weight"),
            norm: t("ssm_norm.weight"),
            out: mt("ssm_out.weight"),
            hist: vec![vec![0f32; ch]; c.conv - 1],
            s: vec![0f32; c.v_heads * c.state * c.state],
        }
    }

    /// `fin_from`: the layer's last product reads this in place of what was computed here (a check that feeds each
    /// product the other program's own input: see `fnref block0`).
    pub fn token(&mut self, c: &Cfg, x: &[f32], fin_from: Option<&[f32]>) -> StateOut {
        let (d, hk, hv, n) = (c.state, c.k_heads, c.v_heads, c.n_embd);
        let ch = 2 * d * hk + d * hv;
        let qkv = self.qkv.mul(c, n, x);
        let z = self.gate.mul(c, n, x);
        let beta: Vec<f32> = self.beta.mul(c, n, x).iter().map(|v| sigmoid(*v)).collect();
        let sp: Vec<f32> = self.alpha.mul(c, n, x).iter().zip(&self.dt).map(|(a, b)| softplus(a + b)).collect();
        let g: Vec<f32> = sp.iter().zip(&self.a).map(|(s, a)| s * a).collect();
        // the convolution over this token and the three before it, a channel by itself (kernel: conv numbers a channel)
        let mut conv = vec![0f32; ch];
        for cch in 0..ch {
            let k = &self.kernel[cch * c.conv..(cch + 1) * c.conv];
            let mut acc = 0f32;
            for j in 0..c.conv - 1 {
                acc += self.hist[j][cch] * k[j];
            }
            conv[cch] = acc + qkv[cch] * k[c.conv - 1];
        }
        self.hist.remove(0);
        self.hist.push(qkv.clone());
        let act: Vec<f32> = conv.iter().map(|v| silu(*v)).collect();
        let l2 = |x: &[f32]| -> Vec<f32> {
            let ss = x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>();
            let s = 1.0 / (ss + c.eps as f64).sqrt();
            x.iter().map(|v| (*v as f64 * s) as f32).collect()
        };
        let mut q = Vec::with_capacity(d * hk);
        let mut k = Vec::with_capacity(d * hk);
        for h in 0..hk {
            q.extend(l2(&act[h * d..(h + 1) * d]));
            k.extend(l2(&act[d * hk + h * d..d * hk + (h + 1) * d]));
        }
        let v = act[2 * d * hk..].to_vec();
        let scale = 1.0 / (d as f32).sqrt();
        let mut attn = vec![0f32; d * hv];
        for h in 0..hv {
            let (kh, qh) = (&k[(h % hk) * d..(h % hk + 1) * d], &q[(h % hk) * d..(h % hk + 1) * d]);
            let s = &mut self.s[h * d * d..(h + 1) * d * d];
            let decay = g[h].exp();
            for e in s.iter_mut() {
                *e *= decay;
            }
            for j in 0..d {
                let col = &mut s[j * d..(j + 1) * d];
                let sk: f32 = col.iter().zip(kh).map(|(a, b)| a * b).sum();
                let dj = (v[h * d + j] - sk) * beta[h];
                for i in 0..d {
                    col[i] += kh[i] * dj;
                }
                attn[h * d + j] = col.iter().zip(qh).map(|(a, b)| a * b * scale).sum();
            }
        }
        // each head's output normed, scaled, and let through by the gate
        let mut fin = Vec::with_capacity(d * hv);
        for h in 0..hv {
            let r = rms(&attn[h * d..(h + 1) * d], c.eps);
            for i in 0..d {
                fin.push(r[i] * self.norm[i] * sigmoid(z[h * d + i]));
            }
        }
        let out = self.out.mul(c, d * hv, fin_from.unwrap_or(&fin));
        StateOut { qkv, z, conv, softplus: sp, g, beta, q, k, v, attn, fin, out }
    }
}

pub struct FfnOut {
    pub logits: Vec<f32>,
    /// the experts picked, the likeliest first; and what each made of the token on its way (gate, up, down), in that order
    pub picked: Vec<usize>,
    pub e_gate: Vec<f32>,
    pub e_up: Vec<f32>,
    pub e_down: Vec<f32>,
    pub sh_raw: Vec<f32>,
    pub sh_gate: f32,
    pub moe: Vec<f32>,
    pub shared: Vec<f32>,
    pub out: Vec<f32>,
}

/// The experts of block `il` for one token: the ten the router picks, weighed by their shares made to sum to one,
/// and the one every token takes, let through by its own gate.
/// `mid_from`: (a check that feeds each product the other program's own input) what the ten experts' last products
/// read, the likeliest expert's first, in place of what was computed here.
pub fn ffn(m: &Model, c: &Cfg, il: usize, x: &[f32], mid_from: Option<&[f32]>) -> FfnOut {
    let n = c.n_embd;
    let t = |name: &str| format!("blk.{il}.{name}");
    let seen = |name: &str, x: &[f32]| {
        let tn = m.tensor(&t(name)).unwrap();
        let n_out = if tn.dims.len() > 1 { tn.dims[1] } else { 1 };
        let round = if name.contains("_exps") { c.like } else { c.rounds(tn.dims[0], n_out) };
        if round {
            as_seen(tn.kind, x)
        } else {
            x.to_vec()
        }
    };
    let logits = mul(&whole(m, &t("ffn_gate_inp.weight")), n, &seen("ffn_gate_inp.weight", x));
    let top = logits.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f64> = logits.iter().map(|l| ((*l - top) as f64).exp()).collect();
    let sum: f64 = e.iter().sum();
    let probs: Vec<f32> = e.iter().map(|v| (*v / sum) as f32).collect();
    let mut order: Vec<usize> = (0..c.n_expert).collect();
    order.sort_by(|a, b| probs[*b].partial_cmp(&probs[*a]).unwrap().then(a.cmp(b)));
    let picked = order[..c.n_used].to_vec();
    let share: f32 = picked.iter().map(|i| probs[*i]).sum();
    let n_ff = m.tensor(&t("ffn_gate_exps.weight")).unwrap().dims[1];
    let mut moe = vec![0f32; n];
    let (mut e_gate, mut e_up, mut e_down) = (Vec::new(), Vec::new(), Vec::new());
    for &ex in &picked {
        let gate = rows(m, &t("ffn_gate_exps.weight"), ex * n_ff, n_ff);
        let up = rows(m, &t("ffn_up_exps.weight"), ex * n_ff, n_ff);
        let down = rows(m, &t("ffn_down_exps.weight"), ex * n, n);
        let (g1, u1) = (mul(&gate, n, &seen("ffn_gate_exps.weight", x)), mul(&up, n, &seen("ffn_up_exps.weight", x)));
        let h: Vec<f32> = g1.iter().zip(&u1).map(|(g, u)| silu(*g) * u).collect();
        let h_in = mid_from.map(|f| f[e_gate.len()..e_gate.len() + n_ff].to_vec()).unwrap_or(h);
        let y = mul(&down, n_ff, &seen("ffn_down_exps.weight", &h_in));
        e_gate.extend(&g1);
        e_up.extend(&u1);
        e_down.extend(&y);
        let w = probs[ex] / share;
        for i in 0..n {
            moe[i] += y[i] * w;
        }
    }
    let h: Vec<f32> = mul(&whole(m, &t("ffn_gate_shexp.weight")), n, &seen("ffn_gate_shexp.weight", x)).iter().zip(mul(&whole(m, &t("ffn_up_shexp.weight")), n, &seen("ffn_up_shexp.weight", x))).map(|(g, u)| silu(*g) * u).collect();
    let sh = mul(&whole(m, &t("ffn_down_shexp.weight")), h.len(), &seen("ffn_down_shexp.weight", &h));
    let gate = sigmoid(whole(m, &t("ffn_gate_inp_shexp.weight")).iter().zip(&seen("ffn_gate_inp_shexp.weight", x)).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32);
    let shared: Vec<f32> = sh.iter().map(|v| v * gate).collect();
    let out = moe.iter().zip(&shared).map(|(a, b)| a + b).collect();
    FfnOut { logits, picked, e_gate, e_up, e_down, sh_raw: sh, sh_gate: gate, moe, shared, out }
}
