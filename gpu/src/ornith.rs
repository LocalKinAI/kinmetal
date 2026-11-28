//! Ornith (GGUF family `qwen35moe`) worked out on the processor, slowly and plainly: the answer the
//! graphics-processor engine is checked against, layer by layer. Written from llama.cpp's own graph for
//! the family (src/models/qwen35moe.cpp, delta-net-base.cpp, build_moe_ffn), one token at a time.
//!
//! The model: 40 layers. Three of every four keep a state instead of looking back (a "gated delta net":
//! a matrix a head, written to and read from with the token's key); the fourth is ordinary attention with
//! a gate on its output. Every layer's feed-forward is 8 experts picked from 256, and one more that every
//! token goes through.
use kinfer_core::gguf::{self, Gguf, Tensor};
use kinfer_core::num::f16_to_f32;

pub struct Cfg {
    pub n_layer: usize,
    pub d: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub n_rot: usize,
    /// of the pairs of numbers a position turns, how many go by time, by row and by column (a picture's cell has
    /// a row and a column of its own; a token's three are its one position)
    pub sections: [usize; 4],
    pub n_exp: usize,
    pub n_used: usize,
    pub ff_exp: usize,
    pub d_conv: usize,
    /// a state layer's values: v_heads x v_dim
    pub d_inner: usize,
    pub k_dim: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub v_dim: usize,
    pub interval: usize,
    pub n_vocab: usize,
}

impl Cfg {
    pub fn read(g: &Gguf) -> Cfg {
        assert!(g.str("general.architecture") == Some("qwen35moe"), "this part reads the qwen35moe family only");
        let u = |k: &str| g.uint(&format!("qwen35moe.{k}")).map(|v| v as usize);
        let must = |k: &str| u(k).unwrap_or_else(|| panic!("the file does not say its {k}"));
        let (d_inner, v_heads) = (must("ssm.inner_size"), must("ssm.time_step_rank"));
        Cfg {
            // the last blocks of the file are the head that guesses further tokens ahead: not layers of the model
            n_layer: must("block_count") - u("nextn_predict_layers").unwrap_or(0),
            d: must("embedding_length"),
            n_head: must("attention.head_count"),
            n_kv: must("attention.head_count_kv"),
            hd: must("attention.key_length"),
            eps: g.float("qwen35moe.attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            rope_base: g.float("qwen35moe.rope.freq_base").unwrap_or(1e7) as f32,
            n_rot: must("rope.dimension_count"),
            sections: g.get("qwen35moe.rope.dimension_sections").and_then(|v| v.i32s()).filter(|s| s.len() == 4).map_or([usize::MAX, 0, 0, 0], |s| [s[0] as usize, s[1] as usize, s[2] as usize, s[3] as usize]),
            n_exp: must("expert_count"),
            n_used: must("expert_used_count"),
            ff_exp: must("expert_feed_forward_length"),
            d_conv: must("ssm.conv_kernel"),
            d_inner,
            k_dim: must("ssm.state_size"),
            k_heads: must("ssm.group_count"),
            v_heads,
            v_dim: d_inner / v_heads,
            interval: u("full_attention_interval").unwrap_or(4),
            n_vocab: g.tensor("token_embd.weight").expect("no token matrix").dims[1],
        }
    }

    /// Which of a place's numbers pair `i` of a head turns by, as llama.cpp has it: time, row or column in turn
    /// (0, 1, 2), as far as the file's sections give each of them pairs; None: by none (no turning).
    pub fn turns_by(&self, i: usize) -> Option<usize> {
        let s = self.sections;
        if s[0] == usize::MAX {
            return Some(0);
        }
        let pairs = (s[0] + s[1] + s[2] + s[3]).clamp(1, self.n_rot / 2);
        let sector = i % pairs;
        let k = sector % 3;
        (sector < 3 * s[k]).then_some(k)
    }

    /// Whether layer `il` keeps a state (else it is attention).
    pub fn keeps_state(&self, il: usize) -> bool {
        (il + 1) % self.interval != 0
    }

    /// q + k + v of a state layer, one after another.
    pub fn conv_dim(&self) -> usize {
        2 * self.k_heads * self.k_dim + self.d_inner
    }
}

fn half(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// A Q4_K row (blocks of 144 bytes, 256 weights each) times x.
pub fn dot_q4k(row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for (b, blk) in row.chunks_exact(144).enumerate() {
        let (d, dmin) = (half(&blk[0..2]), half(&blk[2..4]));
        let (q, qs) = (&blk[4..16], &blk[16..144]);
        let mut acc = 0.0f32;
        for j in 0..8 {
            let (sc, m) = if j < 4 { (q[j] & 63, q[j + 4] & 63) } else { ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)) };
            let chunk = &qs[(j / 2) * 32..(j / 2) * 32 + 32];
            let xs = &x[b * 256 + j * 32..b * 256 + j * 32 + 32];
            let shift = (j % 2) * 4;
            let (mut s, mut t) = (0.0f32, 0.0f32);
            for l in 0..32 {
                s += ((chunk[l] >> shift) & 0xF) as f32 * xs[l];
                t += xs[l];
            }
            acc += d * sc as f32 * s - dmin * m as f32 * t;
        }
        sum += acc as f64;
    }
    sum as f32
}

/// A Q4_K row as numbers.
pub fn row_q4k(row: &[u8], out: &mut [f32]) {
    for (b, blk) in row.chunks_exact(144).enumerate() {
        let (d, dmin) = (half(&blk[0..2]), half(&blk[2..4]));
        let (q, qs) = (&blk[4..16], &blk[16..144]);
        for j in 0..8 {
            let (sc, m) = if j < 4 { (q[j] & 63, q[j + 4] & 63) } else { ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)) };
            for l in 0..32 {
                let nib = (qs[(j / 2) * 32 + l] >> ((j % 2) * 4)) & 0xF;
                out[b * 256 + j * 32 + l] = d * sc as f32 * nib as f32 - dmin * m as f32;
            }
        }
    }
}

/// A Q6_K row (blocks of 210 bytes, 256 weights each) times x.
pub fn dot_q6k(row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for (b, blk) in row.chunks_exact(210).enumerate() {
        let d = half(&blk[208..210]);
        let mut acc = 0.0f32;
        for n in 0..2 {
            let (ql, qh, sc) = (&blk[n * 64..n * 64 + 64], &blk[128 + n * 32..128 + n * 32 + 32], &blk[192 + n * 8..192 + n * 8 + 8]);
            let xs = &x[b * 256 + n * 128..b * 256 + n * 128 + 128];
            let mut part = [0.0f32; 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                part[is] += q1 as f32 * xs[l];
                part[is + 2] += q2 as f32 * xs[l + 32];
                part[is + 4] += q3 as f32 * xs[l + 64];
                part[is + 6] += q4 as f32 * xs[l + 96];
            }
            for i in 0..8 {
                acc += d * (sc[i] as i8) as f32 * part[i];
            }
        }
        sum += acc as f64;
    }
    sum as f32
}

/// A matrix of the file (or one expert's part of a three-dimensional one): rows of `cols` weights.
#[derive(Clone, Copy)]
pub struct MatRef<'a> {
    pub data: &'a [u8],
    pub ty: u32,
    pub rows: usize,
    pub cols: usize,
}

impl<'a> MatRef<'a> {
    pub fn row_bytes(ty: u32, cols: usize) -> usize {
        match ty {
            gguf::Q4_K => cols / 256 * 144,
            gguf::Q6_K => cols / 256 * 210,
            gguf::F32 => cols * 4,
            _ => panic!("a matrix of a kind this part does not read"),
        }
    }

    pub fn of(t: &Tensor<'a>) -> MatRef<'a> {
        assert!(t.dims.len() == 2, "{} is not a matrix", t.name);
        MatRef { data: t.data, ty: t.ty, rows: t.dims[1], cols: t.dims[0] }
    }

    /// Expert `e` of a tensor that holds every expert's matrix one after another.
    pub fn expert(t: &Tensor<'a>, e: usize) -> MatRef<'a> {
        assert!(t.dims.len() == 3 && e < t.dims[2], "{} is not experts' matrices", t.name);
        let (cols, rows) = (t.dims[0], t.dims[1]);
        let one = rows * Self::row_bytes(t.ty, cols);
        MatRef { data: &t.data[e * one..(e + 1) * one], ty: t.ty, rows, cols }
    }

    pub fn dot(&self, r: usize, x: &[f32]) -> f32 {
        let rb = Self::row_bytes(self.ty, self.cols);
        let row = &self.data[r * rb..(r + 1) * rb];
        match self.ty {
            gguf::Q4_K => dot_q4k(row, x),
            gguf::Q6_K => dot_q6k(row, x),
            _ => row.chunks_exact(4).zip(x).map(|(w, x)| f32::from_le_bytes(w.try_into().unwrap()) * x).sum(),
        }
    }

    /// Every row times x, on as many threads as the machine has processors.
    pub fn mul(&self, x: &[f32]) -> Vec<f32> {
        assert!(x.len() == self.cols);
        let mut out = vec![0.0f32; self.rows];
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(self.rows.max(1));
        let per = self.rows.div_ceil(threads);
        std::thread::scope(|s| {
            for (i, piece) in out.chunks_mut(per).enumerate() {
                s.spawn(move || {
                    for (k, o) in piece.iter_mut().enumerate() {
                        *o = self.dot(i * per + k, x);
                    }
                });
            }
        });
        out
    }
}

pub fn floats(t: &Tensor) -> Vec<f32> {
    assert!(t.ty == gguf::F32, "{} is not floats", t.name);
    t.data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
    let scale = 1.0 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    x.iter().zip(w).map(|(x, w)| x * scale * w).collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// What the model keeps of the conversation so far, and the model worked out on the processor.
pub struct Ref<'a> {
    pub g: &'a Gguf<'a>,
    pub c: Cfg,
    /// a state layer's last three q-k-v vectors (before the convolution), by position modulo 3
    hist: Vec<Vec<f32>>,
    /// a state layer's matrices: head, value number, key number
    state: Vec<Vec<f32>>,
    /// an attention layer's keys and values: token, key head, number
    keys: Vec<Vec<f32>>,
    vals: Vec<Vec<f32>>,
    pub pos: usize,
    /// with `tracing`: the vector after each layer of the last token, for whoever checks against it
    pub tracing: bool,
    pub trace: Vec<Vec<f32>>,
    /// and the experts each layer picked, with their weights
    pub picked: Vec<Vec<(usize, f32)>>,
    /// and, of layer `deep`, what its steps gave on the way
    pub deep: usize,
    pub steps: std::collections::BTreeMap<&'static str, Vec<f32>>,
    /// for the head that guesses a token ahead: the vector (through the last norm) after the token before
    pub h_last: Vec<f32>,
}

impl<'a> Ref<'a> {
    pub fn new(g: &'a Gguf<'a>) -> Ref<'a> {
        let c = Cfg::read(g);
        let n = c.n_layer;
        Ref {
            hist: (0..n).map(|l| if c.keeps_state(l) { vec![0.0; 3 * c.conv_dim()] } else { Vec::new() }).collect(),
            state: (0..n).map(|l| if c.keeps_state(l) { vec![0.0; c.v_heads * c.v_dim * c.k_dim] } else { Vec::new() }).collect(),
            // one more than the layers: the guessing head's own attention
            keys: vec![Vec::new(); n + 1],
            vals: vec![Vec::new(); n + 1],
            h_last: vec![0.0; c.d],
            pos: 0,
            tracing: false,
            trace: Vec::new(),
            picked: Vec::new(),
            deep: 0,
            steps: Default::default(),
            g,
            c,
        }
    }

    fn t(&self, name: &str) -> &'a Tensor<'a> {
        self.g.tensor(name).unwrap_or_else(|| panic!("no {name} in the file"))
    }

    fn m(&self, il: usize, what: &str) -> MatRef<'a> {
        MatRef::of(self.t(&format!("blk.{il}.{what}.weight")))
    }

    fn f(&self, il: usize, what: &str) -> Vec<f32> {
        floats(self.t(&format!("blk.{il}.{what}")))
    }

    /// The layer's state part: h (the vector through the layer's norm) to what is added to the vector.
    fn state_layer(&mut self, il: usize, h: &[f32]) -> Vec<f32> {
        let c = &self.c;
        let (cd, kd, nk, nv, vd) = (c.conv_dim(), c.k_dim, c.k_heads, c.v_heads, c.v_dim);
        let qkv = self.m(il, "attn_qkv").mul(h);
        let z = self.m(il, "attn_gate").mul(h);
        let beta = self.m(il, "ssm_beta").mul(h);
        let alpha = self.m(il, "ssm_alpha").mul(h);
        let (a, dt) = (self.f(il, "ssm_a"), self.f(il, "ssm_dt.bias"));
        // a convolution over this token's q-k-v and the three before it, number by number
        let kern = self.f(il, "ssm_conv1d.weight");
        assert!(kern.len() == c.d_conv * cd && c.d_conv == 4);
        let hist = &mut self.hist[il];
        let mut conv = vec![0.0f32; cd];
        for ch in 0..cd {
            let mut s = kern[ch * 4 + 3] * qkv[ch];
            for back in 1..=3usize {
                if self.pos >= back {
                    s += kern[ch * 4 + 3 - back] * hist[((self.pos - back) % 3) * cd + ch];
                }
            }
            conv[ch] = silu(s);
        }
        hist[(self.pos % 3) * cd..(self.pos % 3 + 1) * cd].copy_from_slice(&qkv);
        if self.tracing && il == self.deep {
            self.steps.insert("after the convolution", conv.clone());
            self.steps.insert("gate", z.clone());
            self.steps.insert("alpha and beta", alpha.iter().chain(beta.iter()).cloned().collect());
        }
        // q and k made unit length head by head (q then scaled by one over the root of its length)
        let unit = |v: &mut [f32]| {
            for head in v.chunks_exact_mut(kd) {
                let ss: f32 = head.iter().map(|x| x * x).sum();
                let s = 1.0 / (ss + c.eps).sqrt();
                head.iter_mut().for_each(|x| *x *= s);
            }
        };
        let (qk, v) = conv.split_at_mut(2 * nk * kd);
        let (q, k) = qk.split_at_mut(nk * kd);
        unit(q);
        unit(k);
        q.iter_mut().for_each(|x| *x /= (kd as f32).sqrt());
        let norm_w = self.f(il, "ssm_norm.weight");
        let state = &mut self.state[il];
        let mut y = vec![0.0f32; nv * vd];
        for h in 0..nv {
            // a key head serves several value heads: value head h has key head h modulo the key heads
            // (the file's value heads are laid out for that)
            let (q, k) = (&q[(h % nk) * kd..(h % nk + 1) * kd], &k[(h % nk) * kd..(h % nk + 1) * kd]);
            let decay = (softplus(alpha[h] + dt[h]) * a[h]).exp();
            let write = sigmoid(beta[h]);
            let s = &mut state[h * vd * kd..(h + 1) * vd * kd];
            let mut o = vec![0.0f32; vd];
            for i in 0..vd {
                let row = &mut s[i * kd..(i + 1) * kd];
                let mut sk = 0.0f32;
                for j in 0..kd {
                    row[j] *= decay;
                    sk += row[j] * k[j];
                }
                let d = (v[h * vd + i] - sk) * write;
                let mut out = 0.0f32;
                for j in 0..kd {
                    row[j] += k[j] * d;
                    out += row[j] * q[j];
                }
                o[i] = out;
            }
            // the head's result through a norm of its own, times silu of the gate
            if self.tracing && il == self.deep {
                self.steps.entry("out of the state").or_default().extend_from_slice(&o);
            }
            let n = rms_norm(&o, &norm_w, c.eps);
            for i in 0..vd {
                y[h * vd + i] = n[i] * silu(z[h * vd + i]);
            }
        }
        if self.tracing && il == self.deep {
            self.steps.insert("normed and gated", y.clone());
        }
        self.m(il, "ssm_out").mul(&y)
    }

    /// The layer's attention part.
    fn attention_layer(&mut self, il: usize, h: &[f32]) -> Vec<f32> {
        let c = &self.c;
        let (hd, nh, nkv) = (c.hd, c.n_head, c.n_kv);
        // the q matrix gives, head by head, the question and then a gate for the head's result
        let qg = self.m(il, "attn_q").mul(h);
        let k = self.m(il, "attn_k").mul(h);
        let v = self.m(il, "attn_v").mul(h);
        let (qn, kn) = (self.f(il, "attn_q_norm.weight"), self.f(il, "attn_k_norm.weight"));
        // the first n_rot numbers of a head turned by the position: number i with number i + n_rot / 2
        let half = c.n_rot / 2;
        let theta_scale = c.rope_base.powf(-2.0 / c.n_rot as f32);
        let mut turn = Vec::with_capacity(half);
        let mut theta = self.pos as f32;
        for _ in 0..half {
            turn.push((theta.cos(), theta.sin()));
            theta *= theta_scale;
        }
        let rotate = |v: &mut [f32]| {
            for i in 0..half {
                let (a, b) = (v[i], v[i + half]);
                v[i] = a * turn[i].0 - b * turn[i].1;
                v[i + half] = a * turn[i].1 + b * turn[i].0;
            }
        };
        let mut q = vec![0.0f32; nh * hd];
        for hh in 0..nh {
            let mut one = rms_norm(&qg[hh * 2 * hd..hh * 2 * hd + hd], &qn, c.eps);
            rotate(&mut one);
            q[hh * hd..(hh + 1) * hd].copy_from_slice(&one);
        }
        for kh in 0..nkv {
            let mut one = rms_norm(&k[kh * hd..(kh + 1) * hd], &kn, c.eps);
            rotate(&mut one);
            self.keys[il].extend_from_slice(&one);
        }
        self.vals[il].extend_from_slice(&v);
        let (keys, vals) = (&self.keys[il], &self.vals[il]);
        let n = self.pos + 1;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; nh * hd];
        for hh in 0..nh {
            let kh = hh / (nh / nkv);
            let qh = &q[hh * hd..(hh + 1) * hd];
            let sc: Vec<f32> = (0..n).map(|t| qh.iter().zip(&keys[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
            let max = sc.iter().cloned().fold(f32::MIN, f32::max);
            let e: Vec<f32> = sc.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = e.iter().sum();
            for t in 0..n {
                let p = e[t] / sum;
                for i in 0..hd {
                    out[hh * hd + i] += p * vals[(t * nkv + kh) * hd + i];
                }
            }
            for i in 0..hd {
                out[hh * hd + i] *= sigmoid(qg[hh * 2 * hd + hd + i]);
            }
        }
        self.m(il, "attn_output").mul(&out)
    }

    /// The layer's feed-forward: 8 experts of 256 by the router's choice, and the one every token goes through.
    fn experts(&mut self, il: usize, h: &[f32]) -> Vec<f32> {
        let c = &self.c;
        let logits = self.m(il, "ffn_gate_inp").mul(h);
        if self.tracing && il == self.deep {
            self.steps.insert("through the second norm", h.to_vec());
            self.steps.insert("the router's numbers", logits.clone());
        }
        let max = logits.iter().cloned().fold(f32::MIN, f32::max);
        let e: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
        let sum: f32 = e.iter().sum();
        let mut order: Vec<usize> = (0..c.n_exp).collect();
        order.sort_by(|a, b| e[*b].partial_cmp(&e[*a]).unwrap().then(a.cmp(b)));
        let top = &order[..c.n_used];
        let total: f32 = top.iter().map(|&i| e[i] / sum).sum::<f32>().max(6.103515625e-5);
        let mut out = vec![0.0f32; c.d];
        let glu = |gate: MatRef, up: MatRef, down: MatRef, h: &[f32]| -> Vec<f32> {
            let (g, u) = (gate.mul(h), up.mul(h));
            let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
            down.mul(&act)
        };
        let (tg, tu, td) = (self.t(&format!("blk.{il}.ffn_gate_exps.weight")), self.t(&format!("blk.{il}.ffn_up_exps.weight")), self.t(&format!("blk.{il}.ffn_down_exps.weight")));
        let mut picked = Vec::new();
        for &x in top {
            let w = e[x] / sum / total;
            picked.push((x, w));
            let y = glu(MatRef::expert(tg, x), MatRef::expert(tu, x), MatRef::expert(td, x), h);
            out.iter_mut().zip(&y).for_each(|(o, y)| *o += w * y);
        }
        if self.tracing {
            self.picked.push(picked);
        }
        let shared = glu(self.m(il, "ffn_gate_shexp"), self.m(il, "ffn_up_shexp"), self.m(il, "ffn_down_shexp"), h);
        let gate = sigmoid(floats(self.t(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))).iter().zip(h).map(|(a, b)| a * b).sum());
        out.iter_mut().zip(&shared).for_each(|(o, y)| *o += gate * y);
        out
    }

    /// The next token taken in; with `want`, what may follow it (a number a token of the vocabulary).
    pub fn eval(&mut self, tok: u32, want: bool) -> Vec<f32> {
        let d = self.c.d;
        let embd = self.t("token_embd.weight");
        let rb = MatRef::row_bytes(embd.ty, d);
        let mut x = vec![0.0f32; d];
        assert!(embd.ty == gguf::Q4_K, "the token matrix is not Q4_K");
        row_q4k(&embd.data[tok as usize * rb..(tok as usize + 1) * rb], &mut x);
        if self.tracing {
            self.trace.clear();
            self.picked.clear();
            self.trace.push(x.clone());
        }
        for il in 0..self.c.n_layer {
            let h = rms_norm(&x, &self.f(il, "attn_norm.weight"), self.c.eps);
            let add = if self.c.keeps_state(il) { self.state_layer(il, &h) } else { self.attention_layer(il, &h) };
            x.iter_mut().zip(&add).for_each(|(x, a)| *x += a);
            let h = rms_norm(&x, &self.f(il, "post_attention_norm.weight"), self.c.eps);
            let add = self.experts(il, &h);
            x.iter_mut().zip(&add).for_each(|(x, a)| *x += a);
            if self.tracing {
                self.trace.push(x.clone());
            }
        }
        self.pos += 1;
        let h = rms_norm(&x, &floats(self.t("output_norm.weight")), self.c.eps);
        self.h_last.copy_from_slice(&h);
        if !want {
            return Vec::new();
        }
        MatRef::of(self.t("output.weight")).mul(&h)
    }

    /// The head that guesses a token ahead (the file's last block, llama.cpp's graph_mtp), to be called for
    /// every token BEFORE `eval` takes the token in: it reads the token with the model's vector after the
    /// token before it, and with `want` says what it expects after the token (a number a token of the vocabulary).
    pub fn head(&mut self, tok: u32, want: bool) -> Vec<f32> {
        let (d, il, eps) = (self.c.d, self.c.n_layer, self.c.eps);
        let embd = self.t("token_embd.weight");
        let rb = MatRef::row_bytes(embd.ty, d);
        let mut e = vec![0.0f32; d];
        row_q4k(&embd.data[tok as usize * rb..(tok as usize + 1) * rb], &mut e);
        let mut both = rms_norm(&e, &self.f(il, "nextn.enorm.weight"), eps);
        both.extend(rms_norm(&self.h_last, &self.f(il, "nextn.hnorm.weight"), eps));
        let mut x = self.m(il, "nextn.eh_proj").mul(&both);
        let h = rms_norm(&x, &self.f(il, "attn_norm.weight"), eps);
        let add = self.attention_layer(il, &h);
        x.iter_mut().zip(&add).for_each(|(x, a)| *x += a);
        let h = rms_norm(&x, &self.f(il, "post_attention_norm.weight"), eps);
        let tracing = std::mem::replace(&mut self.tracing, false);
        let add = self.experts(il, &h);
        self.tracing = tracing;
        x.iter_mut().zip(&add).for_each(|(x, a)| *x += a);
        if !want {
            return Vec::new();
        }
        let h = rms_norm(&x, &self.f(il, "nextn.shared_head_norm.weight"), eps);
        MatRef::of(self.t("output.weight")).mul(&h)
    }
}

/// The conversation as the family's template writes it for one message from the user, thinking switched off.
pub fn prompt(message: &str) -> String {
    format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", message.trim())
}
