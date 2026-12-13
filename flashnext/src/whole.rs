//! The whole model in plain arithmetic, block after block to the logits, checked against a run of llama.cpp
//! (tools/llama_dump.c) stage by stage. Two ways:
//!   fed      every product reads what llama.cpp itself read at that place, so a stage is judged by itself;
//!   chained  every stage reads ours of the stage before, as a model of our own would run.
//! Rules: llama.cpp's src/models/qwen4exp.cpp, delta-net-base.cpp and ggml's processor kernels (b11998).
use crate::gguf::Model;
use crate::quant::half;
use crate::refmodel::{as_seen, ffn, hc_combine, hc_mix, mul, ple_rows, rms, rows, sigmoid, silu, to_half, whole, Cfg, Mat, MixW, StateLayer};
use std::collections::BTreeMap;

/// llama.cpp's run of a prompt, as tools/llama_dump.c left it.
pub struct Kept {
    pub dir: String,
}

impl Kept {
    pub fn f32s(&self, name: &str) -> Option<Vec<f32>> {
        let b = std::fs::read(format!("{}/{}.bin", self.dir, name.replace(' ', "_"))).ok()?;
        Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    pub fn i32s(&self, name: &str) -> Option<Vec<i32>> {
        let b = std::fs::read(format!("{}/{}.bin", self.dir, name.replace(' ', "_"))).ok()?;
        Some(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    pub fn halves(&self, name: &str) -> Option<Vec<f32>> {
        let b = std::fs::read(format!("{}/{}.bin", self.dir, name.replace(' ', "_"))).ok()?;
        Some(b.chunks_exact(2).map(|c| half(u16::from_le_bytes([c[0], c[1]]))).collect())
    }
    pub fn tokens(&self) -> Vec<i64> {
        std::fs::read_to_string(format!("{}/tokens.txt", self.dir)).expect("tokens.txt of the run kept").lines().filter_map(|l| l.trim().parse().ok()).collect()
    }
}

/// How the stages compared: for each kind of stage, how many were compared, the one furthest from llama.cpp's
/// (as a share of that stage's largest number) and where.
#[derive(Default)]
pub struct Tally {
    pub rows: BTreeMap<String, (usize, usize, f32, String, usize)>, // compared, missing, worst share, where, numbers
    pub order: Vec<String>,
    pub loud: bool,
}

impl Tally {
    pub fn cmp(&mut self, k: &Kept, kind: &str, name: &str, ours: &[f32]) {
        self.cmp_with(kind, name, ours, k.f32s(name));
    }
    pub fn cmp_with(&mut self, kind: &str, name: &str, ours: &[f32], theirs: Option<Vec<f32>>) {
        if !self.rows.contains_key(kind) {
            self.order.push(kind.to_string());
        }
        let e = self.rows.entry(kind.to_string()).or_insert((0, 0, 0.0, String::new(), 0));
        let Some(theirs) = theirs.filter(|t| t.len() == ours.len()) else {
            e.1 += 1;
            if self.loud {
                println!("    {name}: not in the run kept, or of another size");
            }
            return;
        };
        let most = theirs.iter().fold(0f32, |a, v| a.max(v.abs()));
        let mut far = 0f32;
        for (a, b) in ours.iter().zip(&theirs) {
            let d = (a - b).abs();
            if d > far || !d.is_finite() {
                far = if d.is_finite() { d } else { f32::INFINITY };
            }
        }
        let share = far / most.max(1e-30);
        e.0 += 1;
        e.4 += ours.len();
        if share > e.2 || e.3.is_empty() {
            (e.2, e.3) = (share, name.to_string());
        }
        if self.loud {
            println!("    {name:<30} largest {most:<10.4} furthest {far:<10.3e} ({share:.1e})");
        }
    }
    pub fn print(&self, tol: f32, loose: &[&str], tol_loose: f32) -> usize {
        let mut bad = 0;
        for k in &self.order {
            let (n, missing, worst, at, numbers) = &self.rows[k];
            let t = if loose.contains(&k.as_str()) { tol_loose } else { tol };
            let ok = *worst <= t && *missing == 0;
            if !ok {
                bad += 1;
            }
            println!("  {k:<26} {n:>3} compared ({numbers:>9} numbers), furthest {worst:<8.1e} of its largest (at {at}){}{}", if *missing > 0 { format!(", {missing} NOT IN THE RUN") } else { String::new() }, if ok { "" } else { "   <-- over" });
        }
        bad
    }
}

/// One head's vector turned by its place: pairs (j, j + n_rot / 2), the angle growing down the pairs
/// (ggml_rope_multi with the three places equal, as they are for a token of text).
pub fn rope(x: &mut [f32], pos: usize, n_rot: usize, freq_base: f32) {
    let scale = freq_base.powf(-2.0 / n_rot as f32);
    let mut theta = pos as f32;
    for j in 0..n_rot / 2 {
        let (c, s) = (theta.cos(), theta.sin());
        let (x0, x1) = (x[j], x[j + n_rot / 2]);
        x[j] = x0 * c - x1 * s;
        x[j + n_rot / 2] = x0 * s + x1 * c;
        theta *= scale;
    }
}

/// Which of a place's numbers (0 the time, 1 the row, 2 the column) turns pair `j` of a head: llama.cpp's
/// interleaved M-RoPE (ggml's imrope) takes them in turn, time, row, column, as far as each one's section goes.
/// A token's place is the same number three times, and turns a head as `rope` does.
pub fn axis(j: usize, sections: &[usize; 4]) -> usize {
    let s = j % sections.iter().sum::<usize>().max(1);
    if s % 3 == 1 && s < 3 * sections[1] {
        1
    } else if s % 3 == 2 && s < 3 * sections[2] {
        2
    } else {
        0
    }
}

/// The cosine and sine of each pair a head is turned by at `place` (pairs j and j + n_rot / 2, as `rope`): each of
/// the three numbers turned on by itself, as ggml does, so a token's are `rope`'s to the bit.
pub fn turns(place: [u32; 3], n_rot: usize, freq_base: f32, sections: &[usize; 4]) -> Vec<f32> {
    let scale = freq_base.powf(-2.0 / n_rot as f32);
    let mut th = [place[0] as f32, place[1] as f32, place[2] as f32];
    let mut out = Vec::with_capacity(n_rot);
    for j in 0..n_rot / 2 {
        let t = th[axis(j, sections)];
        out.extend([t.cos(), t.sin()]);
        for x in th.iter_mut() {
            *x *= scale;
        }
    }
    out
}

/// `rope` at a place of three numbers (`turns`).
pub fn rope_at(x: &mut [f32], place: [u32; 3], n_rot: usize, freq_base: f32, sections: &[usize; 4]) {
    let cs = turns(place, n_rot, freq_base, sections);
    for j in 0..n_rot / 2 {
        let (c, s) = (cs[2 * j], cs[2 * j + 1]);
        let (x0, x1) = (x[j], x[j + n_rot / 2]);
        x[j] = x0 * c - x1 * s;
        x[j + n_rot / 2] = x0 * s + x1 * c;
    }
}

pub struct Shape {
    /// how many of a head's turned pairs go by a place's time, row and column (llama.cpp's interleaved M-RoPE;
    /// a file without them: all by the time)
    pub sections: [usize; 4],
    pub heads: usize,
    pub kv_heads: usize,
    pub head: usize,
    pub n_rot: usize,
    pub freq: f32,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub ratios: Vec<i64>,
    pub top_k: usize,
    pub ple_layers: Vec<i64>,
    pub ple_kernel: usize,
}

impl Shape {
    pub fn of(m: &Model) -> Shape {
        let u = |k: &str| m.uint(&format!("qwen4exp.{k}")).unwrap_or_else(|| panic!("the file has no qwen4exp.{k}")) as usize;
        let sections = match m.ints("qwen4exp.rope.dimension_sections") {
            Some(s) if s.len() == 4 => [s[0] as usize, s[1] as usize, s[2] as usize, s[3] as usize],
            _ => [u("rope.dimension_count") / 2, 0, 0, 0],
        };
        Shape {
            sections,
            heads: u("attention.head_count"),
            kv_heads: u("attention.head_count_kv"),
            head: u("attention.key_length"),
            n_rot: u("rope.dimension_count"),
            freq: m.float("qwen4exp.rope.freq_base").unwrap() as f32,
            idx_heads: u("attention.indexer.head_count"),
            idx_dim: u("attention.indexer.key_length"),
            ratios: m.ints("qwen4exp.attention.compress_ratios").unwrap().to_vec(),
            top_k: u("attention.indexer.top_k"),
            ple_layers: m.ints("qwen4exp.ple.layers").unwrap().to_vec(),
            ple_kernel: u("ple.conv_kernel"),
        }
    }
}

/// The per-layer n-gram block (before block `il` reads the streams): the table's rows give a key and a value;
/// each stream takes the value by how well its own content answers the key, plus a convolution over the
/// values taken 3, 6 and 9 tokens back.
pub fn ple(m: &Model, c: &Cfg, sh: &Shape, il: usize, emb: &[Vec<f32>], res: &mut [Vec<f32>], t: &mut Tally, k: &Kept) {
    let (n, hc) = (c.n_embd, c.hc);
    let p = |s: &str| format!("blk.{il}.{s}");
    let (key_w, val_w) = (Mat::of(m, &p("ple_key.weight")), Mat::of(m, &p("ple_value.weight")));
    let (nk, nq, nc) = (whole(m, &p("ple_norm_key.weight")), whole(m, &p("ple_norm_query.weight")), whole(m, &p("ple_norm_conv.weight")));
    let kern = whole(m, &p("ple_conv1d.weight"));
    let grouped = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let mut out = Vec::with_capacity(n * hc);
        for s in 0..hc {
            out.extend(rms(&x[s * n..(s + 1) * n], c.eps));
        }
        out.iter().zip(w).map(|(a, b)| a * b).collect()
    };
    let dil = c.ple_gram;
    let mut normed: Vec<Vec<f32>> = Vec::new();
    let (mut gates, mut gateds, mut convs) = (Vec::new(), Vec::new(), Vec::new());
    for (ti, r) in res.iter_mut().enumerate() {
        let key = grouped(&key_w.mul(c, n, &emb[ti]), &nk);
        let value = val_w.mul(c, n, &emb[ti]);
        let query = grouped(r, &nq);
        let mut gated = vec![0f32; n * hc];
        for s in 0..hc {
            let dot: f32 = (0..n).map(|i| key[s * n + i] * query[s * n + i]).sum::<f32>() / (n as f32).sqrt();
            let g = sigmoid(dot.signum() * dot.abs().max(1e-6).sqrt() * if dot == 0.0 { 0.0 } else { 1.0 });
            gates.push(g);
            for i in 0..n {
                gated[s * n + i] = value[i] * g;
            }
        }
        normed.push(grouped(&gated, &nc));
        let mut conv = vec![0f32; n * hc];
        for ch in 0..n * hc {
            let mut acc = 0f32;
            for kk in 0..sh.ple_kernel {
                let back = (sh.ple_kernel - 1 - kk) * dil;
                if ti >= back {
                    acc += normed[ti - back][ch] * kern[ch * sh.ple_kernel + kk];
                }
            }
            conv[ch] = silu(acc);
        }
        for i in 0..n * hc {
            r[i] += gated[i] + conv[i];
        }
        gateds.extend(gated);
        convs.extend(conv);
    }
    t.cmp(k, "ple_gate", &format!("ple_gate-{il}"), &gates);
    t.cmp(k, "ple_gated_value", &format!("ple_gated_value-{il}"), &gateds);
    t.cmp(k, "ple_conv_out", &format!("ple_conv_out-{il}"), &convs);
}

/// What an attention block computes, every token's side by side.
#[derive(Default)]
pub struct AttnOut {
    pub out: Vec<Vec<f32>>,
}

/// An attention block for all the tokens of a fresh conversation. With `fed`, each product reads llama.cpp's own
/// input (the attention itself: its Q, K, V; the last product: its gated output).
#[allow(clippy::too_many_arguments)]
pub fn attention(m: &Model, c: &Cfg, sh: &Shape, il: usize, xs: &[Vec<f32>], fed: bool, t: &mut Tally, k: &Kept) -> AttnOut {
    let (n, hd, nh, nkv) = (c.n_embd, sh.head, sh.heads, sh.kv_heads);
    let p = |s: &str| format!("blk.{il}.{s}");
    let (wq, wk, wv, wo) = (Mat::of(m, &p("attn_q.weight")), Mat::of(m, &p("attn_k.weight")), Mat::of(m, &p("attn_v.weight")), Mat::of(m, &p("attn_output.weight")));
    let (qn, kn) = (whole(m, &p("attn_q_norm.weight")), whole(m, &p("attn_k_norm.weight")));
    let nt = xs.len();
    // ---- the indexer: a raw key a token, a pooled key a block of `ratio` tokens, a query of four heads
    let ratio = sh.ratios[il] as usize;
    let mut scores_checked = false;
    if ratio > 0 && m.tensor(&p("indexer.k_proj.weight")).is_some() {
        let (ik, iq) = (Mat::of(m, &p("indexer.k_proj.weight")), Mat::of(m, &p("indexer.q_proj.weight")));
        let (ikn, iqn) = (whole(m, &p("indexer.k_norm.weight")), whole(m, &p("indexer.q_norm.weight")));
        let d = sh.idx_dim;
        let raw: Vec<Vec<f32>> = xs.iter().map(|x| ik.mul(c, n, x)).collect();
        t.cmp(k, "indexer_k_raw", &format!("indexer_k_raw-{il}"), &raw.concat());
        let mut q_all = Vec::new();
        let mut qs: Vec<Vec<f32>> = Vec::new();
        for (ti, x) in xs.iter().enumerate() {
            let mut q = iq.mul(c, n, x);
            for h in 0..sh.idx_heads {
                let r = rms(&q[h * d..(h + 1) * d], c.eps);
                for i in 0..d {
                    q[h * d + i] = r[i] * iqn[i];
                }
                rope(&mut q[h * d..(h + 1) * d], ti, sh.n_rot, sh.freq);
            }
            q_all.extend(q.clone());
            qs.push(q);
        }
        t.cmp(k, "indexer_q", &format!("indexer_q-{il}"), &q_all);
        // the pooled keys of the whole blocks: the members' raw keys (as the cache keeps them: halves) averaged,
        // normed, turned to the block's first place
        let pools = nt / ratio;
        let mut pooled: Vec<Vec<f32>> = Vec::new();
        for b in 0..pools {
            let mut mean = vec![0f32; d];
            for j in 0..ratio {
                for i in 0..d {
                    mean[i] += half(to_half(raw[b * ratio + j][i]));
                }
            }
            for v in &mut mean {
                *v /= ratio as f32;
            }
            let r = rms(&mean, c.eps);
            let mut key: Vec<f32> = r.iter().zip(&ikn).map(|(a, b)| a * b).collect();
            rope(&mut key, b * ratio, sh.n_rot, sh.freq);
            pooled.push(key);
        }
        // llama.cpp's own list of new pooled keys is padded to a size of its own: its first rows are the blocks
        if let Some(theirs) = k.f32s(&format!("indexer_pool_k_new-{il}")) {
            let have = (theirs.len() / d).min(pools);
            t.cmp_with("indexer_pool_k_new", &format!("indexer_pool_k_new-{il}"), &pooled[..have].concat(), Some(theirs[..have * d].to_vec()));
        }
        // a block's score for a token: the heads' products, those below zero dropped, summed, over sqrt(d);
        // compared where llama.cpp's is a number (it is -inf for a block the token may not see)
        if let Some(theirs) = k.f32s(&format!("indexer_score-{il}")) {
            let n_pool = theirs.len() / nt;
            let (mut ours, mut their) = (Vec::new(), Vec::new());
            for ti in 0..nt {
                for b in 0..pools.min(n_pool) {
                    let th = theirs[ti * n_pool + b];
                    if th.is_finite() {
                        let kk: Vec<f32> = pooled[b].iter().map(|v| half(to_half(*v))).collect();
                        let s: f32 = (0..sh.idx_heads).map(|h| (0..d).map(|i| qs[ti][h * d + i] * kk[i]).sum::<f32>().max(0.0)).sum::<f32>() / (d as f32).sqrt();
                        ours.push(s);
                        their.push(th);
                    }
                }
            }
            if !ours.is_empty() {
                t.cmp_with("indexer_score", &format!("indexer_score-{il}"), &ours, Some(their));
                scores_checked = true;
            }
        }
        // which cells a token attends to: with fewer blocks than the top-k keeps, every cell up to its own
        if let Some(sel) = k.halves(&format!("indexer_sel-{il}")) {
            let n_kv = sel.len() / nt;
            let mut same = true;
            for ti in 0..nt {
                for j in 0..n_kv {
                    same &= (sel[ti * n_kv + j] == 0.0) == (j <= ti);
                }
            }
            let e = t.rows.entry("cells attended (all <= own)".to_string()).or_insert((0, 0, 0.0, String::new(), 0));
            e.0 += 1;
            e.4 += sel.len();
            if !same {
                (e.2, e.3) = (1.0, format!("indexer_sel-{il}"));
            } else if e.3.is_empty() {
                e.3 = format!("indexer_sel-{il}");
            }
            if !t.order.contains(&"cells attended (all <= own)".to_string()) {
                t.order.push("cells attended (all <= own)".to_string());
            }
        }
    }
    let _ = scores_checked;
    // ---- the query (with the gate beside it), the key, the value
    let (mut qfull, mut qnorm, mut qrot, mut krot, mut vall, mut gates) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut qv, mut kv, mut vv): (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>) = (Vec::new(), Vec::new(), Vec::new());
    for (ti, x) in xs.iter().enumerate() {
        let full = wq.mul(c, n, x);
        let mut q = vec![0f32; hd * nh];
        let mut g = vec![0f32; hd * nh];
        for h in 0..nh {
            q[h * hd..(h + 1) * hd].copy_from_slice(&full[h * 2 * hd..h * 2 * hd + hd]);
            g[h * hd..(h + 1) * hd].copy_from_slice(&full[h * 2 * hd + hd..(h + 1) * 2 * hd]);
            let r = rms(&q[h * hd..(h + 1) * hd], c.eps);
            for i in 0..hd {
                q[h * hd + i] = r[i] * qn[i];
            }
        }
        qnorm.extend(q.clone());
        for h in 0..nh {
            rope(&mut q[h * hd..(h + 1) * hd], ti, sh.n_rot, sh.freq);
        }
        let mut kk = wk.mul(c, n, x);
        for h in 0..nkv {
            let r = rms(&kk[h * hd..(h + 1) * hd], c.eps);
            for i in 0..hd {
                kk[h * hd + i] = r[i] * kn[i];
            }
            rope(&mut kk[h * hd..(h + 1) * hd], ti, sh.n_rot, sh.freq);
        }
        let v = wv.mul(c, n, x);
        qfull.extend(full);
        qrot.extend(q.clone());
        krot.extend(kk.clone());
        vall.extend(v.clone());
        gates.push(g);
        qv.push(q);
        kv.push(kk);
        vv.push(v);
    }
    t.cmp(k, "Qcur_full", &format!("Qcur_full-{il}"), &qfull);
    t.cmp(k, "Qcur_normed", &format!("Qcur_normed-{il}"), &qnorm);
    t.cmp(k, "Qcur (turned)", &format!("Qcur-{il}"), &qrot);
    t.cmp(k, "Kcur (normed, turned)", &format!("Kcur-{il}#1"), &krot);
    t.cmp(k, "Vcur", &format!("Vcur-{il}"), &vall);
    if fed {
        let take = |name: &str, w: usize| k.f32s(name).map(|v| v.chunks_exact(w).map(|c| c.to_vec()).collect::<Vec<_>>());
        if let (Some(q), Some(kk), Some(v)) = (take(&format!("Qcur-{il}"), hd * nh), take(&format!("Kcur-{il}#1"), hd * nkv), take(&format!("Vcur-{il}#1"), hd * nkv)) {
            (qv, kv, vv) = (q, kk, v);
        }
    }
    // ---- the attention: llama.cpp keeps K and V as halves and reads the query as halves too
    let hf = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| half(to_half(*x))).collect() };
    let (kh, vh): (Vec<Vec<f32>>, Vec<Vec<f32>>) = (kv.iter().map(|v| hf(v)).collect(), vv.iter().map(|v| hf(v)).collect());
    let scale = 1.0 / (hd as f32).sqrt();
    let per = nh / nkv;
    let (mut pre_all, mut sig_all, mut gated_all, mut out_all) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let their_gated = if fed { k.f32s(&format!("attn_gated-{il}")) } else { None };
    let mut out = AttnOut::default();
    for ti in 0..nt {
        let qh = hf(&qv[ti]);
        let mut pre = vec![0f32; hd * nh];
        for h in 0..nh {
            let g = h / per;
            let s: Vec<f64> = (0..=ti).map(|j| (0..hd).map(|i| kh[j][g * hd + i] as f64 * qh[h * hd + i] as f64).sum::<f64>() * scale as f64).collect();
            let top = s.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = s.iter().map(|v| (v - top).exp()).collect();
            let sum: f64 = e.iter().sum();
            for i in 0..hd {
                pre[h * hd + i] = ((0..=ti).map(|j| e[j] * vh[j][g * hd + i] as f64).sum::<f64>() / sum) as f32;
            }
        }
        let sig: Vec<f32> = gates[ti].iter().map(|v| sigmoid(*v)).collect();
        let gated: Vec<f32> = pre.iter().zip(&sig).map(|(a, b)| a * b).collect();
        let inp = their_gated.as_ref().map(|v| v[ti * hd * nh..(ti + 1) * hd * nh].to_vec()).unwrap_or(gated.clone());
        let o = wo.mul(c, hd * nh, &inp);
        pre_all.extend(pre);
        sig_all.extend(sig);
        gated_all.extend(gated);
        out_all.extend(o.clone());
        out.out.push(o);
    }
    t.cmp(k, "attn_pregate (the attention)", &format!("attn_pregate-{il}"), &pre_all);
    t.cmp(k, "gate_sigmoid", &format!("gate_sigmoid-{il}"), &sig_all);
    t.cmp(k, "attn_gated", &format!("attn_gated-{il}"), &gated_all);
    t.cmp(k, "attn_output", &format!("attn_output-{il}"), &out_all);
    out
}

pub struct Run {
    /// every position's logits, one after another
    pub logits: Vec<f32>,
    /// the experts picked: [block][token] sorted
    pub picks: Vec<Vec<Vec<usize>>>,
    pub n_vocab: usize,
}

/// The whole model over the tokens of the run kept, compared with it stage by stage.
pub fn run(m: &Model, k: &Kept, like: bool, fed: bool, t: &mut Tally, upto: usize) -> Run {
    let mut c = Cfg::of(m);
    c.like = like;
    let sh = Shape::of(m);
    let toks = k.tokens();
    c.wide = toks.len() >= 32;
    let (n, hc, nt) = (c.n_embd, c.hc, toks.len());
    let n_layer = crate::refmodel::n_layer(m).min(upto);
    let emb: Vec<Vec<f32>> = toks.iter().map(|t| rows(m, "token_embd.weight", *t as usize, 1)).collect();
    t.cmp(k, "model.input_embed", "model.input_embed", &emb.concat());
    let ple_emb: Vec<Vec<f32>> = toks
        .iter()
        .enumerate()
        .map(|(p, tk)| {
            let before: Vec<Option<i64>> = (1..c.ple_gram).map(|s| p.checked_sub(s).map(|q| toks[q])).collect();
            ple_rows(&c, *tk, &before).iter().flat_map(|r| rows(m, "per_layer_token_embd.weight", *r, 1)).collect()
        })
        .collect();
    t.cmp(k, "ple_embd", "ple_embd", &ple_emb.concat());
    let mut res: Vec<Vec<f32>> = emb.iter().map(|e| e.repeat(hc)).collect();
    t.cmp(k, "hc_init", "hc_init", &res.concat());
    let theirs = |name: String, w: usize| -> Option<Vec<Vec<f32>>> { if fed { k.f32s(&name).filter(|v| v.len() == w * nt).map(|v| v.chunks_exact(w).map(|c| c.to_vec()).collect()) } else { None } };
    let mut picks = Vec::new();
    for il in 0..n_layer {
        let t0 = std::time::Instant::now();
        if sh.ple_layers.contains(&(il as i64)) {
            ple(m, &c, &sh, il, &ple_emb, &mut res, t, k);
        }
        // ---- the first mix, and the layer that reads it
        let wa = MixW::of(m, &format!("blk.{il}.hc_attn"));
        let mixes: Vec<_> = res.iter().map(|r| hc_mix(&c, &wa, r)).collect();
        t.cmp(k, "hc_norm (before the layer)", &format!("hc_norm-{il}"), &mixes.iter().flat_map(|x| x.norm.clone()).collect::<Vec<_>>());
        t.cmp(k, "hc_gate", &format!("hc_gate-{il}"), &mixes.iter().flat_map(|x| x.gate.clone()).collect::<Vec<_>>());
        t.cmp(k, "hc_mixed", &format!("hc_mixed-{il}"), &mixes.iter().flat_map(|x| x.mixed.clone()).collect::<Vec<_>>());
        t.cmp(k, "hc_inject", &format!("hc_inject-{il}"), &mixes.iter().flat_map(|x| x.inject.clone()).collect::<Vec<_>>());
        let xs = theirs(format!("hc_mixed-{il}"), n).unwrap_or(mixes.iter().map(|x| x.mixed.clone()).collect());
        let state = m.tensor(&format!("blk.{il}.ssm_a")).is_some();
        let outs: Vec<Vec<f32>> = if state {
            let mut layer = StateLayer::of(m, &c, il);
            let fin = theirs(format!("final_output-{il}"), c.state * c.v_heads);
            let mut st: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
            let mut outs = Vec::new();
            for (ti, x) in xs.iter().enumerate() {
                let o = layer.token(&c, x, fin.as_ref().map(|f| f[ti].as_slice()));
                for (name, v) in [("linear_attn_qkv_mixed", &o.qkv), ("z", &o.z), ("conv_output_raw", &o.conv), ("a_softplus", &o.softplus), ("gate", &o.g), ("beta_sigmoid", &o.beta), ("q_conv_predelta", &o.q), ("k_conv_predelta", &o.k), ("v_conv_predelta", &o.v), ("attn_output (delta rule)", &o.attn), ("final_output", &o.fin), ("linear_attn_out", &o.out)] {
                    st.entry(name).or_default().extend_from_slice(v);
                }
                outs.push(o.out);
            }
            for name in ["linear_attn_qkv_mixed", "z", "conv_output_raw", "a_softplus", "gate", "beta_sigmoid", "q_conv_predelta", "k_conv_predelta", "v_conv_predelta", "attn_output (delta rule)", "final_output", "linear_attn_out"] {
                let file = if name.starts_with("attn_output") { "attn_output" } else { name };
                t.cmp(k, name, &format!("{file}-{il}"), &st[name]);
            }
            t.cmp(k, "new_state", &format!("new_state-{il}"), &layer.s);
            outs
        } else {
            attention(m, &c, &sh, il, &xs, fed, t, k).out
        };
        let out_name = if state { format!("linear_attn_out-{il}") } else { format!("attn_output-{il}") };
        let (outs_f, inj_f) = (theirs(out_name, n).unwrap_or(outs), theirs(format!("hc_inject-{il}"), hc).unwrap_or(mixes.iter().map(|x| x.inject.clone()).collect()));
        for (ti, r) in res.iter_mut().enumerate() {
            hc_combine(&c, r, &outs_f[ti], &inj_f[ti]);
        }
        t.cmp(k, "hc_combine (after the layer)", &format!("hc_combine-{il}"), &res.concat());
        if let Some(v) = theirs(format!("hc_combine-{il}"), n * hc) {
            res = v;
        }
        // ---- the second mix, and the experts
        let wf = MixW::of(m, &format!("blk.{il}.hc_ffn"));
        let mixes: Vec<_> = res.iter().map(|r| hc_mix(&c, &wf, r)).collect();
        t.cmp(k, "hc_norm (before experts)", &format!("hc_norm-{il}#1"), &mixes.iter().flat_map(|x| x.norm.clone()).collect::<Vec<_>>());
        t.cmp(k, "hc_gate (before experts)", &format!("hc_gate-{il}#1"), &mixes.iter().flat_map(|x| x.gate.clone()).collect::<Vec<_>>());
        t.cmp(k, "hc_mixed (before experts)", &format!("hc_mixed-{il}#1"), &mixes.iter().flat_map(|x| x.mixed.clone()).collect::<Vec<_>>());
        t.cmp(k, "hc_inject (before experts)", &format!("hc_inject-{il}#1"), &mixes.iter().flat_map(|x| x.inject.clone()).collect::<Vec<_>>());
        let xs = theirs(format!("hc_mixed-{il}#1"), n).unwrap_or(mixes.iter().map(|x| x.mixed.clone()).collect());
        // (fed: an expert's last product reads llama.cpp's own middle, where it lists the ten as ours would: checked below)
        let mids = theirs(format!("ffn_moe_swiglu-{il}"), c.n_used * 640).filter(|_| k.i32s(&format!("ffn_moe_topk-{il}")).is_some());
        let es: Vec<_> = xs
            .iter()
            .enumerate()
            .map(|(ti, x)| {
                let free = ffn(m, &c, il, x, None);
                match (&mids, k.i32s(&format!("ffn_moe_topk-{il}"))) {
                    (Some(mid), Some(th)) if free.picked.iter().zip(&th[ti * c.n_used..]).all(|(a, b)| *a == *b as usize) => ffn(m, &c, il, x, Some(&mid[ti])),
                    _ => free,
                }
            })
            .collect();
        t.cmp(k, "ffn_moe_logits", &format!("ffn_moe_logits-{il}"), &es.iter().flat_map(|e| e.logits.clone()).collect::<Vec<_>>());
        // the experts' own steps, where llama.cpp lists the ten in the order ours does (the likeliest first)
        if let Some(th) = k.i32s(&format!("ffn_moe_topk-{il}")) {
            if th.len() == nt * c.n_used && es.iter().enumerate().all(|(ti, e)| e.picked.iter().zip(&th[ti * c.n_used..]).all(|(a, b)| *a == *b as usize)) {
                t.cmp(k, "ffn_moe_gate (experts)", &format!("ffn_moe_gate-{il}"), &es.iter().flat_map(|e| e.e_gate.clone()).collect::<Vec<_>>());
                t.cmp(k, "ffn_moe_up (experts)", &format!("ffn_moe_up-{il}"), &es.iter().flat_map(|e| e.e_up.clone()).collect::<Vec<_>>());
                t.cmp(k, "ffn_moe_down (experts)", &format!("ffn_moe_down-{il}"), &es.iter().flat_map(|e| e.e_down.clone()).collect::<Vec<_>>());
            }
        }
        t.cmp(k, "ffn_shexp", &format!("ffn_shexp-{il}"), &es.iter().flat_map(|e| e.sh_raw.clone()).collect::<Vec<_>>());
        t.cmp(k, "shared_expert_gate_sigmoid", &format!("shared_expert_gate_sigmoid-{il}"), &es.iter().map(|e| e.sh_gate).collect::<Vec<_>>());
        t.cmp(k, "ffn_moe_out", &format!("ffn_moe_out-{il}"), &es.iter().flat_map(|e| e.moe.clone()).collect::<Vec<_>>());
        t.cmp(k, "ffn_shexp_gated", &format!("ffn_shexp_gated-{il}"), &es.iter().flat_map(|e| e.shared.clone()).collect::<Vec<_>>());
        t.cmp(k, "ffn_out", &format!("ffn_out-{il}"), &es.iter().flat_map(|e| e.out.clone()).collect::<Vec<_>>());
        picks.push(es.iter().map(|e| { let mut p = e.picked.clone(); p.sort(); p }).collect::<Vec<_>>());
        let (outs_f, inj_f) = (theirs(format!("ffn_out-{il}"), n).unwrap_or(es.iter().map(|e| e.out.clone()).collect()), theirs(format!("hc_inject-{il}#1"), hc).unwrap_or(mixes.iter().map(|x| x.inject.clone()).collect()));
        for (ti, r) in res.iter_mut().enumerate() {
            hc_combine(&c, r, &outs_f[ti], &inj_f[ti]);
        }
        t.cmp(k, "l_last (the block's end)", &format!("l_last-{il}"), &res.concat());
        if let Some(v) = theirs(format!("l_last-{il}"), n * hc) {
            res = v;
        }
        eprintln!("block {il} ({}) {:.1} s", if state { "state" } else { "attention" }, t0.elapsed().as_secs_f64());
    }
    if n_layer < crate::refmodel::n_layer(m) {
        return Run { logits: Vec::new(), picks, n_vocab: 0 };
    }
    // ---- the head: one more mix (nothing injected), then the vocabulary's matrix
    t.cmp(k, "h_nextn", "h_nextn", &res.concat());
    let wh = MixW { norm: whole(m, "output_hc_norm.weight"), down: Mat::of(m, "output_hc_down.weight"), up: Mat::of(m, "output_hc_up.weight"), inject: Mat { w: Vec::new(), kind: 0 } };
    let normed: Vec<Vec<f32>> = res.iter().map(|r| hc_mix(&c, &wh, r).mixed).collect();
    t.cmp(k, "result_norm", "result_norm", &normed.concat());
    let xs = theirs("result_norm".to_string(), n).unwrap_or(normed);
    let out_t = m.tensor("output.weight").unwrap();
    let n_vocab = out_t.dims[1];
    let seen: Vec<Vec<f32>> = xs.iter().map(|x| if c.rounds(n, out_t.dims[1]) { as_seen(out_t.kind, x) } else { x.clone() }).collect();
    let mut logits = vec![0f32; n_vocab * nt];
    let step = 8192;
    let chunks: Vec<usize> = (0..n_vocab).step_by(step).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let parts: Vec<std::sync::Mutex<Vec<f32>>> = chunks.iter().map(|_| std::sync::Mutex::new(Vec::new())).collect();
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&r0) = chunks.get(i) else { break };
                let cnt = step.min(n_vocab - r0);
                let w = rows(m, "output.weight", r0, cnt);
                let mut out = Vec::with_capacity(cnt * nt);
                for x in &seen {
                    out.extend(mul(&w, n, x));
                }
                *parts[i].lock().unwrap() = out;
            });
        }
    });
    for (i, r0) in chunks.iter().enumerate() {
        let part = parts[i].lock().unwrap();
        let cnt = step.min(n_vocab - r0);
        for ti in 0..nt {
            logits[ti * n_vocab + r0..ti * n_vocab + r0 + cnt].copy_from_slice(&part[ti * cnt..(ti + 1) * cnt]);
        }
    }
    t.cmp(k, "result_output (the logits)", "result_output", &logits);
    Run { logits, picks, n_vocab }
}
