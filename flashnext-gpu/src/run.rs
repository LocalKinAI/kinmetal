//! The whole model put to the test and to work: `check` (every stage fed llama.cpp's own input, against the
//! reference's plain arithmetic and against llama.cpp), `chain` (the model run on its own outputs, against
//! llama.cpp's logits and picks), `write` (a prompt read, a reply written, timed).
use crate::engine::{get, put, Engine};
use crate::gpu::{cpu_rows, Gpu};
use flashnext::gguf::Model;
use flashnext::refmodel::{ffn, hc_combine, hc_mix, Cfg, Mat, MixW, StateLayer};
use flashnext::whole::{self, Kept, Shape, Tally};
use std::collections::BTreeMap;
use std::process::Command;

/// The machine's wired memory in GB and the pages its compressor has taken in so far (vm_stat).
pub fn vm() -> (f64, u64) {
    let out = Command::new("vm_stat").output().map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
    let num = |key: &str| out.lines().find(|l| l.starts_with(key)).and_then(|l| l.rsplit(' ').next()).and_then(|v| v.trim_end_matches('.').parse::<u64>().ok()).unwrap_or(0);
    (num("Pages wired down") as f64 * 16384.0 / 1e9, num("Compressions"))
}
/// This process's resident memory in GB (ps).
pub fn rss() -> f64 {
    let out = Command::new("ps").args(["-o", "rss=", "-p", &std::process::id().to_string()]).output().map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
    out.trim().parse::<f64>().unwrap_or(0.0) * 1024.0 / 1e9
}
/// What the graphics processor has free now, in GB: what Metal lets one program keep, less what all programs
/// have in use (the system's count).
pub fn gpu_free(g: &Gpu) -> (f64, f64) {
    let out = Command::new("ioreg").args(["-r", "-d", "1", "-c", "IOAccelerator"]).output().map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
    let used = out.split("\"In use system memory\"=").nth(1).and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next()).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    let all = g.dev.recommended_max_working_set_size() as f64;
    ((all - used) / 1e9, all / 1e9)
}
/// The arena's size for this machine now: 24 GB where the graphics processor has that and 7.5 beside it free,
/// 16 where it has less (FN_ARENA_GB says it outright).
pub fn arena_gb(g: &Gpu) -> f64 {
    let (free, all) = gpu_free(g);
    let gb = std::env::var("FN_ARENA_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(if free >= 31.5 { 24.0 } else { 16.0 });
    println!("the graphics processor: {free:.1} GB free of {all:.1} it lets a program keep; the arena: {gb:.0} GB");
    assert!(free >= gb + 6.0, "too little is free for an arena of {gb} GB and the rest");
    gb
}

#[derive(Default)]
struct Tab {
    rows: BTreeMap<String, (usize, usize, f32, f32, usize, usize)>, // compared, numbers, worst against the reference, against llama.cpp, picks the same, picks compared
    order: Vec<String>,
}
fn far(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    let most = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    a.iter().zip(b).fold(0f32, |m, (x, y)| { let d = (x - y).abs(); if d.is_finite() { m.max(d) } else { f32::INFINITY } }) / most
}
impl Tab {
    fn add(&mut self, kind: &str, ours: &[f32], plain: Option<&[f32]>, llama: Option<&[f32]>) {
        if !self.rows.contains_key(kind) {
            self.order.push(kind.to_string());
        }
        let e = self.rows.entry(kind.to_string()).or_insert((0, 0, 0.0, 0.0, 0, 0));
        e.0 += 1;
        e.1 += ours.len();
        if let Some(p) = plain {
            e.2 = e.2.max(far(ours, p));
        } else if e.0 == 1 {
            e.2 = f32::NAN;
        }
        if let Some(l) = llama {
            e.3 = e.3.max(far(ours, l));
        } else if e.0 == 1 {
            e.3 = f32::NAN;
        }
    }
    fn picks(&mut self, kind: &str, same: bool) {
        if !self.rows.contains_key(kind) {
            self.order.push(kind.to_string());
        }
        let e = self.rows.entry(kind.to_string()).or_insert((0, 0, f32::NAN, f32::NAN, 0, 0));
        e.4 += same as usize;
        e.5 += 1;
    }
    fn print(&self) {
        println!("  {:<44} {:>8} {:>11} {:>22} {:>18}", "stage (fed llama.cpp's input)", "compared", "numbers", "against the reference", "against llama.cpp");
        for k in &self.order {
            let (n, nums, a, b, same, of) = self.rows[k];
            if of > 0 {
                println!("  {:<44} {:>8} {:>11} {:>22}", k, of, "", format!("{same} of {of} the same"));
            } else {
                let show = |v: f32| if v.is_nan() { "-".to_string() } else { format!("{v:.1e}") };
                println!("  {:<44} {:>8} {:>11} {:>22} {:>18}", k, n, nums, show(a), show(b));
            }
        }
    }
}

/// Every stage by itself, layer after layer over the tokens of a run kept: the GPU's stage and the reference's
/// plain arithmetic (flashnext, nothing rounded) both read llama.cpp's own input of that stage; the GPU's
/// result against the reference's (the check of our arithmetic) and against llama.cpp's own (which rounds its
/// activations before most products, so it stands further off).
pub fn check(m: &Model, dir: &str, limit: usize) {
    let k = Kept { dir: dir.to_string() };
    let nt = k.tokens().len().min(limit);
    let g = Gpu::new();
    let e = &mut Engine::new(m, g, 8 << 30, 6, 1024);
    let (c, sh) = (Cfg::of(m), Shape::of(m));
    let (n, hc) = (c.n_embd, c.hc);
    let mut tab = Tab::default();
    let per = |name: &str, w: usize| -> Option<Vec<Vec<f32>>> { k.f32s(name).filter(|v| v.len() >= w * nt && v.len() % w == 0).map(|v| v.chunks_exact(w).take(nt).map(|c| c.to_vec()).collect()) };
    let at = |v: &Option<Vec<Vec<f32>>>, t: usize| v.as_ref().map(|v| v[t].clone());
    let mut r_in = per("hc_init", n * hc).expect("hc_init of the run kept");
    let ple_emb = per("ple_embd", n).expect("ple_embd of the run kept");
    let t0 = std::time::Instant::now();
    for il in 0..e.n_layer {
        if e.has_ple(il) {
            let mut res = r_in.clone();
            whole::ple(m, &c, &sh, il, &ple_emb, &mut res, &mut Tally::default(), &k);
            let gates = per(&format!("ple_gate-{il}"), hc);
            for t in 0..nt {
                put(&e.r, 0, &r_in[t]);
                put(&e.emb, 0, &ple_emb[t]);
                e.g.run(|enc| e.e_ple(enc, il, t));
                tab.add("n-gram block: the streams after it", &get(&e.r, 0, n * hc), Some(&res[t]), None);
                tab.add("n-gram block: its gates", &get(&e.pgate, 0, hc), None, at(&gates, t).as_deref());
            }
            r_in = res;
        }
        // the first mix
        let wa = MixW::of(m, &format!("blk.{il}.hc_attn"));
        let (dm, di) = (per(&format!("hc_mixed-{il}"), n), per(&format!("hc_inject-{il}"), hc));
        let mut xs = Vec::new();
        for t in 0..nt {
            let want = hc_mix(&c, &wa, &r_in[t]);
            put(&e.r, 0, &r_in[t]);
            e.g.run(|enc| e.e_mix(enc, &format!("blk.{il}.hc_attn")));
            tab.add("mix before the layer: the stream", &get(&e.x, 0, n), Some(&want.mixed), at(&dm, t).as_deref());
            tab.add("mix before the layer: inject", &get(&e.lo, 320, hc).iter().map(|v| v / hc as f32).collect::<Vec<_>>(), Some(&want.inject), at(&di, t).as_deref());
            xs.push(at(&dm, t).unwrap_or(want.mixed));
        }
        // the layer
        let state = e.is_state(il);
        let dout = per(&if state { format!("linear_attn_out-{il}") } else { format!("attn_output-{il}") }, n);
        let mut outs = Vec::new();
        if state {
            let mut layer = StateLayer::of(m, &c, il);
            for t in 0..nt {
                let want = layer.token(&c, &xs[t], None);
                put(&e.x, 0, &xs[t]);
                e.g.run(|enc| e.e_state(enc, il, t));
                let ours = get(&e.out, 0, n);
                tab.add("state layer: its output", &ours, Some(&want.out), at(&dout, t).as_deref());
                outs.push(ours);
            }
            let (si, len) = (e.state_of[il].unwrap(), c.v_heads * c.state * c.state);
            let theirs = k.f32s(&format!("new_state-{il}")).filter(|v| v.len() == len && nt == k.tokens().len());
            tab.add("state layer: what it keeps, at the end", &get(&e.st, si * len, len), Some(&layer.s), theirs.as_deref());
        } else {
            let want = whole::attention(m, &c, &sh, il, &xs, false, &mut Tally::default(), &k).out;
            let (hd, nh, nkv, ai) = (sh.head, sh.heads, sh.kv_heads, e.attn_of[il].unwrap());
            let (dq, dk, dv) = (per(&format!("Qcur-{il}"), hd * nh), per(&format!("Kcur-{il}#1"), hd * nkv), per(&format!("Vcur-{il}"), hd * nkv));
            for t in 0..nt {
                put(&e.x, 0, &xs[t]);
                e.turn(t);
                e.g.run(|enc| {
                    e.e_attn_a(enc, il, t);
                    e.e_attn_b(enc, il, t, false);
                });
                let ours = get(&e.out, 0, n);
                tab.add("attention: query, normed and turned", &get(&e.q, 0, hd * nh), None, at(&dq, t).as_deref());
                tab.add("attention: key, normed and turned", &get(&e.kc[ai], t * hd * nkv, hd * nkv), None, at(&dk, t).as_deref());
                tab.add("attention: value", &get(&e.vc[ai], t * hd * nkv, hd * nkv), None, at(&dv, t).as_deref());
                tab.add("attention: its output (reference keeps halves)", &ours, Some(&want[t]), at(&dout, t).as_deref());
                outs.push(ours);
            }
        }
        // the streams take the layer's output
        let dc = per(&format!("hc_combine-{il}"), n * hc);
        let mut r_mid = Vec::new();
        for t in 0..nt {
            let (o, inj) = (at(&dout, t).unwrap_or(outs[t].clone()), at(&di, t).unwrap_or(vec![0.0; hc]));
            let mut want = r_in[t].clone();
            hc_combine(&c, &mut want, &o, &inj);
            put(&e.r, 0, &r_in[t]);
            put(&e.out, 0, &o);
            put(&e.lo, 320, &inj.iter().map(|v| v * hc as f32).collect::<Vec<_>>());
            e.g.run(|enc| e.e_combine(enc));
            tab.add("streams after the layer", &get(&e.r, 0, n * hc), Some(&want), at(&dc, t).as_deref());
            r_mid.push(at(&dc, t).unwrap_or(want));
        }
        // the second mix
        let wf = MixW::of(m, &format!("blk.{il}.hc_ffn"));
        let (dm, di) = (per(&format!("hc_mixed-{il}#1"), n), per(&format!("hc_inject-{il}#1"), hc));
        let mut xs = Vec::new();
        for t in 0..nt {
            let want = hc_mix(&c, &wf, &r_mid[t]);
            put(&e.r, 0, &r_mid[t]);
            e.g.run(|enc| e.e_mix(enc, &format!("blk.{il}.hc_ffn")));
            tab.add("mix before the experts: the stream", &get(&e.x, 0, n), Some(&want.mixed), at(&dm, t).as_deref());
            tab.add("mix before the experts: inject", &get(&e.lo, 320, hc).iter().map(|v| v / hc as f32).collect::<Vec<_>>(), Some(&want.inject), at(&di, t).as_deref());
            xs.push(at(&dm, t).unwrap_or(want.mixed));
        }
        // the experts
        let (dl, dfo, dtop) = (per(&format!("ffn_moe_logits-{il}"), c.n_expert), per(&format!("ffn_out-{il}"), n), k.i32s(&format!("ffn_moe_topk-{il}")));
        let mut fouts = Vec::new();
        for t in 0..nt {
            let want = ffn(m, &c, il, &xs[t], None);
            put(&e.x, 0, &xs[t]);
            e.g.run(|enc| e.e_router(enc, il));
            // the router's turn both ways: on the graphics processor (its picks and shares read back; the flag it
            // sets for an expert not in the arena cleared), then on the host, which also brings the experts in
            e.g.run(|enc| e.e_route(enc, il));
            let (gsel, gsw) = (e.sel_of(il), get(&e.sw, 0, 11));
            e.clear_flag();
            e.route(il);
            tab.picks("router on the GPU: its picks against the host's (in order)", gsel.iter().map(|v| *v as usize).collect::<Vec<_>>() == e.picks[il]);
            tab.add("router on the GPU: shares and the shared gate", &gsw, Some(&get(&e.sw, 0, 11)), None);
            e.g.run(|enc| e.e_experts(enc, il));
            let ours = get(&e.out, 0, n);
            tab.add("router: its 512 numbers", &get(&e.log, 0, c.n_expert), Some(&want.logits), at(&dl, t).as_deref());
            let same = e.picks[il] == want.picked;
            tab.picks("experts picked, against the reference (in order)", same);
            if let Some(th) = &dtop {
                let (mut a, mut b): (Vec<usize>, Vec<usize>) = (e.picks[il].clone(), th[t * 10..t * 10 + 10].iter().map(|v| *v as usize).collect());
                a.sort();
                b.sort();
                tab.picks("experts picked, against llama.cpp (the ten)", a == b);
            }
            tab.add("experts: their output", &ours, same.then_some(&want.out[..]), at(&dfo, t).as_deref());
            fouts.push(ours);
        }
        let dlast = per(&format!("l_last-{il}"), n * hc);
        let mut r_out = Vec::new();
        for t in 0..nt {
            let (o, inj) = (at(&dfo, t).unwrap_or(fouts[t].clone()), at(&di, t).unwrap_or(vec![0.0; hc]));
            let mut want = r_mid[t].clone();
            hc_combine(&c, &mut want, &o, &inj);
            put(&e.r, 0, &r_mid[t]);
            put(&e.out, 0, &o);
            put(&e.lo, 320, &inj.iter().map(|v| v * hc as f32).collect::<Vec<_>>());
            e.g.run(|enc| e.e_combine(enc));
            tab.add("streams at the block's end", &get(&e.r, 0, n * hc), Some(&want), at(&dlast, t).as_deref());
            r_out.push(at(&dlast, t).unwrap_or(want));
        }
        r_in = r_out;
        eprintln!("block {il} ({}) done, {:.0} s", if state { "state" } else { "attention" }, t0.elapsed().as_secs_f64());
    }
    // the head
    let wh = MixW { norm: flashnext::refmodel::whole(m, "output_hc_norm.weight"), down: Mat::of(m, "output_hc_down.weight"), up: Mat::of(m, "output_hc_up.weight"), inject: Mat { w: Vec::new(), kind: 0 } };
    let (dn, dlog) = (per("result_norm", n), per("result_output", e.n_vocab));
    let out_t = m.tensor("output.weight").unwrap();
    for t in 0..nt {
        let want = hc_mix(&c, &wh, &r_in[t]);
        put(&e.r, 0, &r_in[t]);
        e.g.run(|enc| e.e_mix(enc, "output_hc"));
        tab.add("head: its mix", &get(&e.x, 0, n), Some(&want.mixed), at(&dn, t).as_deref());
        if t < 8 {
            let x = at(&dn, t).unwrap_or(want.mixed);
            put(&e.x, 0, &x);
            e.g.run(|enc| e.e_logits(enc));
            let plain: Vec<f32> = cpu_rows(out_t.kind, m.data(out_t), n, &x).iter().map(|v| v.0 as f32).collect();
            tab.add("head: the logits (8 tokens at most)", &get(&e.logits, 0, e.n_vocab), Some(&plain), at(&dlog, t).as_deref());
        }
    }
    println!("{}: {nt} tokens of {dir}, every block, {:.0} s", e.g.name(), t0.elapsed().as_secs_f64());
    tab.print();
}

fn softmax_stats(ours: &[f32], theirs: &[f32]) -> (usize, usize, f64) {
    let arg = |v: &[f32]| (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b });
    let lp = |v: &[f32]| -> Vec<f64> {
        let top = v.iter().cloned().fold(f32::MIN, f32::max) as f64;
        let z: f64 = v.iter().map(|x| (*x as f64 - top).exp()).sum();
        v.iter().map(|x| *x as f64 - top - z.ln()).collect()
    };
    let (a, b) = (lp(ours), lp(theirs));
    let kl: f64 = b.iter().zip(&a).map(|(q, p)| q.exp() * (q - p)).sum();
    (arg(ours), arg(theirs), kl)
}

/// The model run on its own outputs over the tokens of a run kept, with the arena: its logits and its picks
/// against llama.cpp's.
pub fn chain(m: &Model, dir: &str) {
    let k = Kept { dir: dir.to_string() };
    let toks = k.tokens();
    let g = Gpu::new();
    let gb = arena_gb(&g);
    let mut e = Engine::new(m, g, (gb * 1e9) as u64, 6, 1024);
    let nv = e.n_vocab;
    let theirs = std::fs::read(format!("{dir}/logits.f32")).expect("logits.f32 of the run kept");
    let theirs: Vec<f32> = theirs.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert!(theirs.len() == nv * toks.len());
    let tops: Vec<Option<Vec<i32>>> = (0..e.n_layer).map(|l| k.i32s(&format!("ffn_moe_topk-{l}"))).collect();
    let (mut same_top, mut kl_sum, mut kl_most) = (0, 0.0, 0.0f64);
    let (mut sets, mut same_sets, mut shared) = (0usize, 0usize, 0usize);
    let mut wrong = Vec::new();
    for (t, tok) in toks.iter().enumerate() {
        e.token(*tok, true);
        let (a, b, kl) = softmax_stats(&get(&e.logits, 0, nv), &theirs[t * nv..(t + 1) * nv]);
        same_top += (a == b) as usize;
        if a != b {
            wrong.push(t);
        }
        kl_sum += kl;
        kl_most = kl_most.max(kl);
        for l in 0..e.n_layer {
            if let Some(th) = &tops[l] {
                let (mut a, mut b): (Vec<usize>, Vec<usize>) = (e.picks[l].clone(), th[t * 10..t * 10 + 10].iter().map(|v| *v as usize).collect());
                a.sort();
                b.sort();
                sets += 1;
                same_sets += (a == b) as usize;
                shared += a.iter().filter(|x| b.contains(x)).count();
            }
        }
    }
    println!("{dir}: {} tokens, the model on its own outputs: the likeliest next token is llama.cpp's at {same_top} of {} places (not at {:?}); KL from llama.cpp's {:.4} on average, {:.4} at most; of {sets} picks of ten, {same_sets} the same ten ({:.1} in 100), {:.2} in 100 of the experts shared",
        toks.len(), toks.len(), wrong, kl_sum / toks.len() as f64, kl_most, 100.0 * same_sets as f64 / sets.max(1) as f64, 100.0 * shared as f64 / (sets.max(1) * 10) as f64);
}

struct Lap {
    total: f64,
    gpu: f64,
    ssd: f64,
    read: usize,
    buffers: usize,
    orders: usize,
}

/// A prompt read token by token and a reply written (a folder of tools/picks_dump.c: llama.cpp's own tokens
/// and picks for the same prompt, and the vocabulary's text): twice, the arena empty the first time; then
/// llama.cpp's own tokens taken in, for how often the model here would have written what llama.cpp wrote.
pub fn write(m: &Model, dir: &str, want: usize) {
    let toks: Vec<i64> = std::fs::read_to_string(format!("{dir}/tokens.txt")).expect("tokens.txt").lines().filter_map(|l| l.trim().parse().ok()).collect();
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
    let n: usize = meta.lines().find_map(|l| l.strip_prefix("prompt ")).and_then(|v| v.trim().parse().ok()).expect("the prompt's length in meta.txt");
    let vocab: Vec<Vec<u8>> = {
        let b = std::fs::read(format!("{dir}/vocab.bin")).unwrap_or_default();
        let (mut v, mut at) = (Vec::new(), 0);
        while at + 2 <= b.len() {
            let len = u16::from_le_bytes([b[at], b[at + 1]]) as usize;
            v.push(b[at + 2..at + 2 + len].to_vec());
            at += 2 + len;
        }
        v
    };
    let picks: Vec<Vec<i32>> = (0..48).map(|l| std::fs::read(format!("{dir}/ffn_moe_topk-{l}.bin")).map(|b| b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()).unwrap_or_default()).collect();
    let g = Gpu::new();
    let (w0, c0) = vm();
    let gb = arena_gb(&g);
    let t_load = std::time::Instant::now();
    let mut e = Engine::new(m, g, (gb * 1e9) as u64, 6, 8192);
    if std::env::var("FN_WARM").map_or(false, |v| v == "1") {
        // (every expert read in first, as the server does where they all fit)
        let t = std::time::Instant::now();
        let mut k = 0;
        while e.warm_layer() {
            k += 1;
        }
        println!("  every expert read in first: {k} blocks in {:.1} s", t.elapsed().as_secs_f64());
    }
    println!("{dir}: a prompt of {n} tokens; the model ready in {:.1} s; wired memory of the machine {w0:.1} GB before, {:.1} GB now; this program resident {:.1} GB", t_load.elapsed().as_secs_f64(), vm().0, rss());
    let name = dir.trim_end_matches('/').rsplit('/').next().unwrap().to_string();
    let mut ours_first: Vec<i64> = Vec::new();
    for pass in ["the arena empty", "the same again"] {
        e.reset();
        let mut laps: Vec<Lap> = Vec::new();
        let mut out: Vec<i64> = Vec::new();
        let (r0, x0) = (e.arena.read_s, e.read_experts);
        let tp = std::time::Instant::now();
        for (i, tok) in toks[..n].iter().enumerate() {
            e.token(*tok, i == n - 1);
        }
        let (prompt_s, prompt_ssd, prompt_read) = (tp.elapsed().as_secs_f64(), e.arena.read_s - r0, e.read_experts - x0);
        // (FN_LOGHASH=path: every logits row's bits hashed, one a line, into path.<pass>: to tell two builds apart to the bit)
        let mut hashes: Vec<String> = Vec::new();
        for _ in 0..want {
            if std::env::var("FN_LOGHASH").is_ok() {
                let row = crate::engine::get(&e.logits, 0, e.n_vocab);
                let mut h: u64 = 0xcbf29ce484222325;
                for v in &row {
                    h = (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
                }
                hashes.push(format!("{h:016x}"));
            }
            let next = e.likeliest() as i64;
            out.push(next);
            let (t, g0, s0, x0, b0, o0) = (std::time::Instant::now(), e.gpu_s, e.arena.read_s, e.read_experts, e.buffers, e.g.orders.get());
            e.token(next, true);
            laps.push(Lap { total: t.elapsed().as_secs_f64(), gpu: e.gpu_s - g0, ssd: e.arena.read_s - s0, read: e.read_experts - x0, buffers: e.buffers - b0, orders: e.g.orders.get() - o0 });
            let (_, cnow) = vm();
            if laps.len() % 50 == 0 && cnow.saturating_sub(c0) > 400_000 {
                println!("the machine's compressor took in {} pages since the start: stopped here", cnow - c0);
                return;
            }
        }
        if let Ok(path) = std::env::var("FN_LOGHASH") {
            let _ = std::fs::write(format!("{path}.{}", if ours_first.is_empty() { 1 } else { 2 }), hashes.join("\n"));
        }
        let tail = &laps[laps.len() - 200.min(laps.len())..];
        let mean = |f: &dyn Fn(&Lap) -> f64| tail.iter().map(f).sum::<f64>() / tail.len() as f64;
        let (total, gpu, ssd) = (mean(&|l| l.total), mean(&|l| l.gpu), mean(&|l| l.ssd));
        println!("  {name}, {pass}: the prompt read at {:.1} tok/s ({:.1} s, {} experts read, {:.1} s of it reading them); the last {} of {} tokens written at {:.1} tok/s: {:.1} ms a token = graphics processor {:.1} + reading experts {:.2} ({:.1} read a token) + host {:.1}; arena {:.1} in 100 there; wired {:.1} GB, resident {:.1} GB",
            n as f64 / prompt_s, prompt_s, prompt_read, prompt_ssd, tail.len(), laps.len(), 1.0 / total, total * 1e3, gpu * 1e3, ssd * 1e3, mean(&|l| l.read as f64), (total - gpu - ssd) * 1e3, e.arena.hit_rate(), vm().0, rss());
        let mut gs: Vec<f64> = tail.iter().map(|l| l.gpu * 1e3).collect();
        gs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("    command buffers a token: {:.1}; orders a token: {:.0} (those a missing expert left undone too); the graphics processor's ms a token: middle {:.1}, a tenth under {:.1}, a tenth over {:.1}", mean(&|l| l.buffers as f64), mean(&|l| l.orders as f64), gs[gs.len() / 2], gs[gs.len() / 10], gs[gs.len() * 9 / 10]);
        let _ = std::fs::write(format!("{dir}/tokens-ours{}.txt", if e.by_host { "-handover" } else { "" }), out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join("\n"));
        if ours_first.is_empty() {
            ours_first = out.clone();
            let text: Vec<u8> = out.iter().flat_map(|t| vocab.get(*t as usize).cloned().unwrap_or_default()).collect();
            let theirs = &toks[n..];
            let same = out.iter().zip(theirs).take_while(|(a, b)| a == b).count();
            println!("    it wrote (the first of it): {}", String::from_utf8_lossy(&text).chars().take(260).collect::<String>().replace('\n', " "));
            println!("    the same tokens as llama.cpp wrote for the first {same} of {}", out.len().min(theirs.len()));
            let _ = std::fs::write(format!("{dir}/ours.txt"), &text);
        } else {
            println!("    the same tokens as the first time: {}", if out == ours_first { "all" } else { "NOT all" });
        }
        if std::env::var("FN_PROFS").is_ok() {
            for (k, n, v) in e.prof_steps() {
                println!("    {:<36} x{:<4} {:>7.3} ms  {:>6.1} us an order", k, n, v, if n > 0 { v * 1e3 / n as f64 } else { 0.0 });
            }
            return;
        }
        if std::env::var("FN_PROF1").is_ok() {
            for (k, v) in e.prof_1() {
                println!("    {:<24} {:>7.3}", k, v);
            }
            return;
        }
        if std::env::var("FN_QUICK").is_ok() {
            return;
        }
    }
    if let Some(nw) = std::env::var("FN_DRAFT").ok().and_then(|v| v.parse::<usize>().ok()) {
        // (a reply of `nw` tokens written greedily with the drafting block's guesses, two tokens a pass where it
        // guessed right; then the same reply token after token from the same place: the same tokens, and the time)
        assert!(e.can_draft(), "this engine does not draft (a file with the drafting block, FN_MTP not 0, every expert in the arena)");
        let mark = e.mark();
        let start = e.likeliest() as i64;
        let nv = e.n_vocab;
        if std::env::var("FN_BISECT").is_ok() {
            e.bisect_k(start, start + 1);
            return;
        }
        let arg = |l: &[f32]| (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as i64;
        // (each token's logits, bit for bit, as a hash: sampling with a temperature needs them the same, not only
        // their likeliest)
        let bits = |l: &[f32]| l.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3));
        let (mut hd, mut hp) = (Vec::new(), Vec::new());
        let (t0, g0) = (std::time::Instant::now(), e.gpu_s);
        let (mut out, mut next, mut passes, mut kept, mut tg, mut tv) = (Vec::new(), start, 0usize, 0usize, 0.0f64, 0.0f64);
        let miss = std::env::var("FN_DRAFT_MISS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let mut tk = 0.0f64;
        loop {
            out.push(next);
            if out.len() >= nw {
                break;
            }
            let t1 = std::time::Instant::now();
            let mut d = e.guess(next);
            // (FN_DRAFT_MISS=k: every k-th guess made wrong, to time and check the passes whose guess is taken back)
            if miss > 0 && passes % miss == miss - 1 {
                d = (d + 1) % nv as i64;
            }
            let t2 = std::time::Instant::now();
            e.verify(next, d);
            tg += (t2 - t1).as_secs_f64();
            tv += t2.elapsed().as_secs_f64();
            passes += 1;
            let l0 = get(&e.logits, 0, nv);
            hd.push(bits(&l0));
            let y1 = arg(&l0);
            let t3 = std::time::Instant::now();
            if y1 == d {
                e.keep(true);
                kept += 1;
                out.push(d);
                if out.len() >= nw {
                    break;
                }
                let l1 = get(&e.logits, nv, nv);
                hd.push(bits(&l1));
                next = arg(&l1);
            } else {
                e.keep(false);
                next = y1;
            }
            tk += t3.elapsed().as_secs_f64();
        }
        let (draft_s, draft_g) = (t0.elapsed().as_secs_f64(), e.gpu_s - g0);
        e.back_to(&mark);
        let (t0, g0) = (std::time::Instant::now(), e.gpu_s);
        let (mut plain, mut next) = (Vec::new(), start);
        loop {
            plain.push(next);
            if plain.len() >= nw {
                break;
            }
            e.token(next, true);
            hp.push(bits(&get(&e.logits, 0, nv)));
            next = e.likeliest() as i64;
        }
        let (plain_s, plain_g) = (t0.elapsed().as_secs_f64(), e.gpu_s - g0);
        let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
        let n = hd.len().min(hp.len());
        println!("  the logits bit for bit: {} of {} the same", hd.iter().zip(&hp).filter(|(a, b)| a == b).count(), n);
        let text: Vec<u8> = plain.iter().flat_map(|t| vocab.get(*t as usize).cloned().unwrap_or_default()).collect();
        println!("  drafting: {} tokens in {:.2} s = {:.1} tok/s ({:.1} s on the graphics processor), {} passes, the guess kept {} times ({:.0} in 100); a guess {:.2} ms, a pass of two {:.2} ms, the logits read and kept or taken back {:.2} ms",
            out.len(), draft_s, out.len() as f64 / draft_s, draft_g, passes, kept, kept as f64 * 100.0 / passes.max(1) as f64, tg * 1e3 / passes.max(1) as f64, tv * 1e3 / passes.max(1) as f64, tk * 1e3 / passes.max(1) as f64);
        println!("  token after token (the drafting block following): {} tokens in {:.2} s = {:.1} tok/s ({:.1} s on the graphics processor)", plain.len(), plain_s, plain.len() as f64 / plain_s, plain_g);
        println!("  the same tokens: {}", if same == plain.len() && out.len() == plain.len() { "all".to_string() } else { format!("NOT all: the first {same}") });
        println!("  it wrote: {}", String::from_utf8_lossy(&text).chars().take(300).collect::<String>().replace('\n', " "));
        if std::env::var("FN_PROFK").is_ok() {
            let (a, b) = (e.prof_k(1), e.prof_k(2));
            println!("  a pass's steps by kind, all blocks' in one command buffer, ms: one token / two");
            for (x, y) in a.iter().zip(&b) {
                println!("    {:<24} {:>7.2} {:>7.2}", x.0, x.1, y.1);
            }
        }
        return;
    }
    if let Some(k) = std::env::var("FN_PAIR").ok().and_then(|v| v.parse::<usize>().ok()) {
        // (what reading `k` tokens together costs, as a check of drafts would: wall and graphics processor ms a call,
        // beside a token at a time)
        let mut next = e.likeliest() as i64;
        let (mut one, mut onegpu) = (Vec::new(), Vec::new());
        for _ in 0..40 {
            let (t, g0) = (std::time::Instant::now(), e.gpu_s);
            e.token(next, true);
            one.push(t.elapsed().as_secs_f64() * 1e3);
            onegpu.push((e.gpu_s - g0) * 1e3);
            next = e.likeliest() as i64;
        }
        let (mut many, mut manygpu) = (Vec::new(), Vec::new());
        for _ in 0..40 {
            let toks: Vec<i64> = (0..k).map(|i| next + i as i64).collect();
            let (t, g0) = (std::time::Instant::now(), e.gpu_s);
            e.read(&toks, 2048, true);
            many.push(t.elapsed().as_secs_f64() * 1e3);
            manygpu.push((e.gpu_s - g0) * 1e3);
            next = e.likeliest() as i64;
        }
        let mid = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
        println!("  a token alone: {:.2} ms ({:.2} on the graphics processor); {k} together: {:.2} ms ({:.2}); the conversation now {} tokens",
            mid(&mut one), mid(&mut onegpu), mid(&mut many), mid(&mut manygpu), e.toks.len());
        let toks: Vec<i64> = (0..k).map(|i| next + i as i64).collect();
        let by = e.prof_few(&toks);
        println!("  {k} together, each kind of step in command buffers of its own, ms:");
        for (what, ms) in &by {
            println!("    {what:<40} {ms:>7.2}");
        }
        return;
    }
    if std::env::var("FN_PROF").map_or(false, |v| v == "2") {
        // every block's steps of one kind in ONE command buffer, run 12 times back to back: what the kind costs a
        // token without a hand-over between (the conversation's state is spoilt by it: nothing is run after)
        let pos = e.toks.len();
        let best = |f: &dyn Fn(&metal::ComputeCommandEncoderRef)| (0..12).map(|_| { e.clear_flag(); e.g.run(|enc| f(enc)) }).fold(f64::MAX, f64::min) * 1e3;
        let n = e.n_layer;
        println!("  a token's steps by kind, each kind's in one command buffer (the conversation {pos} tokens long), ms:");
        println!("    {:<52} {:>7.2}", "the 97 mixes", best(&|enc| { for il in 0..n { e.e_mix(enc, &format!("blk.{il}.hc_attn")); e.e_mix(enc, &format!("blk.{il}.hc_ffn")); } e.e_mix(enc, "output_hc"); }));
        println!("    {:<52} {:>7.2}", "the 36 state layers", best(&|enc| { for il in 0..n { if e.is_state(il) { e.e_state(enc, il, pos); } } }));
        println!("    {:<52} {:>7.2}", "the 12 attention layers", best(&|enc| { for il in 0..n { if !e.is_state(il) { e.e_attn_a(enc, il, pos); e.e_attn_b(enc, il, pos, false); } } }));
        println!("    {:<52} {:>7.2}", "the 96 times the streams take a result", best(&|enc| { for _ in 0..2 * n { e.e_combine(enc); } }));
        println!("    {:<52} {:>7.2}", "the 48 routers' products", best(&|enc| { for il in 0..n { e.e_router(enc, il); } }));
        println!("    {:<52} {:>7.2}", "the last product", best(&|enc| e.e_logits(enc)));
        println!("    {:<52} {:>7.2}", "the n-gram block", best(&|enc| e.e_ple(enc, 1, pos)));
        return;
    }
    if std::env::var("FN_PROF").is_ok() {
        // (after the second pass: the conversation is prompt and reply long)
        for round in 0..2 {
            let next = e.likeliest() as i64;
            let by = e.profile(next);
            if round == 1 {
                println!("  one token more, every step in a command buffer of its own (the conversation {} tokens long):", e.toks.len());
                for (name, s, n) in &by {
                    println!("    {:<58} x{:<4} {:>7.2} ms", name, n, s * 1e3);
                }
                println!("    {:<58}       {:>7.2} ms", "in all", by.iter().filter(|b| !b.0.starts_with("an empty")).map(|b| b.1).sum::<f64>() * 1e3);
            }
            e.g.run(|enc| e.e_head(enc));
        }
        return;
    }
    // llama.cpp's own tokens taken in
    e.reset();
    let (mut agree, mut of, mut sets, mut same_sets, mut shared) = (0usize, 0usize, 0usize, 0usize, 0usize);
    // (FN_TF_READ=<stretch>: the prompt read a block at a time, as a server would read it, and only the reply a
    // token at a time: how often the model then writes what llama.cpp wrote)
    let by_blocks = std::env::var("FN_TF_READ").ok().and_then(|v| v.parse::<usize>().ok()).filter(|c| *c > 0 && n > 1);
    if let Some(c) = by_blocks {
        e.read(&toks[..n - 1], c, false);
    }
    for p in by_blocks.map_or(0, |_| n - 1)..toks.len() {
        e.token(toks[p], p + 1 >= n);
        if p + 1 >= n && p + 1 < toks.len() {
            of += 1;
            agree += (e.likeliest() as i64 == toks[p + 1]) as usize;
        }
        for l in 0..e.n_layer {
            if picks[l].len() >= (p + 1) * 10 {
                let (mut a, mut b): (Vec<usize>, Vec<usize>) = (e.picks[l].clone(), picks[l][p * 10..p * 10 + 10].iter().map(|v| *v as usize).collect());
                a.sort();
                b.sort();
                sets += 1;
                same_sets += (a == b) as usize;
                shared += a.iter().filter(|x| b.contains(x)).count();
            }
        }
    }
    if let Some(c) = by_blocks {
        println!("  (the prompt read a block at a time, in stretches of {c}; the experts' picks counted over the reply only)");
    }
    println!("  {name}, llama.cpp's own {} tokens taken in: the likeliest next token is the one llama.cpp wrote at {agree} of {of} places ({:.1} in 100); the same ten experts at {:.1} in 100 of {sets} picks, {:.2} in 100 of the experts shared",
        toks.len(), 100.0 * agree as f64 / of.max(1) as f64, 100.0 * same_sets as f64 / sets.max(1) as f64, 100.0 * shared as f64 / (sets.max(1) * 10) as f64);
    let (w1, c1) = vm();
    println!("  wired memory of the machine {w1:.1} GB with everything loaded, this program resident {:.1} GB; the compressor took in {} pages over the run; tokens the indexer picked blocks for: {}", rss(), c1.saturating_sub(c0), e.masked_tokens);
}

/// A prompt read in chunks against the same prompt read a token at a time (`fngpu readcheck <picks_dump folder>
/// <chunk> [tokens to write]`): what the model keeps after it either way (every state layer's state and history,
/// the keys and values and the indexer's keys of the prompt's cells, the n-gram history, the last token's
/// logits), the tokens written after it, and the time each way. FN_NOTOKEN=1: the chunks only (a long prompt),
/// twice, with what llama.cpp wrote next beside it.
pub fn readcheck(m: &Model, dir: &str, chunk: usize, want: usize) {
    let toks: Vec<i64> = std::fs::read_to_string(format!("{dir}/tokens.txt")).expect("tokens.txt").lines().filter_map(|l| l.trim().parse().ok()).collect();
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
    let n: usize = meta.lines().find_map(|l| l.strip_prefix("prompt ")).and_then(|v| v.trim().parse().ok()).expect("the prompt's length in meta.txt");
    let name = dir.trim_end_matches('/').rsplit('/').next().unwrap().to_string();
    let g = Gpu::new();
    let gb = arena_gb(&g);
    let (w0, c0) = vm();
    let mut e = Engine::new(m, g, (gb * 1e9) as u64, 6, 8192);
    if std::env::var("FN_WARM").map_or(false, |v| v == "1") {
        // (every expert read in first, as the server does where they all fit)
        let t = std::time::Instant::now();
        let mut k = 0;
        while e.warm_layer() {
            k += 1;
        }
        println!("  every expert read in first: {k} blocks in {:.1} s", t.elapsed().as_secs_f64());
    }
    let snap = |e: &Engine| -> Vec<(String, Vec<f32>)> {
        let mut v = vec![("state layers' state".to_string(), get(&e.st, 0, e.st.length() as usize / 4)), ("state layers' history".to_string(), get(&e.hist, 0, e.hist.length() as usize / 4)), ("n-gram history".to_string(), get(&e.pn, 0, e.pn.length() as usize / 4)), ("the last token's logits".to_string(), get(&e.logits, 0, e.n_vocab))];
        let cell = e.sh.kv_heads * e.sh.head;
        let (mut k, mut vv, mut ik) = (Vec::new(), Vec::new(), Vec::new());
        for a in 0..e.kc.len() {
            k.extend(get(&e.kc[a], 0, n * cell));
            vv.extend(get(&e.vc[a], 0, n * cell));
            ik.extend(get(&e.ikc[a], 0, n * e.sh.idx_dim));
        }
        v.extend([("attention's keys".to_string(), k), ("attention's values".to_string(), vv), ("the indexer's raw keys".to_string(), ik)]);
        v
    };
    let only_chunks = std::env::var("FN_NOTOKEN").is_ok();
    let mut kept = Vec::new();
    let mut next_a = None;
    if !only_chunks {
        e.reset();
        let (t, g0) = (std::time::Instant::now(), e.gpu_s);
        for (i, tok) in toks[..n].iter().enumerate() {
            e.token(*tok, i == n - 1);
        }
        println!("{name}: {n} tokens, a token at a time: {:.1} tok/s ({:.1} s, {:.1} of it the graphics processor's)", n as f64 / t.elapsed().as_secs_f64(), t.elapsed().as_secs_f64(), e.gpu_s - g0);
        kept = snap(&e);
        next_a = Some(e.likeliest());
    }
    for pass in ["the arena as the token-at-a-time reading left it", "the same again"] {
        e.reset();
        let (t, g0, s0, b0, x0, p0, u0) = (std::time::Instant::now(), e.gpu_s, e.arena.read_s, e.arena.read_bytes, e.read_experts, e.chunk_passes, e.buffers);
        e.read(&toks[..n], chunk, true);
        let s = t.elapsed().as_secs_f64();
        println!("{name}: {n} tokens in chunks of {chunk} ({}): {:.1} tok/s ({:.2} s = graphics processor {:.2} + reading experts {:.2} [{:.2} GB, {} experts] + host {:.2}); {} passes of experts, {} command buffers; wired {:.1} GB, resident {:.1} GB",
            if only_chunks && pass.starts_with("the arena as") { "the arena empty" } else { pass }, n as f64 / s, s, e.gpu_s - g0, e.arena.read_s - s0, (e.arena.read_bytes - b0) as f64 / 1e9, e.read_experts - x0, s - (e.gpu_s - g0) - (e.arena.read_s - s0), e.chunk_passes - p0, e.buffers - u0, vm().0, rss());
    }
    if std::env::var("FN_BPROF").is_ok() {
        println!("  the graphics processor's seconds by kind of step, both passes: {}", e.prof.iter().map(|(k, v)| format!("{k} {v:.2}")).collect::<Vec<_>>().join("; "));
    }
    let next_b = e.likeliest();
    if !only_chunks {
        println!("  what the model keeps after the prompt, in chunks against a token at a time:");
        for ((what, a), (_, b)) in kept.iter().zip(snap(&e)) {
            let most = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
            let (bits, far) = a.iter().zip(&b).fold((0usize, 0f32), |(n, f), (x, y)| (n + (x.to_bits() != y.to_bits()) as usize, f.max((x - y).abs())));
            println!("    {:<26} {:>10} numbers: {} differ in a bit, the furthest by {:.1e} of the largest", what, a.len(), bits, far / most);
        }
        println!("  the likeliest next token: {} in chunks, {} a token at a time", next_b, next_a.unwrap());
    }
    if let Some(theirs) = toks.get(n) {
        println!("  llama.cpp wrote {} next; this build {}{}", theirs, next_b, if *theirs == next_b as i64 { " (the same)" } else { " (NOT the same)" });
    }
    // the reply after the chunks, against the reply after a token at a time (the decode path's earlier run)
    let t = std::time::Instant::now();
    let mut out: Vec<i64> = Vec::new();
    let mut first = 0.0;
    let mut mark = None;
    for i in 0..want {
        if i == want / 3 {
            mark = Some((std::time::Instant::now(), e.gpu_s, e.arena.read_s, e.read_experts, e.buffers));
        }
        let next = e.likeliest() as i64;
        out.push(next);
        e.token(next, true);
        if i == 0 {
            first = t.elapsed().as_secs_f64();
        }
    }
    if let (Some((t1, g1, r1, x1, b1)), true) = (mark, want >= 30) {
        let k = (want - want / 3) as f64;
        let all = t1.elapsed().as_secs_f64() / k * 1e3;
        let (g, r) = ((e.gpu_s - g1) / k * 1e3, (e.arena.read_s - r1) / k * 1e3);
        println!("  the last {} tokens of the reply: {:.1} tok/s, {all:.1} ms a token = graphics processor {g:.1} + reading experts {r:.2} ({:.1} read a token) + host {:.1}; {:.1} command buffers a token",
            want - want / 3, 1e3 / all, (e.read_experts - x1) as f64 / k, all - g - r, (e.buffers - b1) as f64 / k);
    }
    if let Ok(path) = std::env::var("FN_OUT") {
        let _ = std::fs::write(path, out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join("\n"));
    }
    if want > 0 {
        let before: Vec<i64> = std::fs::read_to_string(format!("{dir}/tokens-ours.txt")).unwrap_or_default().lines().filter_map(|l| l.trim().parse().ok()).collect();
        let same = out.iter().zip(&before).take_while(|(a, b)| a == b).count();
        println!("  {} tokens written after the chunks ({:.1} tok/s; the first after {:.0} ms): {}", want, want as f64 / t.elapsed().as_secs_f64(), first * 1e3,
            if before.is_empty() { "no earlier run to compare with".to_string() } else if same == want.min(before.len()) { format!("the same {same} tokens as after a token at a time") } else { format!("the same for the first {same} only: NOT all") });
    }
    let (w1, c1) = vm();
    println!("  wired {w0:.1} GB before, {w1:.1} GB loaded; the compressor took in {} pages; tokens the indexer picked blocks for: {}", c1.saturating_sub(c0), e.masked_tokens);
}
