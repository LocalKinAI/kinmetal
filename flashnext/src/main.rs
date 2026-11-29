//! fnref: Flash-Next's file looked at from the command line.
//!   fnref list   <shard>...            every tensor: place, name, kind, values, file, where, bytes (tab-separated)
//!   fnref hashes <shard>... [-j N]     every tensor decoded whole and summed up (compare with tools/ggml_hash)
//!   fnref show   <shard>... -t NAME [-a FIRST] [-n COUNT]   some of a tensor's numbers, with their bits
//!   fnref whole  <shard>... -d DIR [--free|--plain] [--upto N] [-v] [--also LOGITS]   all 48 blocks and the head, every stage against
//!                                      llama.cpp's run in DIR; then the logits and the experts picked
//!   fnref block0 <shard>... -d DIR [--free|--plain]   the embedding, the n-gram table's rows and the first block computed in plain
//!                                      arithmetic (src/refmodel.rs) and compared with llama.cpp's own (tools/llama_dump.c);
//!                                      --free: each stage reads ours of the stage before, not llama.cpp's;
//!                                      --plain: products in plain floats (no rounding of activations)
use flashnext::gguf::{block, kind_name, Model};
use flashnext::quant::{decode, hash, mix, SEED};
use flashnext::refmodel::{ffn, hc_combine, hc_mix, ple_rows, rows, Cfg, MixW, StateLayer};
use flashnext::whole::{run, Kept, Tally};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Values decoded and summed up at a time: whole blocks of every kind (256, 64 and 32 divide it).
pub const CHUNK: usize = 1 << 22;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("");
    let mut shards = Vec::new();
    let (mut jobs, mut name, mut first, mut count) = (std::thread::available_parallelism().map_or(4, |n| n.get()), String::new(), 0usize, 16usize);
    let (mut dir, mut plain, mut free, mut loud, mut upto) = (String::new(), false, false, false, usize::MAX);
    let mut also = String::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-j" => {
                jobs = args[i + 1].parse().expect("-j N");
                i += 1;
            }
            "-t" => {
                name = args[i + 1].clone();
                i += 1;
            }
            "-d" => {
                dir = args[i + 1].clone();
                i += 1;
            }
            "--plain" => plain = true,
            "--free" => free = true,
            "-v" => loud = true,
            "--also" => {
                also = args[i + 1].clone();
                i += 1;
            }
            "--upto" => {
                upto = args[i + 1].parse().expect("--upto BLOCKS");
                i += 1;
            }
            "-a" => {
                first = args[i + 1].parse().expect("-a FIRST");
                i += 1;
            }
            "-n" => {
                count = args[i + 1].parse().expect("-n COUNT");
                i += 1;
            }
            p => shards.push(p.to_string()),
        }
        i += 1;
    }
    if shards.is_empty() || !["list", "hashes", "show", "block0", "whole"].contains(&cmd) {
        eprintln!("fnref list|hashes|show|block0|whole <shard>... (see the top of src/main.rs)");
        std::process::exit(2);
    }
    let m = match Model::open(&shards) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("fnref: {e}");
            std::process::exit(1);
        }
    };
    match cmd {
        "list" => {
            for (i, t) in m.tensors.iter().enumerate() {
                println!("{i}\t{}\t{}\t{}\t{}\t{}\t{}", t.name, t.kind, t.values(), m.shards[t.shard].path, t.at, t.bytes);
            }
        }
        "block0" => block0(&m, &dir, !plain, !free),
        "whole" => whole_run(&m, &dir, !plain, !free, loud, upto, &also),
        "show" => {
            let t = m.tensor(&name).unwrap_or_else(|| panic!("no tensor {name}"));
            let (bw, bb) = block(t.kind).unwrap();
            let first = first.min(t.values());
            let (b0, b1) = (first / bw, (first + count).div_ceil(bw).min(t.values() / bw));
            let mut out = vec![0f32; (b1 - b0) * bw];
            decode(t.kind, &m.data(t)[b0 * bb..b1 * bb], &mut out);
            for k in first..(first + count).min(t.values()) {
                let x = out[k - b0 * bw];
                println!("{k}\t{:08x}\t{x:e}", x.to_bits());
            }
        }
        _ => {
            // (tensor, chunk) pairs, the largest tensors first so that the threads end together
            let mut work: Vec<(usize, usize)> = Vec::new();
            for (ti, t) in m.tensors.iter().enumerate() {
                for c in 0..t.values().div_ceil(CHUNK) {
                    work.push((ti, c));
                }
            }
            let sums: Vec<Mutex<Vec<u64>>> = m.tensors.iter().map(|t| Mutex::new(vec![0u64; t.values().div_ceil(CHUNK)])).collect();
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..jobs {
                    s.spawn(|| {
                        let mut out = vec![0f32; CHUNK];
                        loop {
                            let k = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&(ti, c)) = work.get(k) else { break };
                            let t = &m.tensors[ti];
                            let (bw, bb) = block(t.kind).unwrap();
                            let n = (t.values() - c * CHUNK).min(CHUNK);
                            let src = &m.data(t)[c * CHUNK / bw * bb..(c * CHUNK + n) / bw * bb];
                            decode(t.kind, src, &mut out[..n]);
                            sums[ti].lock().unwrap()[c] = hash(&out[..n]);
                        }
                    });
                }
            });
            for (t, s) in m.tensors.iter().zip(&sums) {
                let all = s.lock().unwrap().iter().fold(SEED, |a, c| mix(mix(a, *c as u32), (*c >> 32) as u32));
                println!("{}\t{}\t{}\t{:016x}", t.name, kind_name(t.kind), t.values(), all);
            }
        }
    }
}

/// How far apart two stages may be, as a share of the stage's largest number, to be called the same.
const TOL: f32 = 2e-4;

/// llama.cpp's tensor `name` of the run kept in `dir`, as numbers.
fn kept(dir: &str, name: &str) -> Option<Vec<f32>> {
    let b = std::fs::read(format!("{dir}/{}.bin", name.replace(' ', "_"))).ok()?;
    Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// One line a stage: how far ours is from llama.cpp's, against how large the numbers are.
fn against(dir: &str, name: &str, ours: &[f32], bad: &mut usize) {
    let Some(theirs) = kept(dir, name) else {
        println!("  {name:<28} not in the run kept");
        *bad += 1;
        return;
    };
    if theirs.len() != ours.len() {
        println!("  {name:<28} {} numbers here, {} there", ours.len(), theirs.len());
        *bad += 1;
        return;
    }
    let most = theirs.iter().fold(0f32, |a, v| a.max(v.abs()));
    let (mut far, mut at) = (0f32, 0);
    for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
        if (a - b).abs() > far || !(a - b).is_finite() {
            (far, at) = ((a - b).abs(), i);
        }
    }
    let ok = far <= TOL * most.max(1e-6);
    if !ok {
        *bad += 1;
    }
    println!("  {name:<28} {:>8} numbers, largest {most:<10.4} furthest apart {far:<10.3e} ({:.1e} of the largest, at {at}) {}", ours.len(), far / most.max(1e-30), if ok { "same" } else { "DIFFERENT" });
}

fn block0(m: &Model, dir: &str, like: bool, fed: bool) {
    let mut c = Cfg::of(m);
    c.like = like;
    println!("{}", if fed { "each product fed what llama.cpp read at that place" } else { "each stage reads the stage before as computed here" });
    println!("{}", if like { "activations rounded before each product as llama.cpp's processor path rounds them" } else { "products in plain floats (llama.cpp's processor path rounds activations first: expect a few in a thousand)" });
    let toks: Vec<i64> = std::fs::read_to_string(format!("{dir}/tokens.txt")).expect("tokens.txt of the run kept").lines().filter_map(|l| l.trim().parse().ok()).collect();
    let (n, hc) = (c.n_embd, c.hc);
    let mut bad = 0;
    println!("{} tokens; the run kept in {dir}", toks.len());
    // the token's own row
    let mut emb = Vec::new();
    for t in &toks {
        emb.extend(rows(m, "token_embd.weight", *t as usize, 1));
    }
    against(dir, "model.input_embed", &emb, &mut bad);
    // the n-gram table's rows: sixteen of 160 numbers a token, side by side
    let mut ple = Vec::new();
    for (p, t) in toks.iter().enumerate() {
        let before: Vec<Option<i64>> = (1..c.ple_gram).map(|s| p.checked_sub(s).map(|q| toks[q])).collect();
        for r in ple_rows(&c, *t, &before) {
            ple.extend(rows(m, "per_layer_token_embd.weight", r, 1));
        }
    }
    against(dir, "ple_embd", &ple, &mut bad);
    // the streams begin as copies of the token's row
    let mut res: Vec<Vec<f32>> = emb.chunks_exact(n).map(|e| e.repeat(hc)).collect();
    against(dir, "hc_init", &res.concat(), &mut bad);
    // the first block
    let (wa, wf) = (MixW::of(m, "blk.0.hc_attn"), MixW::of(m, "blk.0.hc_ffn"));
    let mut layer = StateLayer::of(m, &c, 0);
    let mut st: std::collections::BTreeMap<&str, Vec<f32>> = Default::default();
    let mut order: Vec<&str> = Vec::new();
    let mut put = |st: &mut std::collections::BTreeMap<&'static str, Vec<f32>>, k: &'static str, v: &[f32]| {
        if !st.contains_key(k) {
            order.push(k);
        }
        st.entry(k).or_default().extend_from_slice(v);
    };
    // With `fed`, every product reads what llama.cpp itself read at that place (its own tensor of the stage
    // before): its processor path rounds activations to 8 bits before most products, and a difference of one in a
    // million upstream now and then tips such a rounding, which shows a few in a thousand downstream. Fed its own
    // inputs, each stage is checked by itself.
    let theirs = |name: &str, t: usize, n: usize| -> Option<Vec<f32>> { if fed { kept(dir, name).map(|v| v[t * n..(t + 1) * n].to_vec()) } else { None } };
    for (t, r) in res.iter_mut().enumerate() {
        let a = hc_mix(&c, &wa, r);
        put(&mut st, "hc_norm-0", &a.norm);
        put(&mut st, "hc_gate-0", &a.gate);
        put(&mut st, "hc_mixed-0", &a.mixed);
        put(&mut st, "hc_inject-0", &a.inject);
        let x = theirs("hc_mixed-0", t, n).unwrap_or(a.mixed.clone());
        let o = layer.token(&c, &x, theirs("final_output-0", t, c.state * c.v_heads).as_deref());
        put(&mut st, "linear_attn_qkv_mixed-0", &o.qkv);
        put(&mut st, "z-0", &o.z);
        put(&mut st, "conv_output_raw-0", &o.conv);
        put(&mut st, "a_softplus-0", &o.softplus);
        put(&mut st, "gate-0", &o.g);
        put(&mut st, "beta_sigmoid-0", &o.beta);
        put(&mut st, "q_conv_predelta-0", &o.q);
        put(&mut st, "k_conv_predelta-0", &o.k);
        put(&mut st, "v_conv_predelta-0", &o.v);
        put(&mut st, "attn_output-0", &o.attn);
        put(&mut st, "final_output-0", &o.fin);
        put(&mut st, "linear_attn_out-0", &o.out);
        hc_combine(&c, r, &theirs("linear_attn_out-0", t, n).unwrap_or(o.out.clone()), &theirs("hc_inject-0", t, hc).unwrap_or(a.inject.clone()));
        put(&mut st, "hc_combine-0", r);
        if let Some(v) = theirs("hc_combine-0", t, n * hc) {
            r.copy_from_slice(&v);
        }
        let f = hc_mix(&c, &wf, r);
        put(&mut st, "hc_norm-0#1", &f.norm);
        put(&mut st, "hc_gate-0#1", &f.gate);
        put(&mut st, "hc_mixed-0#1", &f.mixed);
        put(&mut st, "hc_inject-0#1", &f.inject);
        let e = ffn(m, &c, 0, &theirs("hc_mixed-0#1", t, n).unwrap_or(f.mixed.clone()), None);
        put(&mut st, "ffn_moe_logits-0", &e.logits);
        put(&mut st, "ffn_moe_out-0", &e.moe);
        put(&mut st, "ffn_shexp_gated-0", &e.shared);
        put(&mut st, "ffn_out-0", &e.out);
        hc_combine(&c, r, &theirs("ffn_out-0", t, n).unwrap_or(e.out.clone()), &theirs("hc_inject-0#1", t, hc).unwrap_or(f.inject.clone()));
        put(&mut st, "l_last-0", r);
    }
    for k in order {
        against(dir, k, &st[k], &mut bad);
    }
    against(dir, "new_state-0", &layer.s, &mut bad);
    println!("{}", if bad == 0 { "EVERY STAGE THE SAME (within 2 in ten thousand of its largest number)".to_string() } else { format!("{bad} STAGES DIFFERENT") });
}

/// The whole model against the run kept in `dir`.
fn whole_run(m: &Model, dir: &str, like: bool, fed: bool, loud: bool, upto: usize, also: &str) {
    let k = Kept { dir: dir.to_string() };
    let toks = k.tokens();
    println!("{} tokens; the run kept in {dir}", toks.len());
    println!("{}", if fed { "FED: each product reads what llama.cpp read at that place" } else { "CHAINED: each stage reads ours of the stage before" });
    println!("{}", if !like { "products in plain floats" } else if toks.len() >= 32 { "activations rounded as llama.cpp's processor path rounds them: with 32 tokens or more, only in the experts' products and those with a side under 32" } else { "activations rounded before each product as llama.cpp's processor path rounds them" });
    let mut t = Tally { loud, ..Default::default() };
    let r = run(m, &k, like, fed, &mut t, upto);
    // the attention itself runs in half precision in llama.cpp (keys, values and the running sum): looser
    let loose = ["attn_pregate (the attention)", "attn_gated", "indexer_score", "indexer_pool_k_new"];
    // (a stage whose middle llama.cpp does not name - the mixes' gate, an expert's inside - cannot be fed there: a
    // rounding tipped inside it shows up to 4 in ten thousand)
    let (tol, tol_loose) = if fed { (5e-4, 5e-3) } else { (f32::INFINITY, f32::INFINITY) };
    let bad = t.print(tol, &loose, tol_loose);
    if fed {
        println!("{}", if bad == 0 { format!("EVERY KIND OF STAGE WITHIN {tol:.0e} OF ITS LARGEST NUMBER (the attention itself and the indexer's scores: {tol_loose:.0e})") } else { format!("{bad} KINDS OF STAGE OVER") });
    }
    // the experts picked, against llama.cpp's
    let (mut same, mut all, mut shared, mut first) = (0usize, 0usize, 0usize, String::new());
    for (il, per) in r.picks.iter().enumerate() {
        let Some(theirs) = k.i32s(&format!("ffn_moe_topk-{il}")) else { continue };
        let w = theirs.len() / toks.len();
        for (ti, ours) in per.iter().enumerate() {
            let mut th: Vec<usize> = theirs[ti * w..(ti + 1) * w].iter().map(|v| *v as usize).collect();
            th.sort();
            all += 1;
            shared += ours.iter().filter(|e| th.contains(e)).count();
            if *ours == th {
                same += 1;
            } else if first.is_empty() {
                first = format!("block {il}, token {ti}: ours {ours:?}, llama.cpp's {th:?}");
            }
        }
    }
    if all > 0 {
        println!("experts picked: the same ten in {same} of {all} (block, token) places; {shared} of {} single picks shared{}", all * 10, if first.is_empty() { String::new() } else { format!("; the first that differs: {first}") });
    } else {
        println!("experts picked: the run kept has no ffn_moe_topk to compare with");
    }
    if r.logits.is_empty() {
        return;
    }
    let read = |p: &str| -> Option<Vec<f32>> { std::fs::read(p).ok().map(|b| b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
    match read(&format!("{dir}/logits.f32")) {
        Some(theirs) => logits_against("the run kept", &r.logits, &theirs, r.n_vocab, toks.len()),
        None => println!("no logits in the run kept"),
    }
    if !also.is_empty() {
        match read(also) {
            Some(theirs) => logits_against(also, &r.logits, &theirs, r.n_vocab, toks.len()),
            None => println!("{also}: not read"),
        }
        if let (Some(a), Some(b)) = (read(&format!("{dir}/logits.f32")), read(also)) {
            logits_against(&format!("(llama.cpp's two runs with each other: the run kept as ours, {also})"), &a, &b, r.n_vocab, toks.len());
        }
    }
}

/// How far one run's logits are from another's: the likeliest token at each position, the largest difference,
/// and the spread over the vocabulary (KL, theirs to ours).
fn logits_against(label: &str, ours: &[f32], theirs: &[f32], nv: usize, nt: usize) {
    let (mut top_same, mut worst, mut worst_kl, mut sum_kl) = (0, 0f32, 0f64, 0f64);
    let mut differ = Vec::new();
    for ti in 0..nt {
        let (a, b) = (&ours[ti * nv..(ti + 1) * nv], &theirs[ti * nv..(ti + 1) * nv]);
        let arg = |v: &[f32]| v.iter().enumerate().fold(0, |m, (i, x)| if *x > v[m] { i } else { m });
        let (ia, ib) = (arg(a), arg(b));
        top_same += usize::from(ia == ib);
        if ia != ib {
            differ.push(ti);
        }
        let far = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        worst = worst.max(far);
        let lse = |v: &[f32]| {
            let mx = v.iter().cloned().fold(f32::MIN, f32::max) as f64;
            mx + v.iter().map(|x| (*x as f64 - mx).exp()).sum::<f64>().ln()
        };
        let (la, lb) = (lse(a), lse(b));
        let kl: f64 = b.iter().zip(a).map(|(y, x)| { let (py, px) = (*y as f64 - lb, *x as f64 - la); py.exp() * (py - px) }).sum();
        worst_kl = worst_kl.max(kl);
        sum_kl += kl;
        if ti + 1 == nt {
            println!("  the last position: likeliest next {ia} ({:.4}) against {ib} ({:.4})", a[ia], b[ib]);
        }
    }
    println!("logits against {label}: the likeliest token the same at {top_same} of {nt} positions{}; furthest apart {worst:.4}; KL mean {:.2e}, largest {worst_kl:.2e}", if differ.is_empty() { String::new() } else { format!(" (not at {differ:?})") }, sum_kl / nt as f64);
}
