//! fngpu parity | speed | arena [picks-folder] — the parts of Flash-Next on the graphics processor, each by itself:
//!   parity  every product kernel against flashnext's decoders, on the file's own tensors
//!   speed   what the products of one token cost, by part and by kind of weight
//!   arena   experts read from the SSD into the arena: cold reads, a check of what lies there, and the picks
//!           llama.cpp made for a prompt (a folder of ffn_moe_topk-<layer>.bin) replayed
//!   fused   the same products in fewer orders, checked to the bit against the orders by themselves, and timed
//!   replay  the arena on paper, for the picks of long generations (tools/picks_dump.c): what is there and what
//!           has to be read once a conversation is under way
//! The model's two files: FN_MODEL (the first shard; the second is found beside it), else the laptop's place.
use flashnext::gguf::{kind_name, Model, Tensor};
use flashnext_gpu::arena::{Arena, PG};
use flashnext_gpu::gpu::{cpu_rows, row_bytes, row_units, Gpu, Rng, Wt};
use metal::Buffer;
use std::collections::BTreeMap;

fn model() -> Model {
    let first = std::env::var("FN_MODEL").unwrap_or_else(|_| format!("{}/.kinfer/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf", std::env::var("HOME").unwrap()));
    let second = first.replace("00001-of-00002", "00002-of-00002");
    Model::open(&[first, second]).unwrap_or_else(|e| panic!("{e}"))
}

/// A tensor one token multiplies a vector by (not an expert tensor, not the n-gram table, not a kernel of four taps).
fn is_product(t: &Tensor) -> bool {
    let two = t.dims.len() == 2 || t.name.ends_with("gate_inp_shexp.weight");
    two && !t.name.contains("_exps.") && t.name != "per_layer_token_embd.weight" && t.name != "token_embd.weight" && t.dims[0] % 32 == 0
}

fn part_of(name: &str) -> &'static str {
    let n = name.rsplit('.').nth(1).unwrap_or("");
    if name == "output.weight" {
        "the last product"
    } else if name.contains("hc_") {
        "hyper-connection mixes"
    } else if name.contains("ple_") {
        "the n-gram block (layer 1)"
    } else if name.contains("indexer") || ["attn_q", "attn_k", "attn_v", "attn_output"].contains(&n) {
        "attention layers"
    } else if ["attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out"].contains(&n) {
        "state layers"
    } else {
        "router and shared expert"
    }
}

#[derive(Default, Clone)]
struct Stat {
    tensors: usize,
    values: u64,
    rows: u64,
    /// the largest error against the sum of a row's terms' sizes, and against the largest result of its tensor
    rel: f64,
    of_most: f64,
    unwritten: u64,
}

fn compare(st: &mut Stat, got: &[f32], want: &[(f64, f64)]) {
    let most = want.iter().map(|w| w.0.abs()).fold(0.0, f64::max).max(1e-30);
    for (g, (y, scale)) in got.iter().zip(want) {
        if g.is_nan() {
            st.unwritten += 1;
            continue;
        }
        let err = (*g as f64 - y).abs();
        st.rel = st.rel.max(err / scale.max(1e-30));
        st.of_most = st.of_most.max(err / most);
    }
    st.rows += got.len() as u64;
}

fn show(title: &str, stats: &BTreeMap<String, Stat>) {
    println!("\n{title}");
    println!("  {:<34} {:>7} {:>16} {:>11} {:>12} {:>12}", "", "tensors", "weights", "rows", "err/terms", "err/largest");
    for (k, s) in stats {
        println!("  {:<34} {:>7} {:>16} {:>11} {:>12.2e} {:>12.2e}{}", k, s.tensors, s.values, s.rows, s.rel, s.of_most, if s.unwritten > 0 { format!("  {} ROWS NOT WRITTEN", s.unwritten) } else { String::new() });
    }
}

fn nan(b: &Buffer, n: usize) {
    Gpu::fill(b, f32::NAN, n);
}

fn parity(m: &Model, g: &Gpu) {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut dense: BTreeMap<String, Stat> = BTreeMap::new();
    let (mut skipped, t0) = (Vec::new(), std::time::Instant::now());
    for t in &m.tensors {
        if t.dims.len() < 2 && !t.name.ends_with("gate_inp_shexp.weight") {
            continue;
        }
        if !is_product(t) {
            if !t.name.contains("_exps.") {
                skipped.push(format!("{} ({} {:?})", t.name, kind_name(t.kind), t.dims));
            }
            continue;
        }
        let w = g.wrap(m, t);
        let x = rng.floats(w.cols);
        let (xb, out) = (g.floats(&x), g.bytes((w.rows + 64) * 4));
        let want = cpu_rows(t.kind, m.data(t), w.cols, &x);
        // 32 threads to a row; a thread to a row; 32 to a row with three rows a group, into a place further on, added
        for (which, threads, rps, ooff, add) in [("32 to a row", false, 1u64, 0usize, false), ("a thread to a row", true, 1, 0, false), ("3 rows a group, added", false, 3, 7, true)] {
            nan(&out, w.rows + 64);
            if add {
                Gpu::fill(&out, 0.0, w.rows + 64);
            }
            g.run(|enc| g.mv(enc, &w, 0, w.rows, &xb, &out, ooff, add, Some(threads), rps));
            let got = Gpu::read(&out, w.rows + 64);
            let st = dense.entry(format!("{:<8} {}", kind_name(t.kind), which)).or_default();
            compare(st, &got[ooff..ooff + w.rows], &want);
            st.tensors += 1;
            st.values += t.values() as u64;
            // nothing written beside the rows
            let beside = if add { got[..ooff].iter().chain(&got[ooff + w.rows..]).filter(|v| **v != 0.0).count() } else { got[w.rows..].iter().filter(|v| !v.is_nan()).count() };
            assert!(beside == 0, "{}: {beside} numbers written beside its rows", t.name);
        }
    }
    // F32 and F16: the file has no matrix of them (its norms and its kernels of four taps are not products), so
    // their kernels are tried on numbers made up here: 2,560 wide, 77 rows
    for kind in [0u32, 1] {
        let (rows, cols) = (77usize, 2560usize);
        let data: Vec<u8> = if kind == 0 {
            rng.floats(rows * cols).iter().flat_map(|v| (v * 3.0).to_le_bytes()).collect()
        } else {
            // any half that is a number: its exponent below the top one
            (0..rows * cols).flat_map(|_| { let h = (rng.next() >> 48) as u16; (if (h >> 10) & 31 == 31 { h & 0x83ff | 0x3c00 } else { h }).to_le_bytes() }).collect()
        };
        let buf = g.bytes(data.len());
        // SAFETY: the buffer was made that long
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buf.contents() as *mut u8, data.len()) };
        let w = Wt { buf, off: 0, kind, rows, cols, bytes: data.len(), copied: true };
        let x = rng.floats(cols);
        let (xb, out) = (g.floats(&x), g.bytes((rows + 64) * 4));
        let want = cpu_rows(kind, &data, cols, &x);
        for (which, threads, rps) in [("32 to a row (made up)", false, 3u64), ("a thread to a row (made up)", true, 1)] {
            nan(&out, rows + 64);
            g.run(|enc| g.mv(enc, &w, 0, rows, &xb, &out, 0, false, Some(threads), rps));
            let st = dense.entry(format!("{:<8} {}", kind_name(kind), which)).or_default();
            compare(st, &Gpu::read(&out, rows), &want);
            st.tensors += 1;
            st.values += (rows * cols) as u64;
        }
    }
    println!("{}: threadgroups of {} threads (the kernels allow mv {}, mvt {}, gateup {}, down {})", g.name(), 32 * g.sgs, g.most_threads("mv"), g.most_threads("mvt"), g.most_threads("gateup"), g.most_threads("down"));
    show(&format!("dense products, every tensor a token multiplies by ({:.0} s)", t0.elapsed().as_secs_f64()), &dense);
    println!("  not products, left out: {} tensors, e.g. {}", skipped.len(), skipped.iter().take(3).cloned().collect::<Vec<_>>().join("; "));

    // the experts: ten of each layer (the first, the last, eight others), their bytes copied side by side as
    // they would lie in the arena, and found by the offsets the kernels are given
    let (n_layer, n_exp, ff, d) = (48usize, 512u64, 640usize, 2560usize);
    let mut exps: BTreeMap<String, Stat> = BTreeMap::new();
    let t0 = std::time::Instant::now();
    for l in 0..n_layer {
        let ts: Vec<&Tensor> = ["gate", "up", "down"].iter().map(|w| m.tensor(&format!("blk.{l}.ffn_{w}_exps.weight")).unwrap()).collect();
        assert!(ts[0].kind == ts[1].kind && ts[0].dims[0] == d && ts[0].dims[1] == ff && ts[2].dims[0] == ff && ts[2].dims[1] == d);
        let mut picks = vec![0u64, n_exp - 1];
        while picks.len() < 10 {
            let e = rng.below(n_exp);
            if !picks.contains(&e) {
                picks.push(e);
            }
        }
        let per: Vec<usize> = ts.iter().map(|t| t.bytes / n_exp as usize).collect();
        let slot = per.iter().sum::<usize>();
        let buf = g.bytes(slot * picks.len());
        // SAFETY: the buffer was made that long
        let into = unsafe { std::slice::from_raw_parts_mut(buf.contents() as *mut u8, slot * picks.len()) };
        let (mut gu_off, mut d_off) = (Vec::new(), Vec::new());
        for (k, e) in picks.iter().enumerate() {
            let mut at = k * slot;
            for (i, t) in ts.iter().enumerate() {
                into[at..at + per[i]].copy_from_slice(&m.data(t)[*e as usize * per[i]..(*e as usize + 1) * per[i]]);
                if i < 2 {
                    gu_off.push(at as u64);
                } else {
                    d_off.push(at as u64);
                }
                at += per[i];
            }
        }
        let u64s = |v: &[u64]| {
            let b = g.bytes(v.len() * 8);
            // SAFETY: the buffer was made that long
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), b.contents() as *mut u64, v.len()) };
            b
        };
        let (gub, db) = (u64s(&gu_off), u64s(&d_off));
        let h = rng.floats(d);
        let (hb, act) = (g.floats(&h), g.bytes(2 * picks.len() * ff * 4));
        nan(&act, 2 * picks.len() * ff);
        g.run(|enc| g.gateup(enc, ts[0].kind, d, ff, picks.len(), (&buf, 0), (&buf, 0), &gub, &hb, &act, true, 1));
        let raw = Gpu::read(&act, 2 * picks.len() * ff);
        nan(&act, picks.len() * ff);
        g.run(|enc| g.gateup(enc, ts[0].kind, d, ff, picks.len(), (&buf, 0), (&buf, 0), &gub, &hb, &act, false, 3));
        let both = Gpu::read(&act, picks.len() * ff);
        let st = exps.entry(format!("{:<8} gate and up", kind_name(ts[0].kind))).or_default();
        let mut silu_err = 0.0f64;
        for (k, e) in picks.iter().enumerate() {
            let e = *e as usize;
            let wg = cpu_rows(ts[0].kind, &m.data(ts[0])[e * per[0]..(e + 1) * per[0]], d, &h);
            let wu = cpu_rows(ts[1].kind, &m.data(ts[1])[e * per[1]..(e + 1) * per[1]], d, &h);
            let (gg, gu): (Vec<f32>, Vec<f32>) = (0..ff).map(|r| (raw[2 * (k * ff + r)], raw[2 * (k * ff + r) + 1])).unzip();
            compare(st, &gg, &wg);
            compare(st, &gu, &wu);
            for r in 0..ff {
                let want = wg[r].0 / (1.0 + (-wg[r].0).exp()) * wu[r].0;
                let got = both[k * ff + r] as f64;
                if got.is_nan() {
                    st.unwritten += 1;
                }
                silu_err = silu_err.max((got - want).abs() / (wg[r].1 * wu[r].1).max(1e-30));
            }
            st.values += 2 * (ff * d) as u64;
        }
        st.tensors += 2;
        assert!(silu_err < 1e-4, "layer {l}: gate and up together are off by {silu_err:e} of their terms");
        // down: each expert's rows times its own results, by its share
        let (a, sw) = (rng.floats(picks.len() * ff), rng.floats(picks.len()));
        let (ab, swb, out) = (g.floats(&a), g.floats(&sw), g.bytes((d + 64) * 4));
        let mut want = vec![(0.0f64, 0.0f64); d];
        for (k, e) in picks.iter().enumerate() {
            let e = *e as usize;
            let y = cpu_rows(ts[2].kind, &m.data(ts[2])[e * per[2]..(e + 1) * per[2]], ff, &a[k * ff..(k + 1) * ff]);
            for (w, y) in want.iter_mut().zip(y) {
                w.0 += sw[k] as f64 * y.0;
                w.1 += (sw[k] as f64).abs() * y.1;
            }
        }
        let st = exps.entry(format!("{:<8} down", kind_name(ts[2].kind))).or_default();
        for (rps, ooff, add) in [(1u64, 0usize, false), (3, 5, true)] {
            nan(&out, d + 64);
            if add {
                Gpu::fill(&out, 0.0, d + 64);
            }
            g.run(|enc| g.down(enc, ts[2].kind, ff, d, picks.len(), (&buf, 0), &db, &ab, &swb, &out, ooff, add, rps));
            compare(st, &Gpu::read(&out, d + 64)[ooff..ooff + d], &want);
        }
        st.tensors += 1;
        st.values += (picks.len() * ff * d) as u64;
    }
    show(&format!("experts: 10 of each of the 48 layers, found by their offsets ({:.0} s)", t0.elapsed().as_secs_f64()), &exps);
    let bad = dense.values().chain(exps.values()).filter(|s| s.unwritten > 0 || s.rel > 2e-5).count();
    println!("\n{}", if bad == 0 { "every kernel agrees with the decoders: no row unwritten, no error above 2e-5 of a row's terms".to_string() } else { format!("{bad} LINES ABOVE ARE NOT RIGHT") });
}

/// A layer's ten picked experts copied side by side (as in the arena), with the offsets the kernels go by.
struct Picked {
    buf: Buffer,
    gu: Buffer,
    dn: Buffer,
    kinds: (u32, u32),
    bytes: usize,
}

fn u64s(g: &Gpu, v: &[u64]) -> Buffer {
    let b = g.bytes(v.len() * 8);
    // SAFETY: the buffer was made that long
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), b.contents() as *mut u64, v.len()) };
    b
}

fn picked(m: &Model, g: &Gpu, l: usize, rng: &mut Rng) -> Picked {
    let ts: Vec<&Tensor> = ["gate", "up", "down"].iter().map(|w| m.tensor(&format!("blk.{l}.ffn_{w}_exps.weight")).unwrap()).collect();
    let per: Vec<usize> = ts.iter().map(|t| t.bytes / 512).collect();
    let slot: usize = per.iter().sum();
    let mut picks: Vec<usize> = Vec::new();
    while picks.len() < 10 {
        let e = rng.below(512) as usize;
        if !picks.contains(&e) {
            picks.push(e);
        }
    }
    let buf = g.bytes(slot * 10);
    // SAFETY: the buffer was made that long
    let into = unsafe { std::slice::from_raw_parts_mut(buf.contents() as *mut u8, slot * 10) };
    let (mut gu, mut dn) = (Vec::new(), Vec::new());
    for (k, e) in picks.iter().enumerate() {
        let mut at = k * slot;
        for (i, t) in ts.iter().enumerate() {
            into[at..at + per[i]].copy_from_slice(&m.data(t)[e * per[i]..(e + 1) * per[i]]);
            if i < 2 { gu.push(at as u64) } else { dn.push(at as u64) }
            at += per[i];
        }
    }
    Picked { buf, gu: u64s(g, &gu), dn: u64s(g, &dn), kinds: (ts[0].kind, ts[2].kind), bytes: slot * 10 }
}

enum Op {
    Mv(usize),
    GateUp(usize),
    Down(usize),
}

fn speed(m: &Model, g: &Gpu) {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let t0 = std::time::Instant::now();
    let dense: Vec<(&Tensor, Wt)> = m.tensors.iter().filter(|t| is_product(t)).map(|t| (t, g.wrap(m, t))).collect();
    let picks: Vec<Picked> = (0..48).map(|l| picked(m, g, l, &mut rng)).collect();
    let (ff, d) = (640usize, 2560usize);
    let x = g.floats(&rng.floats(12288));
    let out = g.bytes((248_320 + 64) * 4);
    let act = g.floats(&rng.floats(10 * ff));
    let sw = g.floats(&rng.floats(10));
    println!("{}: {} dense tensors wrapped where the file lies ({:.2} GB), ten experts of each layer copied ({:.2} GB); {} groups of 32 threads to a threadgroup; {:.0} s",
        g.name(), dense.len(), dense.iter().map(|(_, w)| w.bytes).sum::<usize>() as f64 / 1e9, picks.iter().map(|p| p.bytes).sum::<usize>() as f64 / 1e9, g.sgs, t0.elapsed().as_secs_f64());
    let enc_op = |enc: &metal::ComputeCommandEncoderRef, op: &Op| match op {
        Op::Mv(i) => g.mv(enc, &dense[*i].1, 0, dense[*i].1.rows, &x, &out, 0, false, None, 1),
        Op::GateUp(l) => g.gateup(enc, picks[*l].kinds.0, d, ff, 10, (&picks[*l].buf, 0), (&picks[*l].buf, 0), &picks[*l].gu, &x, &out, false, 1),
        Op::Down(l) => g.down(enc, picks[*l].kinds.1, ff, d, 10, (&picks[*l].buf, 0), &picks[*l].dn, &act, &sw, &out, 0, false, 1),
    };
    let bytes_of = |op: &Op| match op {
        Op::Mv(i) => dense[*i].1.bytes,
        Op::GateUp(l) => 2 * 10 * ff * row_bytes(picks[*l].kinds.0, d),
        Op::Down(l) => 10 * d * row_bytes(picks[*l].kinds.1, ff),
    };
    let reps = std::env::var("FN_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(15usize);
    let time = |ops: &[Op]| -> (f64, f64, f64, usize) {
        let mut ts: Vec<f64> = (0..reps + 2).map(|_| g.run(|enc| ops.iter().for_each(|op| enc_op(enc, op)))).skip(2).collect();
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let bytes: usize = ops.iter().map(bytes_of).sum();
        (ts[0] * 1e3, ts[ts.len() / 2] * 1e3, bytes as f64 / 1e9, ops.len())
    };
    let line = |name: &str, r: (f64, f64, f64, usize)| println!("  {:<34} {:>5} orders {:>8.3} GB {:>9.2} ms best {:>9.2} ms middle {:>8.1} GB/s", name, r.3, r.2, r.0, r.1, r.2 / (r.0 / 1e3));

    // one token's products, by part
    let mut parts: BTreeMap<&'static str, Vec<Op>> = BTreeMap::new();
    for (i, (t, _)) in dense.iter().enumerate() {
        parts.entry(part_of(&t.name)).or_default().push(Op::Mv(i));
    }
    for l in 0..48 {
        parts.entry("routed experts (10 a layer)").or_default().extend([Op::GateUp(l), Op::Down(l)]);
    }
    println!("\nthe products of ONE token, by part (each part by itself in one command buffer, {reps} runs after 2):");
    let mut sum = (0.0, 0.0, 0.0);
    for (name, ops) in &parts {
        let r = time(ops);
        line(name, r);
        sum = (sum.0 + r.0, sum.1 + r.1, sum.2 + r.2);
    }
    println!("  {:<34} {:>12} {:>8.3} GB {:>9.2} ms best {:>9.2} ms middle   (the parts' sum)", "", "", sum.2, sum.0, sum.1);
    let all: Vec<Op> = (0..dense.len()).map(Op::Mv).chain((0..48).flat_map(|l| [Op::GateUp(l), Op::Down(l)])).collect();
    line("all of them in one command buffer", time(&all));

    // by kind of weight
    println!("\nby kind of weight (every tensor of the kind, in one command buffer):");
    let mut kinds: BTreeMap<String, Vec<Op>> = BTreeMap::new();
    for (i, (t, w)) in dense.iter().enumerate() {
        let shape = if row_units(t.kind, w.cols) < 32 { "rows of under 32 units" } else { "rows of 32 units and more" };
        kinds.entry(format!("{:<8} dense, {shape}", kind_name(t.kind))).or_default().push(Op::Mv(i));
    }
    for (l, p) in picks.iter().enumerate() {
        kinds.entry(format!("{:<8} experts' gate and up", kind_name(p.kinds.0))).or_default().push(Op::GateUp(l));
        kinds.entry(format!("{:<8} experts' down", kind_name(p.kinds.1))).or_default().push(Op::Down(l));
    }
    for (name, ops) in &kinds {
        line(name, time(ops));
    }
    // the short rows the other way, for the choice between the two kernels
    let short: Vec<usize> = dense.iter().enumerate().filter(|(_, (t, w))| row_units(t.kind, w.cols) < 32).map(|(i, _)| i).collect();
    for (name, threads) in [("short rows, a thread to a row", true), ("short rows, 32 threads to a row", false)] {
        let mut ts: Vec<f64> = (0..reps + 2).map(|_| g.run(|enc| short.iter().for_each(|i| g.mv(enc, &dense[*i].1, 0, dense[*i].1.rows, &x, &out, 0, false, Some(threads), 1)))).skip(2).collect();
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("  {:<34} {:>5} orders {:>9.2} ms best", name, short.len(), ts[0] * 1e3);
    }
}

fn arena(m: &Model, g: &Gpu, dump: Option<String>) {
    let gb = std::env::var("FN_ARENA_GB").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(8.0);
    let io = std::env::var("FN_IO").ok().and_then(|v| v.parse().ok()).unwrap_or(6usize);
    assert!(gb <= 16.0, "an arena of more than 16 GB is not made here");
    let mut rng = Rng(0xA076_1D64_78BD_642F);
    let mut a = Arena::new(Some(&g.dev), m, (gb * 1e9) as u64, io);
    println!("an arena of {:.2} GB: {} slots in {} sizes, {} readers", a.bytes as f64 / 1e9, a.slots(), a.classes.len(), io);
    for c in &a.classes {
        let l = a.layers.iter().find(|l| l.class == a.classes.iter().position(|x| x.pages == c.pages).unwrap()).unwrap();
        println!("  slots of {:.3} MB x {:>5}: {} layers with gate/up {} and down {} ({:.0} of a layer's 512 experts fit)", c.slot as f64 / 1e6, c.n, c.layers, kind_name(l.parts[0].kind), kind_name(l.parts[2].kind), c.n as f64 / c.layers as f64);
    }
    // cold: ten experts of every layer that are not there, three times over; then the first ten again
    // (only experts none of whose pages the system has in memory: a read past the cache is answered from the
    // cache all the same when the pages are there, and would not be the SSD's time)
    let cold = |l: usize, e: u32| a.layers[l].parts.iter().all(|p| {
        let at = (p.at + e as u64 * p.per) as usize;
        flashnext_gpu::arena::in_memory(&m.shards[p.shard].bytes()[at..at + p.per as usize]).0 == 0
    });
    let (mut tried, mut warm) = (0usize, 0usize);
    let mut used: Vec<Vec<u32>> = vec![Vec::new(); 48];
    let sets: Vec<Vec<Vec<u32>>> = (0..3).map(|_| (0..48).map(|l| {
        let mut p: Vec<u32> = Vec::new();
        let mut order: Vec<u32> = (0..512).collect();
        for i in (1..512usize).rev() {
            order.swap(i, rng.below(i as u64 + 1) as usize);
        }
        for e in order {
            if p.len() == 10 { break }
            if used[l].contains(&e) { continue }
            tried += 1;
            if cold(l, e) { p.push(e); used[l].push(e) } else { warm += 1 }
        }
        p
    }).collect()).collect();
    let short = sets.iter().flatten().filter(|p| p.len() < 10).count();
    let whole: (usize, usize) = m.tensors.iter().filter(|t| t.name.contains("_exps.")).map(|t| flashnext_gpu::arena::in_memory(m.data(t))).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    println!("\nthe system has {:.1} of the experts' {:.1} GB in memory now; of {tried} experts looked at for the cold reads {warm} had pages there and were passed over{}",
        whole.0 as f64 * PG as f64 / 1e9, whole.1 as f64 * PG as f64 / 1e9, if short > 0 { format!("; {short} layers' sets are short of ten") } else { String::new() });
    println!("ten experts of a layer brought in from the SSD (not in the arena, none of their pages in the system's memory):");
    let mut cold_ms: Vec<f64> = Vec::new();
    for (round, set) in sets.iter().chain(sets.iter().take(1)).enumerate() {
        let (b0, t) = (a.read_bytes, std::time::Instant::now());
        let mut per: Vec<(f64, f64, usize)> = Vec::new();
        let mut missed = 0;
        for (l, ids) in set.iter().enumerate() {
            let (rb, tl) = (a.read_bytes, std::time::Instant::now());
            missed += a.ensure(l, ids).1;
            per.push((tl.elapsed().as_secs_f64() * 1e3, (a.read_bytes - rb) as f64 / 1e6, l));
        }
        let (ms, mb) = (t.elapsed().as_secs_f64() * 1e3, (a.read_bytes - b0) as f64 / 1e6);
        per.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
        println!("  round {}{}: all 48 layers {:8.1} ms, {:7.1} MB, {:5.2} GB/s, {} experts read ({:.3} ms each); a layer: quickest {:.2} ms, middle {:.2} ms ({:.1} MB), slowest {:.2} ms (layer {})",
            round + 1, if round == 3 { " (round 1's again)" } else { "" }, ms, mb, if mb > 0.0 { mb / ms } else { 0.0 }, missed, ms / missed.max(1) as f64, per[0].0, per[24].0, per[24].1, per[47].0, per[47].2);
        if round < 3 {
            cold_ms.push(ms / missed.max(1) as f64);
        }
    }
    cold_ms.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let cold_each = cold_ms[1];
    // what lies in the arena is the file's bytes, and the kernels find them by the places given
    let (ff, d) = (640usize, 2560usize);
    let buf = a.buf.clone().unwrap();
    let mut worst = 0.0f64;
    for l in [0usize, 1, 17, 47] {
        let ids = sets[2][l].clone();
        let (places, _) = a.ensure(l, &ids);
        let lay = a.layers[l].clone();
        for (k, e) in ids.iter().enumerate() {
            for (i, at) in [places[k].gate, places[k].up, places[k].down].iter().enumerate() {
                let p = lay.parts[i];
                // SAFETY: the place and the part's length lie within the arena's buffer
                let got = unsafe { std::slice::from_raw_parts((buf.contents() as *const u8).add(*at as usize), p.per as usize) };
                let want = &m.shards[p.shard].bytes()[(p.at + *e as u64 * p.per) as usize..(p.at + (*e as u64 + 1) * p.per) as usize];
                assert!(got == want, "layer {l} expert {e} part {i}: the arena does not hold the file's bytes");
            }
        }
        let h = rng.floats(d);
        let (hb, act) = (g.floats(&h), g.bytes(2 * 10 * ff * 4));
        Gpu::fill(&act, f32::NAN, 2 * 10 * ff);
        let off = u64s(g, &places.iter().flat_map(|p| [p.gate, p.up]).collect::<Vec<_>>());
        g.run(|enc| g.gateup(enc, lay.parts[0].kind, d, ff, 10, (&buf, 0), (&buf, 0), &off, &hb, &act, true, 1));
        let raw = Gpu::read(&act, 2 * 10 * ff);
        for (k, e) in ids.iter().enumerate() {
            let p = lay.parts[0];
            let want = cpu_rows(p.kind, &m.shards[p.shard].bytes()[(p.at + *e as u64 * p.per) as usize..(p.at + (*e as u64 + 1) * p.per) as usize], d, &h);
            for r in 0..ff {
                let got = raw[2 * (k * ff + r)] as f64;
                assert!(!got.is_nan());
                worst = worst.max((got - want[r].0).abs() / want[r].1.max(1e-30));
            }
        }
    }
    println!("\nthe arena holds the file's bytes (layers 0, 1, 17, 47 compared), and gate products read from it are right to {worst:.1e} of a row's terms");

    // the picks llama.cpp made for a prompt, token after token
    let Some(dir) = dump else { return };
    let picks: Vec<Vec<i32>> = (0..48).map(|l| {
        let b = std::fs::read(format!("{dir}/ffn_moe_topk-{l}.bin")).unwrap_or_else(|e| panic!("{dir}/ffn_moe_topk-{l}.bin: {e}"));
        b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }).collect();
    let tokens = picks[0].len() / 10;
    let replay = |ar: &mut Arena| -> Vec<(usize, f64)> {
        (0..tokens).map(|t| {
            let (s0, mut missed) = (ar.read_s, 0);
            for (l, p) in picks.iter().enumerate() {
                let ids: Vec<u32> = p[t * 10..t * 10 + 10].iter().map(|e| *e as u32).collect();
                missed += ar.ensure(l, &ids).1;
            }
            (missed, (ar.read_s - s0) * 1e3)
        }).collect()
    };
    drop(a);
    let mut real = Arena::new(Some(&g.dev), m, (gb * 1e9) as u64, io);
    let per = replay(&mut real);
    let (miss, ms): (usize, f64) = (per.iter().map(|p| p.0).sum(), per.iter().map(|p| p.1).sum());
    let per_expert = ms / miss.max(1) as f64;
    println!("\nllama.cpp's picks for {tokens} tokens ({dir}), token after token, the arena empty at first:");
    let in_mem: (usize, usize) = picks.iter().enumerate().flat_map(|(l, p)| p.iter().map(move |e| (l, *e as u64))).map(|(l, e)| {
        let p = real.layers[l].parts[0];
        flashnext_gpu::arena::in_memory(&m.shards[p.shard].bytes()[(p.at + e * p.per) as usize..(p.at + (e + 1) * p.per) as usize])
    }).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    println!("  the {:.0} GB arena, read for real: {:.1} of 100 picks were there; {} experts read, {:.2} GB, {:.1} ms of reading a token on average ({:.3} ms an expert)",
        gb, real.hit_rate(), miss, real.read_bytes as f64 / 1e9, ms / tokens as f64, per_expert);
    println!("    ({:.0} in 100 of these experts' pages were in the system's memory already, llama.cpp having just read them: where that is most of them the time above is a copy's, not the SSD's; reckoned below with the cold reads' {:.3} ms an expert)",
        100.0 * in_mem.0 as f64 / in_mem.1.max(1) as f64, cold_each);
    let per_expert = cold_each;
    let show_tokens = |per: &[(usize, f64)]| per.iter().enumerate().filter(|(t, _)| [0, 1, 2, 4, 8, 16, 32, tokens - 1].contains(t)).map(|(t, p)| format!("token {}: {} read, {:.0} ms", t + 1, p.0, p.1)).collect::<Vec<_>>().join("; ");
    println!("    {}", show_tokens(&per));
    drop(real);
    for size in [8.0f64, 16.0, 24.0] {
        let mut paper = Arena::new(None, m, (size * 1e9) as u64, 0);
        let per = replay(&mut paper);
        let miss: usize = per.iter().map(|p| p.0).sum();
        let late: usize = per[tokens / 2..].iter().map(|p| p.0).sum();
        println!("  a {:>2.0} GB arena on paper ({} slots): {:.1} of 100 picks there; {} experts to read, {:.0} a token over the second half of the tokens (x {:.3} ms = {:.0} ms a token)",
            size, paper.slots(), paper.hit_rate(), miss, late as f64 / (tokens - tokens / 2) as f64, per_expert, late as f64 / (tokens - tokens / 2) as f64 * per_expert);
    }
    // how much of the model these tokens touched at all
    let mut seen = std::collections::HashSet::new();
    let mut bytes = 0u64;
    let (layers, classes) = flashnext_gpu::arena::plan(m, 8 << 30);
    for (l, p) in picks.iter().enumerate() {
        for e in p {
            if seen.insert((l, *e)) {
                bytes += classes[layers[l].class].slot - 3 * PG;
            }
        }
    }
    println!("  the {tokens} tokens picked {} different (layer, expert) pairs of {}: {:.2} GB of experts", seen.len(), 48 * 512, bytes as f64 / 1e9);
}

/// Fewer orders a token (`fngpu fused`): what can be one order is made one (several matrices times their vectors;
/// the shared expert with the picked ones), checked to the bit against the orders by themselves, and timed.
fn fused(m: &Model, g: &Gpu) {
    enum F {
        One(usize),
        Many(Vec<usize>),
        GateUp(usize),
        Down(usize),
    }
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let dense: Vec<(&Tensor, Wt)> = m.tensors.iter().filter(|t| is_product(t)).map(|t| (t, g.wrap(m, t))).collect();
    let at = |name: String| dense.iter().position(|(t, _)| t.name == name);
    let must = |name: String| at(name.clone()).unwrap_or_else(|| panic!("no {name}"));
    let picks: Vec<Picked> = (0..48).map(|l| picked(m, g, l, &mut rng)).collect();
    let (ff, d) = (640usize, 2560usize);
    let mut plan: Vec<F> = Vec::new();
    for b in 0..48 {
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        plan.push(F::Many(vec![must(n("hc_attn_down")), must(n("hc_attn_inject"))]));
        plan.push(F::One(must(n("hc_attn_up"))));
        if at(n("attn_qkv")).is_some() {
            plan.push(F::Many(vec![must(n("attn_qkv")), must(n("attn_gate")), must(n("ssm_alpha")), must(n("ssm_beta"))]));
            plan.push(F::One(must(n("ssm_out"))));
        } else {
            plan.push(F::Many(vec![must(n("attn_q")), must(n("attn_k")), must(n("attn_v")), must(n("indexer.q_proj")), must(n("indexer.k_proj"))]));
            plan.push(F::One(must(n("attn_output"))));
        }
        plan.push(F::Many(vec![must(n("hc_ffn_down")), must(n("hc_ffn_inject"))]));
        plan.push(F::One(must(n("hc_ffn_up"))));
        if let Some(k) = at(n("ple_key")) {
            plan.push(F::One(k));
            plan.push(F::One(must(n("ple_value"))));
        }
        plan.push(F::Many(vec![must(n("ffn_gate_inp")), must(n("ffn_gate_inp_shexp"))]));
        plan.push(F::GateUp(b));
        plan.push(F::Down(b));
    }
    for name in ["output_hc_down.weight", "output_hc_up.weight", "output.weight"] {
        plan.push(F::One(must(name.to_string())));
    }
    let shared = |b: usize| [must(format!("blk.{b}.ffn_gate_shexp.weight")), must(format!("blk.{b}.ffn_up_shexp.weight")), must(format!("blk.{b}.ffn_down_shexp.weight"))];
    let covered: usize = plan.iter().map(|f| match f { F::One(_) => 1, F::Many(v) => v.len(), F::GateUp(_) => 2, F::Down(_) => 1 }).sum();
    assert!(covered == dense.len(), "{covered} of the {} tensors are in the plan", dense.len());

    // where every product's result goes (the same place for the orders by themselves and for the fused ones)
    let mut off = vec![0usize; dense.len()];
    let mut total = 0usize;
    for (i, (_, w)) in dense.iter().enumerate() {
        off[i] = total;
        total += w.rows;
    }
    let dn: Vec<usize> = (0..48).map(|l| total + l * d).collect();
    total += 48 * d;
    let x = g.floats(&rng.floats(12288 + 64));
    let act = g.floats(&rng.floats(11 * ff));
    // (the shared expert's gate after the ten shares: 1 here, so that its sum is the plain product `mv` adds)
    let sw = g.floats(&rng.floats(10).into_iter().chain([1.0]).collect::<Vec<_>>());
    let (a, b) = (g.bytes(total * 4), g.bytes(total * 4));
    let raw_a: Vec<Buffer> = (0..48).map(|_| g.bytes(2 * 10 * ff * 4)).collect();
    let raw_b: Vec<Buffer> = (0..48).map(|_| g.bytes(2 * 11 * ff * 4)).collect();
    let act_a: Vec<Buffer> = (0..48).map(|_| g.bytes(10 * ff * 4)).collect();
    let act_b: Vec<Buffer> = (0..48).map(|_| g.bytes(11 * ff * 4)).collect();
    nan(&a, total);
    nan(&b, total);
    // a matrix of a fused order reads its vector from a place of its own (j x 32 floats in), to try that too
    let xo = |j: usize| j * 32;
    let single = |enc: &metal::ComputeCommandEncoderRef, out: &Buffer, check: bool| {
        for f in &plan {
            match f {
                F::One(i) => g.mv(enc, &dense[*i].1, 0, dense[*i].1.rows, &x, out, off[*i], false, None, 1),
                F::Many(v) => v.iter().enumerate().for_each(|(j, i)| g.mv_at(enc, &dense[*i].1, 0, dense[*i].1.rows, (&x, (xo(j) * 4) as u64), out, off[*i], false, None, 1)),
                F::GateUp(l) => {
                    let (p, s) = (&picks[*l], shared(*l));
                    g.gateup(enc, p.kinds.0, d, ff, 10, (&p.buf, 0), (&p.buf, 0), &p.gu, &x, if check { &raw_a[*l] } else { &act_a[*l] }, check, 1);
                    if check {
                        g.gateup(enc, p.kinds.0, d, ff, 10, (&p.buf, 0), (&p.buf, 0), &p.gu, &x, &act_a[*l], false, 1);
                    }
                    g.mv(enc, &dense[s[0]].1, 0, ff, &x, out, off[s[0]], false, None, 1);
                    g.mv(enc, &dense[s[1]].1, 0, ff, &x, out, off[s[1]], false, None, 1);
                }
                F::Down(l) => {
                    let (p, s) = (&picks[*l], shared(*l));
                    g.down(enc, p.kinds.1, ff, d, 10, (&p.buf, 0), &p.dn, &act, &sw, out, dn[*l], false, 1);
                    g.mv_at(enc, &dense[s[2]].1, 0, d, (&act, (10 * ff * 4) as u64), out, dn[*l], true, None, 1);
                }
            }
        }
    };
    let joined = |enc: &metal::ComputeCommandEncoderRef, out: &Buffer, check: bool| {
        for f in &plan {
            match f {
                F::One(i) => g.mv(enc, &dense[*i].1, 0, dense[*i].1.rows, &x, out, off[*i], false, None, 1),
                F::Many(v) => g.mvn(enc, &v.iter().enumerate().map(|(j, i)| (&dense[*i].1, off[*i], xo(j))).collect::<Vec<_>>(), &x, out, false, 1),
                F::GateUp(l) => {
                    let (p, s) = (&picks[*l], shared(*l));
                    if check {
                        g.gateup2(enc, p.kinds.0, d, ff, 10, (&p.buf, 0), (&p.buf, 0), &p.gu, &dense[s[0]].1, &dense[s[1]].1, &x, &raw_b[*l], true, 1);
                    }
                    g.gateup2(enc, p.kinds.0, d, ff, 10, (&p.buf, 0), (&p.buf, 0), &p.gu, &dense[s[0]].1, &dense[s[1]].1, &x, &act_b[*l], false, 1);
                }
                F::Down(l) => {
                    let (p, s) = (&picks[*l], shared(*l));
                    g.down2(enc, p.kinds.1, ff, d, 10, (&p.buf, 0), &p.dn, &dense[s[2]].1, &act, &sw, out, dn[*l], false, 1);
                }
            }
        }
    };
    g.run(|enc| single(enc, &a, true));
    g.run(|enc| joined(enc, &b, true));
    // to the bit: every product's result but the shared gate's and up's (which the fused order keeps to itself)...
    let (ra, rb) = (Gpu::read(&a, total), Gpu::read(&b, total));
    let own: Vec<bool> = {
        let mut v = vec![false; total];
        for l in 0..48 {
            let s = shared(l);
            for i in [s[0], s[1]] {
                v[off[i]..off[i] + ff].fill(true);
            }
            // (and the shared down's own place is written by neither: its result is added where the picked experts' is)
            v[off[s[2]]..off[s[2]] + d].fill(true);
        }
        v
    };
    let (mut differ, mut unwritten) = (0usize, 0usize);
    for i in 0..total {
        if own[i] { continue }
        unwritten += (ra[i].is_nan() || rb[i].is_nan()) as usize;
        differ += (ra[i].to_bits() != rb[i].to_bits()) as usize;
    }
    // ... and those two against the fused order's own gate and up, and the picked experts' both ways
    let mut silu_off = 0.0f64;
    for l in 0..48 {
        let s = shared(l);
        let (pa, pb) = (Gpu::read(&raw_a[l], 2 * 10 * ff), Gpu::read(&raw_b[l], 2 * 11 * ff));
        differ += pa.iter().zip(&pb).filter(|(u, v)| u.to_bits() != v.to_bits()).count();
        for r in 0..ff {
            differ += (pb[2 * (10 * ff + r)].to_bits() != ra[off[s[0]] + r].to_bits()) as usize;
            differ += (pb[2 * (10 * ff + r) + 1].to_bits() != ra[off[s[1]] + r].to_bits()) as usize;
        }
        let (aa, ab) = (Gpu::read(&act_a[l], 10 * ff), Gpu::read(&act_b[l], 11 * ff));
        differ += aa.iter().zip(&ab).filter(|(u, v)| u.to_bits() != v.to_bits()).count();
        for r in 0..ff {
            let (gt, up) = (pb[2 * (10 * ff + r)] as f64, pb[2 * (10 * ff + r) + 1] as f64);
            let want = gt / (1.0 + (-gt).exp()) * up;
            silu_off = silu_off.max((ab[10 * ff + r] as f64 - want).abs() / want.abs().max(1e-6));
        }
    }
    let orders = |fused: bool| plan.iter().map(|f| match f { F::One(_) => 1, F::Many(v) => if fused { 1 } else { v.len() }, F::GateUp(_) => if fused { 1 } else { 3 }, F::Down(_) => if fused { 1 } else { 2 } }).sum::<usize>();
    println!("{}: {} products' results compared, the orders by themselves ({}) against the fused ones ({}): {} numbers differ in a bit, {} unwritten; the shared expert's silu(gate) x up within {:.1e} of the processor's own",
        g.name(), total - 48 * d + 48 * (2 * 10 * ff + 10 * ff), orders(false), orders(true), differ, unwritten, silu_off);
    assert!(differ == 0 && unwritten == 0, "the fused orders do not give the unfused ones' results");
    let reps = std::env::var("FN_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(15usize);
    let time = |f: &dyn Fn(&metal::ComputeCommandEncoderRef)| {
        let mut ts: Vec<f64> = (0..reps + 2).map(|_| g.run(|enc| f(enc))).skip(2).collect();
        ts.sort_by(|p, q| p.partial_cmp(q).unwrap());
        (ts[0] * 1e3, ts[ts.len() / 2] * 1e3)
    };
    // the same fused orders with the graphics processor left alone a while before each run (FN_GAP_MS, e.g. "0,1,3,10"):
    // what a host's turn between command buffers costs the next one
    if let Ok(gaps) = std::env::var("FN_GAP_MS") {
        for gap in gaps.split(',').filter_map(|v| v.parse::<u64>().ok()) {
            let mut ts: Vec<f64> = (0..40).map(|_| {
                std::thread::sleep(std::time::Duration::from_millis(gap));
                g.run(|enc| joined(enc, &b, false))
            }).skip(5).collect();
            ts.sort_by(|p, q| p.partial_cmp(q).unwrap());
            println!("  after {gap} ms of rest: {:.2} ms best, {:.2} middle, {:.2} worst of 35", ts[0] * 1e3, ts[ts.len() / 2] * 1e3, ts[ts.len() - 1] * 1e3);
            // the same wait filled with one small order after another (a product of 4 rows): is it the rest that costs?
            let small = dense.iter().position(|(t, _)| t.name.ends_with("hc_attn_inject.weight")).unwrap();
            let mut ts: Vec<f64> = (0..40).map(|_| {
                let t = std::time::Instant::now();
                while t.elapsed().as_micros() < gap as u128 * 1000 {
                    g.run(|enc| g.mv(enc, &dense[small].1, 0, dense[small].1.rows, &x, &b, 0, false, None, 1));
                }
                g.run(|enc| joined(enc, &b, false))
            }).skip(5).collect();
            ts.sort_by(|p, q| p.partial_cmp(q).unwrap());
            println!("  after {gap} ms kept busy with small orders: {:.2} ms best, {:.2} middle, {:.2} worst of 35", ts[0] * 1e3, ts[ts.len() / 2] * 1e3, ts[ts.len() - 1] * 1e3);
        }
    }
    for round in 0..2 {
        let (s0, s1) = time(&|enc| single(enc, &a, false));
        let (j0, j1) = time(&|enc| joined(enc, &b, false));
        println!("  round {}: the products of one token in one command buffer: {} orders {:.2} ms best, {:.2} middle; fused, {} orders {:.2} ms best, {:.2} middle", round + 1, orders(false), s0, s1, orders(true), j0, j1);
    }
}

/// A run of picks_dump: the experts llama.cpp picked, layer by layer, for a prompt's tokens and then a reply's.
struct Trace {
    name: String,
    picks: Vec<Vec<i32>>,
    prompt: usize,
    tokens: usize,
}

impl Trace {
    fn read(dir: &str) -> Trace {
        let picks: Vec<Vec<i32>> = (0..48).map(|l| {
            let b = std::fs::read(format!("{dir}/ffn_moe_topk-{l}.bin")).unwrap_or_else(|e| panic!("{dir}/ffn_moe_topk-{l}.bin: {e}"));
            b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        }).collect();
        let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
        let tokens = picks[0].len() / 10;
        let prompt = meta.lines().find_map(|l| l.strip_prefix("prompt ")).and_then(|v| v.trim().parse().ok()).unwrap_or(tokens);
        assert!(picks.iter().all(|p| p.len() == tokens * 10));
        Trace { name: dir.trim_end_matches('/').rsplit('/').next().unwrap().to_string(), picks, prompt, tokens }
    }
    fn ids(&self, l: usize, t: usize) -> Vec<u32> {
        self.picks[l][t * 10..t * 10 + 10].iter().map(|e| *e as u32).collect()
    }
    /// every (layer, expert) picked, with how often, the most picked first
    fn counts(&self, from: usize, to: usize) -> Vec<((u16, u16), usize)> {
        let mut c: std::collections::HashMap<(u16, u16), usize> = std::collections::HashMap::new();
        for (l, p) in self.picks.iter().enumerate() {
            for e in &p[from * 10..to * 10] {
                *c.entry((l as u16, *e as u16)).or_default() += 1;
            }
        }
        let mut v: Vec<_> = c.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }
    /// the trace through an arena: the experts that had to be read, token by token
    fn through(&self, ar: &mut Arena) -> Vec<usize> {
        (0..self.tokens).map(|t| (0..48).map(|l| ar.ensure(l, &self.ids(l, t)).1).sum()).collect()
    }
}

/// The steady state of the arena on long generations (`fngpu replay <picks_dump folder>...`): everything on paper.
fn replay(m: &Model, dirs: &[String]) {
    const EACH_MS: f64 = 0.18; // an expert read cold by six readers, as `fngpu arena` measured on this laptop
    const SIZES: [f64; 4] = [8.0, 16.0, 24.0, 28.0];
    let runs: Vec<Trace> = dirs.iter().map(|d| Trace::read(d)).collect();
    let (layers, classes) = flashnext_gpu::arena::plan(m, 8 << 30);
    let bytes_of = |l: u16| classes[layers[l as usize].class].slot - 3 * PG;
    let all: f64 = (0..48u16).map(|l| bytes_of(l) as f64 * 512.0).sum::<f64>() / 1e9;
    let mean = |v: &[usize]| v.iter().sum::<usize>() as f64 / v.len().max(1) as f64;
    let last = |r: &Trace| r.tokens - 200.min(r.tokens - r.prompt)..r.tokens;
    println!("an expert read costs {EACH_MS} ms (cold, six readers); every expert of the model is {all:.1} GB; a token asks for 480");
    for r in &runs {
        println!("  {}: {} tokens of prompt, {} of reply", r.name, r.prompt, r.tokens - r.prompt);
    }

    println!("\n1. how the picks are spread");
    for r in &runs {
        let c = r.counts(0, r.tokens);
        let total: usize = c.iter().map(|x| x.1).sum();
        let cover = |share: f64| {
            let (mut acc, mut n, mut gb) = (0usize, 0usize, 0.0);
            for (k, v) in &c {
                if acc as f64 >= share * total as f64 { break }
                acc += v;
                n += 1;
                gb += bytes_of(k.0) as f64 / 1e9;
            }
            format!("{n} pairs ({gb:.1} GB)")
        };
        let mut per_layer: Vec<usize> = (0..48u16).map(|l| c.iter().filter(|(k, _)| k.0 == l).count()).collect();
        per_layer.sort();
        let gb: f64 = c.iter().map(|(k, _)| bytes_of(k.0) as f64 / 1e9).sum();
        println!("  {:<6} {} different (layer, expert) pairs of 24576 ({:.1} GB) in {} picks; half of the picks: {}; 80 in 100: {}; 90: {}; 99: {}; a layer's different experts: fewest {}, middle {}, most {} of 512",
            r.name, c.len(), gb, total, cover(0.5), cover(0.8), cover(0.9), cover(0.99), per_layer[0], per_layer[24], per_layer[47]);
    }

    println!("\n2. does the reply use the prompt's experts? (no arena: of the reply's picks, those picked before)");
    for r in &runs {
        let in_prompt: std::collections::HashSet<(u16, u16)> = r.counts(0, r.prompt).into_iter().map(|x| x.0).collect();
        let mut seen = in_prompt.clone();
        let (mut by_prompt, mut by_any, mut total) = (0usize, 0usize, 0usize);
        for t in r.prompt..r.tokens {
            for l in 0..48 {
                for e in r.ids(l, t) {
                    let k = (l as u16, e as u16);
                    total += 1;
                    by_prompt += in_prompt.contains(&k) as usize;
                    by_any += !seen.insert(k) as usize;
                }
            }
        }
        println!("  {:<6} the prompt picked {} pairs; of the reply's picks {:.1} in 100 were pairs of the prompt, {:.1} in 100 pairs picked at any time before (prompt or reply)",
            r.name, in_prompt.len(), 100.0 * by_prompt as f64 / total as f64, 100.0 * by_any as f64 / total as f64);
    }

    println!("\n3. the arena empty at first: the prompt, then the reply");
    println!("  {:<6} {:>5} {:>7} | {:>16} {:>16} | {:>22} {:>10} {:>9}", "", "arena", "slots", "there, prompt", "there, reply", "last 200 of the reply:", "read/token", "SSD ms");
    for r in &runs {
        for gb in SIZES {
            let mut ar = Arena::new(None, m, (gb * 1e9) as u64, 0);
            let miss = r.through(&mut ar);
            let there = |v: &[usize]| 100.0 * (1.0 - v.iter().sum::<usize>() as f64 / (v.len() * 480) as f64);
            let tail = &miss[last(r)];
            println!("  {:<6} {:>3.0} GB {:>7} | {:>13.1} in 100 {:>9.1} in 100 | {:>15.1} in 100 {:>10.1} {:>9.1}",
                r.name, gb, ar.slots(), there(&miss[..r.prompt]), there(&miss[r.prompt..]), there(tail), mean(tail), mean(tail) * EACH_MS);
        }
    }

    println!("\n4. the arena filled at first with the most-used pairs of the OTHER runs (a stand-in for a profile)");
    println!("  {:<6} {:>5} | {:>16} {:>16} | {:>22} {:>10} {:>9} | {:>20}", "", "arena", "there, prompt", "there, reply", "last 200 of the reply:", "read/token", "SSD ms", "read in the whole run");
    for (i, r) in runs.iter().enumerate() {
        let mut other: std::collections::HashMap<(u16, u16), usize> = std::collections::HashMap::new();
        for (j, o) in runs.iter().enumerate() {
            if j != i {
                for (k, v) in o.counts(0, o.tokens) {
                    *other.entry(k).or_default() += v;
                }
            }
        }
        let mut order: Vec<_> = other.into_iter().collect();
        order.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let order: Vec<(u16, u16)> = order.into_iter().map(|x| x.0).collect();
        for gb in SIZES {
            let mut ar = Arena::new(None, m, (gb * 1e9) as u64, 0);
            ar.prefill(&order);
            let miss = r.through(&mut ar);
            let there = |v: &[usize]| 100.0 * (1.0 - v.iter().sum::<usize>() as f64 / (v.len() * 480) as f64);
            let tail = &miss[last(r)];
            println!("  {:<6} {:>3.0} GB | {:>13.1} in 100 {:>9.1} in 100 | {:>15.1} in 100 {:>10.1} {:>9.1} | {:>8} experts, {:.1} GB",
                r.name, gb, there(&miss[..r.prompt]), there(&miss[r.prompt..]), there(tail), mean(tail), mean(tail) * EACH_MS, miss.iter().sum::<usize>(), miss.iter().sum::<usize>() as f64 * all / 24576.0);
        }
    }

    // which experts a full arena gives up: the one unused longest (as built), or the one this conversation has
    // picked least often, of those the one unused longest. And what the reads are: experts never picked before
    // in the conversation (nothing kept could have had them), or ones given up and wanted again.
    println!("\n6. a 24 GB arena, the last 200 tokens of the reply: experts read a token, and the blocks a token that had to read (each is a hand-over)");
    for r in &runs {
        let (layers, classes) = flashnext_gpu::arena::plan(m, 24_000_000_000);
        for policy in ["unused longest", "picked least, then unused longest"] {
            // per size of slot: the pairs held, each with (times picked, when last picked)
            let mut held: Vec<std::collections::HashMap<(u16, u16), (u32, u64)>> = vec![std::collections::HashMap::new(); classes.len()];
            let mut ever: std::collections::HashSet<(u16, u16)> = std::collections::HashSet::new();
            let mut count: std::collections::HashMap<(u16, u16), u32> = std::collections::HashMap::new();
            let (mut clock, mut reads, mut fresh, mut blocks, mut toks) = (0u64, 0usize, 0usize, 0usize, 0usize);
            let from = r.tokens - 200.min(r.tokens - r.prompt);
            for t in 0..r.tokens {
                for l in 0..48 {
                    let ci = layers[l].class;
                    let ids = r.ids(l, t);
                    clock += 1;
                    let mut missed = 0;
                    for e in &ids {
                        let k = (l as u16, *e as u16);
                        let c = { let c = count.entry(k).or_default(); *c += 1; *c };
                        if let Some(h) = held[ci].get_mut(&k) {
                            *h = (c, clock);
                            continue;
                        }
                        missed += 1;
                        if t >= from {
                            reads += 1;
                            fresh += !ever.contains(&k) as usize;
                        }
                        if held[ci].len() >= classes[ci].n {
                            let victim = held[ci].iter().filter(|(_, v)| v.1 != clock).min_by_key(|(_, v)| if policy == "unused longest" { (0, v.1) } else { (v.0, v.1) }).map(|(k, _)| *k).unwrap();
                            held[ci].remove(&victim);
                        }
                        held[ci].insert(k, (c, clock));
                    }
                    for e in &ids {
                        ever.insert((l as u16, *e as u16));
                    }
                    if t >= from && missed > 0 {
                        blocks += 1;
                    }
                }
                toks += (t >= from) as usize;
            }
            println!("  {:<6} giving up the one {:<34} {:>5.1} read a token ({:.1} of them never picked before in the conversation), in {:.1} blocks a token", r.name, policy, reads as f64 / toks as f64, fresh as f64 / toks as f64, blocks as f64 / toks as f64);
        }
    }

    println!("\n5. two conversations in turn: A whole, B whole, then A whole again (what coming back to A costs)");
    println!("  {:<14} {:>5} | {:>24} | {:>30} | {:>30}", "", "arena", "A the first time, read", "A again: read in all (SSD s)", "A again, last 200: read/token");
    for (i, j) in [(0usize, 1usize), (1, 2), (2, 0)] {
        if runs.len() <= i.max(j) { continue }
        for gb in SIZES {
            let mut ar = Arena::new(None, m, (gb * 1e9) as u64, 0);
            let first = runs[i].through(&mut ar);
            runs[j].through(&mut ar);
            let again = runs[i].through(&mut ar);
            println!("  {:<14} {:>3.0} GB | {:>24} | {:>20} ({:>5.1} s) | {:>30.1}", format!("{} / {}", runs[i].name, runs[j].name), gb, first.iter().sum::<usize>(),
                again.iter().sum::<usize>(), again.iter().sum::<usize>() as f64 * EACH_MS / 1e3, mean(&again[last(&runs[i])]));
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let m = model();
    // the whole model (flashnext_gpu::run): these make a graphics processor's program of their own
    match args.get(1).map(String::as_str) {
        Some("check") => return flashnext_gpu::run::check(&m, &args[2], args.get(3).and_then(|v| v.parse().ok()).unwrap_or(usize::MAX)),
        Some("chain") => return flashnext_gpu::run::chain(&m, &args[2]),
        Some("write") => return flashnext_gpu::run::write(&m, &args[2], args.get(3).and_then(|v| v.parse().ok()).unwrap_or(300)),
        Some("readcheck") => return flashnext_gpu::run::readcheck(&m, &args[2], args.get(3).and_then(|v| v.parse().ok()).unwrap_or(64), args.get(4).and_then(|v| v.parse().ok()).unwrap_or(0)),
        _ => {}
    }
    let g = Gpu::new();
    match args.get(1).map(String::as_str) {
        Some("parity") => parity(&m, &g),
        Some("speed") => speed(&m, &g),
        Some("arena") => arena(&m, &g, args.get(2).cloned()),
        Some("replay") => replay(&m, &args[2..]),
        Some("fused") => fused(&m, &g),
        _ => eprintln!("fngpu parity | speed | arena [folder of ffn_moe_topk-<layer>.bin] | replay <picks_dump folder>... | fused | check <run kept> [tokens] | chain <run kept> | write <picks_dump folder> [tokens]"),
    }
}
