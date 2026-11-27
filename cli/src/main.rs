//! The model part of kinfer-bare tried on an ordinary system, to check it against llama.cpp.
//!   kcore <model.gguf> tok <text>             the text's tokens
//!   kcore <model.gguf> gen <prompt> [n]       n tokens after the prompt, the likeliest each time
//!   kcore <model.gguf> chat <message> [n]     the same with the prompt put as a conversation
//!   kcore <model.gguf> bench x                pieces of the work timed
//!   kcore <model.gguf> exp x                  the fast e-to-the-x against the exact one
//! KCORE_THREADS=n gives the work out to n threads. Built with `--features prof`, gen and chat also say where a token's time went.
use kinfer_core::{gguf::Gguf, model, tok};
use std::io::Write;
use std::time::Instant;

mod pool;
static POOL: pool::Pool = pool::Pool;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: kcore <model.gguf> tok|gen|chat|bench|exp <text> [n]");
        std::process::exit(2);
    }
    let t0 = Instant::now();
    if std::env::var("KCORE_EXACT").is_ok() {
        model::EXACT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // before the model is loaded: its rows are laid out for the instruction
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") && std::env::var("KCORE_NO_DOTPROD").is_err() {
        model::DOTPROD.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if a[2] == "exp" {
        let (mut worst, mut x) = (0.0f64, -90.0f32);
        while x < 20.0 {
            let (got, want) = (model::exp_fast(x) as f64, (x.max(-87.0) as f64).exp());
            worst = worst.max(((got - want) / want).abs());
            x += 0.00137;
        }
        println!("e to the x four at a time against the exact one, -90 to 20: worst relative difference {:.2e}", worst);
        return;
    }
    let file = std::fs::read(&a[1]).expect("read the model");
    let g = Gguf::parse(&file).expect("gguf");
    let tk = tok::Tokenizer::load(&g).expect("tokenizer");
    if a[2] == "tok" {
        let ids = tk.encode(&a[3]);
        println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        return;
    }
    let t_load = Instant::now();
    let mut m = model::Model::load(&g).expect("model");
    // KCORE_THREADS=n: the work given out to n threads, as the kernel gives it out to its processors
    if let Some(n) = std::env::var("KCORE_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 1) {
        pool::start(n - 1);
        m.par = &POOL;
    }
    let load_s = t_load.elapsed().as_secs_f64();
    if a[2] == "bench" {
        let mut s = m.session(8);
        let names = ["token matrix x vector", "1000 roundings", "100,000 exp", "100,000 sin", "small matrix x 2000", "all layers once", "all layers again", "token matrix again"];
        for (i, name) in names.iter().enumerate() {
            let what = match i {
                6 => 5,
                7 => 0,
                w => w,
            };
            let t = Instant::now();
            let r = m.bench(&mut s, what);
            println!("bench: {:24} {:8.3} ms  ({})", name, t.elapsed().as_secs_f64() * 1e3, r);
        }
        return;
    }
    let n: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(64);
    let prompt = if a[2] == "chat" { tok::chatml(None, &[("user", &a[3])]) } else { a[3].clone() };
    let ids = tk.encode(&prompt);
    let mut s = m.session(ids.len() + n + 1);
    eprintln!("[loaded in {:.3} s, of which the matrices {:.3}; prompt {} tokens]", t0.elapsed().as_secs_f64(), load_s, ids.len());
    let t1 = Instant::now();
    for (i, id) in ids.iter().enumerate() {
        m.eval(&mut s, *id, i + 1 == ids.len()).expect("eval");
    }
    let prompt_s = t1.elapsed().as_secs_f64();
    #[cfg(feature = "prof")]
    let c0 = {
        for t in model::T.iter() {
            t.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        model::clock()
    };
    let t2 = Instant::now();
    let (mut out, mut bytes, mut made) = (Vec::new(), Vec::new(), 0);
    let ids_only = std::env::var("KCORE_IDS").is_ok();
    let show_top = std::env::var("KCORE_TOP").is_ok();
    for _ in 0..n {
        let next = model::greedy(&s.logits);
        if show_top {
            // the five likeliest, with their shares
            let max = s.logits.iter().cloned().fold(f32::MIN, f32::max);
            let sum: f64 = s.logits.iter().map(|v| ((*v - max) as f64).exp()).sum();
            let mut idx: Vec<usize> = (0..s.logits.len()).collect();
            idx.sort_by(|x, y| s.logits[*y].partial_cmp(&s.logits[*x]).unwrap());
            let top: Vec<String> = idx[..5].iter().map(|&i| format!("{:?} {:.4}", tk.tokens[i], ((s.logits[i] - max) as f64).exp() / sum)).collect();
            eprintln!("  top: {}", top.join(" | "));
        }
        if Some(next) == tk.eos || tk.is_mark(next) {
            break;
        }
        out.push(next);
        made += 1;
        if !ids_only {
            tk.bytes(next, &mut bytes);
            // whole characters only: one may be split between two tokens
            let whole = match std::str::from_utf8(&bytes) {
                Ok(_) => bytes.len(),
                Err(e) => e.valid_up_to(),
            };
            std::io::stdout().write_all(&bytes[..whole]).unwrap();
            std::io::stdout().flush().unwrap();
            bytes.drain(..whole);
        }
        m.eval(&mut s, next, true).expect("eval");
    }
    let gen_s = t2.elapsed().as_secs_f64();
    if ids_only {
        println!("{}", out.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    } else {
        println!();
    }
    #[cfg(feature = "prof")]
    {
        // the clock's counts a second, from this run itself
        let per_ms = (model::clock() - c0) as f64 / (t2.elapsed().as_secs_f64() * 1e3);
        let mut sum = 0.0;
        for (name, t) in model::T_NAMES.iter().zip(model::T.iter()) {
            let ms = t.load(std::sync::atomic::Ordering::Relaxed) as f64 / per_ms / made.max(1) as f64;
            sum += ms;
            eprintln!("   {:14} {:6.3} ms a token", name, ms);
        }
        eprintln!("   {:14} {:6.3} ms a token (of {:.3})", "outside", gen_s * 1e3 / made.max(1) as f64 - sum, gen_s * 1e3 / made.max(1) as f64);
    }
    eprintln!("[prompt {:.1} tok/s; {} tokens made, {:.1} tok/s]", ids.len() as f64 / prompt_s, made, made as f64 / gen_s);
}
