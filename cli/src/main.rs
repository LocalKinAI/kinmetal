//! The model part of kinfer-bare tried on an ordinary system, to check it against llama.cpp.
//!   kcore <model.gguf> tok <text>             the text's tokens
//!   kcore <model.gguf> gen <prompt> [n]       n tokens after the prompt, the likeliest each time
//!   kcore <model.gguf> chat <message> [n]     the same with the prompt put as a conversation
use kinfer_core::{gguf::Gguf, model, tok};
use std::io::Write;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: kcore <model.gguf> tok|gen|chat <text> [n]");
        std::process::exit(2);
    }
    let t0 = Instant::now();
    if std::env::var("KCORE_EXACT").is_ok() {
        model::EXACT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let file = std::fs::read(&a[1]).expect("read the model");
    let g = Gguf::parse(&file).expect("gguf");
    let tk = tok::Tokenizer::load(&g).expect("tokenizer");
    if a[2] == "tok" {
        let ids = tk.encode(&a[3]);
        println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        return;
    }
    let m = model::Model::load(&g).expect("model");
    if std::arch::is_aarch64_feature_detected!("dotprod") && std::env::var("KCORE_NO_DOTPROD").is_err() {
        model::DOTPROD.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if a[2] == "bench" {
        let mut s = m.session(8);
        for (what, name) in ["token matrix x vector", "1000 roundings", "100,000 exp", "100,000 sin"].iter().enumerate() {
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
    eprintln!("[loaded in {:.3} s; prompt {} tokens]", t0.elapsed().as_secs_f64(), ids.len());
    let t1 = Instant::now();
    for (i, id) in ids.iter().enumerate() {
        m.eval(&mut s, *id, i + 1 == ids.len()).expect("eval");
    }
    let prompt_s = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let (mut out, mut bytes, mut made) = (Vec::new(), Vec::new(), 0);
    let ids_only = std::env::var("KCORE_IDS").is_ok();
    for _ in 0..n {
        let next = model::greedy(&s.logits);
        if std::env::var("KCORE_TOP").is_ok() {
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
    if ids_only {
        println!("{}", out.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    } else {
        println!();
    }
    let gen_s = t2.elapsed().as_secs_f64();
    eprintln!("[prompt {:.1} tok/s; {} tokens made, {:.1} tok/s]", ids.len() as f64 / prompt_s, made, made as f64 / gen_s);
}
