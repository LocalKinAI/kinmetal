//! kinfer-bare: a machine that is a model. Power on, and it answers — on its serial line and on its
//! network port; nothing else is there.
#![no_std]
#![no_main]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::arch::global_asm;
use kinfer_core::{gguf::Gguf, model, tok};

mod arch;
mod gic;
mod heap;
mod http;
mod mmio;
mod net;
mod smp;
mod uart;
mod virtio;

global_asm!(include_str!("boot.S"));

/// Where a model's file is put into memory by whatever starts the machine (2 GiB; a gigabyte into memory).
const MODEL_AT: usize = 0x8000_0000;
/// The most a model's file may be.
const MODEL_ROOM: usize = 2 << 30;
/// Tokens of conversation kept.
const CONTEXT: usize = 2048;
/// What a model is told when a conversation does not begin by telling it something: the line its own
/// template would put there (found by looking for it in the template the file carries).
const SYSTEMS: [&str; 2] =
    ["You are a helpful AI assistant named SmolLM, trained by Hugging Face", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."];

pub use kinfer_core::api::Cost;

/// The model with the one conversation it keeps in mind: the tokens taken in so far. Asked to continue
/// another text, it keeps what the two begin with alike and reads only the rest.
pub struct Machine<'a> {
    pub name: &'a str,
    /// the name clients call it by (smollm2:135m)
    pub tag: String,
    /// what it is told when a conversation does not begin by telling it something
    pub system: &'static str,
    /// the dice's state
    pub rng: u64,
    pub m: model::Model<'a>,
    pub tk: tok::Tokenizer<'a>,
    pub s: model::Session,
    seen: Vec<u32>,
}

impl Machine<'_> {
    /// Continue `prompt` by at most `most` tokens; every whole piece of text goes to `out` as it is
    /// written (false from it stops the reply).
    /// `temperature` 0: the likeliest token every time; above it, drawn (see `model::sample`).
    pub fn reply(&mut self, prompt: &str, most: usize, temperature: f32, top_p: f32, mut out: impl FnMut(&[u8]) -> bool) -> Result<Cost, &'static str> {
        let ids = self.tk.encode(prompt);
        if ids.is_empty() {
            return Err("nothing to continue");
        }
        if ids.len() + 8 > self.s.n_ctx {
            return Err("the conversation is longer than this machine keeps");
        }
        smp::busy();
        let t0 = arch::seconds();
        let mut same = 0;
        while same < ids.len() - 1 && same < self.seen.len() && self.seen[same] == ids[same] {
            same += 1;
        }
        self.seen.truncate(same);
        self.s.n_past = same;
        for (i, id) in ids.iter().enumerate().skip(same) {
            self.m.eval(&mut self.s, *id, i + 1 == ids.len())?;
            self.seen.push(*id);
        }
        let t1 = arch::seconds();
        #[cfg(feature = "prof")]
        for t in model::T.iter() {
            t.store(0, core::sync::atomic::Ordering::Relaxed);
        }
        let (mut written, mut ended, mut bytes) = (0, false, Vec::new());
        while written < most && self.s.n_past + 1 < self.s.n_ctx {
            let next = model::sample(&self.s.logits, temperature, top_p, &mut self.rng);
            if Some(next) == self.tk.eos || self.tk.is_mark(next) {
                ended = true;
                break;
            }
            written += 1;
            self.tk.bytes(next, &mut bytes);
            // whole characters only: one may be split between two tokens
            let whole = match core::str::from_utf8(&bytes) {
                Ok(_) => bytes.len(),
                Err(e) => e.valid_up_to(),
            };
            let go = whole == 0 || out(&bytes[..whole]);
            bytes.drain(..whole);
            self.m.eval(&mut self.s, next, true)?;
            self.seen.push(next);
            if !go {
                break;
            }
        }
        smp::idle();
        #[cfg(feature = "prof")]
        {
            let per = arch::ticks_per_second() as f64 / 1e3 * written.max(1) as f64;
            for (name, t) in model::T_NAMES.iter().zip(model::T.iter()) {
                println!("   {:14} {:6.3} ms a token", name, t.load(core::sync::atomic::Ordering::Relaxed) as f64 / per);
            }
            println!("   {:14} {:6.3} ms a token, all", "", (arch::seconds() - t1) * 1e3 / written.max(1) as f64);
            let ms = |c: u64| c as f64 / per;
            let ld = |a: &core::sync::atomic::AtomicU64| a.swap(0, core::sync::atomic::Ordering::Relaxed);
            println!("   given out {} times a token; the giver worked {:.3} ms a token and then waited {:.3} for the others", ld(&smp::RUNS[0]) / written.max(1) as u64, ms(ld(&smp::RUNS[1])), ms(ld(&smp::RUNS[2])));
            for i in 0..smp::count() {
                println!("   processor {}: {} pieces a token, {:.3} ms a token", i, ld(&smp::TOOK[i].0[0]) / written.max(1) as u64, ms(ld(&smp::TOOK[i].0[1])));
            }
        }
        Ok(Cost { asked: ids.len(), read: ids.len() - same, read_s: t1 - t0, written, written_s: arch::seconds() - t1, ended })
    }
}

/// One turn on the serial line.
fn console(mc: &mut Machine, talk: &mut Vec<(String, String)>, text: &str) {
    talk.push((String::from("user"), String::from(text)));
    let turns: Vec<(&str, &str)> = talk.iter().map(|(r, t)| (r.as_str(), t.as_str())).collect();
    let prompt = tok::chatml(Some(mc.system), &turns);
    let mut said = Vec::new();
    let r = mc.reply(&prompt, CONTEXT, 0.0, 1.0, |piece| {
        for b in piece {
            if *b == b'\n' {
                uart::put(b'\r');
            }
            uart::put(*b);
        }
        said.extend_from_slice(piece);
        true
    });
    println!();
    match r {
        Ok(c) => {
            talk.push((String::from("assistant"), String::from_utf8_lossy(&said).into_owned()));
            println!(
                "[{} tokens read at {:.0} a second, first word after {:.2} s; {} written at {:.0} a second; {} of {} kept]",
                c.read,
                c.read as f64 / c.read_s.max(1e-9),
                c.read_s,
                c.written,
                c.written as f64 / c.written_s.max(1e-9),
                mc.s.n_past,
                mc.s.n_ctx
            );
        }
        Err(e) => {
            println!("({}: starting a new conversation)", e);
            talk.clear();
        }
    }
}

#[no_mangle]
pub extern "C" fn kmain() -> ! {
    heap::init(MODEL_AT);
    println!("kinfer-bare {}: up {:.3} s after power-on", env!("CARGO_PKG_VERSION"), arch::seconds());

    // SAFETY: memory from MODEL_AT on is the machine's own and nothing else of ours lies there
    let file = unsafe { core::slice::from_raw_parts(MODEL_AT as *const u8, MODEL_ROOM) };
    let t0 = arch::seconds();
    let g = match Gguf::parse(file) {
        Ok(g) => g,
        Err(e) => {
            println!("no model in memory at {:#x} ({}): nothing to do. off.", MODEL_AT, e);
            arch::poweroff()
        }
    };
    let tk = tok::Tokenizer::load(&g).unwrap_or_else(|e| panic!("{}", e));
    // before the model is loaded: its rows are laid out for the instruction
    if arch::has_dotprod() {
        model::DOTPROD.store(true, core::sync::atomic::Ordering::Relaxed);
    }
    let mut m = model::Model::load(&g).unwrap_or_else(|e| panic!("{}", e));
    m.par = &smp::Cores;
    gic::init();
    uart::wake_on_keys();
    smp::start();
    let s = m.session(CONTEXT);
    // the name clients call it by: the family and the size where the file says both, else the file's own name
    let tag = match (g.str("general.basename"), g.str("general.size_label")) {
        (Some(base), Some(size)) => alloc::format!("{base}:{size}"),
        _ => g.str("general.name").unwrap_or("model").replace(' ', "-"),
    }
    .to_lowercase();
    let template = g.str("tokenizer.chat_template").unwrap_or("");
    if !template.contains("<|im_start|>") {
        println!("this model's way of writing a conversation is not the one this build writes (ChatML): its answers may be poor");
    }
    let system = SYSTEMS.iter().copied().find(|s| template.contains(s)).unwrap_or("You are a helpful assistant.");
    let mut mc = Machine { name: g.str("general.name").unwrap_or("model"), tag, system, rng: arch::ticks() | 1, m, tk, s, seen: Vec::new() };
    println!(
        "model: {} ({} layers, {} wide, {} MiB), read in {:.3} s; {} processors; heap {} MiB",
        mc.name,
        mc.m.cfg.n_layer,
        mc.m.cfg.n_embd,
        g.len >> 20,
        arch::seconds() - t0,
        smp::count(),
        heap::used() >> 20
    );
    let mut net = net::Stack::new();
    match &net {
        Some(n) => {
            let a = n.mac();
            println!("network: card {:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}, 10.0.2.15, listening on port {}", a[0], a[1], a[2], a[3], a[4], a[5], net::PORT)
        }
        None => println!("network: no card"),
    }
    let mut web = http::Server::new(g.len as u64);
    println!("ready {:.3} s after power-on. type a message (/off switches the machine off)", arch::seconds());

    let (mut line, mut talk): (Vec<u8>, Vec<(String, String)>) = (Vec::new(), Vec::new());
    print!("> ");
    loop {
        let mut busy = false;
        if let Some(n) = net.as_mut() {
            busy |= n.poll();
            busy |= web.step(n, &mut mc);
        }
        while let Some(c) = uart::get() {
            busy = true;
            match c {
                b'\r' | b'\n' => {
                    println!();
                    let text = String::from_utf8_lossy(&line).trim().into();
                    line.clear();
                    let text: String = text;
                    match text.as_str() {
                        "" => {}
                        "/off" => {
                            println!("off.");
                            arch::poweroff();
                        }
                        "/new" => talk.clear(),
                        t => console(&mut mc, &mut talk, t),
                    }
                    print!("> ");
                }
                8 | 127 => {
                    if line.pop().is_some() {
                        print!("\x08 \x08");
                    }
                }
                _ => {
                    line.push(c);
                    uart::put(c);
                }
            }
        }
        if !busy {
            // nothing to do: stop until a key, a frame, or the time the network asked to be looked at again
            let wait = net.as_mut().and_then(|n| n.delay()).unwrap_or(1_000_000).min(1_000_000);
            if wait > 0 {
                arch::wake_after(wait);
                gic::wait();
                arch::wake_cancel();
            }
        }
    }
}

/// Something went wrong in the processor itself: what, where, and at which address.
#[no_mangle]
pub extern "C" fn kfault(esr: u64, elr: u64, far: u64) -> ! {
    println!("\nFAULT: class {:#x} (syndrome {:#x}) at instruction {:#x}, address {:#x}", esr >> 26, esr, elr, far);
    arch::poweroff()
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    println!("\nPANIC: {}", info);
    arch::poweroff()
}
