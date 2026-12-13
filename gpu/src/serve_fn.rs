//! Flash-Next (family qwen4exp) behind kinmetal's own front: the same addresses, the same requests and answers
//! as ornith's server (serve.rs, whose connection handling this uses as it is), so kinfer starts and talks to it
//! the same way. The model is flashnext-gpu's engine: the dense weights on the graphics processor, the routed
//! experts in an arena of slots read from the SSD as tokens ask for them.
//!   kinmetal <first shard of the model> serve [port]
//! One conversation at a time (requests wait their turn); a request that goes on from what the conversation
//! has taken in is read from there, or from one of two places kept along it (after the system's turn, and where
//! the model's last turn begins). Pictures as kinfer's reader gives them (ornith's parts): a cell a vector, its
//! place a time, a row and a column, as llama.cpp places them.
use crate::serve::{self, Asked, Event, Job, Part};
use flashnext::gguf::Model;
use flashnext_gpu::engine::{get, Engine, Mark, PICTURE};
use flashnext_gpu::gpu::Gpu;
use kinfer_core::api::Cost;
use kinfer_core::gguf::Gguf;
use kinfer_core::{model, tok};
use std::collections::VecDeque;
use std::io::Read;
use std::net::TcpListener;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Instant;

/// Whether the file at `path` is one this serves.
pub fn is_ours(g: &Gguf) -> bool {
    g.str("general.architecture") == Some("qwen4exp")
}

/// The files of a model in shards, from its first: "...-00001-of-00002.gguf" and the rest beside it.
fn shards(first: &str) -> Vec<String> {
    let Some(at) = first.rfind("-00001-of-") else { return vec![first.to_string()] };
    let tail = &first[at + 10..];
    let n: usize = tail.trim_end_matches(".gguf").parse().unwrap_or(1);
    (1..=n).map(|i| format!("{}-{:05}-of-{}", &first[..at], i, tail)).collect()
}

/// Tokens of a conversation, unless KGPU_CTX says otherwise (keys and values of the 12 attention blocks, the
/// indexer's keys: 61 KB a token, 2 GB at this length).
const CONTEXT: usize = 32768;

/// The arena's size in GB: what the graphics processor has free less the dense weights, the conversation's
/// room, the buffers a prompt is read in and a margin; at most half the machine's memory (on the 48 GB MacBook
/// Pro a larger arena left 0.2 GB free) and no more than every expert needs. KGPU_ARENA_GB says it outright.
fn arena_gb(g: &Gpu, ncap: usize, whole: f64) -> (f64, f64) {
    let (free, _) = flashnext_gpu::run::gpu_free(g);
    // (half the memory in GiB, as GB of arena: 24 on the 48 GiB MacBook Pro, the size measured there)
    let ram = crate::ornith_gpu::memory() as f64 / (1u64 << 30) as f64;
    let room = free - 4.6 - ncap as f64 * 61_000.0 / 1e9 - 3.5 - 2.0;
    // Where every expert fits within 60% of the memory (the line Strata settled on after its panics; the box's
    // 96 GiB: 52 GB of experts), room for all of them: none is ever read twice, a token is one command buffer,
    // and the idle moments read them all in.
    let all = whole + 0.1;
    let auto = if all <= room.min(ram * 0.6) { all } else { room.min(ram * 0.5).min(54.0) };
    let gb = std::env::var("KGPU_ARENA_GB").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(auto);
    (gb, free)
}

/// A conversation whose client chooses every token (kinfer's held replies): what it was last sent, and when it
/// last said anything.
struct Hold {
    top: usize,
    asked: usize,
    same: usize,
    row: Vec<f32>,
    last: Instant,
}

/// A request's cells: the numbers that tell them apart (a picture's cell: PICTURE and what tells it from every
/// other), and, where there are pictures, every cell's place and each picture cell's vector.
struct Cells {
    ids: Vec<u32>,
    places: Vec<[u32; 3]>,
    vectors: Vec<Option<Vec<f32>>>,
}

/// Whether a reply is being written two tokens a pass with the drafting block's guesses (flashnext-gpu's
/// draft.rs), as ornith's server decides it (serve.rs's Guessing): guessing pays where more guesses are right than
/// a guess and a pass of two cost over a token alone, less one (`Pace::need`); text that is not that easy to guess
/// is written a token at a time, and guessing is tried again after a while, each failed try further off.
#[derive(Clone, Copy)]
struct Guessing {
    right: f32,
    goes: usize,
    hits: usize,
    wait: usize,
    waited: usize,
}

impl Default for Guessing {
    fn default() -> Guessing {
        Guessing { right: 0.8, goes: 0, hits: 0, wait: 0, waited: 0 }
    }
}

impl Guessing {
    /// A guess right or not, with the part of guesses that must be right for guessing to pay.
    fn went(&mut self, right: bool, need: f32) {
        self.right = 0.9 * self.right + if right { 0.1 } else { 0.0 };
        self.goes += 1;
        self.hits += right as usize;
        let poor = (self.goes == 6 && (self.hits as f32) < 6.0 * (need - 0.15)) || (self.goes >= 12 && self.right < need - 0.03);
        if poor {
            self.waited = (self.waited * 2).clamp(64, 512);
            *self = Guessing { wait: self.waited, waited: self.waited, ..Guessing::default() };
        } else if self.goes == 64 {
            self.waited = 0;
        }
    }
}

/// What a token alone and a pass with a guess (the guess, the pass of two, the guess kept or taken back) take on
/// this machine, as the replies find them (seconds, each a running mean).
#[derive(Clone, Copy, Default)]
struct Pace {
    one: f64,
    two: f64,
    ones: usize,
    twos: usize,
}

impl Pace {
    fn add(v: &mut f64, n: &mut usize, s: f64) {
        *v = if *n == 0 { s } else { 0.95 * *v + 0.05 * s };
        *n += 1;
    }
    /// The part of guesses that must be right for a pass with a guess to write as fast as tokens alone: a pass
    /// writes 1 + that part, in the time of `two` against `one` a token. (Until both are measured: 0.6, the M3
    /// Ultra's for Qwen4, a pass of two 16.5 ms and the guess 1.6 against 11.5 a token.)
    fn need(&self) -> f32 {
        if self.ones < 16 || self.twos < 16 {
            return 0.6;
        }
        ((self.two / self.one - 1.0) as f32).clamp(0.3, 0.9)
    }
}

struct Server<'a> {
    e: Engine<'a>,
    tk: tok::Tokenizer<'a>,
    /// the places along the conversation it can go back to: after the system's turn, where the model's turn begins
    marks: [Option<Mark>; 2],
    hold: Option<Hold>,
    seed: u64,
    pace: Pace,
}

/// The likeliest `n` of `logits`, likeliest first (of equal ones the lower-numbered first), and their numbers.
fn likeliest(logits: &[f32], n: usize) -> (Vec<u32>, Vec<f32>) {
    let mut ids: Vec<u32> = (0..logits.len() as u32).collect();
    let n = n.min(ids.len());
    let order = |a: &u32, b: &u32| logits[*b as usize].partial_cmp(&logits[*a as usize]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b));
    if n < ids.len() {
        ids.select_nth_unstable_by(n, order);
        ids.truncate(n);
    }
    ids.sort_by(order);
    let vals = ids.iter().map(|i| logits[*i as usize]).collect();
    (ids, vals)
}

impl Server<'_> {
    fn logits(&self) -> Vec<f32> {
        get(&self.e.logits, 0, self.e.n_vocab)
    }

    fn stop(&self, id: u32) -> bool {
        // (Qwen4's file calls the tags a reply writes marks too: they do not end it)
        let tag = matches!(self.tk.tokens.get(id as usize), Some(&"<think>" | &"</think>" | &"<tool_call>" | &"</tool_call>"));
        Some(id) == self.tk.eos || (self.tk.is_mark(id) && !tag)
    }

    /// `ids[from..to]` taken in (the last of them with the logits of what follows when `head`).
    fn take(&mut self, ids: &[u32], from: usize, to: usize, head: bool) {
        if to <= from {
            return;
        }
        let t: Vec<i64> = ids[from..to].iter().map(|x| *x as i64).collect();
        if t.len() >= 8 {
            self.e.read(&t, 2048, head);
        } else {
            for (i, x) in t.iter().enumerate() {
                self.e.token(*x, head && i + 1 == t.len());
            }
        }
    }

    /// A request's conversation taken in, from as far on as what the engine has in mind allows: how many of its
    /// tokens were in mind already. Places worth going back to are kept on the way.
    fn read(&mut self, cells: &Cells) -> usize {
        let ids = &cells.ids[..];
        let seen: Vec<u32> = self.e.toks.iter().map(|t| *t as u32).collect();
        let common = seen.iter().zip(ids).take_while(|(a, b)| a == b).count();
        // (a place to go on from leaves the request's last token at least to be read: it gives the logits)
        let mut keep = 0;
        let mut from_mark = None;
        if common == seen.len() && seen.len() < ids.len() {
            keep = seen.len();
        }
        for (k, m) in self.marks.iter().enumerate() {
            if let Some(m) = m {
                if m.at <= common && m.at < ids.len() && m.at > keep {
                    (keep, from_mark) = (m.at, Some(k));
                }
            }
        }
        if keep < seen.len() {
            match from_mark {
                Some(k) => {
                    let m = self.marks[k].take().unwrap();
                    self.e.back_to(&m);
                    self.marks[k] = Some(m);
                }
                None => self.e.reset(),
            }
            for m in &mut self.marks {
                if m.as_ref().map_or(false, |m| m.at > keep) {
                    *m = None;
                }
            }
        }
        // (a request with pictures: every cell still to be read where the request puts it, a picture's with its vector)
        if !cells.places.is_empty() {
            for at in keep..ids.len() {
                self.e.staged.insert(at, (cells.places[at], cells.vectors[at].clone()));
            }
        }
        let last = ids.len() - 1;
        // where the system's turn ends: many requests begin with the same one
        let sys = self.tk.encode("<|im_start|>system");
        let told = match self.tk.id("<|im_end|>") {
            Some(end) if !sys.is_empty() && ids.len() > sys.len() && ids[..sys.len()] == sys[..] => {
                ids.iter().position(|t| *t == end).map(|p| p + 1).filter(|p| *p > keep && *p + 1 < ids.len())
            }
            _ => None,
        };
        // where the model's turn begins at the request's end: the next request gives this turn back as the client
        // keeps it (its thinking left out), so it is the same only as far as there
        let begins = self.tk.encode("<|im_start|>assistant\n");
        let turn = (last.saturating_sub(8)..=last.saturating_sub(begins.len().max(1)))
            .rev()
            .find(|j| !begins.is_empty() && ids[*j..].starts_with(&begins))
            .map(|j| j + begins.len())
            .filter(|p| *p > keep && *p <= last);
        let mut at = keep;
        if let Some(t) = told {
            self.take(ids, at, t, false);
            at = t;
            self.marks[0] = Some(self.e.mark());
        }
        if let Some(t) = turn.filter(|t| *t > at) {
            self.take(ids, at, t, false);
            at = t;
            self.marks[1] = Some(self.e.mark());
        }
        self.take(ids, at, ids.len(), true);
        keep
    }

    fn too_long(&self, n: usize) -> Option<String> {
        (n + 12 >= self.e.ncap).then(|| format!("the conversation is {} tokens: this engine keeps {} at most", n, self.e.ncap))
    }

    /// A request answered, start to end.
    /// A request's cells: its prompt's tokens; or its parts, text and pictures, each picture's cells at the time
    /// it begins and a row and a column on from there, and what follows it as far on as its longer side (ornith's
    /// server, serve.rs, as llama.cpp counts).
    fn cells(&self, job: &Job) -> Result<Cells, String> {
        if job.parts.is_empty() {
            return Ok(Cells { ids: self.tk.encode(&job.prompt), places: Vec::new(), vectors: Vec::new() });
        }
        let d = self.e.c.n_embd;
        let mut c = Cells { ids: Vec::new(), places: Vec::new(), vectors: Vec::new() };
        let mut next = 0u32;
        for part in &job.parts {
            match part {
                Part::Tokens(t) => {
                    for id in t {
                        if *id as usize >= self.e.n_vocab {
                            return Err(format!("no token {id}"));
                        }
                        c.ids.push(*id);
                        c.places.push([next; 3]);
                        c.vectors.push(None);
                        next += 1;
                    }
                }
                Part::Picture { vectors, across, key } => {
                    if vectors.is_empty() || vectors.len() % d != 0 {
                        return Err(format!("a picture's vectors are not {d} numbers a cell"));
                    }
                    let cells = vectors.len() / d;
                    for (k, v) in vectors.chunks_exact(d).enumerate() {
                        let mix = (key.wrapping_mul(0x9E37_79B9) ^ (k as u32).wrapping_mul(0x85EB_CA6B)).rotate_left(13).wrapping_mul(0xC2B2_AE35);
                        c.ids.push(PICTURE as u32 | (mix >> 1));
                        c.places.push([next, next + (k / across) as u32, next + (k % across) as u32]);
                        c.vectors.push(Some(v.to_vec()));
                    }
                    next += (*across).max(cells.div_ceil(*across)) as u32;
                }
            }
        }
        if c.ids.last().map_or(false, |id| *id as i64 >= PICTURE) {
            return Err("a conversation cannot end with a picture".into());
        }
        Ok(c)
    }

    fn job(&mut self, job: Job) {
        let cells = match self.cells(&job) {
            Ok(c) => c,
            Err(why) => {
                let _ = job.out.send(Event::Failed(why));
                return;
            }
        };
        let ids = &cells.ids;
        if ids.is_empty() {
            let _ = job.out.send(Event::Failed("an empty prompt".into()));
            return;
        }
        if let Some(why) = self.too_long(ids.len()) {
            let _ = job.out.send(Event::Failed(why));
            return;
        }
        let t0 = Instant::now();
        let same = self.read(&cells);
        let read_s = t0.elapsed().as_secs_f64();
        if job.choose {
            let row = self.logits();
            let (top_ids, sent) = if job.top == 0 { (Vec::new(), row.clone()) } else { likeliest(&row, job.top) };
            if job.out.send(Event::Row { seat: 0, ids: top_ids, logits: sent, asked: ids.len(), same }).is_ok() {
                self.hold = Some(Hold { top: job.top, asked: ids.len(), same, row, last: Instant::now() });
            }
            return;
        }
        let t1 = Instant::now();
        let mut rng = job.seed.map_or(self.seed, |s| s.wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let (mut written, mut bytes, mut ended) = (0usize, Vec::new(), false);
        // (a token already chosen: the second of a pass whose guess was right, or the first after one whose was not)
        let mut chosen: Option<u32> = None;
        let mut guessing = Guessing::default();
        let (mut passes, mut kept) = (0usize, 0usize);
        // (KGPU_DRAFT_LOG: where the time went: guesses, passes of two, tokens alone)
        let (mut t_guess, mut t_pass, mut t_one, mut ones) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        let nv = self.e.n_vocab;
        let pick = |logits: &[f32], rng: &mut u64| if job.temperature <= 0.0 { model::greedy(logits) } else { model::sample(logits, job.temperature, job.top_p, rng) };
        loop {
            let nx = match chosen.take() {
                Some(t) => t,
                None => pick(self.e.row(0, nv), &mut rng),
            };
            if self.stop(nx) {
                ended = true;
                break;
            }
            if !self.emit(nx, &mut bytes, &job.out) {
                break;
            }
            written += 1;
            if job.gone.load(Ordering::Relaxed) || written >= job.most || self.too_long(self.e.toks.len() + 1).is_some() {
                break;
            }
            // Two tokens a pass: the drafting block guesses the token after nx, the model reads both, and what it
            // writes after nx is chosen from its own logits as always: where that is the guess, the logits after
            // the guess are there too, and the pass has written two tokens; where not, the guess is taken back.
            // (while the guesses do not pay the drafting block does not follow; it reads what it missed when they
            // are tried again)
            if guessing.wait > 0 {
                self.e.mtp_pause();
            } else {
                self.e.mtp_resume();
            }
            let draft = guessing.wait == 0 && written + 1 < job.most && self.too_long(self.e.toks.len() + 2).is_none() && self.e.can_draft();
            if !draft {
                guessing.wait = guessing.wait.saturating_sub(1);
                let t = Instant::now();
                self.e.token(nx as i64, true);
                let s = t.elapsed().as_secs_f64();
                t_one += s;
                ones += 1;
                let Pace { one, ones, .. } = &mut self.pace;
                Pace::add(one, ones, s);
                continue;
            }
            let t = Instant::now();
            let d = self.e.guess(nx as i64);
            t_guess += t.elapsed().as_secs_f64();
            let tp = Instant::now();
            self.e.verify(nx as i64, d);
            t_pass += tp.elapsed().as_secs_f64();
            let y1 = pick(self.e.row(0, nv), &mut rng);
            let right = y1 as i64 == d;
            guessing.went(right, self.pace.need());
            passes += 1;
            let keep = right && !self.stop(y1);
            self.e.keep(keep);
            let Pace { two, twos, .. } = &mut self.pace;
            Pace::add(two, twos, t.elapsed().as_secs_f64());
            if keep {
                kept += 1;
                if !self.emit(y1, &mut bytes, &job.out) {
                    break;
                }
                written += 1;
                if job.gone.load(Ordering::Relaxed) || written >= job.most || self.too_long(self.e.toks.len() + 1).is_some() {
                    break;
                }
                chosen = Some(pick(self.e.row(1, nv), &mut rng));
            } else {
                chosen = Some(y1);
            }
        }
        self.e.mtp_resume();
        if passes > 0 && std::env::var("KGPU_DRAFT_LOG").is_ok() {
            let all = t1.elapsed().as_secs_f64();
            eprintln!("kinmetal: {written} tokens written, {passes} passes of two, the guess kept {kept} times ({:.0} in 100), {:.1} tok/s; ms: guesses {:.2} a pass, passes of two {:.2}, {ones} tokens alone {:.2} each, the rest {:.0} in all; guessing pays from {:.0} in 100 right",
                kept as f64 * 100.0 / passes as f64, written as f64 / all, t_guess * 1e3 / passes as f64, t_pass * 1e3 / passes as f64, t_one * 1e3 / ones.max(1) as f64, (all - t_guess - t_pass - t_one) * 1e3, self.pace.need() * 100.0);
        }
        let cost = Cost { asked: ids.len(), read: ids.len() - same, read_s, written, written_s: t1.elapsed().as_secs_f64(), ended };
        let _ = job.out.send(Event::Done(cost));
    }

    /// A token of the reply sent (as far as its bytes make whole characters): false when the client has gone.
    fn emit(&self, id: u32, bytes: &mut Vec<u8>, out: &mpsc::Sender<Event>) -> bool {
        self.tk.bytes(id, bytes);
        let piece = tok::whole(bytes);
        if !piece.is_empty() {
            if out.send(Event::Piece(piece)).is_err() {
                return false;
            }
        }
        true
    }

    fn next(&mut self, token: u32, out: mpsc::Sender<Event>) {
        let Some(h) = self.hold.as_ref() else {
            let _ = out.send(Event::Failed("no conversation waits for a token on that seat".into()));
            return;
        };
        if token as usize >= self.e.n_vocab {
            let _ = out.send(Event::Failed("no such token".into()));
            return;
        }
        if let Some(why) = self.too_long(self.e.toks.len() + 1) {
            let _ = out.send(Event::Failed(why));
            self.hold = None;
            return;
        }
        let (top, asked, same) = (h.top, h.asked, h.same);
        self.e.token(token as i64, true);
        let row = self.logits();
        let (ids, sent) = if top == 0 { (Vec::new(), row.clone()) } else { likeliest(&row, top) };
        let _ = out.send(Event::Row { seat: 0, ids, logits: sent, asked, same });
        let h = self.hold.as_mut().unwrap();
        (h.row, h.last) = (row, Instant::now());
    }
}

pub fn serve(path: &str, port: u16) {
    let t = Instant::now();
    let files = shards(path);
    let m: &'static Model = match Model::open(&files) {
        Ok(m) => Box::leak(Box::new(m)),
        Err(why) => {
            eprintln!("kinmetal: this file is not run: {why}");
            std::process::exit(3);
        }
    };
    // (its keys only: kinfer_core's reader takes the kinds of weight ornith has, and the vocabulary is all that is wanted of it)
    let g: &'static Gguf<'static> = match Gguf::parse_keys(crate::map(path)) {
        Ok(g) => Box::leak(Box::new(g)),
        Err(why) => {
            eprintln!("kinmetal: this file is not run: {why}");
            std::process::exit(3);
        }
    };
    let tk = match tok::Tokenizer::load(g) {
        Ok(tk) => tk,
        Err(why) => {
            eprintln!("kinmetal: this file is not run: {why}");
            std::process::exit(3);
        }
    };
    let name = g.str("general.name").unwrap_or("flash-next").to_string();
    serve::set_name(&name);
    let ncap = std::env::var("KGPU_CTX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(CONTEXT).clamp(2048, 131072).next_multiple_of(64);
    let gpu = Gpu::new();
    let (gb, free) = arena_gb(&gpu, ncap, flashnext_gpu::arena::whole_bytes(m) as f64 / 1e9);
    if gb < 8.0 {
        eprintln!("kinmetal: this file is not run: the graphics processor has {free:.1} GB free, and an arena of experts this small ({gb:.1} GB) would read most of them from the SSD every token");
        std::process::exit(3);
    }
    let half = gpu.half;
    let e = Engine::new(m, gpu, (gb * 1e9) as u64, 6, ncap);
    if std::env::var("KINMETAL_STDIN").is_ok() {
        // started by kinfer: when it closes our standard input (it has ended, however it ended), this ends too
        std::thread::spawn(|| {
            let mut buf = [0u8; 64];
            while matches!(std::io::stdin().read(&mut buf), Ok(n) if n > 0) {}
            std::process::exit(0);
        });
    }
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1) | 1;
    let mut s = Server { e, tk, marks: [None, None], hold: None, seed, pace: Pace::default() };
    // Where the arena has room for every expert they are all read in before the first question (the box: 52 GB, a
    // few seconds): kinfer asks its questions one after another as soon as the engine answers, and replies written
    // while their experts were still on the SSD were slower than llama.cpp's, which reads them all as it loads
    // (a story through kinfer 38.5 tok/s against 44.7). KGPU_WARM=0: read as they are asked for.
    let warm_on = std::env::var("KGPU_WARM").map_or(true, |v| v != "0");
    let tw = Instant::now();
    let mut warmed = 0;
    while warm_on && s.e.warm_layer() {
        warmed += 1;
    }
    if warmed > 0 {
        eprintln!("kinmetal: every expert read in ({} blocks) in {:.1} s", warmed, tw.elapsed().as_secs_f64());
    }
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap_or_else(|err| panic!("port {port}: {err}"));
    let bytes = (4.6e9 + gb * 1e9) as u64;
    eprintln!(
        "kinmetal: {} ready after {:.1} s, an arena of {:.0} GB for its experts ({:.1} GB of the graphics processor was free), one conversation of {} tokens at a time, questions read with {}-bit matrix products; listening on 127.0.0.1:{}",
        name, t.elapsed().as_secs_f64(), gb, free, ncap, if half { 16 } else { 32 }, port
    );
    let (jobs, asked) = mpsc::channel::<Asked>();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            if let Ok(mut st) = stream {
                let jobs = jobs.clone();
                std::thread::spawn(move || {
                    let _ = st.set_nodelay(true);
                    serve::answer(jobs, bytes, &mut st);
                });
            }
        }
    });
    let mut waiting: VecDeque<Job> = VecDeque::new();
    loop {
        match asked.recv_timeout(std::time::Duration::from_secs(5)) {
            Ok(a) => {
                let mut said = vec![a];
                while let Ok(a) = asked.try_recv() {
                    said.push(a);
                }
                for a in said {
                    match a {
                        Asked::Job(job) => waiting.push_back(job),
                        Asked::Next { token, out, .. } => s.next(token, out),
                        Asked::Row { out, .. } => match s.hold.as_ref() {
                            Some(h) => {
                                let _ = out.send(Event::Row { seat: 0, ids: Vec::new(), logits: h.row.clone(), asked: h.asked, same: h.same });
                            }
                            None => {
                                let _ = out.send(Event::Failed("no conversation waits for a token on that seat".into()));
                            }
                        },
                        Asked::Close { .. } => s.hold = None,
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        }
        // a client that chooses and has said nothing for a minute has gone
        if s.hold.as_ref().map_or(false, |h| h.last.elapsed().as_secs() >= 60) {
            s.hold = None;
        }
        // the requests in turn; one whose client chooses keeps the conversation until it closes it
        while s.hold.is_none() {
            let Some(job) = waiting.pop_front() else { break };
            s.job(job);
        }
    }
}
