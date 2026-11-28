//! Ornith on our graphics-processor engine, kept loaded and answering requests as kinfer's clients make them
//! (Ollama's /api/chat and /api/generate, OpenAI's /v1/chat/completions; whole replies or streamed).
//!   kgpu <model.gguf> serve [port, default 11598]        on 127.0.0.1 only
//! Several conversations at once (KGPU_SLOTS, 4 unless said): each has a seat of its own on the graphics
//! processor, and those being written take a token each in one step, every matrix read once for all of them.
//! Text only, thinking off, at most 2,048 tokens a conversation. The requests are read with the same code
//! kinfer-bare's kernel uses (kinfer_core::api).
use crate::ornith_batch::TOGETHER;
use crate::ornith_gpu::Ornith;
use kinfer_core::api::{self, Cost};
use kinfer_core::gguf::Gguf;
use kinfer_core::json::quoted;
use kinfer_core::{model, tok};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::time::Instant;

/// Tokens a conversation may have, the reply with them, unless KGPU_CTX says otherwise (the keys and values of
/// attention take 45 KB a token of every seat: 1.5 GiB a seat at this length).
const CONTEXT: usize = 32768;
/// no token is written at or past this place
fn context() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("KGPU_CTX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(CONTEXT).clamp(2048, 131072).next_multiple_of(64))
}

/// (a few places short of it: the graphics processor may write a few tokens on before the processor looks)
fn room() -> usize {
    context() - 12
}
/// tokens of a question read between two steps of the conversations being written
const CHUNK: usize = 256;
const NAME: &str = "ornith-1.5:35b";

/// A request, as the thread that holds its connection hands it to the one that holds the engine.
struct Job {
    prompt: String,
    /// the conversation in parts, when it has pictures: tokens and pictures, in order (the prompt is not read then)
    parts: Vec<Part>,
    most: usize,
    temperature: f32,
    top_p: f32,
    seed: Option<u64>,
    out: Sender<Event>,
    /// set by the connection's thread when its client has gone
    gone: Arc<AtomicBool>,
}

/// A part of a conversation that has pictures.
enum Part {
    Tokens(Vec<u32>),
    /// a picture as its reader gave it: a vector a cell, row after row of `across` cells; `key` tells one
    /// picture from another (a conversation that begins with the same pictures is read from there on)
    Picture { vectors: Vec<f32>, across: usize, key: u32 },
}

/// A cell of a picture among a conversation's tokens: the highest bit, and what tells it from every other cell.
const PICTURE: u32 = 0x8000_0000;

/// What comes back.
enum Event {
    /// whole characters of the reply, as they are written
    Piece(Vec<u8>),
    Done(Cost),
    Failed(String),
}

/// A request being answered.
struct Run {
    job: Job,
    ids: Vec<u32>,
    /// of the request's tokens, those the seat had in mind already
    same: usize,
    /// and those taken in by now (all but the last are read in batches)
    at: usize,
    /// the place of the token to take in next, once the reading is done
    feed: usize,
    /// where the system's turn ends among the tokens, if the seat has no copy of that place yet
    told: Option<usize>,
    /// the request's last token has been taken in: what follows is the reply
    begun: bool,
    written: usize,
    bytes: Vec<u8>,
    rng: u64,
    t0: Instant,
    read_s: f64,
    t1: Instant,
}

/// A conversation's seat on the graphics processor.
#[derive(Default)]
struct Seat {
    /// the tokens taken in, in order: a request that begins with all of them is read from there on
    seen: Vec<u32>,
    run: Option<Run>,
    /// when it last began a request (a count of requests)
    used: u64,
    /// The seat can go back to two places among `seen`, where what its state layers kept was copied aside:
    /// after what the model is told before the conversation (the system's turn), and after the last request
    /// but for its last token. Each: how many tokens had been taken in.
    marks: [Option<usize>; 2],
    /// how many of `seen` the head for guessing ahead has read (it has to read every token, in turn)
    head_at: usize,
    guessing: Guessing,
    /// the conversation's words lie beyond the rows the head looks through for a guess (Chinese): it looks through all
    wide: bool,
    /// the first cell of the conversation's first picture: from there on its cells' places are not their count
    /// (`Ornith::lay`), and the head for guessing ahead, which reads tokens, is not asked
    pictured: Option<usize>,
}

/// Whether a reply is being written with the head's guesses (two positions a go: see `Ornith::guess_pair`).
/// A go of two is worth it when about two guesses in three are right; text that is not that easy to guess is
/// written a token at a time, and guessing is tried again after a while, each failed try further off.
#[derive(Clone, Copy)]
struct Guessing {
    /// the share of the last guesses that were right, the newest counting most
    right: f32,
    /// goes since guessing was (again) begun, and how many of them were right
    goes: usize,
    hits: usize,
    /// tokens to write a token at a time before guessing is tried again; and how many it was last time
    wait: usize,
    waited: usize,
}

impl Default for Guessing {
    fn default() -> Guessing {
        Guessing { right: 0.8, goes: 0, hits: 0, wait: 0, waited: 0 }
    }
}

impl Guessing {
    fn went(&mut self, right: bool) {
        self.right = 0.9 * self.right + if right { 0.1 } else { 0.0 };
        self.goes += 1;
        self.hits += right as usize;
        // given up early when a try begins badly (half or fewer right of the first six), later when the share
        // right has sunk under what a go of two needs (measured on the M3 Ultra: about two in three)
        let poor = (self.goes == 6 && self.hits <= 3) || (self.goes >= 12 && self.right < 0.6);
        if poor {
            self.waited = (self.waited * 2).clamp(128, 1024);
            *self = Guessing { wait: self.waited, waited: self.waited, ..Guessing::default() };
        } else if self.goes == 64 {
            // it has held: the next failure waits the short while again
            self.waited = 0;
        }
    }
}

struct Engine<'a> {
    gpu: Ornith,
    tk: tok::Tokenizer<'a>,
    seats: Vec<Seat>,
    count: u64,
    seed: u64,
    /// replies are written with the head's guesses where they pay (the file has the head; KGPU_GUESS=0: never)
    guess: bool,
}

fn now() -> String {
    api::when(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0))
}

fn stop(tk: &tok::Tokenizer, id: u32) -> bool {
    Some(id) == tk.eos || tk.is_mark(id)
}

/// The reply is over: its numbers go to the connection, and the seat is free.
fn finish(seat: &mut Seat, ended: bool) {
    if let Some(run) = seat.run.take() {
        let cost = Cost { asked: run.ids.len(), read: run.ids.len() - run.same, read_s: run.read_s, written: run.written, written_s: run.t1.elapsed().as_secs_f64(), ended };
        let _ = run.job.out.send(Event::Done(cost));
    }
}

/// A token of the reply, sent as far as it makes whole characters (one may be split between two tokens).
/// False when nobody is listening any more.
fn say(run: &mut Run, tk: &tok::Tokenizer, id: u32) -> bool {
    run.written += 1;
    tk.bytes(id, &mut run.bytes);
    let whole = match std::str::from_utf8(&run.bytes) {
        Ok(_) => run.bytes.len(),
        Err(e) => e.valid_up_to(),
    };
    if whole == 0 {
        return !run.job.gone.load(Ordering::Relaxed);
    }
    let piece: Vec<u8> = run.bytes.drain(..whole).collect();
    run.job.out.send(Event::Piece(piece)).is_ok() && !run.job.gone.load(Ordering::Relaxed)
}

impl Engine<'_> {
    /// A request given a free seat: the one that has its beginning in mind, or the one longest unused. The
    /// request is handed back if every seat is taken.
    fn seat(&mut self, job: Job) -> Option<Job> {
        if self.seats.iter().all(|s| s.run.is_some()) {
            return Some(job);
        }
        // the request's cells: a token is itself; a picture's cell is told from every other by the picture's key
        // and its place in it. `feed` is what the graphics processor reads at a cell (a picture's cell: its row
        // among the conversation's vectors), `places` where each cell is (see `Ornith::lay`), `vectors` the pictures'.
        let d = self.gpu.c.d;
        let (mut feed, mut places, mut vectors) = (Vec::new(), Vec::new(), Vec::<f32>::new());
        let mut next = 0u32;
        let mut first_picture = None;
        if job.parts.iter().any(|p| matches!(p, Part::Picture { vectors, .. } if vectors.len() % d != 0)) {
            let _ = job.out.send(Event::Failed(format!("a picture's vectors are not {d} numbers a cell")));
            return None;
        }
        let ids: Vec<u32> = if job.parts.is_empty() {
            self.tk.encode(&job.prompt)
        } else {
            let mut ids = Vec::new();
            for part in &job.parts {
                match part {
                    Part::Tokens(t) => {
                        for id in t {
                            ids.push(*id & !PICTURE);
                            feed.push(*id & !PICTURE);
                            places.push([next; 3]);
                            next += 1;
                        }
                    }
                    Part::Picture { vectors: v, across, key } => {
                        let (cells, row0) = (v.len() / d, vectors.len() / d);
                        first_picture.get_or_insert(ids.len());
                        for c in 0..cells {
                            let mix = (key.wrapping_mul(0x9E37_79B9) ^ (c as u32).wrapping_mul(0x85EB_CA6B)).rotate_left(13).wrapping_mul(0xC2B2_AE35);
                            ids.push(PICTURE | (mix >> 1));
                            feed.push(PICTURE | (row0 + c) as u32);
                            places.push([next, next + (c / across) as u32, next + (c % across) as u32]);
                        }
                        vectors.extend_from_slice(v);
                        // (as llama.cpp counts: a picture moves the conversation on by its longer side)
                        next += (*across).max(cells.div_ceil(*across)) as u32;
                    }
                }
            }
            ids
        };
        if ids.last().map_or(false, |id| id & PICTURE != 0) {
            let _ = job.out.send(Event::Failed("a conversation cannot end with a picture".into()));
            return None;
        }
        if ids.is_empty() {
            let _ = job.out.send(Event::Failed("nothing to continue".into()));
            return None;
        }
        if ids.len() + 16 > context() {
            let _ = job.out.send(Event::Failed(format!("the conversation is {} tokens: this engine keeps {} at most", ids.len(), context())));
            return None;
        }
        // what a state layer has kept cannot be taken back: a seat serves only a request that goes on from
        // everything the seat has taken in
        // everything the seat has taken in, or one of the places it can go back to: (seat, tokens kept, which place)
        let mut best: Option<(usize, usize, Option<usize>)> = None;
        for (i, s) in self.seats.iter().enumerate().filter(|(_, s)| s.run.is_none()) {
            let same = s.seen.iter().zip(&ids).take_while(|(a, b)| a == b).count();
            let mut ways = vec![(same, None)];
            ways.extend(s.marks.iter().enumerate().filter_map(|(m, at)| at.map(|at| (at, Some(m)))));
            for (keep, mark) in ways {
                let whole = mark.is_some() || keep == s.seen.len();
                if keep > 0 && keep <= same && whole && keep < ids.len() && best.map_or(true, |(_, b, _)| keep > b) {
                    best = Some((i, keep, mark));
                }
            }
        }
        let (i, same) = match best {
            Some((i, keep, mark)) => {
                if let Some(m) = mark {
                    self.gpu.back(i, m);
                    let s = &mut self.seats[i];
                    s.seen.truncate(keep);
                    // a place further on than this one is no longer of this conversation
                    for other in &mut s.marks {
                        if other.map_or(false, |at| at > keep) {
                            *other = None;
                        }
                    }
                }
                (i, keep)
            }
            None => {
                let i = (0..self.seats.len()).filter(|i| self.seats[*i].run.is_none()).min_by_key(|i| (!self.seats[*i].seen.is_empty(), self.seats[*i].used)).unwrap();
                self.gpu.reset(i);
                self.seats[i].seen.clear();
                self.seats[i].marks = [None; 2];
                (i, 0)
            }
        };
        // the cells' places: laid out again from the first cell that was, or now is, somewhere other than its count
        let was = self.seats[i].pictured;
        if let Some(from) = was.into_iter().chain(first_picture).min() {
            match first_picture {
                Some(_) => self.gpu.lay(i, from, &places[from..], next),
                None => self.gpu.lay(i, from, &[], from as u32),
            }
        }
        if first_picture.is_some() {
            self.gpu.show(i, &vectors);
        }
        let s = &mut self.seats[i];
        s.pictured = first_picture;
        (s.head_at, s.guessing) = (s.head_at.min(same), Guessing::default());
        if first_picture.is_some() {
            // the head reads tokens: a conversation with pictures is written without its guesses
            s.guessing.wait = usize::MAX;
        }
        // (the marks of the conversation's turns are the vocabulary's last rows: not counted)
        s.wide = ids.iter().filter(|t| (65536..248000).contains(*t)).count() * 10 > ids.len();
        if feed.is_empty() {
            self.gpu.toks(i)[same..ids.len()].copy_from_slice(&ids[same..]);
        } else {
            self.gpu.toks(i)[same..ids.len()].copy_from_slice(&feed[same..]);
        }
        // where the system's turn ends (the conversation begins with it): a place worth going back to, since
        // many requests begin with the same one
        let told = match (self.seats[i].marks[0], self.tk.id("<|im_end|>"), self.tk.encode("<|im_start|>system").len()) {
            (None, Some(end), n) if n > 0 && ids.len() > n && ids[..n] == self.tk.encode("<|im_start|>system")[..] => {
                ids.iter().position(|t| *t == end).map(|p| p + 1).filter(|p| *p > same && *p + 1 < ids.len())
            }
            _ => None,
        };
        self.count += 1;
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let rng = job.seed.map_or(self.seed, |s| s.wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
        let t = Instant::now();
        self.seats[i].used = self.count;
        self.seats[i].run = Some(Run { job, same, at: same, feed: ids.len() - 1, told, ids, begun: false, written: 0, bytes: Vec::new(), rng, t0: t, read_s: 0.0, t1: t });
        None
    }

    /// One round: the request that has waited longest to be read has a stretch of it read; then every
    /// conversation being written takes a token.
    fn round(&mut self, waiting: bool) {
        for s in &mut self.seats {
            if s.run.as_ref().map_or(false, |r| r.job.gone.load(Ordering::Relaxed)) {
                finish(s, false);
            }
        }
        let busy = self.seats.iter().filter(|s| s.run.is_some()).count();
        let reading = |r: &Run| r.at + 1 < r.ids.len();
        let reader = (0..self.seats.len()).filter(|i| self.seats[*i].run.as_ref().map_or(false, reading)).min_by_key(|i| self.seats[*i].run.as_ref().unwrap().t0);
        if let Some(i) = reader {
            let s = &mut self.seats[i];
            let run = s.run.as_mut().unwrap();
            let last = run.ids.len() - 1;
            let most = self.gpu.batch_most(run.at);
            let mut n = (last - run.at).min(if busy == 1 { most } else { CHUNK.min(most) });
            // the reading stops where the system's turn ends, for a copy to be made there
            if let Some(told) = run.told.filter(|t| *t > run.at) {
                n = n.min(told - run.at);
            }
            self.gpu.batch(i, run.at, run.at, n, false);
            if self.guess && s.head_at == run.at && s.pictured.is_none() {
                // the head for guessing ahead reads the stretch too (a fortieth of the reading), so that the
                // reply does not wait for it after its first word
                self.gpu.head_batch(i, run.at, n);
                s.head_at += n;
            }
            s.seen.extend_from_slice(&run.ids[run.at..run.at + n]);
            run.at += n;
            if run.told == Some(run.at) {
                self.gpu.keep(i, 0);
                s.marks[0] = Some(run.at);
                run.told = None;
            }
            if run.at == last {
                self.gpu.keep(i, 1);
                s.marks[1] = Some(run.at);
            }
        }
        let rows: Vec<(usize, usize)> = self.seats.iter().enumerate().filter_map(|(i, s)| s.run.as_ref().filter(|r| !reading(r)).map(|r| (i, r.feed))).collect();
        match rows.len() {
            0 => {}
            1 => {
                let (i, p) = rows[0];
                let run = self.seats[i].run.as_ref().unwrap();
                let k = 8.min(run.job.most - run.written.min(run.job.most)).min(room().saturating_sub(p + 1));
                let alone = busy == 1 && !waiting && run.begun && k >= 2;
                // KGPU_TOP: a reply's first token is taken by the plain path, and what was likeliest there is said
                let top = !run.begun && std::env::var("KGPU_TOP").is_ok();
                if alone && self.guess && self.seats[i].guessing.wait == 0 {
                    self.pair(i);
                } else if alone && run.job.temperature <= 0.0 {
                    let w = &mut self.seats[i].guessing.wait;
                    *w = w.saturating_sub(k);
                    self.chain(i, k);
                } else {
                    let w = &mut self.seats[i].guessing.wait;
                    *w = w.saturating_sub(1);
                    self.gpu.run(|enc| self.gpu.token(enc, i, p, p, true, false));
                    if top {
                        let lg = self.gpu.logits();
                        let mx = lg.iter().fold(f32::MIN, |a, b| a.max(*b)) as f64;
                        let sum: f64 = lg.iter().map(|v| (*v as f64 - mx).exp()).sum();
                        let mut idx: Vec<usize> = (0..lg.len()).collect();
                        idx.sort_by(|a, b| lg[*b].total_cmp(&lg[*a]));
                        for t in &idx[..10] {
                            let mut piece = Vec::new();
                            self.tk.bytes(*t as u32, &mut piece);
                            eprintln!("TOP {:6} {:.5} {:?}", t, (lg[*t] as f64 - mx).exp() / sum, String::from_utf8_lossy(&piece));
                        }
                    }
                    let run = self.seats[i].run.as_mut().unwrap();
                    let nx = model::sample(self.gpu.logits(), run.job.temperature, run.job.top_p, &mut run.rng);
                    self.took(i, nx);
                }
            }
            _ => {
                self.gpu.step(&rows);
                for (row, (i, _)) in rows.iter().enumerate() {
                    let run = self.seats[*i].run.as_mut().unwrap();
                    let nx = model::sample(self.gpu.logits_of(row), run.job.temperature, run.job.top_p, &mut run.rng);
                    self.took(*i, nx);
                }
            }
        }
    }

    /// Seat `i`'s token at `feed` has been taken in, and `nx` is to follow it.
    fn took(&mut self, i: usize, nx: u32) {
        let s = &mut self.seats[i];
        let run = s.run.as_mut().unwrap();
        s.seen.push(self.gpu.toks(i)[run.feed]);
        if !run.begun {
            run.begun = true;
            run.read_s = run.t0.elapsed().as_secs_f64();
            run.t1 = Instant::now();
        }
        if stop(&self.tk, nx) {
            return finish(s, true);
        }
        if run.written >= run.job.most {
            return finish(s, false);
        }
        let on = say(run, &self.tk, nx);
        if !on || run.written >= run.job.most || run.feed + 1 >= room() {
            return finish(s, false);
        }
        self.gpu.toks(i)[run.feed + 1] = nx;
        run.feed += 1;
    }

    /// The only conversation there is, written with the head's guess: the token at `feed` and the head's guess
    /// of the next are read in one go; if the token chosen to follow the first is the guess, the one after it
    /// comes with it; if not (or the reply ends there), the guess is taken back. Every token is one the model
    /// chose, by the one-token path's own arithmetic: the words are what they are without guessing.
    fn pair(&mut self, i: usize) {
        let p = self.seats[i].run.as_ref().unwrap().feed;
        // the head catches up with what was written while it was not asked (all but the token before this
        // one in a batch; that one, if it is the only one, goes with the guess)
        let at = self.seats[i].head_at;
        if at + 1 < p {
            let mut from = at;
            while from < p {
                let n = (p - from).min(self.gpu.batch_most(from));
                self.gpu.head_batch(i, from, n);
                from += n;
            }
        }
        self.gpu.guess_pair(i, p, false, at + 1 == p, self.seats[i].wide);
        self.seats[i].head_at = p + 1;
        let guess = self.gpu.toks(i)[p + 1];
        let run = self.seats[i].run.as_mut().unwrap();
        let first = model::sample(self.gpu.logits_of(0), run.job.temperature, run.job.top_p, &mut run.rng);
        self.took(i, first);
        let right = first == guess && self.seats[i].run.is_some();
        if right {
            let run = self.seats[i].run.as_mut().unwrap();
            let second = model::sample(self.gpu.logits_of(1), run.job.temperature, run.job.top_p, &mut run.rng);
            self.took(i, second);
        } else {
            self.gpu.undo_last(i, p + 1);
        }
        self.seats[i].guessing.went(first == guess);
    }

    /// The only conversation there is, written without dice: the graphics processor writes `k` tokens, each
    /// the likeliest after the one before, before the processor looks.
    fn chain(&mut self, i: usize, k: usize) {
        let gpu = &self.gpu;
        let s = &mut self.seats[i];
        let run = s.run.as_mut().unwrap();
        let p = run.feed;
        gpu.run_kept(i, |enc| {
            for j in 0..k {
                gpu.token(enc, i, p + j, p + j, true, true);
            }
        });
        let mut on = true;
        for j in 0..k {
            s.seen.push(gpu.toks(i)[p + j]);
            let nx = gpu.toks(i)[p + j + 1];
            if stop(&self.tk, nx) {
                if j + 1 < k {
                    // it wrote on past the reply's end: back to where it was, and the reply's own tokens again
                    gpu.restore(i);
                    gpu.run(|enc| {
                        for m in 0..=j {
                            gpu.token(enc, i, p + m, p + m, false, false);
                        }
                    });
                }
                return finish(s, true);
            }
            if on {
                on = say(run, &self.tk, nx);
            }
        }
        run.feed = p + k;
        if !on || run.written >= run.job.most || run.feed + 1 >= room() {
            finish(s, false);
        }
    }
}

fn head(status: &str, kind: &str, length: Option<usize>) -> String {
    let body = match length {
        Some(n) => format!("Content-Length: {n}"),
        None => "Transfer-Encoding: chunked".to_string(),
    };
    format!("HTTP/1.1 {status}\r\nContent-Type: {kind}\r\n{body}\r\nConnection: close\r\n\r\n")
}

fn chunk(text: &str) -> Vec<u8> {
    let mut v = format!("{:x}\r\n", text.len()).into_bytes();
    v.extend_from_slice(text.as_bytes());
    v.extend_from_slice(b"\r\n");
    v
}

/// A whole request: its first line's method and path, and its body.
fn request(s: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut got = Vec::new();
    let mut buf = [0u8; 65536];
    let end = loop {
        if let Some(i) = got.windows(4).position(|w| w == b"\r\n\r\n") {
            break i;
        }
        let n = s.read(&mut buf).ok()?;
        if n == 0 || got.len() > 1 << 20 {
            return None;
        }
        got.extend_from_slice(&buf[..n]);
    };
    let top = String::from_utf8_lossy(&got[..end]).to_string();
    let length = top.lines().filter_map(|l| l.split_once(':')).find(|(k, _)| k.eq_ignore_ascii_case("content-length")).and_then(|(_, v)| v.trim().parse::<usize>().ok()).unwrap_or(0);
    if length > 16 << 20 {
        return None;
    }
    while got.len() < end + 4 + length {
        let n = s.read(&mut buf).ok()?;
        if n == 0 {
            return None;
        }
        got.extend_from_slice(&buf[..n]);
    }
    let mut first = top.lines().next().unwrap_or("").split(' ');
    let (method, path) = (first.next().unwrap_or("").to_string(), first.next().unwrap_or("").split('?').next().unwrap_or("").to_string());
    Some((method, path, got[end + 4..end + 4 + length].to_vec()))
}

/// A connection: its request read, handed to the engine's thread, and the reply written as it comes back.
fn answer(jobs: Sender<Job>, bytes: u64, s: &mut TcpStream) {
    let Some((method, path, body)) = request(s) else { return };
    let json = "application/json";
    let plain = |s: &mut TcpStream, status: &str, kind: &str, body: String| {
        let _ = s.write_all(format!("{}{}", head(status, kind, Some(body.len())), body).as_bytes());
    };
    match (method.as_str(), path.as_str()) {
        ("GET", "/") | ("HEAD", "/") => plain(s, "200 OK", "text/plain; charset=utf-8", format!("kinmetal is running: {} ({} MiB of weights on the graphics processor)\n", NAME, bytes >> 20)),
        ("GET", "/api/version") => plain(s, "200 OK", json, format!("{{\"version\":\"{}-kinmetal\"}}\n", env!("CARGO_PKG_VERSION"))),
        ("GET", "/api/tags") => plain(s, "200 OK", json, api::tags(NAME, bytes, &now())),
        ("GET", "/v1/models") => plain(s, "200 OK", json, api::models(NAME)),
        ("POST", "/api/chat") | ("POST", "/api/generate") | ("POST", "/v1/chat/completions") => {
            // no line of our own is put before a conversation that begins without one: the family's template has none
            let mut ask = match api::ask(&path, &body, "") {
                Ok(a) => a,
                Err(err) => return plain(s, "400 Bad Request", json, format!("{{\"error\":{}}}\n", quoted(&err))),
            };
            let asked = kinfer_core::json::parse(&body).unwrap_or(kinfer_core::json::Value::Null);
            let tools: Vec<kinfer_core::json::Value> = asked.get("tools").and_then(|t| t.arr()).map(|t| t.to_vec()).unwrap_or_default();
            // "raw": the prompt is the conversation already written out as the model reads it (kinfer writes it,
            // with its own handling of turns, thinking and functions): taken as it is, and the reply given as it
            // is written
            let raw = path == "/api/generate" && asked.get("raw").and_then(|r| r.bool()).unwrap_or(false);
            if raw {
                ask.prompt = asked.get("prompt").and_then(|p| p.str()).unwrap_or("").to_string();
            }
            // "parts" (with "raw"): the conversation as tokens and pictures, in order. A picture comes as the
            // file its reader's vectors were written to (32-bit floats, a cell after another, row after row),
            // how many cells it has across, and a number that tells it from other pictures.
            let mut parts = Vec::new();
            for part in asked.get("parts").and_then(|p| p.arr()).filter(|_| raw).unwrap_or(&[]) {
                if let Some(ids) = part.get("ids").and_then(|i| i.arr()) {
                    parts.push(Part::Tokens(ids.iter().filter_map(|n| n.num()).map(|n| n as u32).collect()));
                } else if let Some(pic) = part.get("picture") {
                    let num = |k: &str| pic.get(k).and_then(|n| n.num()).unwrap_or(0.0);
                    let bytes = match pic.get("file").and_then(|f| f.str()).map(std::fs::read) {
                        Some(Ok(b)) if !b.is_empty() && b.len() % 4 == 0 => b,
                        _ => return plain(s, "400 Bad Request", json, "{\"error\":\"a picture's vectors could not be read\"}\n".to_string()),
                    };
                    let vectors = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                    parts.push(Part::Picture { vectors, across: (num("across") as usize).max(1), key: num("key") as u32 });
                }
            }
            match asked.get("messages").and_then(|m| m.arr()) {
                // a conversation: the family's turns, with the functions the request declares (crate::tools)
                Some(messages) => match crate::tools::prompt(messages, &tools) {
                    Ok(p) => ask.prompt = p,
                    Err(err) => return plain(s, "400 Bad Request", json, format!("{{\"error\":{}}}\n", quoted(&err))),
                },
                // a bare prompt: every turn of the model's is written with its thinking before it; thinking is off: an empty one
                None if raw => {}
                None => ask.prompt = ask.prompt.replace("<|im_start|>assistant\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            }
            let when = now();
            // a reply that may hold an asking for a function is read whole before anything of it is sent
            let hold = !tools.is_empty();
            let (mut begun, mut said) = (false, Vec::new());
            let (out, back) = mpsc::channel();
            let gone = Arc::new(AtomicBool::new(false));
            let job = Job { prompt: std::mem::take(&mut ask.prompt), parts, most: ask.most, temperature: ask.temperature, top_p: ask.top_p, seed: ask.seed, out, gone: gone.clone() };
            if jobs.send(job).is_err() {
                return plain(s, "503 Service Unavailable", json, "{\"error\":\"the engine has stopped\"}\n".to_string());
            }
            let r = loop {
                match back.recv() {
                    Ok(Event::Piece(piece)) => {
                        if !ask.stream || hold {
                            said.extend_from_slice(&piece);
                            continue;
                        }
                        let mut sent = Vec::new();
                        if !begun {
                            begun = true;
                            sent.extend_from_slice(head("200 OK", ask.content_type(), None).as_bytes());
                        }
                        sent.extend_from_slice(&chunk(&ask.piece(NAME, &when, std::str::from_utf8(&piece).unwrap_or(""))));
                        if s.write_all(&sent).and_then(|_| s.flush()).is_err() {
                            // the client has gone: the engine is told, and stops writing for it
                            gone.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                    Ok(Event::Done(cost)) => break Ok(cost),
                    Ok(Event::Failed(err)) => break Err(err),
                    Err(_) => break Err("the engine has stopped".to_string()),
                }
            };
            let text = String::from_utf8_lossy(&said).to_string();
            let (content, calls) = if hold { crate::tools::parse(&text, &tools) } else { (text, Vec::new()) };
            let openai = ask.way == api::Way::OpenAi;
            match r {
                Err(err) if !begun => plain(s, "400 Bad Request", json, format!("{{\"error\":{}}}\n", quoted(&err))),
                Err(err) => {
                    let _ = s.write_all(&chunk(&format!("{{\"error\":{}}}\n", quoted(&err))));
                    let _ = s.write_all(b"0\r\n\r\n");
                }
                // the model asked for functions: the answer names them, in the dialect's own shape
                Ok(cost) if !calls.is_empty() => {
                    let list = crate::tools::calls_json(&calls, openai, ask.stream);
                    let said = if content.is_empty() && openai { "null".to_string() } else { quoted(&content) };
                    if !ask.stream {
                        let body = if openai {
                            format!(
                                "{{\"id\":\"chatcmpl-kinmetal\",\"object\":\"chat.completion\",\"created\":0,\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{said},\"tool_calls\":{list}}},\"finish_reason\":\"tool_calls\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n",
                                quoted(NAME), cost.asked, cost.written, cost.asked + cost.written
                            )
                        } else {
                            format!("{{\"model\":{},\"created_at\":{},\"message\":{{\"role\":\"assistant\",\"content\":{said},\"tool_calls\":{list}}},{}}}\n", quoted(NAME), quoted(&when), api::Ask::numbers(&cost))
                        };
                        return plain(s, "200 OK", json, body);
                    }
                    let _ = s.write_all(head("200 OK", ask.content_type(), None).as_bytes());
                    let piece = if openai {
                        format!(
                            "data: {{\"id\":\"chatcmpl-kinmetal\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":{said},\"tool_calls\":{list}}},\"finish_reason\":null}}]}}\n\ndata: {{\"id\":\"chatcmpl-kinmetal\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]}}\n\ndata: [DONE]\n\n",
                            quoted(NAME), quoted(NAME)
                        )
                    } else {
                        format!("{{\"model\":{},\"created_at\":{},\"message\":{{\"role\":\"assistant\",\"content\":{said},\"tool_calls\":{list}}},\"done\":false}}\n{}", quoted(NAME), quoted(&when), ask.last(NAME, &when, &cost))
                    };
                    let _ = s.write_all(&chunk(&piece));
                    let _ = s.write_all(b"0\r\n\r\n");
                }
                Ok(cost) if ask.stream => {
                    if !begun {
                        let _ = s.write_all(head("200 OK", ask.content_type(), None).as_bytes());
                    }
                    if hold && !content.is_empty() {
                        let _ = s.write_all(&chunk(&ask.piece(NAME, &when, &content)));
                    }
                    let _ = s.write_all(&chunk(&ask.last(NAME, &when, &cost)));
                    let _ = s.write_all(b"0\r\n\r\n");
                }
                Ok(cost) => plain(s, "200 OK", json, ask.whole(NAME, &when, &content, &cost)),
            }
        }
        _ => plain(s, "404 Not Found", json, format!("{{\"error\":{}}}\n", quoted(&format!("no such place: {} {}", method, path)))),
    }
}

pub fn serve(path: &str, port: u16) {
    let t = Instant::now();
    let file = crate::map(path);
    let g = Gguf::parse(file).expect("gguf");
    let tk = tok::Tokenizer::load(&g).expect("tokenizer");
    let seats = std::env::var("KGPU_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4).clamp(1, TOGETHER);
    let gpu = Ornith::load(&g, context(), seats);
    let bytes = gpu.bytes as u64;
    // once through each way of working, so that the first request does not pay for what is made at first use
    for i in 0..seats {
        gpu.toks(i)[0] = tk.id("<|im_start|>").unwrap_or(0);
        gpu.toks(i)[1] = gpu.toks(i)[0];
    }
    let first = gpu.toks(0)[0];
    let warm = 2032.min(gpu.batch_most(0));
    gpu.toks(0)[..warm + 1].fill(first);
    gpu.batch(0, 0, 0, warm, false);
    gpu.run(|enc| gpu.token(enc, 0, 1, 1, true, true));
    if seats > 1 {
        gpu.step(&(0..seats).map(|i| (i, 0)).collect::<Vec<_>>());
    }
    for i in 0..seats {
        for m in 0..crate::ornith_gpu::MARKS {
            gpu.keep(i, m);
        }
        gpu.reset(i);
    }
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1) | 1;
    if std::env::var("KINMETAL_STDIN").is_ok() {
        // started by kinfer: it holds the other end of our standard input, and when that closes (kinfer has
        // ended, however it ended) this process ends too
        std::thread::spawn(|| {
            let mut buf = [0u8; 64];
            while matches!(std::io::stdin().read(&mut buf), Ok(n) if n > 0) {}
            std::process::exit(0);
        });
    }
    let guess = gpu.guesses() && std::env::var("KGPU_GUESS").map_or(true, |v| v != "0");
    let mut e = Engine { gpu, tk, seats: (0..seats).map(|_| Seat::default()).collect(), count: 0, seed, guess };
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap_or_else(|err| panic!("port {port}: {err}"));
    let reads = match (e.gpu.tensor, e.gpu.half) {
        (true, true) => "questions read with 16-bit matrix products",
        (true, false) => "questions read with 32-bit matrix products",
        _ => "questions read the older way",
    };
    eprintln!("kinmetal: {} ready after {:.1} s, {:.1} GiB of weights on the graphics processor, {} conversations at once, {}; listening on 127.0.0.1:{}", NAME, t.elapsed().as_secs_f64(), bytes as f64 / 1073741824.0, seats, reads, port);
    let (jobs, asked) = mpsc::channel::<Job>();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            if let Ok(mut s) = stream {
                let jobs = jobs.clone();
                std::thread::spawn(move || {
                    let _ = s.set_nodelay(true);
                    answer(jobs, bytes, &mut s);
                });
            }
        }
    });
    // this thread holds the engine: requests come to it, and it shares the graphics processor out among them
    let mut waiting: VecDeque<Job> = VecDeque::new();
    loop {
        if waiting.is_empty() && e.seats.iter().all(|s| s.run.is_none()) {
            match asked.recv() {
                Ok(job) => waiting.push_back(job),
                Err(_) => return,
            }
        }
        while let Ok(job) = asked.try_recv() {
            waiting.push_back(job);
        }
        while let Some(job) = waiting.pop_front() {
            if let Some(back) = e.seat(job) {
                waiting.push_front(back);
                break;
            }
        }
        e.round(!waiting.is_empty());
    }
}
