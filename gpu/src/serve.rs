//! Ornith on our graphics-processor engine, kept loaded and answering requests as kinfer's clients make them
//! (Ollama's /api/chat and /api/generate, OpenAI's /v1/chat/completions; whole replies or streamed).
//!   kgpu <model.gguf> serve [port, default 11598]        on 127.0.0.1 only
//! One conversation at a time, text only, thinking off, at most 2,048 tokens kept. The requests are read with
//! the same code kinfer-bare's kernel uses (kinfer_core::api).
use crate::ornith_batch::BATCH;
use crate::ornith_gpu::Ornith;
use kinfer_core::api::{self, Cost};
use kinfer_core::gguf::Gguf;
use kinfer_core::json::quoted;
use kinfer_core::{model, tok};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Instant;

const CONTEXT: usize = 2048;
const NAME: &str = "ornith-1.5:35b";

struct Engine<'a> {
    gpu: Ornith,
    tk: tok::Tokenizer<'a>,
    /// the tokens the engine has taken in, in order: a request that begins with all of them is read from there on
    seen: Vec<u32>,
    rng: u64,
    bytes: u64,
}

fn now() -> String {
    api::when(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0))
}

impl Engine<'_> {
    /// Continue `prompt` by at most `most` tokens; every whole piece of text goes to `out` as it is written
    /// (false from it stops the reply).
    fn reply(&mut self, prompt: &str, most: usize, temperature: f32, top_p: f32, mut out: impl FnMut(&[u8]) -> bool) -> Result<Cost, String> {
        let ids = self.tk.encode(prompt);
        if ids.is_empty() {
            return Err("nothing to continue".into());
        }
        if ids.len() + 16 > CONTEXT {
            return Err(format!("the conversation is {} tokens: this engine keeps {} at most", ids.len(), CONTEXT));
        }
        let t0 = Instant::now();
        // what a state layer has kept cannot be taken back: a request that does not go on from everything
        // taken in so far is read from its beginning
        let mut same = 0;
        while same < ids.len() && same < self.seen.len() && self.seen[same] == ids[same] {
            same += 1;
        }
        if same < self.seen.len() || same >= ids.len() {
            self.gpu.reset();
            self.seen.clear();
            same = 0;
        }
        let last = ids.len() - 1;
        self.gpu.toks()[same..ids.len()].copy_from_slice(&ids[same..]);
        let mut at = same;
        while at < last {
            let n = (last - at).min(BATCH);
            self.gpu.batch(at, at, n, false);
            at += n;
        }
        // the likeliest token is picked on the graphics processor when no dice are wanted
        let greedy = temperature <= 0.0;
        self.gpu.run(|enc| self.gpu.token(enc, last, last, true, greedy));
        self.seen.extend_from_slice(&ids[same..]);
        let read_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let room = CONTEXT - 12;
        let stop = |id: u32, tk: &tok::Tokenizer| Some(id) == tk.eos || tk.is_mark(id);
        let (mut written, mut ended, mut bytes, mut go) = (0usize, false, Vec::new(), true);
        let mut say = |id: u32, tk: &tok::Tokenizer, bytes: &mut Vec<u8>| -> bool {
            tk.bytes(id, bytes);
            // whole characters only: one may be split between two tokens
            let whole = match std::str::from_utf8(bytes) {
                Ok(_) => bytes.len(),
                Err(e) => e.valid_up_to(),
            };
            let on = whole == 0 || out(&bytes[..whole]);
            bytes.drain(..whole);
            on
        };
        let mut pos = ids.len();
        if greedy {
            // the graphics processor writes up to 8 tokens before the processor looks; the first of them is
            // already at the place after the question
            'all: while written < most && pos < room && go {
                if stop(self.gpu.toks()[pos], &self.tk) {
                    ended = true;
                    break;
                }
                let k = 8.min(most - written).min(room - pos);
                self.gpu.run(|enc| {
                    for i in 0..k {
                        self.gpu.token(enc, pos + i, pos + i, true, true);
                    }
                });
                for i in 0..k {
                    let id = self.gpu.toks()[pos + i];
                    if stop(id, &self.tk) {
                        // it went on past its own end: what it kept is no longer this conversation
                        ended = true;
                        self.seen.clear();
                        self.seen.push(u32::MAX);
                        break 'all;
                    }
                    written += 1;
                    self.seen.push(id);
                    go = say(id, &self.tk, &mut bytes);
                }
                pos += k;
            }
        } else {
            while written < most && pos < room && go {
                let next = model::sample(self.gpu.logits(), temperature, top_p, &mut self.rng);
                if stop(next, &self.tk) {
                    ended = true;
                    break;
                }
                written += 1;
                go = say(next, &self.tk, &mut bytes);
                self.gpu.toks()[pos] = next;
                self.gpu.run(|enc| self.gpu.token(enc, pos, pos, true, false));
                self.seen.push(next);
                pos += 1;
            }
        }
        Ok(Cost { asked: ids.len(), read: ids.len() - same, read_s, written, written_s: t1.elapsed().as_secs_f64(), ended })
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

fn answer(e: &mut Engine, s: &mut TcpStream) {
    let Some((method, path, body)) = request(s) else { return };
    let json = "application/json";
    let plain = |s: &mut TcpStream, status: &str, kind: &str, body: String| {
        let _ = s.write_all(format!("{}{}", head(status, kind, Some(body.len())), body).as_bytes());
    };
    match (method.as_str(), path.as_str()) {
        ("GET", "/") | ("HEAD", "/") => plain(s, "200 OK", "text/plain; charset=utf-8", format!("kgpu is running: {} ({} MiB of weights on the graphics processor)\n", NAME, e.bytes >> 20)),
        ("GET", "/api/version") => plain(s, "200 OK", json, format!("{{\"version\":\"{}-kgpu\"}}\n", env!("CARGO_PKG_VERSION"))),
        ("GET", "/api/tags") => plain(s, "200 OK", json, api::tags(NAME, e.bytes, &now())),
        ("GET", "/v1/models") => plain(s, "200 OK", json, api::models(NAME)),
        ("POST", "/api/chat") | ("POST", "/api/generate") | ("POST", "/v1/chat/completions") => {
            // no line of our own is put before a conversation that begins without one: the family's template has none
            let mut ask = match api::ask(&path, &body, "") {
                Ok(a) => a,
                Err(err) => return plain(s, "400 Bad Request", json, format!("{{\"error\":{}}}\n", quoted(&err))),
            };
            // the family writes every turn of the model's with its thinking before it; thinking is off here: an empty one
            ask.prompt = ask.prompt.replace("<|im_start|>assistant\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n");
            if let Some(seed) = ask.seed {
                e.rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            }
            let when = now();
            let (mut begun, mut said) = (false, Vec::new());
            let r = e.reply(&ask.prompt, ask.most, ask.temperature, ask.top_p, |piece| {
                if !ask.stream {
                    said.extend_from_slice(piece);
                    return true;
                }
                if !begun {
                    begun = true;
                    if s.write_all(head("200 OK", ask.content_type(), None).as_bytes()).is_err() {
                        return false;
                    }
                }
                s.write_all(&chunk(&ask.piece(NAME, &when, std::str::from_utf8(piece).unwrap_or("")))).and_then(|_| s.flush()).is_ok()
            });
            match r {
                Err(err) if !begun => plain(s, "400 Bad Request", json, format!("{{\"error\":{}}}\n", quoted(&err))),
                Err(err) => {
                    let _ = s.write_all(&chunk(&format!("{{\"error\":{}}}\n", quoted(&err))));
                    let _ = s.write_all(b"0\r\n\r\n");
                }
                Ok(cost) if ask.stream => {
                    if !begun {
                        let _ = s.write_all(head("200 OK", ask.content_type(), None).as_bytes());
                    }
                    let _ = s.write_all(&chunk(&ask.last(NAME, &when, &cost)));
                    let _ = s.write_all(b"0\r\n\r\n");
                }
                Ok(cost) => plain(s, "200 OK", json, ask.whole(NAME, &when, std::str::from_utf8(&said).unwrap_or(""), &cost)),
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
    let gpu = Ornith::load(&g, CONTEXT);
    let bytes = gpu.bytes as u64;
    // once through, so that the first request does not pay for what is made at first use
    gpu.toks()[0] = tk.id("<|im_start|>").unwrap_or(0);
    gpu.batch(0, 0, 1, false);
    gpu.run(|enc| gpu.token(enc, 1, 0, true, true));
    gpu.reset();
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1) | 1;
    let mut e = Engine { gpu, tk, seen: Vec::new(), rng: seed, bytes };
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap_or_else(|err| panic!("port {port}: {err}"));
    eprintln!("kgpu: {} ready after {:.1} s, {:.1} GiB of weights on the graphics processor; listening on 127.0.0.1:{}", NAME, t.elapsed().as_secs_f64(), bytes as f64 / 1073741824.0, port);
    for stream in listener.incoming() {
        if let Ok(mut s) = stream {
            let _ = s.set_nodelay(true);
            answer(&mut e, &mut s);
        }
    }
}
