//! The machine's port 80: requests taken off the sockets and answered — kinfer's conversations in the
//! two ways clients ask for them (Ollama's /api/chat and /api/generate, OpenAI's /v1/chat/completions),
//! and the few questions a client asks first (which models, which version).
use crate::net::{Stack, PORT};
use crate::{mmio, Machine, SYSTEM};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use kinfer_core::api;
use kinfer_core::json::quoted;
use smoltcp::iface::SocketHandle;

pub struct Server {
    /// what has come in on each socket so far
    got: Vec<Vec<u8>>,
    model_bytes: u64,
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// The date and time, from the machine's clock chip (a PL031 at 0x0901_0000: seconds since 1970).
fn now() -> String {
    api::when(mmio::r32(0x0901_0000) as u64)
}

fn head(status: &str, kind: &str, length: Option<usize>) -> String {
    let how = match length {
        Some(n) => format!("Content-Length: {}", n),
        None => String::from("Transfer-Encoding: chunked"),
    };
    format!("HTTP/1.1 {}\r\nContent-Type: {}\r\n{}\r\nConnection: close\r\n\r\n", status, kind, how)
}

/// One piece of an answer sent piece by piece.
fn chunk(data: &str) -> Vec<u8> {
    let mut v = format!("{:x}\r\n", data.len()).into_bytes();
    v.extend_from_slice(data.as_bytes());
    v.extend_from_slice(b"\r\n");
    v
}

impl Server {
    pub fn new(model_bytes: u64) -> Server {
        Server { got: Vec::new(), model_bytes }
    }

    /// Look at every socket once. True when something was done.
    pub fn step(&mut self, net: &mut Stack, mc: &mut Machine) -> bool {
        let handles = net.handles.clone();
        self.got.resize(handles.len(), Vec::new());
        let mut did = false;
        for (i, h) in handles.into_iter().enumerate() {
            let s = net.socket(h);
            if !s.is_open() {
                self.got[i].clear();
                let _ = s.listen(PORT);
                continue;
            }
            if s.can_recv() {
                let got = &mut self.got[i];
                let _ = s.recv(|b| {
                    got.extend_from_slice(b);
                    (b.len(), ())
                });
                did = true;
            }
            // a whole request: its head, and as much after it as the head says
            let Some(end) = find(&self.got[i], b"\r\n\r\n") else {
                if net.socket(h).state() == smoltcp::socket::tcp::State::CloseWait {
                    net.socket(h).close(); // the other side closed without asking anything whole
                }
                continue;
            };
            let text = core::str::from_utf8(&self.got[i][..end]).unwrap_or("");
            let length = text
                .lines()
                .filter_map(|l| l.split_once(':'))
                .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, v)| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if length > 4 << 20 {
                net.send(h, format!("{}{{\"error\":\"too much\"}}\n", head("413 Payload Too Large", "application/json", Some(21))).as_bytes());
                net.socket(h).close();
                continue;
            }
            if self.got[i].len() < end + 4 + length {
                continue;
            }
            let request = core::mem::take(&mut self.got[i]);
            self.answer(net, h, mc, &request[..end], &request[end + 4..end + 4 + length]);
            net.socket(h).close();
            net.poll();
            did = true;
        }
        did
    }

    fn answer(&mut self, net: &mut Stack, h: SocketHandle, mc: &mut Machine, top: &[u8], body: &[u8]) {
        let top = core::str::from_utf8(top).unwrap_or("");
        let mut first = top.lines().next().unwrap_or("").split(' ');
        let (method, path) = (first.next().unwrap_or(""), first.next().unwrap_or(""));
        let path = path.split('?').next().unwrap_or("");
        let plain = |net: &mut Stack, status: &str, kind: &str, body: String| {
            net.send(h, format!("{}{}", head(status, kind, Some(body.len())), body).as_bytes());
        };
        let json = "application/json";
        match (method, path) {
            ("GET", "/") | ("HEAD", "/") => plain(net, "200 OK", "text/plain; charset=utf-8", format!("kinfer-bare is running: {} ({} MiB)\n", mc.tag, self.model_bytes >> 20)),
            ("GET", "/api/version") => plain(net, "200 OK", json, format!("{{\"version\":\"{}-bare\"}}\n", env!("CARGO_PKG_VERSION"))),
            ("GET", "/api/tags") => plain(net, "200 OK", json, api::tags(&mc.tag, self.model_bytes, &now())),
            ("GET", "/v1/models") => plain(net, "200 OK", json, api::models(&mc.tag)),
            ("POST", "/api/chat") | ("POST", "/api/generate") | ("POST", "/v1/chat/completions") => {
                let ask = match api::ask(path, body, SYSTEM) {
                    Ok(a) => a,
                    Err(e) => return plain(net, "400 Bad Request", json, format!("{{\"error\":{}}}\n", quoted(&e))),
                };
                if let Some(seed) = ask.seed {
                    mc.rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                }
                let (tag, when) = (mc.tag.clone(), now());
                let (mut begun, mut said) = (false, Vec::new());
                let r = mc.reply(&ask.prompt, ask.most, ask.temperature, ask.top_p, |piece| {
                    if !ask.stream {
                        said.extend_from_slice(piece);
                        return true;
                    }
                    if !begun {
                        begun = true;
                        if !net.send(h, head("200 OK", ask.content_type(), None).as_bytes()) {
                            return false;
                        }
                    }
                    net.send(h, &chunk(&ask.piece(&tag, &when, core::str::from_utf8(piece).unwrap_or(""))))
                });
                match r {
                    Err(e) if !begun => plain(net, "400 Bad Request", json, format!("{{\"error\":{}}}\n", quoted(e))),
                    Err(e) => {
                        net.send(h, &chunk(&format!("{{\"error\":{}}}\n", quoted(e))));
                        net.send(h, b"0\r\n\r\n");
                    }
                    Ok(cost) if ask.stream => {
                        if !begun {
                            net.send(h, head("200 OK", ask.content_type(), None).as_bytes());
                        }
                        net.send(h, &chunk(&ask.last(&tag, &when, &cost)));
                        net.send(h, b"0\r\n\r\n");
                    }
                    Ok(cost) => plain(net, "200 OK", json, ask.whole(&tag, &when, core::str::from_utf8(&said).unwrap_or(""), &cost)),
                }
            }
            _ => plain(net, "404 Not Found", json, format!("{{\"error\":{}}}\n", quoted(&format!("no such place: {} {}", method, path)))),
        }
    }
}
