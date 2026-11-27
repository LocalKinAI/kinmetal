//! JSON, as much as a request needs: read into a tree, and strings written out with their escapes.
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Value>),
    Obj(Vec<(String, Value)>),
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Obj(o) => o.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn num(&self) -> Option<f64> {
        match self {
            Value::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

struct P<'a> {
    b: &'a [u8],
    at: usize,
    depth: usize,
}

type R<T> = Result<T, &'static str>;

impl P<'_> {
    fn space(&mut self) {
        while self.at < self.b.len() && matches!(self.b[self.at], b' ' | b'\n' | b'\r' | b'\t') {
            self.at += 1;
        }
    }
    fn word(&mut self, w: &[u8], v: Value) -> R<Value> {
        if self.b[self.at..].starts_with(w) {
            self.at += w.len();
            Ok(v)
        } else {
            Err("json: a word that is none of true, false, null")
        }
    }
    fn hex4(&mut self) -> R<u32> {
        let h = self.b.get(self.at..self.at + 4).ok_or("json: a \\u cut short")?;
        self.at += 4;
        u32::from_str_radix(core::str::from_utf8(h).map_err(|_| "json: a \\u that is not hex")?, 16).map_err(|_| "json: a \\u that is not hex")
    }
    fn string(&mut self) -> R<String> {
        self.at += 1;
        let mut out = Vec::new();
        loop {
            let c = *self.b.get(self.at).ok_or("json: a string that does not end")?;
            self.at += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = *self.b.get(self.at).ok_or("json: a string that does not end")?;
                    self.at += 1;
                    match e {
                        b'n' => out.push(b'\n'),
                        b't' => out.push(b'\t'),
                        b'r' => out.push(b'\r'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'u' => {
                            let mut cp = self.hex4()?;
                            if (0xD800..0xDC00).contains(&cp) && self.b[self.at..].starts_with(b"\\u") {
                                self.at += 2;
                                let lo = self.hex4()?;
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo.wrapping_sub(0xDC00) & 0x3ff);
                            }
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(char::from_u32(cp).unwrap_or('\u{fffd}').encode_utf8(&mut buf).as_bytes());
                        }
                        other => out.push(other),
                    }
                }
                _ => out.push(c),
            }
        }
        String::from_utf8(out).map_err(|_| "json: a string that is not UTF-8")
    }
    fn value(&mut self) -> R<Value> {
        self.space();
        let c = *self.b.get(self.at).ok_or("json: ends early")?;
        match c {
            b'{' | b'[' => {
                self.depth += 1;
                if self.depth > 64 {
                    return Err("json: nested too deep");
                }
                self.at += 1;
                let (mut obj, mut arr) = (Vec::new(), Vec::new());
                let close = if c == b'{' { b'}' } else { b']' };
                loop {
                    self.space();
                    if self.b.get(self.at) == Some(&close) {
                        self.at += 1;
                        break;
                    }
                    if c == b'{' {
                        if self.b.get(self.at) != Some(&b'"') {
                            return Err("json: a name was expected");
                        }
                        let k = self.string()?;
                        self.space();
                        if self.b.get(self.at) != Some(&b':') {
                            return Err("json: a colon was expected");
                        }
                        self.at += 1;
                        obj.push((k, self.value()?));
                    } else {
                        arr.push(self.value()?);
                    }
                    self.space();
                    match self.b.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(x) if *x == close => {}
                        _ => return Err("json: a comma or a close was expected"),
                    }
                }
                self.depth -= 1;
                Ok(if c == b'{' { Value::Obj(obj) } else { Value::Arr(arr) })
            }
            b'"' => Ok(Value::Str(self.string()?)),
            b't' => self.word(b"true", Value::Bool(true)),
            b'f' => self.word(b"false", Value::Bool(false)),
            b'n' => self.word(b"null", Value::Null),
            _ => {
                let from = self.at;
                while self.at < self.b.len() && matches!(self.b[self.at], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.at += 1;
                }
                core::str::from_utf8(&self.b[from..self.at]).ok().and_then(|s| s.parse().ok()).map(Value::Num).ok_or("json: not a value")
            }
        }
    }
}

pub fn parse(b: &[u8]) -> R<Value> {
    let mut p = P { b, at: 0, depth: 0 };
    let v = p.value()?;
    p.space();
    if p.at != b.len() {
        return Err("json: something after the value");
    }
    Ok(v)
}

/// `s` as a JSON string, quotes and all, added to `out`.
pub fn quote(s: &str, out: &mut String) {
    use core::fmt::Write;
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    quote(s, &mut out);
    out
}
