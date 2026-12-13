//! The tokenizer: byte-level BPE as GPT-2 has it (GGUF's "gpt2"), with the splitting of text that the
//! model's family asks for before the merging. Text to token numbers, and back.
use crate::gguf::Gguf;
use crate::uni::{letter, mark, number};
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, PartialEq)]
enum Pre {
    /// every digit by itself, then GPT-2's words
    Smollm,
    /// GPT-2's words
    Gpt2,
    /// Qwen's words: letters with the one character before them, every digit by itself, marks with
    /// the line ends after them, line ends with the blanks before them
    Qwen2,
    /// the same with the marks that go with letters (accents written apart, vowel signs) counted as letters
    Qwen35,
}

pub struct Tokenizer<'a> {
    pub tokens: Vec<&'a str>,
    kinds: Vec<i32>,
    ids: BTreeMap<&'a str, u32>,
    ranks: BTreeMap<(&'a str, &'a str), u32>,
    /// tokens found in text as they are written (<|im_start|> ...), the longest first
    special: Vec<u32>,
    pre: Pre,
    /// a word that is a token whole is taken as that token, its pairs never joined (llama.cpp's ignore_merges:
    /// Qwen4's "qwen4")
    whole_words: bool,
    enc: [char; 256],
    dec: BTreeMap<char, u8>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
}

const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;

fn other(c: char) -> bool {
    !c.is_whitespace() && !letter(c) && !number(c)
}

/// How many characters GPT-2's word pattern takes at `i` (0: none):
/// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)  and, with `tail`, |\s+
fn word_at(c: &[char], i: usize, tail: bool) -> usize {
    let n = c.len();
    if c[i] == '\'' && i + 1 < n {
        for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
            let s: Vec<char> = suffix.chars().collect();
            if i + 1 + s.len() <= n && c[i + 1..i + 1 + s.len()] == s[..] {
                return 1 + s.len();
            }
        }
    }
    let lead = if c[i] == ' ' { 1 } else { 0 };
    for class in [letter as fn(char) -> bool, number, other] {
        // with the space before it, then (the pattern's second try) without
        for skip in [lead, 0] {
            let mut j = i + skip;
            while j < n && class(c[j]) {
                j += 1;
            }
            if j > i + skip {
                return j - i;
            }
            if lead == 0 {
                break;
            }
        }
    }
    let mut j = i;
    while j < n && c[j].is_whitespace() {
        j += 1;
    }
    let run = j - i;
    if run > 0 {
        if j == n || tail {
            return run;
        }
        if run >= 2 {
            return run - 1;
        }
    }
    0
}

/// How many characters Qwen's word pattern takes at `i` (always at least one):
/// '[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD] | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
/// |  ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
fn qwen_at(c: &[char], i: usize, marks: bool) -> usize {
    let n = c.len();
    let lettered = |ch: char| letter(ch) || (marks && mark(ch));
    let other = |ch: char| other(ch) && !(marks && mark(ch));
    let line_end = |ch: char| ch == '\r' || ch == '\n';
    if c[i] == '\'' {
        for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
            let k = suffix.len();
            if i + 1 + k <= n && c[i + 1..i + 1 + k].iter().zip(suffix.chars()).all(|(a, b)| a.to_ascii_lowercase() == b) {
                return 1 + k;
            }
        }
    }
    // letters, with one character before them that is neither a line end, a letter nor a number
    let lead = if !line_end(c[i]) && !letter(c[i]) && !number(c[i]) && i + 1 < n && lettered(c[i + 1]) { 1 } else { 0 };
    let mut j = i + lead;
    while j < n && lettered(c[j]) {
        j += 1;
    }
    if j > i + lead {
        return j - i;
    }
    if number(c[i]) {
        return 1;
    }
    // marks (with a space before them), and the line ends after them
    let lead = if c[i] == ' ' && i + 1 < n && other(c[i + 1]) { 1 } else { 0 };
    let mut j = i + lead;
    while j < n && other(c[j]) {
        j += 1;
    }
    if j > i + lead {
        while j < n && line_end(c[j]) {
            j += 1;
        }
        return j - i;
    }
    // blanks: up to the last line end among them; else all but the last of them when more text
    // follows (the last goes with what follows); else all
    let mut j = i;
    let mut last_end = None;
    while j < n && c[j].is_whitespace() {
        if line_end(c[j]) {
            last_end = Some(j);
        }
        j += 1;
    }
    if let Some(e) = last_end {
        return e + 1 - i;
    }
    let run = j - i;
    if j < n && run >= 2 {
        return run - 1;
    }
    run.max(1)
}

/// GPT-2's words over c[from..to]; what the pattern passes over between two words is a piece too.
fn words(c: &[char], from: usize, to: usize, tail: bool, out: &mut Vec<(usize, usize)>) {
    let part = &c[from..to];
    let (mut i, mut gap) = (0, None);
    while i < part.len() {
        let m = word_at(part, i, tail);
        if m == 0 {
            gap.get_or_insert(i);
            i += 1;
            continue;
        }
        if let Some(g) = gap.take() {
            out.push((from + g, from + i));
        }
        out.push((from + i, from + i + m));
        i += m;
    }
    if let Some(g) = gap {
        out.push((from + g, to));
    }
}

impl<'a> Tokenizer<'a> {
    pub fn load(g: &Gguf<'a>) -> Result<Tokenizer<'a>, &'static str> {
        if g.str("tokenizer.ggml.model") != Some("gpt2") {
            return Err("tokenizer: only the BPE kind (gpt2) is read by this build");
        }
        let pre = match g.str("tokenizer.ggml.pre") {
            Some("smollm") => Pre::Smollm,
            Some("qwen2") => Pre::Qwen2,
            Some("qwen35") | Some("qwen4") => Pre::Qwen35,
            Some("gpt-2") | Some("default") | None => Pre::Gpt2,
            _ => return Err("tokenizer: this family's way of splitting text is not in this build"),
        };
        let tokens = g.get("tokenizer.ggml.tokens").and_then(|v| v.strs()).ok_or("tokenizer: no tokens")?;
        let kinds = g.get("tokenizer.ggml.token_type").and_then(|v| v.i32s()).unwrap_or_default();
        let merges = g.get("tokenizer.ggml.merges").and_then(|v| v.strs()).ok_or("tokenizer: no merges")?;
        let mut ids = BTreeMap::new();
        for (i, t) in tokens.iter().enumerate() {
            ids.entry(*t).or_insert(i as u32);
        }
        let mut ranks = BTreeMap::new();
        for (i, m) in merges.iter().enumerate() {
            if let Some((l, r)) = m.split_once(' ') {
                ranks.entry((l, r)).or_insert(i as u32);
            }
        }
        let mut special: Vec<u32> = (0..tokens.len() as u32)
            .filter(|&i| matches!(kinds.get(i as usize), Some(&CONTROL) | Some(&USER_DEFINED)) && !tokens[i as usize].is_empty())
            .collect();
        special.sort_by(|a, b| tokens[*b as usize].len().cmp(&tokens[*a as usize].len()).then(a.cmp(b)));
        // GPT-2's letters for bytes: a byte that prints stands for itself, the others for 256 and up
        let mut enc = ['\0'; 256];
        let mut dec = BTreeMap::new();
        let mut next = 256u32;
        for b in 0..256u32 {
            let own = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            let c = char::from_u32(if own { b } else { next }).unwrap();
            if !own {
                next += 1;
            }
            enc[b as usize] = c;
            dec.insert(c, b as u8);
        }
        let id = |k: &str| g.uint(k).map(|v| v as u32).filter(|&v| (v as usize) < tokens.len());
        Ok(Tokenizer {
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            add_bos: g.bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
            tokens,
            kinds,
            ids,
            ranks,
            special,
            pre,
            whole_words: g.str("tokenizer.ggml.pre") == Some("qwen4"),
            enc,
            dec,
        })
    }

    pub fn id(&self, text: &str) -> Option<u32> {
        self.ids.get(text).copied()
    }

    /// Whether the token is one of the model's own marks (not text).
    pub fn is_mark(&self, id: u32) -> bool {
        matches!(self.kinds.get(id as usize), Some(&CONTROL))
    }

    /// Text to tokens. The model's marks written out in the text (<|im_start|>) are taken as the marks.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.add_bos {
            out.extend(self.bos);
        }
        let b = text.as_bytes();
        let (mut i, mut plain) = (0, 0);
        while i < b.len() {
            let hit = if text.is_char_boundary(i) {
                self.special.iter().copied().find(|&s| b[i..].starts_with(self.tokens[s as usize].as_bytes()))
            } else {
                None
            };
            match hit {
                Some(s) => {
                    self.plain(&text[plain..i], &mut out);
                    out.push(s);
                    i += self.tokens[s as usize].len();
                    plain = i;
                }
                None => i += 1,
            }
        }
        self.plain(&text[plain..], &mut out);
        out
    }

    fn plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let c: Vec<char> = text.chars().collect();
        let mut pieces = Vec::new();
        match self.pre {
            Pre::Gpt2 => words(&c, 0, c.len(), true, &mut pieces),
            Pre::Qwen2 | Pre::Qwen35 => {
                let mut i = 0;
                while i < c.len() {
                    let m = qwen_at(&c, i, self.pre == Pre::Qwen35);
                    pieces.push((i, i + m));
                    i += m;
                }
            }
            Pre::Smollm => {
                let mut from = 0;
                for i in 0..c.len() {
                    if number(c[i]) {
                        if i > from {
                            words(&c, from, i, false, &mut pieces);
                        }
                        pieces.push((i, i + 1));
                        from = i + 1;
                    }
                }
                if from < c.len() {
                    words(&c, from, c.len(), false, &mut pieces);
                }
            }
        }
        let mut word = String::new();
        for (a, z) in pieces {
            word.clear();
            word.extend(&c[a..z]);
            self.bpe(&word, out);
        }
    }

    /// One word: its bytes as GPT-2's letters, then the pair that was learned earliest joined, again and
    /// again, until no pair left is one that was learned.
    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        let mut text = String::with_capacity(word.len() * 2);
        let mut sym: Vec<(usize, usize)> = Vec::with_capacity(word.len());
        for b in word.bytes() {
            let from = text.len();
            text.push(self.enc[b as usize]);
            sym.push((from, text.len()));
        }
        if self.whole_words {
            if let Some(&id) = self.ids.get(text.as_str()) {
                out.push(id);
                return;
            }
        }
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..sym.len().saturating_sub(1) {
                let pair = (&text[sym[i].0..sym[i].1], &text[sym[i + 1].0..sym[i + 1].1]);
                if let Some(&rank) = self.ranks.get(&pair) {
                    if best.map_or(true, |(r, _)| rank < r) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            sym[i].1 = sym[i + 1].1;
            sym.remove(i + 1);
        }
        for (a, z) in sym {
            match self.ids.get(&text[a..z]) {
                Some(&id) => out.push(id),
                None => {
                    let mut buf = [0u8; 4];
                    for ch in text[a..z].chars() {
                        if let Some(&id) = self.ids.get(&*ch.encode_utf8(&mut buf)) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// The bytes a token stands for, added to `out` (a character may be split between two tokens).
    pub fn bytes(&self, id: u32, out: &mut Vec<u8>) {
        let Some(t) = self.tokens.get(id as usize) else { return };
        if matches!(self.kinds.get(id as usize), Some(&CONTROL) | Some(&USER_DEFINED)) {
            out.extend_from_slice(t.as_bytes());
            return;
        }
        for ch in t.chars() {
            match self.dec.get(&ch) {
                Some(&b) => out.push(b),
                None => {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
    }
}

/// The front of a reply's bytes that makes whole characters, taken out of `bytes`; a character split
/// between tokens stays behind for the next token. Bytes that can never make a character (a model may
/// write a broken sequence) go out as U+FFFD: kept, they would hold back the rest of the reply for good.
pub fn whole(bytes: &mut Vec<u8>) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        match core::str::from_utf8(bytes) {
            Ok(_) => {
                out.append(bytes);
                return out;
            }
            Err(e) => {
                out.extend(bytes.drain(..e.valid_up_to()));
                match e.error_len() {
                    None => return out,
                    Some(n) => {
                        bytes.drain(..n);
                        out.extend_from_slice("\u{FFFD}".as_bytes());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod whole_tests {
    extern crate std;
    use super::whole;
    use alloc::string::String;
    use alloc::vec;

    #[test]
    fn split_character_waits_for_its_end() {
        let mut b = "ab".as_bytes().to_vec();
        b.extend_from_slice(&"\u{0261}".as_bytes()[..1]);
        assert_eq!(whole(&mut b), b"ab");
        b.extend_from_slice(&"\u{0261}".as_bytes()[1..]);
        assert_eq!(whole(&mut b), "\u{0261}".as_bytes());
        assert!(b.is_empty());
    }

    #[test]
    fn broken_bytes_do_not_hold_the_rest() {
        // a lead byte followed by a character that cannot continue it, then more text
        let mut b = vec![0xC9];
        b.extend_from_slice("x\u{64e2}y".as_bytes());
        assert_eq!(String::from_utf8(whole(&mut b)).unwrap(), "\u{FFFD}x\u{64e2}y");
        assert!(b.is_empty());
        let mut b = vec![0xA1, b'o', b'k'];
        assert_eq!(String::from_utf8(whole(&mut b)).unwrap(), "\u{FFFD}ok");
    }
}

/// A conversation as the ChatML models are given it, ending where the model's own turn begins.
pub fn chatml(system: Option<&str>, turns: &[(&str, &str)]) -> String {
    let mut s = String::new();
    if let Some(sys) = system {
        s.push_str("<|im_start|>system\n");
        s.push_str(sys);
        s.push_str("<|im_end|>\n");
    }
    for (role, text) in turns {
        s.push_str("<|im_start|>");
        s.push_str(role);
        s.push('\n');
        s.push_str(text);
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>assistant\n");
    s
}
