//! A GGUF file, read in place: names, values and tensors are slices of the file's own bytes.
use alloc::vec::Vec;

pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q8_0: u32 = 8;
/// 4 and 6 bits a weight, 256 weights to a block: carried (their sizes are known), not run by the model part
pub const Q4_K: u32 = 12;
pub const Q6_K: u32 = 14;

#[derive(Clone, Copy)]
pub enum Value<'a> {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(&'a str),
    Array { ty: u32, n: usize, data: &'a [u8] },
}

pub struct Tensor<'a> {
    pub name: &'a str,
    pub dims: Vec<usize>,
    pub ty: u32,
    pub data: &'a [u8],
}

pub struct Gguf<'a> {
    pub kv: Vec<(&'a str, Value<'a>)>,
    pub tensors: Vec<Tensor<'a>>,
    /// How long the file is (its last tensor's end): what is in memory after that is not the file's.
    pub len: usize,
}

type R<T> = Result<T, &'static str>;

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self.at.checked_add(n).ok_or("gguf: a size too large")?;
        if end > self.b.len() {
            return Err("gguf: the file ends early");
        }
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str(&mut self) -> R<&'a str> {
        let n = self.u64()? as usize;
        core::str::from_utf8(self.take(n)?).map_err(|_| "gguf: a string is not UTF-8")
    }
    fn value(&mut self, ty: u32) -> R<Value<'a>> {
        Ok(match ty {
            0 => Value::Uint(self.take(1)?[0] as u64),
            1 => Value::Int(self.take(1)?[0] as i8 as i64),
            2 => Value::Uint(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Value::Int(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Value::Uint(self.u32()? as u64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_bits(self.u32()?) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.str()?),
            9 => {
                let ty = self.u32()?;
                let n = self.u64()? as usize;
                let start = self.at;
                match ty {
                    8 => {
                        for _ in 0..n {
                            self.str()?;
                        }
                    }
                    0 | 1 | 7 => {
                        self.take(n)?;
                    }
                    2 | 3 => {
                        self.take(n.checked_mul(2).ok_or("gguf: a size too large")?)?;
                    }
                    4..=6 => {
                        self.take(n.checked_mul(4).ok_or("gguf: a size too large")?)?;
                    }
                    10..=12 => {
                        self.take(n.checked_mul(8).ok_or("gguf: a size too large")?)?;
                    }
                    _ => return Err("gguf: an array of a kind not known"),
                }
                Value::Array { ty, n, data: &self.b[start..self.at] }
            }
            10 => Value::Uint(self.u64()?),
            11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_bits(self.u64()?)),
            _ => return Err("gguf: a value of a kind not known"),
        })
    }
}

/// Bytes a tensor of this kind and this many numbers takes.
fn bytes(ty: u32, n: usize) -> R<usize> {
    match ty {
        F32 => Ok(n * 4),
        F16 => Ok(n * 2),
        Q8_0 if n % 32 == 0 => Ok(n / 32 * 34),
        Q4_K if n % 256 == 0 => Ok(n / 256 * 144),
        Q6_K if n % 256 == 0 => Ok(n / 256 * 210),
        _ => Err("gguf: a tensor of a kind this build does not read (F32, F16 and Q8_0 only)"),
    }
}

impl<'a> Gguf<'a> {
    /// `b` begins at the file's first byte and may run on past its end.
    pub fn parse(b: &'a [u8]) -> R<Gguf<'a>> {
        let mut r = Rd { b, at: 0 };
        if r.take(4)? != b"GGUF" {
            return Err("gguf: not a GGUF file");
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err("gguf: a version this build does not read");
        }
        let n_tensors = r.u64()? as usize;
        let n_kv = r.u64()? as usize;
        if n_tensors > 1 << 20 || n_kv > 1 << 20 {
            return Err("gguf: counts beyond reason");
        }
        let mut kv = Vec::with_capacity(n_kv);
        for _ in 0..n_kv {
            let k = r.str()?;
            let ty = r.u32()?;
            kv.push((k, r.value(ty)?));
        }
        let mut infos = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = r.str()?;
            let nd = r.u32()? as usize;
            if nd > 4 {
                return Err("gguf: a tensor of more than four dimensions");
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(r.u64()? as usize);
            }
            let ty = r.u32()?;
            let off = r.u64()? as usize;
            infos.push((name, dims, ty, off));
        }
        let align = kv.iter().find(|(k, _)| *k == "general.alignment").and_then(|(_, v)| v.uint()).unwrap_or(32) as usize;
        let data = r.at.div_ceil(align) * align;
        let mut tensors = Vec::with_capacity(n_tensors);
        let mut len = data;
        for (name, dims, ty, off) in infos {
            let n = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or("gguf: a tensor too large")?;
            let size = bytes(ty, n)?;
            let start = data.checked_add(off).ok_or("gguf: a tensor's place too large")?;
            let end = start.checked_add(size).ok_or("gguf: a tensor's place too large")?;
            if end > b.len() {
                return Err("gguf: a tensor lies past the end of the file");
            }
            len = len.max(end);
            tensors.push(Tensor { name, dims, ty, data: &b[start..end] });
        }
        Ok(Gguf { kv, tensors, len })
    }

    /// The file's keys and values only, no tensor looked at (whatever their kinds): what a file is, its
    /// vocabulary. `parse` is the file as this crate's engine reads it.
    pub fn parse_keys(b: &'a [u8]) -> R<Gguf<'a>> {
        let mut r = Rd { b, at: 0 };
        if r.take(4)? != b"GGUF" {
            return Err("gguf: not a GGUF file");
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err("gguf: a version this build does not read");
        }
        let _ = r.u64()?;
        let n_kv = r.u64()? as usize;
        if n_kv > 1 << 20 {
            return Err("gguf: counts beyond reason");
        }
        let mut kv = Vec::with_capacity(n_kv);
        for _ in 0..n_kv {
            let k = r.str()?;
            let ty = r.u32()?;
            kv.push((k, r.value(ty)?));
        }
        Ok(Gguf { kv, tensors: Vec::new(), len: r.at })
    }

    pub fn get(&self, key: &str) -> Option<Value<'a>> {
        self.kv.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
    }
    pub fn uint(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(|v| v.uint())
    }
    pub fn float(&self, key: &str) -> Option<f64> {
        match self.get(key) {
            Some(Value::Float(f)) => Some(f),
            _ => None,
        }
    }
    pub fn str(&self, key: &str) -> Option<&'a str> {
        match self.get(key) {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }
    pub fn bool(&self, key: &str) -> Option<bool> {
        match self.get(key) {
            Some(Value::Bool(b)) => Some(b),
            _ => None,
        }
    }
    pub fn tensor(&self, name: &str) -> Option<&Tensor<'a>> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

impl<'a> Value<'a> {
    pub fn uint(&self) -> Option<u64> {
        match *self {
            Value::Uint(u) => Some(u),
            Value::Int(i) if i >= 0 => Some(i as u64),
            _ => None,
        }
    }
    /// An array of strings.
    pub fn strs(&self) -> Option<Vec<&'a str>> {
        match *self {
            Value::Array { ty: 8, n, data } => {
                let mut r = Rd { b: data, at: 0 };
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(r.str().ok()?);
                }
                Some(out)
            }
            _ => None,
        }
    }
    /// An array of 32-bit integers.
    pub fn i32s(&self) -> Option<Vec<i32>> {
        match *self {
            Value::Array { ty: 4 | 5, n, data } => {
                Some((0..n).map(|i| i32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap())).collect())
            }
            _ => None,
        }
    }
}
