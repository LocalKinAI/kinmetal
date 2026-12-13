//! A GGUF model in one file or several shards, mapped and read in place.
//! (The engine's own reader, infer/src/gguf.rs, knows the two kinds ornith has; this one knows every kind
//! Flash-Next's files use and reads a model split over shards.)
use std::fs::File;
use std::os::fd::AsRawFd;

#[derive(Clone, Debug)]
pub enum Value {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    /// an array of numbers
    Nums(Vec<f64>),
    Ints(Vec<i64>),
    /// an array of strings is counted, not kept (the vocabulary: read where it is needed)
    Strs { n: usize, at: usize, shard: usize },
}

pub struct Tensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub kind: u32,
    pub shard: usize,
    /// where its bytes begin in its shard, and how many they are
    pub at: usize,
    pub bytes: usize,
}

impl Tensor {
    pub fn values(&self) -> usize {
        self.dims.iter().product()
    }
}

pub struct Shard {
    pub path: String,
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for Shard {}
unsafe impl Sync for Shard {}

impl Shard {
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping lives as long as the Shard, and is only read
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

pub struct Model {
    pub shards: Vec<Shard>,
    pub kv: Vec<(String, Value)>,
    pub tensors: Vec<Tensor>,
}

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
}

fn map(path: &str) -> Result<Shard, String> {
    let f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let len = f.metadata().map_err(|e| format!("{path}: {e}"))?.len() as usize;
    // SAFETY: a read-only private mapping of a file we hold open; PROT_READ = 1, MAP_PRIVATE = 2
    let ptr = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, f.as_raw_fd(), 0) };
    if ptr as isize == -1 {
        return Err(format!("{path}: it could not be mapped"));
    }
    Ok(Shard { path: path.to_string(), ptr, len })
}

/// (weights to a block, bytes to a block) of a kind of tensor
pub fn block(kind: u32) -> Option<(usize, usize)> {
    Some(match kind {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        8 => (32, 34),    // Q8_0
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        42 => (64, 18),   // Q2_0
        _ => return None,
    })
}

pub fn kind_name(kind: u32) -> &'static str {
    match kind {
        0 => "F32",
        1 => "F16",
        8 => "Q8_0",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        29 => "IQ1_M",
        30 => "BF16",
        42 => "Q2_0",
        _ => "?",
    }
}

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.b.len()).ok_or("gguf: the file ends early")?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn num(&mut self, ty: u32) -> Result<Value, String> {
        Ok(match ty {
            0 => Value::Uint(self.take(1)?[0] as u64),
            1 => Value::Int(self.take(1)?[0] as i8 as i64),
            2 => Value::Uint(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Value::Int(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Value::Uint(self.u32()? as u64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_bits(self.u32()?) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            10 => Value::Uint(self.u64()?),
            11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_bits(self.u64()?)),
            _ => return Err(format!("gguf: a value of type {ty}")),
        })
    }
    fn value(&mut self, shard: usize) -> Result<Value, String> {
        let ty = self.u32()?;
        Ok(match ty {
            8 => Value::Str(self.str()?),
            9 => {
                let (et, n) = (self.u32()?, self.u64()? as usize);
                if et == 8 {
                    let at = self.at;
                    for _ in 0..n {
                        let l = self.u64()? as usize;
                        self.take(l)?;
                    }
                    Value::Strs { n, at, shard }
                } else {
                    let mut nums = Vec::with_capacity(n);
                    let mut ints = Vec::with_capacity(n);
                    let mut whole = true;
                    for _ in 0..n {
                        match self.num(et)? {
                            Value::Uint(u) => {
                                nums.push(u as f64);
                                ints.push(u as i64);
                            }
                            Value::Int(i) => {
                                nums.push(i as f64);
                                ints.push(i);
                            }
                            Value::Float(f) => {
                                nums.push(f);
                                whole = false;
                            }
                            Value::Bool(b) => {
                                nums.push(b as u8 as f64);
                                ints.push(b as i64);
                            }
                            _ => unreachable!(),
                        }
                    }
                    if whole {
                        Value::Ints(ints)
                    } else {
                        Value::Nums(nums)
                    }
                }
            }
            t => self.num(t)?,
        })
    }
}

impl Model {
    /// The model in the shards given, in order (the first holds the model's values).
    pub fn open(paths: &[String]) -> Result<Model, String> {
        let mut m = Model { shards: Vec::new(), kv: Vec::new(), tensors: Vec::new() };
        for (si, p) in paths.iter().enumerate() {
            let sh = map(p)?;
            let b = sh.bytes();
            let mut r = Rd { b, at: 0 };
            if r.take(4)? != b"GGUF" {
                return Err(format!("{p}: not a GGUF file"));
            }
            let (_ver, nt, nkv) = (r.u32()?, r.u64()? as usize, r.u64()? as usize);
            let mut align = 32usize;
            for _ in 0..nkv {
                let k = r.str()?;
                let v = r.value(si)?;
                if k == "general.alignment" {
                    if let Value::Uint(a) = v {
                        align = a as usize;
                    }
                }
                if !m.kv.iter().any(|(have, _)| *have == k) {
                    m.kv.push((k, v));
                }
            }
            let mut heads = Vec::with_capacity(nt);
            for _ in 0..nt {
                let name = r.str()?;
                let nd = r.u32()? as usize;
                let dims = (0..nd).map(|_| r.u64().map(|d| d as usize)).collect::<Result<Vec<_>, _>>()?;
                let (kind, off) = (r.u32()?, r.u64()? as usize);
                heads.push((name, dims, kind, off));
            }
            let base = r.at.div_ceil(align) * align;
            for (name, dims, kind, off) in heads {
                let n: usize = dims.iter().product();
                let (bw, bb) = block(kind).ok_or(format!("{name}: a tensor of kind {kind}, which this does not read"))?;
                if n % bw != 0 {
                    return Err(format!("{name}: {n} values are not whole blocks of {bw}"));
                }
                let bytes = n / bw * bb;
                if base + off + bytes > b.len() {
                    return Err(format!("{name}: it ends after its file does"));
                }
                m.tensors.push(Tensor { name, dims, kind, shard: si, at: base + off, bytes });
            }
            m.shards.push(sh);
        }
        Ok(m)
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn uint(&self, key: &str) -> Option<u64> {
        match self.get(key)? {
            Value::Uint(u) => Some(*u),
            Value::Int(i) if *i >= 0 => Some(*i as u64),
            _ => None,
        }
    }
    pub fn float(&self, key: &str) -> Option<f64> {
        match self.get(key)? {
            Value::Float(f) => Some(*f),
            Value::Uint(u) => Some(*u as f64),
            Value::Int(i) => Some(*i as f64),
            _ => None,
        }
    }
    pub fn ints(&self, key: &str) -> Option<&[i64]> {
        match self.get(key)? {
            Value::Ints(v) => Some(v),
            _ => None,
        }
    }
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
    /// A tensor's bytes as they lie in its file.
    pub fn data(&self, t: &Tensor) -> &[u8] {
        &self.shards[t.shard].bytes()[t.at..t.at + t.bytes]
    }
}
