//! The graphics processor's side: the program (kernels.metal, with the i-quants' tables written in from
//! flashnext's), weights wrapped where the file lies in memory, and the orders for a product.
use flashnext::gguf::{self, Model, Tensor};
use flashnext::grids::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use metal::*;
use std::collections::HashMap;

pub const SRC: &str = include_str!("kernels.metal");
pub const SRC_MODEL: &str = include_str!("model.metal");
pub const SRC_GEMM: &str = include_str!("gemm.metal");

/// What `gemm_d` is told (gemm.metal's GD).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GD {
    pub kind: u32,
    pub rows: u32,
    pub rowb: u32,
    pub cols: u32,
    pub nt: u32,
    pub xoff: u32,
    pub xs: u32,
    pub ooff: u32,
    pub os: u32,
    pub pad: [u32; 3],
}

/// The compiler told to read the program as Metal 4 (what Metal 4's matrix products need).
fn metal4() -> CompileOptions {
    use objc::{msg_send, sel, sel_impl};
    let o = CompileOptions::new();
    // SAFETY: MTLCompileOptions has this setter; the value is MTLLanguageVersion4_0
    unsafe {
        let obj: *mut objc::runtime::Object = foreign_types::ForeignType::as_ptr(&o) as *mut _;
        let _: () = msg_send![obj, setLanguageVersion: (4u64 << 16)];
    }
    o
}

/// What one of model.metal's orders is told (its S).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct S {
    pub u: [u32; 16],
    pub f: [f32; 4],
}

/// What an order is told (kernels.metal's P).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct P {
    pub kind: u32,
    pub rows: u32,
    pub rowb: u32,
    pub units: u32,
    pub flags: u32,
    pub ooff: u32,
    pub sgs: u32,
    pub rps: u32,
    pub n_used: u32,
    pub ff: u32,
    pub kind2: u32,
    pub rowb2: u32,
    pub units2: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
}

/// What `mvn` is told (kernels.metal's MN).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct MN {
    pub n: u32,
    pub sgs: u32,
    pub rps: u32,
    pub flags: u32,
    pub rows: [u32; 8],
    pub kind: [u32; 8],
    pub rowb: [u32; 8],
    pub units: [u32; 8],
    pub ooff: [u32; 8],
    pub xoff: [u32; 8],
    pub tsx: u32,
    pub tso: u32,
}

/// What `mvnb` is told (model.metal's MNB).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct MNB {
    pub n: u32,
    pub sgs: u32,
    pub rps: u32,
    pub flags: u32,
    pub nt: u32,
    pub xoff: u32,
    pub xstride: u32,
    pub pad: u32,
    pub rows: [u32; 8],
    pub kind: [u32; 8],
    pub rowb: [u32; 8],
    pub units: [u32; 8],
    pub ooff: [u32; 8],
    pub ostride: [u32; 8],
}

/// The weights one thread decodes in one go, for a kind.
pub fn unit_weights(kind: u32) -> usize {
    match kind {
        12 | 13 | 14 | 42 => 64,
        _ => 32,
    }
}
/// A row of `cols` weights of a kind: its bytes and its units.
pub fn row_bytes(kind: u32, cols: usize) -> usize {
    let (bw, bb) = gguf::block(kind).expect("a kind the file reader knows");
    assert!(cols % bw == 0 && cols % unit_weights(kind) == 0, "a row of {cols} weights of kind {kind} is not whole blocks and units");
    cols / bw * bb
}
pub fn row_units(kind: u32, cols: usize) -> usize {
    cols / unit_weights(kind)
}

/// A tensor of weights as the graphics processor reads it: the file's own pages, from the page it begins in.
pub struct Wt {
    pub buf: Buffer,
    pub off: u64,
    pub kind: u32,
    pub rows: usize,
    pub cols: usize,
    pub bytes: usize,
    pub copied: bool,
}

impl Wt {
    /// Rows `from..from + n` of the matrix: the same buffer from a later place. (Qwen4's file keeps some of the
    /// engine's matrices one above the other in one: the query, key and value of a state layer over its gate,
    /// beta over alpha, a mix's narrow down over its inject rows.)
    pub fn rows_of(&self, from: usize, n: usize) -> Wt {
        let rb = row_bytes(self.kind, self.cols);
        assert!(from + n <= self.rows, "rows {from}..{} of a matrix of {}", from + n, self.rows);
        Wt { buf: self.buf.clone(), off: self.off + (from * rb) as u64, kind: self.kind, rows: n, cols: self.cols, bytes: n * rb, copied: self.copied }
    }
}

pub struct Gpu {
    pub dev: Device,
    pub queue: CommandQueue,
    k: HashMap<&'static str, ComputePipelineState>,
    /// groups of 32 threads to a threadgroup
    pub sgs: u64,
    pub page: usize,
    /// what every order looks at first: not zero, and it does nothing (model.metal's `route` sets it; zero otherwise)
    pub flag: Buffer,
    /// orders written so far (those a set flag makes do nothing too)
    pub orders: std::cell::Cell<usize>,
    /// a prompt's dense products are Metal 4's matrix products (gemm.metal): where the system has them, unless
    /// FN_GEMM=0
    pub gemm_on: bool,
    /// those products multiply 16-bit numbers (the vectors given as a 16-bit copy in `hx`): on chips with units
    /// made for them (Apple's M5 and A19 on, known by name), unless FN_HALF=0; FN_HALF=1 anywhere
    pub half: bool,
    /// the 16-bit copy of the vectors a product is about to read (as large as the largest so far)
    hx: std::cell::RefCell<Option<Buffer>>,
    /// a split product's parts (see gemm_raw)
    kpart: std::cell::RefCell<Option<Buffer>>,
    /// the matrix products' program, and its kernels made for one kind of weight each (built when first wanted) —
    /// only with FN_KIND=1: measured on the M5 Max, 7,495 tokens are read at 874 tok/s with them and 870 without,
    /// and the first prompt waits a second for their building)
    lib4: Option<Library>,
    k4: std::cell::RefCell<HashMap<(&'static str, u32), ComputePipelineState>>,
    pub(crate) by_kind: bool,
    /// tokens an order is run for at once (a token with the drafts after it: the grid's depth a token), 1 but
    /// in such a pass; and how far apart a token's rows lie in each buffer that holds a row a token (by the
    /// buffer, in bytes: every other buffer, the weights and kept keys, is the same for all)
    pub tk: std::cell::Cell<u32>,
    strides: std::cell::RefCell<HashMap<usize, u32>>,
}

/// The kernels that run for several tokens at once by the grid's depth (the others are written a token at a time).
const BY_DEPTH: [&str; 12] = ["mvmix8", "mv", "mvn", "gateup2", "down2", "mvmix", "gnorm", "gnormw", "combine", "combnorm", "mvns", "mvmixs"];
/// The orders a pass of several tokens runs a token the grid deep, and their kernels that read the depth as the
/// token (kernels.metal: two kernels of one template each, the one for a token at a time as it was before).
const DEEP: [(&str, &str); 12] = [("mvmix8", "mvmix8_deep"), ("mv", "mv_deep"), ("mvn", "mvn_deep"), ("gateup2", "gateup2_deep"), ("down2", "down2_deep"), ("mvmix", "mvmix_deep"), ("gnorm", "gnorm_deep"), ("gnormw", "gnormw_deep"), ("combine", "combine_deep"), ("combnorm", "combnorm_deep"), ("mvns", "mvns_deep"), ("mvmixs", "mvmixs_deep")];

pub fn size(n: u64) -> MTLSize {
    MTLSize { width: n, height: 1, depth: 1 }
}

/// The tables of the i-quants as the program's constants.
fn tables() -> String {
    // the eighth sign of seven makes the minus signs even in number: the program works it out instead of looking it up
    for (i, s) in KSIGNS_IQ2XS.iter().enumerate() {
        assert!(*s as usize == i | (((i.count_ones() & 1) as usize) << 7), "the signs' table is not the rule the program uses");
    }
    let list = |v: Vec<String>| v.join(",");
    format!(
        "constant float KV[16] = {{{}}};\nconstant uint G3XXS[256] = {{{}}};\nconstant uint G3S[512] = {{{}}};\nconstant uint G2S[2048] = {{{}}};\nconstant uint G2XXS[512] = {{{}}};\nconstant uint G2XS[1024] = {{{}}};\nconstant uint G1S[4096] = {{{}}};\n",
        list(KVALUES_IQ4NL.iter().map(|v| format!("{v}.0f")).collect()),
        list(IQ3XXS_GRID.iter().map(|v| format!("{v}u")).collect()),
        list(IQ3S_GRID.iter().map(|v| format!("{v}u")).collect()),
        list(IQ2S_GRID.iter().flat_map(|v| [format!("{}u", *v as u32), format!("{}u", (*v >> 32) as u32)]).collect()),
        list(IQ2XXS_GRID.iter().flat_map(|v| [format!("{}u", *v as u32), format!("{}u", (*v >> 32) as u32)]).collect()),
        list(IQ2XS_GRID.iter().flat_map(|v| [format!("{}u", *v as u32), format!("{}u", (*v >> 32) as u32)]).collect()),
        list(IQ1S_GRID.iter().flat_map(|v| [format!("{}u", *v as u32), format!("{}u", (*v >> 32) as u32)]).collect()),
    )
}

impl Gpu {
    pub fn new() -> Gpu {
        let dev = Device::system_default().expect("no graphics processor");
        let src = format!("#include <metal_stdlib>\nusing namespace metal;\n{}{}{}", tables(), SRC, SRC_MODEL);
        let lib = dev.new_library_with_source(&src, &CompileOptions::new()).unwrap_or_else(|e| panic!("the graphics processor's program: {e}"));
        let mut k = HashMap::new();
        let mut most = u64::MAX;
        for name in ["mv", "mvt", "gateup", "down", "mvn", "gateup2", "down2", "gnorm", "mixmid", "mixout", "combine", "copyf", "conv", "delta", "aprep", "ascore", "asoft", "amix", "plegate", "pleconv", "mvmix", "combnorm", "egroup", "copyu", "plegateb", "pleconvb", "plering", "route", "gnormw", "mvnb", "shact", "egather", "eadd", "convb", "histb", "gnormb", "deltab", "aprepb", "ascoreb", "asoftb", "amixb", "ascorel", "asoftl", "amixl", "asl", "amixt", "asoftz", "agate", "ipool", "ichoose", "dattn", "dattn32", "dattn16", "dcomb", "convk", "mtpin", "deltao", "mvns", "mvmixs", "mvq6two", "mvmix8"] {
            // (the orders that also run a pass of several tokens: their kernel for it beside)
            let deep = DEEP.iter().find(|(n, _)| *n == name).map(|(_, d)| *d);
            for key in [Some(name), deep].into_iter().flatten() {
                let p = dev.new_compute_pipeline_state_with_function(&lib.get_function(key, None).unwrap()).unwrap();
                if ["route", "gnormw", "ichoose", "dattn", "mtpin"].contains(&name) {
                    assert!(p.max_total_threads_per_threadgroup() >= 1024, "{name}: a threadgroup of 1024 threads is not allowed");
                } else {
                    assert!(p.thread_execution_width() == 32, "{name}: groups of {} threads, and the kernels share a row among 32", p.thread_execution_width());
                    most = most.min(p.max_total_threads_per_threadgroup());
                }
                k.insert(key, p);
            }
        }
        // A threadgroup larger than a kernel allows is not run and nothing says so (Strata's #2323): the size is
        // taken from what the kernels allow, and every order checks it again (`fits`). (Two groups of 32: on the
        // M5 Max a token's products take 14.3 ms with 1 to 4, 14.7 with 8, 17.2 with 32.)
        let want = std::env::var("FN_SGS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(2);
        let sgs = want.min(most / 32).max(1);
        extern "C" {
            fn getpagesize() -> i32;
        }
        // SAFETY: a call that takes nothing and gives the size of a page
        let page = unsafe { getpagesize() } as usize;
        let flag = dev.new_buffer(16, MTLResourceOptions::StorageModeShared);
        // Metal 4's matrix products, in a program of their own: a system without them still has all the rest
        let mut gemm_on = false;
        let mut lib4_kept = None;
        if std::env::var("FN_GEMM").map_or(true, |v| v != "0") {
            let src4 = format!("#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n{}{}{}", tables(), SRC, SRC_GEMM);
            match dev.new_library_with_source(&src4, &metal4()) {
                Ok(lib4) => {
                    for name in ["gemm_d32", "gemm_d64", "gemm_e8", "gemm_e16", "gemm_e32", "gemm_d32h", "gemm_d64h", "gemm_d128h", "gemm_e8h", "gemm_e16h", "gemm_e32h", "gemm_e64h", "att_mm32", "att_mm16", "tohalf", "ksum"] {
                        // (the kernels for all kinds: the constant that would name one kind says "none")
                        let any = || {
                            let c = FunctionConstantValues::new();
                            c.set_constant_value_at_index(&0xFFFFu32 as *const u32 as *const _, MTLDataType::UInt, 0);
                            Some(c)
                        };
                        if name == "tohalf" || name == "ksum" {
                            k.insert(name, dev.new_compute_pipeline_state_with_function(&lib4.get_function(name, any()).unwrap()).unwrap());
                            continue;
                        }
                        let p = dev.new_compute_pipeline_state_with_function(&lib4.get_function(name, any()).unwrap()).unwrap();
                        assert!(p.max_total_threads_per_threadgroup() >= 128, "{name}: a threadgroup of 128 threads is not allowed");
                        k.insert(name, p);
                    }
                    gemm_on = true;
                    lib4_kept = Some(lib4);
                }
                Err(e) => {
                    if std::env::var("FN_WHY").is_ok() {
                        eprintln!("no Metal 4 matrix products here: {e}");
                    }
                }
            }
        }
        let made_for_half = ["M5", "M6", "A19", "A20"].iter().any(|n| dev.name().contains(n));
        let half = gemm_on && std::env::var("FN_HALF").map_or(made_for_half, |v| v == "1");
        Gpu { queue: dev.new_command_queue(), dev, k, sgs, page, flag, orders: std::cell::Cell::new(0), gemm_on, half, hx: std::cell::RefCell::new(None), kpart: std::cell::RefCell::new(None), lib4: lib4_kept, k4: std::cell::RefCell::new(HashMap::new()), by_kind: std::env::var("FN_KIND").map_or(false, |v| v == "1"), tk: std::cell::Cell::new(1), strides: std::cell::RefCell::new(HashMap::new()) }
    }

    pub fn name(&self) -> String {
        self.dev.name().to_string()
    }
    pub fn most_threads(&self, kernel: &str) -> u64 {
        self.k[kernel].max_total_threads_per_threadgroup()
    }

    fn fits(&self, kernel: &str, threads: u64) {
        let most = self.k[kernel].max_total_threads_per_threadgroup();
        assert!(threads <= most, "{kernel}: a threadgroup of {threads} threads, and it allows {most}: the order would not be run");
    }

    /// A tensor of the file, nothing copied: the pages are the system's own copy of the file.
    pub fn wrap(&self, m: &Model, t: &Tensor) -> Wt {
        let data = m.data(t);
        let (cols, rows) = (t.dims[0], t.dims[1..].iter().product::<usize>().max(1));
        let shared = MTLResourceOptions::StorageModeShared;
        let at = data.as_ptr() as usize;
        let first = at & !(self.page - 1);
        let len = (at - first + data.len()).next_multiple_of(self.page);
        let b = self.dev.new_buffer_with_bytes_no_copy(first as *const _, len as u64, shared, None);
        if b.length() == len as u64 {
            Wt { buf: b, off: (at - first) as u64, kind: t.kind, rows, cols, bytes: data.len(), copied: false }
        } else {
            let b = self.dev.new_buffer_with_data(data.as_ptr() as *const _, data.len() as u64, shared);
            Wt { buf: b, off: 0, kind: t.kind, rows, cols, bytes: data.len(), copied: true }
        }
    }

    pub fn bytes(&self, n: usize) -> Buffer {
        self.dev.new_buffer(n.max(16) as u64, MTLResourceOptions::StorageModeShared)
    }
    pub fn floats(&self, v: &[f32]) -> Buffer {
        let b = self.bytes(v.len() * 4);
        // SAFETY: the buffer was made that long
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), b.contents() as *mut f32, v.len()) };
        b
    }
    pub fn fill(b: &Buffer, v: f32, n: usize) {
        // SAFETY: the caller made the buffer n floats long or longer; the graphics processor is not at work
        unsafe { std::slice::from_raw_parts_mut(b.contents() as *mut f32, n) }.fill(v);
    }
    pub fn read(b: &Buffer, n: usize) -> Vec<f32> {
        // SAFETY: as above
        unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n) }.to_vec()
    }

    /// A product's pipeline: the one that reads the grid's depth as the token in a pass of several tokens. (Not a
    /// kernel that reads each row once for both tokens of a pass of two: written for mv, mvn and mvmix, the same
    /// bit for bit, a pass took 17.5 ms against 16.5.)
    fn deep<'a>(&self, kernel: &'a str) -> &'a str {
        if self.tk.get() > 1 {
            DEEP.iter().find(|(n, _)| *n == kernel).map_or(kernel, |(_, d)| *d)
        } else {
            kernel
        }
    }

    fn rows(&self, enc: &ComputeCommandEncoderRef, kernel: &'static str, n: usize, rps: u64) {
        let kernel = self.deep(kernel);
        self.fits(kernel, 32 * self.sgs);
        // (a pass of several tokens: a token the grid deep)
        enc.dispatch_thread_groups(MTLSize { width: (n as u64).div_ceil(self.sgs * rps), height: 1, depth: self.tk.get() as u64 }, size(32 * self.sgs));
    }

    /// A buffer that holds a row a token, its rows `bytes` apart (for passes of several tokens).
    pub fn by_token(&self, b: &Buffer, bytes: usize) {
        self.strides.borrow_mut().insert(foreign_types::ForeignType::as_ptr(b) as usize, bytes as u32);
    }
    /// In a pass of several tokens: each buffer's distance between tokens' rows, by the place it is bound at
    /// (buffers.0), as the kernels read it at 29.
    fn depth(&self, enc: &ComputeCommandEncoderRef, kernel: &str, bufs: &[(u64, &Buffer)]) {
        if self.tk.get() <= 1 {
            return;
        }
        assert!(BY_DEPTH.contains(&kernel), "{kernel} is written a token at a time");
        let st = self.strides.borrow();
        let mut ts = [0u32; 32];
        for (at, b) in bufs {
            ts[*at as usize] = st.get(&(foreign_types::ForeignType::as_ptr(*b) as usize)).copied().unwrap_or(0);
        }
        enc.set_bytes(29, 128, ts.as_ptr() as *const _);
    }

    /// out[ooff..] (+)= rows `rows` of w (from `base` bytes into it) . x. `threads`: a thread to a row instead
    /// of 32 (None: 32); `rps`: rows a group takes in turn.
    #[allow(clippy::too_many_arguments)]
    pub fn mv(&self, enc: &ComputeCommandEncoderRef, w: &Wt, base: u64, rows: usize, x: &Buffer, out: &Buffer, ooff: usize, add: bool, threads: Option<bool>, rps: u64) {
        self.mv_at(enc, w, base, rows, (x, 0), out, ooff, add, threads, rps)
    }

    /// `mv` with the vector beginning `x.1` bytes into its buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn mv_at(&self, enc: &ComputeCommandEncoderRef, w: &Wt, base: u64, rows: usize, x: (&Buffer, u64), out: &Buffer, ooff: usize, add: bool, threads: Option<bool>, rps: u64) {
        let units = row_units(w.kind, w.cols);
        let p = P { kind: w.kind, rows: rows as u32, rowb: row_bytes(w.kind, w.cols) as u32, units: units as u32, flags: add as u32, ooff: ooff as u32, sgs: self.sgs as u32, rps: rps as u32, ..P::default() };
        // (32 threads to a row also where a row has fewer units than that: measured on the M5 Max, the 145 short-rowed
        // tensors of a token take 1.67 ms so and 2.94 ms with a thread to a row)
        let by_thread = threads.unwrap_or(false);
        let kernel = if by_thread { "mvt" } else { "mv" };
        assert!(!by_thread || self.tk.get() == 1);
        self.depth(enc, kernel, &[(2, x.0), (3, out)]);
        self.orders.set(self.orders.get() + 1);
        enc.set_compute_pipeline_state(&self.k[self.deep(kernel)]);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_buffer(1, Some(&w.buf), w.off + base);
        enc.set_buffer(2, Some(x.0), x.1);
        enc.set_buffer(3, Some(out), 0);
        if by_thread {
            let per = self.k[kernel].max_total_threads_per_threadgroup().min(256);
            self.fits(kernel, per);
            enc.dispatch_threads(size(rows as u64), size(per));
        } else {
            self.rows(enc, kernel, rows, rps);
        }
    }

    /// `mv` of a whole Q6_K matrix in a pass of two tokens, each row read once for both (kernels.metal's mvq6two):
    /// the same to the bit as mv_deep. False (nothing written) where it does not apply.
    pub fn mv_two(&self, enc: &ComputeCommandEncoderRef, w: &Wt, x: &Buffer, out: &Buffer) -> bool {
        if self.tk.get() != 2 || w.kind != 14 || std::env::var("FN_TWO").map_or(false, |v| v == "0") {
            return false;
        }
        let p = P { kind: w.kind, rows: w.rows as u32, rowb: row_bytes(w.kind, w.cols) as u32, units: row_units(w.kind, w.cols) as u32, sgs: self.sgs as u32, rps: 1, ..P::default() };
        let st = self.strides.borrow();
        let of = |b: &Buffer| st.get(&(foreign_types::ForeignType::as_ptr(b) as usize)).copied().unwrap_or(0);
        let mut ts = [0u32; 32];
        (ts[2], ts[3]) = (of(x), of(out));
        assert!(ts[2] > 0 && ts[3] > 0, "a pass of two's vector and result a token apart");
        drop(st);
        self.orders.set(self.orders.get() + 1);
        enc.set_compute_pipeline_state(&self.k["mvq6two"]);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
        enc.set_bytes(29, 128, ts.as_ptr() as *const _);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_buffer(1, Some(&w.buf), w.off);
        enc.set_buffer(2, Some(x), 0);
        enc.set_buffer(3, Some(out), 0);
        self.fits("mvq6two", 32 * self.sgs);
        enc.dispatch_thread_groups(MTLSize { width: (w.rows as u64).div_ceil(self.sgs), height: 1, depth: 1 }, size(32 * self.sgs));
        true
    }

    /// A mix's up product and its end (kernels.metal's mvmix): `xn` the normed streams, `lo` the middle, → `x`.
    pub fn mvmix(&self, enc: &ComputeCommandEncoderRef, up: &Wt, lo: &Buffer, xn: &Buffer, x: &Buffer, n: usize, hc: usize) {
        let p = P { kind: up.kind, rowb: row_bytes(up.kind, up.cols) as u32, units: row_units(up.kind, up.cols) as u32, sgs: self.sgs as u32, n_used: hc as u32, ff: n as u32, ..P::default() };
        self.depth(enc, "mvmix", &[(2, lo), (3, xn), (4, x)]);
        self.orders.set(self.orders.get() + 1);
        enc.set_compute_pipeline_state(&self.k[self.deep("mvmix")]);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_buffer(1, Some(&up.buf), up.off);
        enc.set_buffer(2, Some(lo), 0);
        enc.set_buffer(3, Some(xn), 0);
        enc.set_buffer(4, Some(x), 0);
        self.rows(enc, "mvmix", n, 1);
    }

    /// The picked experts' gate and up times h (see the kernel). `ge`, `ue`: a buffer and the place in it the
    /// offsets in `off` (pairs of 64-bit numbers) are counted from.
    #[allow(clippy::too_many_arguments)]
    pub fn gateup(&self, enc: &ComputeCommandEncoderRef, kind: u32, cols: usize, ff: usize, n_used: usize, ge: (&Buffer, u64), ue: (&Buffer, u64), off: &Buffer, h: &Buffer, act: &Buffer, raw: bool, rps: u64) {
        let p = P { kind, rowb: row_bytes(kind, cols) as u32, units: row_units(kind, cols) as u32, flags: if raw { 2 } else { 0 }, sgs: self.sgs as u32, rps: rps as u32, n_used: n_used as u32, ff: ff as u32, ..P::default() };
        self.orders.set(self.orders.get() + 1);
        enc.set_compute_pipeline_state(&self.k["gateup"]);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
        enc.set_buffer(1, Some(ge.0), ge.1);
        enc.set_buffer(2, Some(ue.0), ue.1);
        enc.set_buffer(3, Some(off), 0);
        enc.set_buffer(4, Some(h), 0);
        enc.set_buffer(5, Some(act), 0);
        self.rows(enc, "gateup", n_used * ff, rps);
    }

    /// out[ooff..] (+)= the picked experts' down rows times their own results, by their shares (see the kernel).
    #[allow(clippy::too_many_arguments)]
    pub fn down(&self, enc: &ComputeCommandEncoderRef, kind: u32, ff: usize, rows: usize, n_used: usize, de: (&Buffer, u64), off: &Buffer, act: &Buffer, sw: &Buffer, out: &Buffer, ooff: usize, add: bool, rps: u64) {
        let p = P { rows: rows as u32, flags: add as u32, ooff: ooff as u32, sgs: self.sgs as u32, rps: rps as u32, n_used: n_used as u32, ff: ff as u32, kind2: kind, rowb2: row_bytes(kind, ff) as u32, units2: row_units(kind, ff) as u32, ..P::default() };
        self.orders.set(self.orders.get() + 1);
        enc.set_compute_pipeline_state(&self.k["down"]);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
        enc.set_buffer(1, Some(de.0), de.1);
        enc.set_buffer(2, Some(off), 0);
        enc.set_buffer(3, Some(act), 0);
        enc.set_buffer(4, Some(sw), 0);
        enc.set_buffer(5, Some(out), 0);
        self.rows(enc, "down", rows, rps);
    }

    /// Up to eight matrices as one order (kernels.metal's mvn): each with where its result goes in `out` and where
    /// its vector begins in `x`, both in floats (the vector's place a multiple of four).
    pub fn mvn(&self, enc: &ComputeCommandEncoderRef, ws: &[(&Wt, usize, usize)], x: &Buffer, out: &Buffer, add: bool, rps: u64) {
        self.mvn_flags(enc, ws, x, out, add as u32, rps)
    }

    /// `mvn` with the kernel's flags said (4 | hc << 8: the first matrix's results through a mix's middle).
    pub fn mvn_flags(&self, enc: &ComputeCommandEncoderRef, ws: &[(&Wt, usize, usize)], x: &Buffer, out: &Buffer, flags: u32, rps: u64) {
        assert!(!ws.is_empty() && ws.len() <= 8 && ws.iter().all(|w| w.2 % 4 == 0));
        let mut p = MN { n: ws.len() as u32, sgs: self.sgs as u32, rps: rps as u32, flags: flags, ..MN::default() };
        if self.tk.get() > 1 {
            let st = self.strides.borrow();
            let of = |b: &Buffer| st.get(&(foreign_types::ForeignType::as_ptr(b) as usize)).copied().unwrap_or(0);
            (p.tsx, p.tso) = (of(x), of(out));
        }
        self.orders.set(self.orders.get() + 1);
        enc.set_compute_pipeline_state(&self.k[self.deep("mvn")]);
        enc.set_buffer(30, Some(&self.flag), 0);
        for j in 0..8 {
            // (a place no matrix is given to is bound all the same, to the first one's: the kernel never reads it)
            let (w, ooff, xoff) = ws[j.min(ws.len() - 1)];
            if j < ws.len() {
                (p.rows[j], p.kind[j], p.rowb[j], p.units[j], p.ooff[j], p.xoff[j]) = (w.rows as u32, w.kind, row_bytes(w.kind, w.cols) as u32, row_units(w.kind, w.cols) as u32, ooff as u32, (xoff / 4) as u32);
            }
            enc.set_buffer(1 + j as u64, Some(&w.buf), w.off);
        }
        enc.set_bytes(0, std::mem::size_of::<MN>() as u64, &p as *const MN as *const _);
        enc.set_buffer(9, Some(x), 0);
        enc.set_buffer(10, Some(out), 0);
        self.rows(enc, "mvn", ws.iter().map(|w| w.0.rows).sum(), rps);
    }

    /// `mvn_flags` for matrices of few long rows (kernels.metal's mvns): a threadgroup to a row, its groups of 32
    /// sharing the row's units (as many groups as a thread has units, eight at most). The same to the bit.
    pub fn mvns_flags(&self, enc: &ComputeCommandEncoderRef, ws: &[(&Wt, usize, usize)], x: &Buffer, out: &Buffer, flags: u32) {
        assert!(!ws.is_empty() && ws.len() <= 8 && ws.iter().all(|w| w.2 % 4 == 0));
        let per = ws.iter().map(|w| row_units(w.0.kind, w.0.cols).div_ceil(32)).max().unwrap();
        assert!(per <= 32, "a row of more than 1,024 units");
        let groups = per.clamp(1, 8) as u64;
        let mut p = MN { n: ws.len() as u32, sgs: groups as u32, rps: 1, flags, ..MN::default() };
        if self.tk.get() > 1 {
            let st = self.strides.borrow();
            let of = |b: &Buffer| st.get(&(foreign_types::ForeignType::as_ptr(b) as usize)).copied().unwrap_or(0);
            (p.tsx, p.tso) = (of(x), of(out));
        }
        self.orders.set(self.orders.get() + 1);
        let kernel = self.deep("mvns");
        enc.set_compute_pipeline_state(&self.k[kernel]);
        enc.set_buffer(30, Some(&self.flag), 0);
        for j in 0..8 {
            let (w, ooff, xoff) = ws[j.min(ws.len() - 1)];
            if j < ws.len() {
                (p.rows[j], p.kind[j], p.rowb[j], p.units[j], p.ooff[j], p.xoff[j]) = (w.rows as u32, w.kind, row_bytes(w.kind, w.cols) as u32, row_units(w.kind, w.cols) as u32, ooff as u32, (xoff / 4) as u32);
            }
            enc.set_buffer(1 + j as u64, Some(&w.buf), w.off);
        }
        enc.set_bytes(0, std::mem::size_of::<MN>() as u64, &p as *const MN as *const _);
        enc.set_buffer(9, Some(x), 0);
        enc.set_buffer(10, Some(out), 0);
        self.fits(kernel, 32 * groups);
        let rows: usize = ws.iter().map(|w| w.0.rows).sum();
        enc.dispatch_thread_groups(MTLSize { width: rows as u64, height: 1, depth: self.tk.get() as u64 }, size(32 * groups));
    }

    /// `mvmix` with a group of 32 to each of a number's rows (model.metal's mvmixs): the same to the bit.
    pub fn mvmixs(&self, enc: &ComputeCommandEncoderRef, up: &Wt, lo: &Buffer, xn: &Buffer, x: &Buffer, n: usize, hc: usize) {
        let units = row_units(up.kind, up.cols);
        if units <= 8 && hc <= 4 && std::env::var("FN_MIX8").map_or(true, |v| v != "0") {
            // (a row of 8 units or fewer: 8 threads to it, a group of 32 to a number — kernels' mvmix8)
            let per = std::env::var("FN_MIX8N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).clamp(1, 32);
            let p = P { kind: up.kind, rowb: row_bytes(up.kind, up.cols) as u32, units: units as u32, sgs: per as u32, n_used: hc as u32, ff: n as u32, ..P::default() };
            self.depth(enc, "mvmix8", &[(2, lo), (3, xn), (4, x)]);
            self.orders.set(self.orders.get() + 1);
            let kernel = self.deep("mvmix8");
            enc.set_compute_pipeline_state(&self.k[kernel]);
            enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
            enc.set_buffer(30, Some(&self.flag), 0);
            enc.set_buffer(1, Some(&up.buf), up.off);
            enc.set_buffer(2, Some(lo), 0);
            enc.set_buffer(3, Some(xn), 0);
            enc.set_buffer(4, Some(x), 0);
            self.fits(kernel, (32 * per) as u64);
            enc.dispatch_thread_groups(MTLSize { width: n.div_ceil(per) as u64, height: 1, depth: self.tk.get() as u64 }, size((32 * per) as u64));
            return;
        }
        let per = std::env::var("FN_MIXN").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).max(1);
        assert!(hc * per <= 32);
        let p = P { kind: up.kind, rowb: row_bytes(up.kind, up.cols) as u32, units: row_units(up.kind, up.cols) as u32, sgs: (hc * per) as u32, rps: per as u32, n_used: hc as u32, ff: n as u32, ..P::default() };
        self.depth(enc, "mvmixs", &[(2, lo), (3, xn), (4, x)]);
        self.orders.set(self.orders.get() + 1);
        let kernel = self.deep("mvmixs");
        enc.set_compute_pipeline_state(&self.k[kernel]);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_buffer(1, Some(&up.buf), up.off);
        enc.set_buffer(2, Some(lo), 0);
        enc.set_buffer(3, Some(xn), 0);
        enc.set_buffer(4, Some(x), 0);
        self.fits(kernel, (32 * hc * per) as u64);
        enc.dispatch_thread_groups(MTLSize { width: n.div_ceil(per) as u64, height: 1, depth: self.tk.get() as u64 }, size((32 * hc * per) as u64));
    }

    /// Up to eight matrices times the vectors of `nt` tokens as one order (model.metal's mvnb): each matrix with
    /// where its results begin in `out` and how far apart the tokens' lie; the tokens' vectors from `x.1`, `x.2`
    /// apart (all in floats; multiples of four).
    pub fn mvnb(&self, enc: &ComputeCommandEncoderRef, ws: &[(&Wt, usize, usize)], x: (&Buffer, usize, usize), out: &Buffer, nt: usize) {
        assert!(!ws.is_empty() && ws.len() <= 8 && x.1 % 4 == 0 && x.2 % 4 == 0 && nt > 0);
        // Metal 4's matrix products for the matrices they are written for (a few tokens are not worth a group's
        // setting up: those stay with the units)
        if self.gemm_on && nt >= 8 {
            // (a matrix of fewer than 64 rows stays with the units too: a group of the products takes 64 rows, so
            // there would be few groups and most of their rows nothing — the mixes' four inject rows, a state
            // layer's 48 of alpha and of beta, the shared expert's one gate row; 866 tokens on the M3 Ultra: 418 →
            // 462 tok/s; FN_SKINNY=0: those too by the products)
            let skinny = std::env::var("FN_SKINNY").map_or(true, |v| v != "0");
            let fit = |w: &Wt| matches!(w.kind, 12 | 13 | 14 | 23 | 20 | 8 | 30) && w.cols % 32 == 0 && !(skinny && w.rows < 64);
            let rest: Vec<(&Wt, usize, usize)> = ws.iter().filter(|w| !fit(w.0)).cloned().collect();
            for (w, ooff, ostride) in ws.iter().filter(|w| fit(w.0)) {
                self.gemm(enc, w, x, out, *ooff, *ostride, nt);
            }
            if rest.is_empty() {
                return;
            }
            return self.mvnb_units(enc, &rest, x, out, nt);
        }
        self.mvnb_units(enc, ws, x, out, nt)
    }

    /// A matrix times the vectors of `nt` tokens with Metal 4's matrix products (gemm.metal): places as `mvnb`'s.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&self, enc: &ComputeCommandEncoderRef, w: &Wt, x: (&Buffer, usize, usize), out: &Buffer, ooff: usize, ostride: usize, nt: usize) {
        self.gemm_raw(enc, (&w.buf, w.off), w.kind, w.rows, w.cols, x, out, ooff, ostride, nt)
    }

    /// `gemm` for a matrix that is bytes somewhere in a buffer (an expert in the arena): its kind, rows and numbers to a row said.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_raw(&self, enc: &ComputeCommandEncoderRef, w: (&Buffer, u64), kind: u32, rows: usize, cols: usize, x: (&Buffer, usize, usize), out: &Buffer, ooff: usize, ostride: usize, nt: usize) {
        assert!(cols % 32 == 0 && matches!(kind, 12 | 13 | 14 | 23 | 20 | 8 | 30 | 18 | 21 | 22 | 42 | 16 | 17 | 29), "a matrix the matrix products are not written for");
        let tall = (rows as u64).div_ceil(64);
        // as many tokens to a group as leaves the graphics processor enough groups to be busy with (kinMetal's rule:
        // 64 with 32-bit numbers, 128 with 16-bit ones, each only while it leaves ~200 groups)
        let widths: &[u64] = if self.half { &[128, 64] } else { &[64] };
        let nrb: u64 = widths.iter().copied().find(|n| tall * (nt as u64).div_ceil(*n) >= 200).unwrap_or(32);
        let kernel = match (self.half, nrb) {
            (true, 128) => "gemm_d128h",
            (true, 64) => "gemm_d64h",
            (true, _) => "gemm_d32h",
            (false, 64) => "gemm_d64",
            _ => "gemm_d32",
        };
        // (16-bit: the vectors' 16-bit copy first, at the same places in a buffer of halves)
        let xh = if self.half { Some(self.halves(enc, x.0, x.1, (nt - 1) * x.2 + cols)) } else { None };
        let xbuf = xh.as_ref().unwrap_or(x.0);
        // A long row and few groups (a mix's narrow product: 320 rows of 10,240 numbers, 140 groups for 866 tokens,
        // each going along the whole row): the row in parts, a group for each part, the parts' sums added after.
        // FN_KSPLIT: the groups wanted (0: no split); 866 tokens on the M3 Ultra: 581 → 597 tok/s, 7,495: 705 → 711.
        let groups = tall * (nt as u64).div_ceil(nrb);
        let want = std::env::var("FN_KSPLIT").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1600);
        let splits = if want > groups { want.div_ceil(groups).min(cols as u64 / 512).max(1) } else { 1 };
        let kper = (cols as u64).div_ceil(splits).next_multiple_of(32);
        let splits = (cols as u64).div_ceil(kper);
        let part = if splits > 1 {
            let want = splits * nt as u64 * rows as u64 * 4;
            let mut kp = self.kpart.borrow_mut();
            if kp.as_ref().map_or(true, |b| b.length() < want) {
                *kp = Some(self.dev.new_buffer(want.next_multiple_of(1 << 20), MTLResourceOptions::StorageModeShared));
            }
            Some(kp.as_ref().unwrap().clone())
        } else {
            None
        };
        let p = GD { kind, rows: rows as u32, rowb: row_bytes(kind, cols) as u32, cols: cols as u32, nt: nt as u32, xoff: x.1 as u32, xs: x.2 as u32, ooff: ooff as u32, os: ostride as u32, pad: [if splits > 1 { kper as u32 } else { 0 }, 0, 0] };
        self.orders.set(self.orders.get() + 1);
        self.fits(kernel, 128);
        self.set4(enc, kernel, kind);
        enc.set_bytes(0, std::mem::size_of::<GD>() as u64, &p as *const GD as *const _);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_buffer(1, Some(w.0), w.1);
        enc.set_buffer(2, Some(xbuf), 0);
        enc.set_buffer(3, Some(part.as_ref().unwrap_or(out)), 0);
        enc.dispatch_thread_groups(MTLSize { width: (nt as u64).div_ceil(nrb), height: tall, depth: splits }, MTLSize { width: 128, height: 1, depth: 1 });
        if let Some(part) = part {
            let k = [rows as u32, nt as u32, splits as u32, ooff as u32, ostride as u32, 0, 0, 0];
            self.orders.set(self.orders.get() + 1);
            enc.set_compute_pipeline_state(&self.k["ksum"]);
            enc.set_bytes(0, 32, k.as_ptr() as *const _);
            enc.set_buffer(30, Some(&self.flag), 0);
            enc.set_buffer(1, Some(&part), 0);
            enc.set_buffer(2, Some(out), 0);
            let per = self.k["ksum"].max_total_threads_per_threadgroup().min(256);
            enc.dispatch_thread_groups(size(((rows * nt) as u64).div_ceil(per)), size(per));
        }
    }

    /// The matrix-product kernel `name` set for the next order: the one made for weights of `kind` (built now if
    /// this is the first order for that kind), or the one for all kinds.
    fn set4(&self, enc: &ComputeCommandEncoderRef, name: &'static str, kind: u32) {
        if !self.by_kind {
            enc.set_compute_pipeline_state(&self.k[name]);
            return;
        }
        let mut k4 = self.k4.borrow_mut();
        let p = k4.entry((name, kind)).or_insert_with(|| {
            let c = FunctionConstantValues::new();
            c.set_constant_value_at_index(&kind as *const u32 as *const _, MTLDataType::UInt, 0);
            let f = self.lib4.as_ref().unwrap().get_function(name, Some(c)).unwrap_or_else(|e| panic!("{name} for kind {kind}: {e}"));
            self.dev.new_compute_pipeline_state_with_function(&f).unwrap_or_else(|e| panic!("{name} for kind {kind}: {e}"))
        });
        enc.set_compute_pipeline_state(p);
    }

    /// The 16-bit copy of `n` floats of `x` from float `xoff` on, at the same places of the buffer of halves
    /// (an order of its own before the product that reads it; the buffer is the same for every product, each
    /// order being carried out before the next).
    pub fn halves(&self, enc: &ComputeCommandEncoderRef, x: &Buffer, xoff: usize, n: usize) -> Buffer {
        let want = ((xoff + n) * 2).next_multiple_of(1 << 20) as u64;
        let mut hx = self.hx.borrow_mut();
        if hx.as_ref().map_or(true, |b| b.length() < want) {
            *hx = Some(self.dev.new_buffer(want, MTLResourceOptions::StorageModeShared));
        }
        let b = hx.as_ref().unwrap().clone();
        let p = [n as u32, xoff as u32, 0, 0];
        self.orders.set(self.orders.get() + 1);
        enc.set_compute_pipeline_state(&self.k["tohalf"]);
        enc.set_bytes(0, 16, p.as_ptr() as *const _);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_buffer(1, Some(x), 0);
        enc.set_buffer(2, Some(&b), 0);
        let per = self.k["tohalf"].max_total_threads_per_threadgroup().min(256);
        enc.dispatch_threads(size(n as u64), size(per));
        b
    }

    /// The attention's scores (p.u[10] = 0) or mix (1) over the tokens' lists of cells as matrix products
    /// (gemm.metal's att_mm): `kv` the kept keys or values, `x` the queries or the shares (`xn` floats of it are
    /// read: copied to 16 bits first where the products are 16-bit), `y` where the result goes; `tall` groups of 64
    /// rows for each of `deep` (token, key head).
    #[allow(clippy::too_many_arguments)]
    pub fn att_mm(&self, enc: &ComputeCommandEncoderRef, p: &S, kv: &Buffer, list: &Buffer, cnt: &Buffer, x: &Buffer, xn: usize, y: &Buffer, tall: usize, deep: usize) {
        let kernel = if self.half { "att_mm16" } else { "att_mm32" };
        let xh = if self.half { Some(self.halves(enc, x, 0, xn)) } else { None };
        self.orders.set(self.orders.get() + 1);
        self.fits(kernel, 128);
        enc.set_compute_pipeline_state(&self.k[kernel]);
        enc.set_bytes(0, std::mem::size_of::<S>() as u64, p as *const S as *const _);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_buffer(1, Some(kv), 0);
        enc.set_buffer(2, Some(list), 0);
        enc.set_buffer(3, Some(cnt), 0);
        enc.set_buffer(4, Some(xh.as_ref().unwrap_or(x)), 0);
        enc.set_buffer(5, Some(y), 0);
        enc.dispatch_thread_groups(MTLSize { width: 1, height: tall as u64, depth: deep as u64 }, MTLSize { width: 128, height: 1, depth: 1 });
    }

    /// One part (0 gate, 1 up, 2 down) of every expert a prompt's tokens picked, as one order (gemm.metal's
    /// gemm_e): `tiles` says where each tile's expert lies in `arena` and which entries are its; the entries'
    /// vectors lie `xs` floats apart in `x`, their results `os` apart in `out` from `ooff` on. `wide`: tiles of 32.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_e(&self, enc: &ComputeCommandEncoderRef, arena: &Buffer, tiles: (&Buffer, u64), n_tiles: usize, part: u32, kind: u32, rows: usize, cols: usize, x: (&Buffer, usize), n_ent: usize, out: (&Buffer, usize, usize), per: usize) {
        if n_tiles == 0 {
            return;
        }
        self.gemm_e_set(enc, arena, tiles, part, kind, rows, cols, x, n_ent, out, per);
        enc.dispatch_thread_groups(MTLSize { width: n_tiles as u64, height: (rows as u64).div_ceil(64), depth: 1 }, MTLSize { width: 128, height: 1, depth: 1 });
    }

    /// `gemm_e` with its grid (tiles, row groups, 1) read from `grid` where the graphics processor wrote it
    /// (model.metal's `egroup`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_e_ind(&self, enc: &ComputeCommandEncoderRef, arena: &Buffer, tiles: (&Buffer, u64), grid: (&Buffer, u64), part: u32, kind: u32, rows: usize, cols: usize, x: (&Buffer, usize), n_ent: usize, out: (&Buffer, usize, usize), per: usize) {
        self.gemm_e_set(enc, arena, tiles, part, kind, rows, cols, x, n_ent, out, per);
        enc.dispatch_thread_groups_indirect(grid.0, grid.1, MTLSize { width: 128, height: 1, depth: 1 });
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_e_set(&self, enc: &ComputeCommandEncoderRef, arena: &Buffer, tiles: (&Buffer, u64), part: u32, kind: u32, rows: usize, cols: usize, x: (&Buffer, usize), n_ent: usize, out: (&Buffer, usize, usize), per: usize) {
        assert!(cols % 32 == 0 && matches!(kind, 12 | 13 | 14 | 23 | 20 | 8 | 30 | 18 | 21 | 22 | 42 | 16 | 17 | 29), "a matrix the matrix products are not written for");
        let kernel = match (self.half, per) {
            (true, 64) => "gemm_e64h",
            (true, 32) => "gemm_e32h",
            (true, 8) => "gemm_e8h",
            (true, _) => "gemm_e16h",
            (false, 32) => "gemm_e32",
            (false, 16) => "gemm_e16",
            (false, 8) => "gemm_e8",
            _ => panic!("tiles of {per} are not made for these products"),
        };
        let p = [kind, rows as u32, row_bytes(kind, cols) as u32, cols as u32, x.1 as u32, out.2 as u32, out.1 as u32, part];
        self.orders.set(self.orders.get() + 1);
        self.fits(kernel, 128);
        enc.set_compute_pipeline_state(&self.k[kernel]);
        enc.set_bytes(0, 32, p.as_ptr() as *const _);
        enc.set_buffer(30, Some(&self.flag), 0);
        // (16-bit: the entries' vectors' 16-bit copy first)
        let xh = if self.half { Some(self.halves(enc, x.0, 0, n_ent * x.1)) } else { None };
        self.set4(enc, kernel, kind);
        enc.set_bytes(0, 32, p.as_ptr() as *const _);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_buffer(1, Some(arena), 0);
        enc.set_buffer(2, Some(tiles.0), tiles.1);
        enc.set_buffer(3, Some(xh.as_ref().unwrap_or(x.0)), 0);
        enc.set_buffer(4, Some(out.0), 0);
    }

    /// `mvnb` by the units (model.metal's mvnb).
    pub fn mvnb_units(&self, enc: &ComputeCommandEncoderRef, ws: &[(&Wt, usize, usize)], x: (&Buffer, usize, usize), out: &Buffer, nt: usize) {
        // (every token through `unit` itself unless FN_MVNB=ready: a unit made ready once and multiplied by the
        // tile's tokens was tried and is slower on the M5 Max — a state layer's products 9.1 s against 7.5 over
        // 1,732 tokens — and its sums differ from `unit`'s in the last bit)
        let whole = std::env::var("FN_MVNB").map_or(true, |v| v != "ready");
        let mut p = MNB { n: ws.len() as u32, sgs: self.sgs as u32, rps: 1, flags: if whole { 2 } else { 0 }, nt: nt as u32, xoff: x.1 as u32, xstride: x.2 as u32, ..MNB::default() };
        self.orders.set(self.orders.get() + 1);
        enc.set_compute_pipeline_state(&self.k["mvnb"]);
        enc.set_buffer(30, Some(&self.flag), 0);
        for j in 0..8 {
            let (w, ooff, ostride) = ws[j.min(ws.len() - 1)];
            if j < ws.len() {
                (p.rows[j], p.kind[j], p.rowb[j], p.units[j], p.ooff[j], p.ostride[j]) = (w.rows as u32, w.kind, row_bytes(w.kind, w.cols) as u32, row_units(w.kind, w.cols) as u32, ooff as u32, ostride as u32);
            }
            enc.set_buffer(1 + j as u64, Some(&w.buf), w.off);
        }
        enc.set_bytes(0, std::mem::size_of::<MNB>() as u64, &p as *const MNB as *const _);
        enc.set_buffer(9, Some(x.0), 0);
        enc.set_buffer(10, Some(out), 0);
        let rows: usize = ws.iter().map(|w| w.0.rows).sum();
        self.fits("mvnb", 32 * self.sgs);
        enc.dispatch_thread_groups(MTLSize { width: (rows as u64).div_ceil(self.sgs), height: (nt as u64).div_ceil(16), depth: 1 }, size(32 * self.sgs));
    }

    /// `gateup` with the shared expert as one more (its gate `gs` and up `us`: whole tensors).
    #[allow(clippy::too_many_arguments)]
    pub fn gateup2(&self, enc: &ComputeCommandEncoderRef, kind: u32, cols: usize, ff: usize, n_used: usize, ge: (&Buffer, u64), ue: (&Buffer, u64), off: &Buffer, gs: &Wt, us: &Wt, h: &Buffer, act: &Buffer, raw: bool, rps: u64) {
        self.gateup2_at(enc, kind, cols, ff, n_used, ge, ue, (off, 0), gs, us, (h, 0), (act, 0), raw, rps)
    }

    /// `gateup2` with the places, the vector and the result each beginning so many bytes into its buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn gateup2_at(&self, enc: &ComputeCommandEncoderRef, kind: u32, cols: usize, ff: usize, n_used: usize, ge: (&Buffer, u64), ue: (&Buffer, u64), off: (&Buffer, u64), gs: &Wt, us: &Wt, h: (&Buffer, u64), act: (&Buffer, u64), raw: bool, rps: u64) {
        assert!(gs.rows == ff && us.rows == ff && gs.cols == cols && us.cols == cols);
        let p = P { kind, rowb: row_bytes(kind, cols) as u32, units: row_units(kind, cols) as u32, flags: if raw { 2 } else { 0 }, sgs: self.sgs as u32, rps: rps as u32, n_used: n_used as u32, ff: ff as u32,
            kind2: gs.kind, rowb2: row_bytes(gs.kind, cols) as u32, units2: row_units(gs.kind, cols) as u32, pad0: us.kind, pad1: row_bytes(us.kind, cols) as u32, pad2: row_units(us.kind, cols) as u32, ..P::default() };
        self.depth(enc, "gateup2", &[(3, off.0), (4, h.0), (5, act.0)]);
        self.orders.set(self.orders.get() + 1);
        enc.set_compute_pipeline_state(&self.k[self.deep("gateup2")]);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
        enc.set_buffer(1, Some(ge.0), ge.1);
        enc.set_buffer(2, Some(ue.0), ue.1);
        enc.set_buffer(3, Some(off.0), off.1);
        enc.set_buffer(4, Some(h.0), h.1);
        enc.set_buffer(5, Some(act.0), act.1);
        enc.set_buffer(6, Some(&gs.buf), gs.off);
        enc.set_buffer(7, Some(&us.buf), us.off);
        self.rows(enc, "gateup2", (n_used + 1) * ff, rps);
    }

    /// `down` with the shared expert's down (`ds`, a whole tensor) times its own result, which lies after the
    /// picked experts' in `act`, added.
    #[allow(clippy::too_many_arguments)]
    pub fn down2(&self, enc: &ComputeCommandEncoderRef, kind: u32, ff: usize, rows: usize, n_used: usize, de: (&Buffer, u64), off: &Buffer, ds: &Wt, act: &Buffer, sw: &Buffer, out: &Buffer, ooff: usize, add: bool, rps: u64) {
        self.down2_at(enc, kind, ff, rows, n_used, de, (off, 0), ds, (act, 0), (sw, 0), out, ooff, add, rps)
    }

    /// `down2` with the places, the experts' results and the shares each beginning so many bytes into its buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn down2_at(&self, enc: &ComputeCommandEncoderRef, kind: u32, ff: usize, rows: usize, n_used: usize, de: (&Buffer, u64), off: (&Buffer, u64), ds: &Wt, act: (&Buffer, u64), sw: (&Buffer, u64), out: &Buffer, ooff: usize, add: bool, rps: u64) {
        assert!(ds.rows == rows && ds.cols == ff);
        let p = P { kind: ds.kind, rowb: row_bytes(ds.kind, ff) as u32, units: row_units(ds.kind, ff) as u32, rows: rows as u32, flags: add as u32, ooff: ooff as u32, sgs: self.sgs as u32, rps: rps as u32, n_used: n_used as u32, ff: ff as u32,
            kind2: kind, rowb2: row_bytes(kind, ff) as u32, units2: row_units(kind, ff) as u32, ..P::default() };
        self.depth(enc, "down2", &[(2, off.0), (3, act.0), (4, sw.0), (5, out)]);
        self.orders.set(self.orders.get() + 1);
        enc.set_compute_pipeline_state(&self.k[self.deep("down2")]);
        enc.set_buffer(30, Some(&self.flag), 0);
        enc.set_bytes(0, std::mem::size_of::<P>() as u64, &p as *const P as *const _);
        enc.set_buffer(1, Some(de.0), de.1);
        enc.set_buffer(2, Some(off.0), off.1);
        enc.set_buffer(3, Some(act.0), act.1);
        enc.set_buffer(4, Some(sw.0), sw.1);
        enc.set_buffer(5, Some(out), 0);
        enc.set_buffer(6, Some(&ds.buf), ds.off);
        self.rows(enc, "down2", rows, rps);
    }

    /// One of model.metal's orders: its numbers, its buffers in turn (each with where it begins, in bytes), and
    /// either `n` groups of 32 threads (`groups`) or `n` threads.
    pub fn small(&self, enc: &ComputeCommandEncoderRef, kernel: &str, p: &S, bufs: &[(&Buffer, u64)], n: usize, groups: bool) {
        let bound: Vec<(u64, &Buffer)> = bufs.iter().enumerate().map(|(i, (b, _))| (1 + i as u64, *b)).collect();
        self.depth(enc, kernel, &bound);
        let pipe = self.deep(kernel);
        let z = self.tk.get() as u64;
        self.orders.set(self.orders.get() + 1);
        enc.set_compute_pipeline_state(&self.k[pipe]);
        enc.set_bytes(0, std::mem::size_of::<S>() as u64, p as *const S as *const _);
        enc.set_buffer(30, Some(&self.flag), 0);
        for (i, (b, off)) in bufs.iter().enumerate() {
            enc.set_buffer(1 + i as u64, Some(b), *off);
        }
        if kernel == "route" {
            // (a group of 32 threads a token)
            enc.dispatch_thread_groups(size(n as u64), size(32));
            return;
        }
        if kernel == "egroup" {
            // (one threadgroup, a thread an expert)
            enc.dispatch_thread_groups(size(n as u64), size(512));
            return;
        }
        if kernel == "dattn" || kernel == "dattn32" || kernel == "dattn16" {
            // (a piece of cells and a key head a threadgroup of 256: n pieces, two key heads)
            self.fits(pipe, 256);
            enc.dispatch_thread_groups(MTLSize { width: n as u64, height: 2, depth: 1 }, size(256));
            return;
        }
        if kernel == "gnormw" || kernel == "ichoose" || kernel == "combnorm" || kernel == "mtpin" {
            enc.dispatch_thread_groups(MTLSize { width: n as u64, height: 1, depth: z }, size(1024));
            return;
        }
        if groups {
            self.fits(pipe, 32);
            enc.dispatch_thread_groups(MTLSize { width: n as u64, height: 1, depth: z }, size(32));
        } else {
            let per = self.k[pipe].max_total_threads_per_threadgroup().min(256);
            self.fits(pipe, per);
            enc.dispatch_threads(MTLSize { width: n as u64, height: 1, depth: z }, size(per));
        }
    }

    /// One of model.metal's orders over a grid of groups of 32 threads, `x` by `y` by `z` of them.
    pub fn grid(&self, enc: &ComputeCommandEncoderRef, kernel: &str, p: &S, bufs: &[(&Buffer, u64)], x: usize, y: usize, z: usize) {
        self.orders.set(self.orders.get() + 1);
        self.fits(kernel, 32);
        enc.set_compute_pipeline_state(&self.k[kernel]);
        enc.set_bytes(0, std::mem::size_of::<S>() as u64, p as *const S as *const _);
        enc.set_buffer(30, Some(&self.flag), 0);
        for (i, (b, off)) in bufs.iter().enumerate() {
            enc.set_buffer(1 + i as u64, Some(b), *off);
        }
        enc.dispatch_thread_groups(MTLSize { width: x as u64, height: y as u64, depth: z as u64 }, size(32));
    }

    /// Orders written by `f`, sent and waited for: the seconds from sending to done.
    pub fn run(&self, f: impl FnOnce(&ComputeCommandEncoderRef)) -> f64 {
        let mut secs = 0.0;
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            f(enc);
            enc.end_encoding();
            let t = std::time::Instant::now();
            cb.commit();
            cb.wait_until_completed();
            secs = t.elapsed().as_secs_f64();
            assert!(cb.status() == MTLCommandBufferStatus::Completed, "the graphics processor did not finish its orders");
        });
        secs
    }
}

impl Default for Gpu {
    fn default() -> Self {
        Self::new()
    }
}

/// Numbers that are the same every run: xorshift, as floats in [-1, 1).
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn float(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
    pub fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.float()).collect()
    }
    pub fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n
    }
}

/// What the processor's own arithmetic says of rows of weights times x: each row's product and the sum of
/// its terms' sizes (what an error is measured against), in 64-bit floats over the weights as flashnext's
/// decoders give them. `data`: whole rows of `cols` weights.
pub fn cpu_rows(kind: u32, data: &[u8], cols: usize, x: &[f32]) -> Vec<(f64, f64)> {
    let rb = row_bytes(kind, cols);
    let rows = data.len() / rb;
    let mut out = vec![(0.0f64, 0.0f64); rows];
    let workers = std::thread::available_parallelism().map_or(8, |n| n.get()).min(16);
    let per = rows.div_ceil(workers).max(1);
    std::thread::scope(|s| {
        for (o, d) in out.chunks_mut(per).zip(data.chunks(per * rb)) {
            s.spawn(move || {
                let mut w = vec![0f32; cols];
                for (y, row) in o.iter_mut().zip(d.chunks_exact(rb)) {
                    flashnext::quant::decode(kind, row, &mut w);
                    let (mut a, mut b) = (0.0f64, 0.0f64);
                    for (wv, xv) in w.iter().zip(x) {
                        let t = *wv as f64 * *xv as f64;
                        a += t;
                        b += t.abs();
                    }
                    *y = (a, b);
                }
            });
        }
    });
    out
}
