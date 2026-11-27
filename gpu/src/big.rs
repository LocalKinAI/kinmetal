//! A large model's products by themselves: every matrix of a GGUF file whose weights are 4 or 6 bits
//! (Q4_K, Q6_K) times a vector, once each, as a token would need them — with kernels written the way the
//! small models' are. Nothing else of the model is here (no attention, no state, no text): it answers one
//! question, how long the multiplying alone takes, before anyone writes the rest.
//!   kgpu <model.gguf> products
use kinfer_core::gguf::{self, Gguf};
use metal::*;
use std::time::Instant;

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q { uint rows, nsb, sgs, pad; };

static inline float half_at(const device uchar *p) {
    return float(as_type<half>(ushort(ushort(p[0]) | (ushort(p[1]) << 8))));
}

// the scale and the offset (6 bits each) of run j of a Q4_K block; q: the block's 12 bytes of them
static inline void scale_min(const device uchar *q, uint j, thread float &sc, thread float &m) {
    if (j < 4) {
        sc = float(q[j] & 63);
        m = float(q[j + 4] & 63);
    } else {
        sc = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Q4_K: 256 weights to a block of 144 bytes: two half-precision numbers (a scale and an offset for the block),
// 12 bytes holding 8 scales and 8 offsets of 6 bits, then 128 bytes of 4-bit weights: 32 bytes hold two runs
// of 32 weights, one in the low halves of the bytes, one in the high. A row is shared by 32 threads; a thread
// takes every 32nd such pair of runs, four bytes at a time (a mask leaves four weights in four bytes, which
// become four floats at once). xs: the vector's sums over runs of 32, for the offsets.
kernel void mv_q4k(constant Q &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(2)]],
                   const device float4 *x [[buffer(3)]], const device float *xs [[buffer(4)]], device float *out [[buffer(5)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r = tg.x * p.sgs + sg;
    if (r >= p.rows) return;
    uint row = r * p.nsb * 144;
    float sum = 0.0f;
    for (uint pr = ti; pr < p.nsb * 4; pr += 32) {
        uint blk = row + (pr / 4) * 144;
        uint c = pr & 3;
        float sc0, m0, sc1, m1;
        scale_min(W + blk + 4, 2 * c, sc0, m0);
        scale_min(W + blk + 4, 2 * c + 1, sc1, m1);
        uint w4 = (blk + 16 + c * 32) / 4;
        uint xb = pr * 16;
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (uint l = 0; l < 8; l++) {
            uint v = W4[w4 + l];
            a0 += float4(as_type<uchar4>(v & 0x0F0F0F0Fu)) * x[xb + l];
            a1 += float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)) * x[xb + 8 + l];
        }
        float d = half_at(W + blk), dmin = half_at(W + blk + 2);
        sum += d * (sc0 * (a0.x + a0.y + a0.z + a0.w) + sc1 * (a1.x + a1.y + a1.z + a1.w)) - dmin * (m0 * xs[2 * pr] + m1 * xs[2 * pr + 1]);
    }
    sum = simd_sum(sum);
    if (ti == 0) out[r] = sum;
}

// Q6_K: 256 weights to a block: 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 scales of 8 bits, one
// half-precision number (210 bytes in the file; here each block is given 2 bytes more, so that it begins on a
// word). 16 bytes of the high bits and 32 of the low hold four runs of 16 weights: a thread takes every 32nd
// such four, a word at a time.
kernel void mv_q6k(constant Q &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(2)]],
                   const device float4 *x [[buffer(3)]], device float *out [[buffer(5)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r = tg.x * p.sgs + sg;
    if (r >= p.rows) return;
    uint row = r * p.nsb * 212;
    float sum = 0.0f;
    const uint lo = 0x0F0F0F0Fu, two = 0x03030303u;
    for (uint un = ti; un < p.nsb * 4; un += 32) {
        uint blk = row + (un / 4) * 212;
        uint n = (un >> 1) & 1, lh = un & 1;
        uint ql = (blk + n * 64 + lh * 16) / 4, qh = (blk + 128 + n * 32 + lh * 16) / 4;
        uint xb = (un / 4) * 64 + n * 32 + lh * 4;
        float4 a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f), a4 = float4(0.0f);
        for (uint i = 0; i < 4; i++) {
            uint a = W4[ql + i], b = W4[ql + 8 + i], h = W4[qh + i];
            a1 += (float4(as_type<uchar4>((a & lo) | ((h & two) << 4))) - 32.0f) * x[xb + i];
            a2 += (float4(as_type<uchar4>((b & lo) | (((h >> 2) & two) << 4))) - 32.0f) * x[xb + 8 + i];
            a3 += (float4(as_type<uchar4>(((a >> 4) & lo) | (((h >> 4) & two) << 4))) - 32.0f) * x[xb + 16 + i];
            a4 += (float4(as_type<uchar4>(((b >> 4) & lo) | (((h >> 6) & two) << 4))) - 32.0f) * x[xb + 24 + i];
        }
        const device uchar *sc = W + blk + 192 + n * 8 + lh;
        sum += half_at(W + blk + 208) * (float(as_type<char>(sc[0])) * (a1.x + a1.y + a1.z + a1.w) + float(as_type<char>(sc[2])) * (a2.x + a2.y + a2.z + a2.w)
             + float(as_type<char>(sc[4])) * (a3.x + a3.y + a3.z + a3.w) + float(as_type<char>(sc[6])) * (a4.x + a4.y + a4.z + a4.w));
    }
    sum = simd_sum(sum);
    if (ti == 0) out[r] = sum;
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Q {
    rows: u32,
    nsb: u32,
    sgs: u32,
    pad: u32,
}

fn half(b: &[u8]) -> f64 {
    kinfer_core::num::f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64
}

/// Row `r` of a Q4_K matrix as numbers, by the format's own rule (ggml's dequantize_row_q4_K).
fn row_q4k(data: &[u8], cols: usize, r: usize) -> Vec<f64> {
    let nsb = cols / 256;
    let mut y = vec![0.0; cols];
    for b in 0..nsb {
        let blk = &data[(r * nsb + b) * 144..(r * nsb + b + 1) * 144];
        let (d, dmin) = (half(&blk[0..2]), half(&blk[2..4]));
        let (q, qs) = (&blk[4..16], &blk[16..144]);
        for j in 0..8 {
            let (sc, m) = if j < 4 { (q[j] & 63, q[j + 4] & 63) } else { ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)) };
            for l in 0..32 {
                let v = qs[(j / 2) * 32 + l];
                let nib = if j % 2 == 0 { v & 0xF } else { v >> 4 };
                y[b * 256 + j * 32 + l] = d * sc as f64 * nib as f64 - dmin * m as f64;
            }
        }
    }
    y
}

/// Row `r` of a Q6_K matrix as numbers (ggml's dequantize_row_q6_K).
fn row_q6k(data: &[u8], cols: usize, r: usize) -> Vec<f64> {
    let nsb = cols / 256;
    let mut y = vec![0.0; cols];
    for b in 0..nsb {
        let blk = &data[(r * nsb + b) * 210..(r * nsb + b + 1) * 210];
        let d = half(&blk[208..210]);
        for n in 0..2 {
            let (ql, qh, sc) = (&blk[n * 64..n * 64 + 64], &blk[128 + n * 32..128 + n * 32 + 32], &blk[192 + n * 8..192 + n * 8 + 8]);
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                let at = b * 256 + n * 128 + l;
                y[at] = d * (sc[is] as i8) as f64 * q1 as f64;
                y[at + 32] = d * (sc[is + 2] as i8) as f64 * q2 as f64;
                y[at + 64] = d * (sc[is + 4] as i8) as f64 * q3 as f64;
                y[at + 96] = d * (sc[is + 6] as i8) as f64 * q4 as f64;
            }
        }
    }
    y
}

struct Mat {
    name: String,
    kind: String,
    ty: u32,
    rows: usize,
    cols: usize,
    w: Buffer,
    bytes: usize,
}

pub fn products(path: &str) {
    let t0 = Instant::now();
    let file = std::fs::read(path).expect("read the model");
    let g = Gguf::parse(&file).expect("gguf");
    let dev = Device::system_default().expect("no graphics processor");
    let lib = dev.new_library_with_source(SRC, &CompileOptions::new()).expect("the graphics processor's program");
    let k4 = dev.new_compute_pipeline_state_with_function(&lib.get_function("mv_q4k", None).unwrap()).unwrap();
    let k6 = dev.new_compute_pipeline_state_with_function(&lib.get_function("mv_q6k", None).unwrap()).unwrap();
    let shared = MTLResourceOptions::StorageModeShared;
    let sgs: u64 = std::env::var("KGPU_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);

    // every matrix a token multiplies by: not the token matrix (a row of it is looked up), not the head that
    // guesses further tokens ahead (plain writing does not run it)
    let mut mats = Vec::new();
    let (mut weights, mut bytes) = (0usize, 0usize);
    for t in g.tensors.iter() {
        if t.dims.len() != 2 || !(t.ty == gguf::Q4_K || t.ty == gguf::Q6_K) || t.name == "token_embd.weight" || t.name.starts_with("blk.") && t.name.contains("nextn") || t.name.starts_with("nextn") {
            continue;
        }
        let (cols, rows) = (t.dims[0], t.dims[1]);
        assert!(cols % 256 == 0, "{}: a row is not whole blocks", t.name);
        let kind = t.name.split('.').skip(if t.name.starts_with("blk.") { 2 } else { 0 }).collect::<Vec<_>>().join(".");
        let w = if t.ty == gguf::Q6_K {
            // each block of 210 bytes given 2 more, so that it begins on a word
            let blocks = t.data.len() / 210;
            let w = dev.new_buffer((blocks * 212) as u64, shared);
            // SAFETY: the buffer was made this long just above
            let into = unsafe { std::slice::from_raw_parts_mut(w.contents() as *mut u8, blocks * 212) };
            for (b, blk) in t.data.chunks_exact(210).enumerate() {
                into[b * 212..b * 212 + 210].copy_from_slice(blk);
            }
            w
        } else {
            dev.new_buffer_with_data(t.data.as_ptr() as *const _, t.data.len() as u64, shared)
        };
        weights += rows * cols;
        bytes += t.data.len();
        mats.push(Mat { name: t.name.to_string(), kind, ty: t.ty, rows, cols, w, bytes: t.data.len() });
    }
    eprintln!(
        "[{}; {} matrices, {:.2} thousand million weights, {:.2} GiB, on the graphics processor after {:.1} s]",
        dev.name(), mats.len(), weights as f64 / 1e9, bytes as f64 / 1073741824.0, t0.elapsed().as_secs_f64()
    );

    // a vector for every width there is (and its sums over runs of 32), room for every height
    let widths: std::collections::BTreeSet<usize> = mats.iter().map(|m| m.cols).collect();
    let heights: std::collections::BTreeSet<usize> = mats.iter().map(|m| m.rows).collect();
    let mut xs = std::collections::BTreeMap::new();
    for &n in &widths {
        let v: Vec<f32> = (0..n).map(|i| (((i * 2654435761usize) >> 7) % 2001) as f32 / 1000.0 - 1.0).collect();
        let s: Vec<f32> = v.chunks(32).map(|c| c.iter().sum()).collect();
        let xb = dev.new_buffer_with_data(v.as_ptr() as *const _, (n * 4) as u64, shared);
        let sb = dev.new_buffer_with_data(s.as_ptr() as *const _, (s.len() * 4) as u64, shared);
        xs.insert(n, (v, xb, sb));
    }
    let outs: std::collections::BTreeMap<usize, Buffer> = heights.iter().map(|&n| (n, dev.new_buffer((n * 4 + 64) as u64, shared))).collect();
    let queue = dev.new_command_queue();
    let order = |enc: &ComputeCommandEncoderRef, m: &Mat| {
        let (_, xb, sb) = &xs[&m.cols];
        let q = Q { rows: m.rows as u32, nsb: (m.cols / 256) as u32, sgs: sgs as u32, pad: 0 };
        enc.set_compute_pipeline_state(if m.ty == gguf::Q4_K { &k4 } else { &k6 });
        enc.set_bytes(0, 16, &q as *const Q as *const _);
        enc.set_buffer(1, Some(&m.w), 0);
        enc.set_buffer(2, Some(&m.w), 0);
        enc.set_buffer(3, Some(xb), 0);
        enc.set_buffer(4, Some(sb), 0);
        enc.set_buffer(5, Some(&outs[&m.rows]), 0);
        enc.dispatch_thread_groups(MTLSize { width: (m.rows as u64).div_ceil(sgs), height: 1, depth: 1 }, MTLSize { width: 32 * sgs, height: 1, depth: 1 });
    };
    let run = |f: &dyn Fn(&ComputeCommandEncoderRef)| -> f64 {
        let t = Instant::now();
        objc::rc::autoreleasepool(|| {
            let cb = queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            f(enc);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert!(cb.status() == MTLCommandBufferStatus::Completed, "the graphics processor did not finish its orders");
        });
        t.elapsed().as_secs_f64()
    };

    // right? one matrix of each kind against the format's rule worked out on the processor
    for ty in [gguf::Q4_K, gguf::Q6_K] {
        let Some(m) = mats.iter().find(|m| m.ty == ty && m.rows >= 64) else { continue };
        let t = g.tensor(&m.name).unwrap();
        run(&|enc| order(enc, m));
        // SAFETY: the buffer has room for the matrix's rows, and the graphics processor has finished
        let got = unsafe { std::slice::from_raw_parts(outs[&m.rows].contents() as *const f32, m.rows) };
        let x = &xs[&m.cols].0;
        let mut worst = 0.0f64;
        for r in [0, 1, 2, 31, 32, 33, m.rows / 2, m.rows - 2, m.rows - 1] {
            let y = if ty == gguf::Q4_K { row_q4k(t.data, m.cols, r) } else { row_q6k(t.data, m.cols, r) };
            let (want, size): (f64, f64) = y.iter().zip(x).fold((0.0, 0.0), |(s, a), (w, x)| (s + w * *x as f64, a + (w * *x as f64).abs()));
            worst = worst.max((got[r] as f64 - want).abs() / size.max(1e-9));
        }
        eprintln!("   {} ({} x {}, {}): against the format's rule on the processor, 9 rows, worst difference {:.1e} of the sum's size", m.name, m.rows, m.cols, if ty == gguf::Q4_K { "Q4_K" } else { "Q6_K" }, worst);
    }

    // by kind, then the whole token
    let mut kinds: Vec<String> = Vec::new();
    for m in &mats {
        if !kinds.contains(&m.kind) {
            kinds.push(m.kind.clone());
        }
    }
    let mut sum = 0.0;
    for k in &kinds {
        let these: Vec<&Mat> = mats.iter().filter(|m| &m.kind == k).collect();
        let best = (0..4).map(|_| run(&|enc| these.iter().for_each(|m| order(enc, m)))).fold(f64::MAX, f64::min);
        let (w, b): (usize, usize) = these.iter().fold((0, 0), |(w, b), m| (w + m.rows * m.cols, b + m.bytes));
        sum += best;
        eprintln!(
            "   {:22} {:3} x {:6} x {:6} {}  {:7.2} ms   {:5.0} thousand million weights a second, {:4.0} GB/s",
            k, these.len(), these[0].rows, these[0].cols, if these.iter().all(|m| m.ty == gguf::Q4_K) { "4 bits  " } else if these.iter().all(|m| m.ty == gguf::Q6_K) { "6 bits  " } else { "4 and 6 " },
            best * 1e3, w as f64 / best / 1e9, b as f64 / best / 1e9
        );
    }
    let mut all: Vec<f64> = (0..6).map(|_| run(&|enc| mats.iter().for_each(|m| order(enc, m)))).collect();
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!("   by kind, added up: {:.1} ms", sum * 1e3);
    eprintln!(
        "one token's products in one go: best {:.1} ms, middle {:.1} ms = at most {:.1} tokens a second if everything else cost nothing ({:.0} GB/s)",
        all[0] * 1e3, all[all.len() / 2] * 1e3, 1.0 / all[0], bytes as f64 / all[0] / 1e9
    );
}
