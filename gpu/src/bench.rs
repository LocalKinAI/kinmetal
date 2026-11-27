//! What this machine's graphics processor is good at, in the terms our engine's kernels are written in:
//!   kgpu x gpubench
//! Each test alone, best of three: reading memory, arithmetic in registers, 8 x 8 matrix products out of a
//! group's own memory (with and without the batch product's barriers), 4-bit weights made floats, and what
//! an order costs. No model is read.
use metal::*;
use std::time::Instant;

const SRC: &str = r#"
struct Q { uint n, k, rows, cols; };

// memory: every thread adds up a stretch of k float4s (16 k bytes)
kernel void read4(constant Q &p [[buffer(0)]], const device float4 *x [[buffer(1)]], device float *out [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    float4 s = float4(0.0f);
    uint at = i * p.k;
    for (uint j = 0; j < p.k; j++) s += x[at + j];
    out[i] = s.x + s.y + s.z + s.w;
}

// arithmetic: k rounds of four float4 multiply-adds a thread, nothing read
kernel void alu(constant Q &p [[buffer(0)]], device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    float4 a = float4(float(i & 1023) * 1e-6f), b = a + 1.0f, c = a + 2.0f, d = a + 3.0f;
    float4 m = float4(0.999f), q = float4(0.001f);
    for (uint j = 0; j < p.k; j++) { a = a * m + q; b = b * m + q; c = c * m + q; d = d * m + q; }
    float4 s = a + b + c + d;
    out[i] = s.x + s.y + s.z + s.w;
}

// 8 x 8 matrix products out of the group's own memory: 128 threads, each of the four smaller groups k products
kernel void mm8(constant Q &p [[buffer(0)]], device float *out [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]],
                ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sa[1024];
    threadgroup float sb[1024];
    for (uint j = 0; j < 8; j++) { sa[t * 8 + j] = float(t + j) * 1e-3f; sb[t * 8 + j] = float(t ^ j) * 1e-3f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint r = 0; r < p.k; r++) {
        simdgroup_float8x8 ma, mb;
        simdgroup_load(ma, sa + (sg * 8) * 32 + (r & 3) * 8, 32);
        simdgroup_load(mb, sb + ((r & 3) * 8) * 32 + sg * 8, 32);
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, sa + (sg * 8) * 32, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) out[tg.x] = sa[0] + sa[8 * 32] + sa[16 * 32] + sa[24 * 32];
}

// the same products as the batch product does them: every round the threads put 8 numbers each into the two
// shared squares, wait for one another, and each smaller group multiplies 16 x 16 as four 8 x 8 products
kernel void mm8b(constant Q &p [[buffer(0)]], device float *out [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]],
                 ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sa[1024];
    threadgroup float sb[1024];
    threadgroup float sc[1024];
    uint mine = t / 4, part = (t % 4) * 8;
    uint sr = sg & 1, sq = sg >> 1;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (uint r = 0; r < p.k; r++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 8; j++) { sa[mine * 32 + part + j] = float(t + j + r) * 1e-4f; sb[(part + j) * 32 + mine] = float((t ^ j) + r) * 1e-4f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kb = 0; kb < 4; kb++) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sa + (16 * sr) * 32 + kb * 8, 32);
            simdgroup_load(ma1, sa + (16 * sr + 8) * 32 + kb * 8, 32);
            simdgroup_load(mb0, sb + (kb * 8) * 32 + 16 * sq, 32);
            simdgroup_load(mb1, sb + (kb * 8) * 32 + 16 * sq + 8, 32);
            simdgroup_multiply_accumulate(acc0, ma0, mb0, acc0);
            simdgroup_multiply_accumulate(acc2, ma1, mb0, acc2);
            simdgroup_multiply_accumulate(acc1, ma0, mb1, acc1);
            simdgroup_multiply_accumulate(acc3, ma1, mb1, acc3);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc0, sc + (16 * sr) * 32 + 16 * sq, 32);
    simdgroup_store(acc1, sc + (16 * sr) * 32 + 16 * sq + 8, 32);
    simdgroup_store(acc2, sc + (16 * sr + 8) * 32 + 16 * sq, 32);
    simdgroup_store(acc3, sc + (16 * sr + 8) * 32 + 16 * sq + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) out[tg.x] = sc[0] + sc[33];
}

// 4-bit weights made floats as the batch product reads them: four threads to a row, each with 8 of every 32
kernel void deq(constant Q &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(3)]],
                const device float *WF [[buffer(4)]], device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint row = i / 4, part = (i % 4) * 8;
    if (row >= p.rows) return;
    float4 s = float4(0.0f);
    for (uint k0 = 0; k0 < p.cols; k0 += 32) {
        float4 a, b;
        weights8(0, W, W4, WF, 0, row, p.cols, k0 + part, 0, a, b);
        s += a + b;
    }
    out[i] = s.x + s.y + s.z + s.w;
}

// 4-bit weights times one vector the single-token way: 32 threads to a row, each with every 32nd piece
kernel void mv1(constant Q &p [[buffer(0)]], const device uchar *W [[buffer(1)]], const device uint *W4 [[buffer(3)]],
                const device float4 *x [[buffer(4)]], device float *out [[buffer(2)]],
                uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint r = tg.x * 2 + sg;
    if (r >= p.rows) return;
    float v = simd_sum(row_part(0, W, W4, x, r * (p.cols / 256) * 144, p.cols / 256, ti));
    if (ti == 0) out[r] = v;
}

kernel void nothing(constant Q &p [[buffer(0)]], device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) out[0] = float(p.n);
}
"#;

/// The same matrix products through Metal 4's tensor operations (what an M5's graphics processor has its own
/// units for), as llama.cpp's batch product lays them out: a group of 128 threads has 64 rows of weights and 32
/// vectors, 32 numbers of each at a time, in its own memory. Built at language version 4.0; a machine that
/// cannot build it skips the test.
const SRC_T: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct Q { uint n, k, rows, cols; };

template <typename T>
static inline void mmt(constant Q &p, device float *out, uint3 tg, ushort t, threadgroup T *sa, threadgroup T *sb, threadgroup float *sc) {
    constexpr int NR0 = 64, NR1H = 16, NK = 32;
    auto tA = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));
    auto tB0 = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(NK, NR1H));
    auto tB1 = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(sb + NR1H * NK, dextents<int32_t, 2>(NK, NR1H));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1H, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
    for (uint r = 0; r < p.k; r++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 16; j++) sa[t * 16 + j] = T(float(t + j + r) * 1e-4f);
        for (uint j = 0; j < 8; j++) sb[t * 8 + j] = T(float((t ^ j) + r) * 1e-4f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);
        auto sB1 = tB1.slice(0, 0);
        mm.run(sB0, sA, cT0);
        mm.run(sB1, sA, cT1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1H));
    cT0.store(tC0);
    auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + NR1H * NR0, dextents<int32_t, 2>(NR0, NR1H));
    cT1.store(tC1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) out[tg.x] = sc[0] + sc[65] + sc[NR1H * NR0 + 3];
}

kernel void mmt_f(constant Q &p [[buffer(0)]], device float *out [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]],
                  ushort t [[thread_index_in_threadgroup]]) {
    threadgroup float sa[2048];
    threadgroup float sb[1024];
    threadgroup float sc[2048];
    mmt<float>(p, out, tg, t, sa, sb, sc);
}

kernel void mmt_h(constant Q &p [[buffer(0)]], device float *out [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]],
                  ushort t [[thread_index_in_threadgroup]]) {
    threadgroup half sa[2048];
    threadgroup half sb[1024];
    threadgroup float sc[2048];
    mmt<half>(p, out, tg, t, sa, sb, sc);
}
"#;

/// Compile options at Metal language version 4.0 (the tensor headers are there only from it).
pub(crate) fn metal4() -> CompileOptions {
    use objc::{msg_send, sel, sel_impl};
    let o = CompileOptions::new();
    // SAFETY: MTLCompileOptions has this setter; the value is MTLLanguageVersion4_0
    unsafe {
        let obj: *mut objc::runtime::Object = foreign_types::ForeignType::as_ptr(&o) as *mut _;
        let _: () = msg_send![obj, setLanguageVersion: (4u64 << 16)];
    }
    o
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Q {
    n: u32,
    k: u32,
    rows: u32,
    cols: u32,
}

pub fn run() {
    let dev = Device::system_default().expect("a graphics processor");
    let src = format!("#include <metal_simdgroup_matrix>\n{}{}{}", crate::ornith_gpu::SRC, crate::ornith_batch::SRC, SRC);
    let lib = dev.new_library_with_source(&src, &CompileOptions::new()).expect("the program");
    let kernel = |name: &str| dev.new_compute_pipeline_state_with_function(&lib.get_function(name, None).unwrap()).unwrap();
    let queue = dev.new_command_queue();
    let shared = MTLResourceOptions::StorageModeShared;
    let size1 = |w: u64| MTLSize { width: w, height: 1, depth: 1 };
    // best of three, each sent and waited for by itself, after one run that is not counted
    let time = |f: &dyn Fn(&ComputeCommandEncoderRef)| -> f64 {
        let mut best = f64::MAX;
        for round in 0..4 {
            let s = objc::rc::autoreleasepool(|| {
                let cb = queue.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                f(enc);
                enc.end_encoding();
                let t = Instant::now();
                cb.commit();
                cb.wait_until_completed();
                t.elapsed().as_secs_f64()
            });
            if round > 0 {
                best = best.min(s);
            }
        }
        best
    };
    println!("{} ({} MiB it may use)", dev.name(), dev.recommended_max_working_set_size() >> 20);
    let out = dev.new_buffer(64 << 20, shared);

    // memory
    let gib = 4u64;
    let big = dev.new_buffer(gib << 30, shared);
    // SAFETY: the buffer is that long; every page is written so that it is there before the timing
    unsafe { std::ptr::write_bytes(big.contents() as *mut u8, 0x11, (gib << 30) as usize) };
    for k in [8u32, 32, 128] {
        let n = ((gib << 30) / 16 / k as u64) as u32;
        let (p, q) = (kernel("read4"), Q { n, k, ..Q::default() });
        let s = time(&|enc| {
            enc.set_compute_pipeline_state(&p);
            enc.set_bytes(0, 16, &q as *const Q as *const _);
            enc.set_buffer(1, Some(&big), 0);
            enc.set_buffer(2, Some(&out), 0);
            enc.dispatch_threads(size1(n as u64), size1(64));
        });
        println!("memory read, {:>4} bytes a thread:            {:>7.0} GB a second", 16 * k, (gib << 30) as f64 / 1e9 / s);
    }

    // arithmetic
    let (n, k) = (4u32 << 20, 256u32);
    let (p, q) = (kernel("alu"), Q { n, k, ..Q::default() });
    let s = time(&|enc| {
        enc.set_compute_pipeline_state(&p);
        enc.set_bytes(0, 16, &q as *const Q as *const _);
        enc.set_buffer(2, Some(&out), 0);
        enc.dispatch_threads(size1(n as u64), size1(64));
    });
    println!("arithmetic in registers:                        {:>7.0} thousand million multiply-adds a second", n as f64 * k as f64 * 16.0 / 1e9 / s);

    // matrix products
    for (name, per, label) in [("mm8", 4.0 * 512.0, "8 x 8 products, nothing between them:          "), ("mm8b", 4.0 * 4.0 * 512.0, "8 x 8 products as the batch product does them:  ")] {
        let (groups, k) = (16384u32, 256u32);
        let (p, q) = (kernel(name), Q { n: groups, k, ..Q::default() });
        let s = time(&|enc| {
            enc.set_compute_pipeline_state(&p);
            enc.set_bytes(0, 16, &q as *const Q as *const _);
            enc.set_buffer(2, Some(&out), 0);
            enc.dispatch_thread_groups(size1(groups as u64), size1(128));
        });
        println!("{label} {:>7.0} thousand million multiply-adds a second", groups as f64 * k as f64 * per / 1e9 / s);
    }

    // the same through Metal 4's tensor operations
    match dev.new_library_with_source(SRC_T, &metal4()) {
        Err(e) => println!("Metal 4's tensor products: not built here ({})", e.lines().next().unwrap_or("")),
        Ok(lib4) => {
            for (name, label) in [("mmt_f", "tensor products, 32-bit numbers:               "), ("mmt_h", "tensor products, 16-bit numbers:               ")] {
                let made = lib4.get_function(name, None).and_then(|f| dev.new_compute_pipeline_state_with_function(&f));
                let p = match made {
                    Ok(p) => p,
                    Err(e) => {
                        println!("{label} not made ({})", e.lines().next().unwrap_or(""));
                        continue;
                    }
                };
                let (groups, k) = (16384u32, 256u32);
                let q = Q { n: groups, k, ..Q::default() };
                let s = time(&|enc| {
                    enc.set_compute_pipeline_state(&p);
                    enc.set_bytes(0, 16, &q as *const Q as *const _);
                    enc.set_buffer(2, Some(&out), 0);
                    enc.dispatch_thread_groups(size1(groups as u64), size1(128));
                });
                println!("{label} {:>7.0} thousand million multiply-adds a second", groups as f64 * k as f64 * 65536.0 / 1e9 / s);
            }
        }
    }

    // 4-bit weights: 2 GiB of them, rows of 2,048 (a block of 144 bytes holds 256)
    let cols = 2048u32;
    let rows = ((2u64 << 30) / (cols as u64 / 256 * 144)) as u32;
    let bytes = rows as u64 * (cols as u64 / 256 * 144);
    // SAFETY: within the 4 GiB buffer
    unsafe {
        let w = std::slice::from_raw_parts_mut(big.contents() as *mut u8, bytes as usize);
        let mut s = 0x9E37_79B9u32;
        for b in w.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (s >> 24) as u8;
        }
    }
    let x = dev.new_buffer(cols as u64 * 4 + 64, shared);
    let (p, q) = (kernel("deq"), Q { rows, cols, ..Q::default() });
    let s = time(&|enc| {
        enc.set_compute_pipeline_state(&p);
        enc.set_bytes(0, 16, &q as *const Q as *const _);
        enc.set_buffer(1, Some(&big), 0);
        enc.set_buffer(3, Some(&big), 0);
        enc.set_buffer(4, Some(&x), 0);
        enc.set_buffer(2, Some(&out), 0);
        enc.dispatch_threads(size1(rows as u64 * 4), size1(64));
    });
    println!("4-bit weights made floats (the batch's way):    {:>7.1} thousand million weights a second ({:.0} GB a second of the file)", rows as f64 * cols as f64 / 1e9 / s, bytes as f64 / 1e9 / s);
    let (p, q) = (kernel("mv1"), Q { rows, cols, ..Q::default() });
    let s = time(&|enc| {
        enc.set_compute_pipeline_state(&p);
        enc.set_bytes(0, 16, &q as *const Q as *const _);
        enc.set_buffer(1, Some(&big), 0);
        enc.set_buffer(3, Some(&big), 0);
        enc.set_buffer(4, Some(&x), 0);
        enc.set_buffer(2, Some(&out), 0);
        enc.dispatch_thread_groups(size1(rows as u64 / 2), size1(64));
    });
    println!("4-bit weights times a vector (a token's way):   {:>7.1} thousand million weights a second ({:.0} GB a second of the file)", rows as f64 * cols as f64 / 1e9 / s, bytes as f64 / 1e9 / s);

    // orders
    let p = kernel("nothing");
    let q = Q { n: 1, ..Q::default() };
    let one = time(&|enc| {
        enc.set_compute_pipeline_state(&p);
        enc.set_bytes(0, 16, &q as *const Q as *const _);
        enc.set_buffer(2, Some(&out), 0);
        enc.dispatch_threads(size1(64), size1(64));
    });
    let many = time(&|enc| {
        for _ in 0..2000 {
            enc.set_compute_pipeline_state(&p);
            enc.set_bytes(0, 16, &q as *const Q as *const _);
            enc.set_buffer(2, Some(&out), 0);
            enc.dispatch_threads(size1(64), size1(64));
        }
    });
    println!("an order that does nothing: sent by itself {:.0} microseconds; one of 2,000 in a go {:.2} microseconds", one * 1e6, (many - one) * 1e6 / 1999.0);
}
