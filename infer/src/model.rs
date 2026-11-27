//! The transformer (the "llama" family: RMS norm, rotary positions, grouped attention, SwiGLU), run on
//! the processor, one token at a time, with what was computed for earlier tokens kept.
//!
//! Weights are 8-bit numbers in blocks of 32 with a scale each (Q8_0). What is multiplied with them is
//! brought to the same form first, as llama.cpp does on a processor, so a product is a sum of small
//! integers — the processor's fastest work — times two scales. Where the processor has the dot-product
//! instruction the rows are laid out again when the model is loaded, four together, so that one
//! instruction gives a piece of four rows' sums at once (as llama.cpp's own fast path does).
use crate::gguf::{self, Gguf, Tensor};
use crate::num;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering::Relaxed};

type R<T> = Result<T, &'static str>;

/// Work over 0..n given out to the processors there are: `f(from, to)` is called for pieces that together
/// are 0..n, each once, and `run` returns when all are done. `grain`: how many of the n make a piece
/// worth another processor's while (fewer than two such pieces: the caller does it all).
pub trait Par: Sync {
    fn run(&self, n: usize, grain: usize, f: &(dyn Fn(usize, usize) + Sync));
}

/// One processor.
pub struct Alone;

impl Par for Alone {
    fn run(&self, n: usize, _grain: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        f(0, n)
    }
}

/// Whether the processor has the dot-product instruction. Set by whoever knows (asking the processor is
/// the system's business) BEFORE a model is loaded: with it the rows are laid out four together.
pub static DOTPROD: AtomicBool = AtomicBool::new(false);

/// The reference path: the weights as floats times the vector as it is, nothing rounded. Slow; for checking.
pub static EXACT: AtomicBool = AtomicBool::new(false);

struct Out(*mut f32);
// SAFETY: the pieces of work write places that do not overlap
unsafe impl Sync for Out {}

/// Where a token's time goes, for whoever builds with `prof`: counts of the processor's clock.
#[cfg(feature = "prof")]
pub static T: [core::sync::atomic::AtomicU64; 8] = [const { core::sync::atomic::AtomicU64::new(0) }; 8];
#[cfg(feature = "prof")]
pub const T_NAMES: [&str; 7] = ["norm + round", "q k v o", "attention", "gate up down", "silu", "output", "other"];
#[cfg(feature = "prof")]
#[inline(always)]
pub fn clock() -> u64 {
    let t: u64;
    // SAFETY: reading the counter changes nothing
    unsafe { core::arch::asm!("mrs {}, cntvct_el0", out(reg) t, options(nomem, nostack)) };
    t
}
macro_rules! tick {
    ($last:ident, $k:expr) => {
        #[cfg(feature = "prof")]
        {
            let n = clock();
            T[$k].fetch_add(n - $last, Relaxed);
            $last = n;
        }
    };
}

pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub eps: f32,
    pub rope_base: f32,
    /// which two numbers of a head turn together by the position: neighbours (llama's way), or a number
    /// and the one half a head further on (Qwen's, as GPT-NeoX had it)
    pub rope_halves: bool,
}

const BLOCK: usize = 34;

/// One block of four rows laid together: the 32 bytes of each, four bytes of the first row, four of the
/// second, of the third, of the fourth, and round again. Sixteen bytes of it times four bytes of the
/// vector is then one instruction, giving the four rows' sums side by side. Each begins a line of the
/// processor's near memory (64 bytes), so no read of 16 bytes lies across two lines.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Four {
    w: [u8; 128],
}

/// A matrix of Q8_0 rows: each row `cols / 32` blocks of (a half-precision scale, 32 signed bytes).
pub struct Q8<'a> {
    data: &'a [u8],
    pub rows: usize,
    pub cols: usize,
    /// the rows four together, block after block (`rows / 4 * cols / 32` of them), when laid out so
    four: Vec<Four>,
    /// and their scales, four to a block, at half precision as the file has them
    four_scale: Vec<[u16; 4]>,
    /// else the blocks' scales as ordinary floats, row after row
    scale: Vec<f32>,
}

fn half_at(data: &[u8], block: usize) -> f32 {
    num::f16_to_f32(u16::from_le_bytes([data[block * BLOCK], data[block * BLOCK + 1]]))
}

impl<'a> Q8<'a> {
    /// `lay_out`: the rows four together, where the processor has the instruction for it (a matrix
    /// that is only looked up a row at a time needs no such thing).
    fn new(t: &Tensor<'a>, lay_out: bool) -> R<Q8<'a>> {
        if t.ty != gguf::Q8_0 || t.dims.len() != 2 || t.dims[0] % 32 != 0 {
            return Err("model: a weight is not a Q8_0 matrix");
        }
        let (cols, rows) = (t.dims[0], t.dims[1]);
        let nb = cols / 32;
        if t.data.len() != rows * nb * BLOCK {
            return Err("model: a weight is not as long as its size says");
        }
        let (mut four, mut four_scale, mut scale) = (Vec::new(), Vec::new(), Vec::new());
        if lay_out && cfg!(target_arch = "aarch64") && DOTPROD.load(Relaxed) && rows % 4 == 0 {
            four.reserve_exact(rows / 4 * nb);
            four_scale.reserve_exact(rows / 4 * nb);
            for g in 0..rows / 4 {
                for b in 0..nb {
                    let mut f = Four { w: [0; 128] };
                    let mut sc = [0u16; 4];
                    for k in 0..4 {
                        let block = (g * 4 + k) * nb + b;
                        sc[k] = u16::from_le_bytes([t.data[block * BLOCK], t.data[block * BLOCK + 1]]);
                        let src = &t.data[block * BLOCK + 2..block * BLOCK + 34];
                        for j in 0..8 {
                            f.w[j * 16 + k * 4..j * 16 + k * 4 + 4].copy_from_slice(&src[j * 4..j * 4 + 4]);
                        }
                    }
                    four.push(f);
                    four_scale.push(sc);
                }
            }
        } else if lay_out {
            scale.reserve_exact(rows * nb);
            for b in 0..rows * nb {
                scale.push(half_at(t.data, b));
            }
        }
        Ok(Q8 { data: t.data, rows, cols, four, four_scale, scale })
    }

    /// Row `r` as floats.
    fn row(&self, r: usize, out: &mut [f32]) {
        let nb = self.cols / 32;
        for b in 0..nb {
            let at = (r * nb + b) * BLOCK + 2;
            let d = half_at(self.data, r * nb + b);
            for i in 0..32 {
                out[b * 32 + i] = d * (self.data[at + i] as i8) as f32;
            }
        }
    }

    /// out[r] = row r · x, a row at a time: the path for a processor without the dot-product instruction,
    /// and, with EXACT, the reference.
    fn mul_plain(&self, par: &dyn Par, x: &Act, out: &mut [f32]) {
        let nb = self.cols / 32;
        assert!(x.q.len() == self.cols && out.len() >= self.rows);
        if EXACT.load(Relaxed) {
            let mut row = vec![0.0f32; self.cols];
            for r in 0..self.rows {
                self.row(r, &mut row);
                out[r] = dot(&row, &x.f);
            }
            return;
        }
        assert!(self.scale.len() == self.rows * nb, "model: this matrix was laid out for the dot-product instruction");
        let out = Out(out.as_mut_ptr());
        par.run(self.rows, (4096 / nb).max(1), &|from, to| {
            let out = &out;
            for r in from..to {
                let w = &self.data[r * nb * BLOCK..(r + 1) * nb * BLOCK];
                let ws = &self.scale[r * nb..(r + 1) * nb];
                // SAFETY: r < rows <= out's length, and no other piece has this r
                unsafe { *out.0.add(r) = dot_q8(w, ws, &x.q, &x.scale) };
            }
        });
    }
}

/// out[i][r] = matrix i's row r · x, for matrices that take the same vector: one piece of work for the
/// processors, however many matrices (a layer's q, k and v; its gate and up).
fn mul_all(par: &dyn Par, x: &Act, m: &[&Q8], out: &mut [&mut [f32]]) {
    assert!(m.len() == out.len() && m.len() <= 4);
    let nb = x.q.len() / 32;
    for (q, o) in m.iter().zip(out.iter()) {
        assert!(q.cols == x.q.len() && o.len() >= q.rows);
    }
    let exact = EXACT.load(Relaxed);
    if exact || !m.iter().all(|q| !q.four.is_empty()) {
        for (q, o) in m.iter().zip(out.iter_mut()) {
            if exact || q.four.is_empty() {
                q.mul_plain(par, x, o);
            } else {
                mul_all(par, x, &[q], &mut [&mut o[..]]);
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        struct Outs([*mut f32; 4]);
        // SAFETY: the pieces of work write places that do not overlap
        unsafe impl Sync for Outs {}
        let mut ptr = [core::ptr::null_mut(); 4];
        let mut groups = 0;
        for (i, o) in out.iter_mut().enumerate() {
            ptr[i] = o.as_mut_ptr();
            groups += m[i].rows / 4;
        }
        let ptr = Outs(ptr);
        // about a microsecond and a half of work to a piece
        par.run(groups, (1024 / nb).max(1), &|from, to| {
            let ptr = &ptr;
            let mut base = 0;
            for (i, q) in m.iter().enumerate() {
                let n = q.rows / 4;
                let (a, b) = (from.max(base), to.min(base + n));
                for g in a..b {
                    let g = g - base;
                    // SAFETY: the processor has the instruction (the rows were laid out for it); group g's
                    // blocks and its four places in `out` are there, and no other piece has this g
                    unsafe {
                        let v = four_rows(q.four.as_ptr().add(g * nb), q.four_scale.as_ptr().add(g * nb), nb, x.q.as_ptr(), x.scale.as_ptr());
                        core::arch::aarch64::vst1q_f32(ptr.0[i].add(g * 4), v);
                    }
                }
                base += n;
            }
        });
    }
}

/// A block of four rows times the vector's block: the four whole sums of 32 products, as floats.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn four_block(f: *const Four, q: *const i8) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    let w = f as *const i8;
    let (b0, b1) = (vld1q_s8(q), vld1q_s8(q.add(16)));
    let (w0, w1, w2, w3) = (vld1q_s8(w), vld1q_s8(w.add(16)), vld1q_s8(w.add(32)), vld1q_s8(w.add(48)));
    let (w4, w5, w6, w7) = (vld1q_s8(w.add(64)), vld1q_s8(w.add(80)), vld1q_s8(w.add(96)), vld1q_s8(w.add(112)));
    let (mut s0, mut s1) = (vdupq_n_s32(0), vdupq_n_s32(0));
    core::arch::asm!(
        "sdot {s0:v}.4s, {w0:v}.16b, {b0:v}.4b[0]",
        "sdot {s1:v}.4s, {w1:v}.16b, {b0:v}.4b[1]",
        "sdot {s0:v}.4s, {w2:v}.16b, {b0:v}.4b[2]",
        "sdot {s1:v}.4s, {w3:v}.16b, {b0:v}.4b[3]",
        "sdot {s0:v}.4s, {w4:v}.16b, {b1:v}.4b[0]",
        "sdot {s1:v}.4s, {w5:v}.16b, {b1:v}.4b[1]",
        "sdot {s0:v}.4s, {w6:v}.16b, {b1:v}.4b[2]",
        "sdot {s1:v}.4s, {w7:v}.16b, {b1:v}.4b[3]",
        s0 = inout(vreg) s0, s1 = inout(vreg) s1,
        w0 = in(vreg) w0, w1 = in(vreg) w1, w2 = in(vreg) w2, w3 = in(vreg) w3,
        w4 = in(vreg) w4, w5 = in(vreg) w5, w6 = in(vreg) w6, w7 = in(vreg) w7,
        b0 = in(vreg) b0, b1 = in(vreg) b1,
        options(pure, nomem, nostack)
    );
    vcvtq_f32_s32(vaddq_s32(s0, s1))
}

/// Four rows times the vector: each block's sums times (the rows' scales × the vector's scale), added up
/// in two running sums (even blocks, odd blocks).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn four_rows(f: *const Four, sc: *const [u16; 4], nb: usize, q: *const i8, qs: *const f32) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    // four half-precision scales to floats (one instruction every 64-bit ARM processor has), times the vector's
    #[inline(always)]
    unsafe fn scales(sc: *const [u16; 4], qs: *const f32) -> float32x4_t {
        let h = vld1_u16(sc as *const u16);
        let f: float32x4_t;
        core::arch::asm!("fcvtl {f:v}.4s, {h:v}.4h", f = out(vreg) f, h = in(vreg) h, options(pure, nomem, nostack));
        vmulq_f32(f, vld1q_dup_f32(qs))
    }
    let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let mut i = 0;
    while i + 1 < nb {
        let d0 = scales(sc.add(i), qs.add(i));
        let d1 = scales(sc.add(i + 1), qs.add(i + 1));
        a0 = vfmaq_f32(a0, four_block(f.add(i), q.add(i * 32)), d0);
        a1 = vfmaq_f32(a1, four_block(f.add(i + 1), q.add(i * 32 + 32)), d1);
        i += 2;
    }
    if i < nb {
        let d0 = scales(sc.add(i), qs.add(i));
        a0 = vfmaq_f32(a0, four_block(f.add(i), q.add(i * 32)), d0);
    }
    vaddq_f32(a0, a1)
}

/// A vector brought to Q8_0's form: per block of 32 a scale and 32 signed bytes.
pub struct Act {
    q: Vec<i8>,
    scale: Vec<f32>,
    /// the vector itself, for the reference path
    f: Vec<f32>,
}

impl Act {
    fn new(n: usize) -> Act {
        Act { q: vec![0; n], scale: vec![0.0; n / 32], f: vec![0.0; n] }
    }

    /// As llama.cpp's quantize_row_q8_0: the scale is the largest magnitude over 127, kept at half
    /// precision; each number is rounded to the nearest step (ties to even).
    fn set(&mut self, x: &[f32]) {
        debug_assert!(x.len() == self.q.len());
        if EXACT.load(Relaxed) {
            self.f.copy_from_slice(x);
            return;
        }
        for (b, blk) in x.chunks_exact(32).enumerate() {
            self.scale[b] = round_block(blk, &mut self.q[b * 32..b * 32 + 32]);
        }
    }
}

/// 32 numbers to 32 steps of their largest magnitude over 127; the step is returned (at half precision).
#[cfg(target_arch = "aarch64")]
fn round_block(x: &[f32], q: &mut [i8]) -> f32 {
    use core::arch::aarch64::*;
    assert!(x.len() == 32 && q.len() == 32);
    // SAFETY: both are 32 long; NEON is part of every 64-bit ARM processor this is built for
    unsafe {
        let p = x.as_ptr();
        let v = [
            vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12)),
            vld1q_f32(p.add(16)), vld1q_f32(p.add(20)), vld1q_f32(p.add(24)), vld1q_f32(p.add(28)),
        ];
        let m = vmaxq_f32(
            vmaxq_f32(vmaxq_f32(vabsq_f32(v[0]), vabsq_f32(v[1])), vmaxq_f32(vabsq_f32(v[2]), vabsq_f32(v[3]))),
            vmaxq_f32(vmaxq_f32(vabsq_f32(v[4]), vabsq_f32(v[5])), vmaxq_f32(vabsq_f32(v[6]), vabsq_f32(v[7]))),
        );
        let d = vmaxvq_f32(m) / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let n = |a: float32x4_t, b: float32x4_t| {
            vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(a, id))), vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(b, id)))))
        };
        vst1q_s8(q.as_mut_ptr(), vcombine_s8(n(v[0], v[1]), n(v[2], v[3])));
        vst1q_s8(q.as_mut_ptr().add(16), vcombine_s8(n(v[4], v[5]), n(v[6], v[7])));
        // to half precision and back: two instructions every 64-bit ARM processor has
        let back: f32;
        core::arch::asm!("fcvt {h:h}, {d:s}", "fcvt {b:s}, {h:h}", d = in(vreg) d, h = out(vreg) _, b = lateout(vreg) back, options(pure, nomem, nostack));
        back
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn round_block(x: &[f32], q: &mut [i8]) -> f32 {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    for i in 0..32 {
        q[i] = libm::rintf(x[i] * id) as i8;
    }
    num::f16_to_f32(num::f32_to_f16(d))
}

/// One row times a vector, both Q8_0: per block the integer sum of 32 products, times the two scales.
/// For a processor without the dot-product instruction.
#[cfg(target_arch = "aarch64")]
fn dot_q8(w: &[u8], ws: &[f32], q: &[i8], qs: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let nb = ws.len();
    assert!(w.len() == nb * BLOCK && q.len() == nb * 32 && qs.len() == nb);

    #[inline(always)]
    unsafe fn block(w: *const u8, q: *const i8) -> float32x4_t {
        let (a0, a1) = (vld1q_s8(w as *const i8), vld1q_s8(w.add(16) as *const i8));
        let (b0, b1) = (vld1q_s8(q), vld1q_s8(q.add(16)));
        let p0 = vpaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(a0), vget_low_s8(b0))), vpaddlq_s16(vmull_high_s8(a0, b0)));
        let p1 = vpaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(a1), vget_low_s8(b1))), vpaddlq_s16(vmull_high_s8(a1, b1)));
        vcvtq_f32_s32(vaddq_s32(p0, p1))
    }
    // SAFETY: the lengths were checked above
    unsafe {
        let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (wp, qp) = (w.as_ptr(), q.as_ptr());
        let mut i = 0;
        while i + 1 < nb {
            s0 = vmlaq_n_f32(s0, block(wp.add(i * BLOCK + 2), qp.add(i * 32)), ws[i] * qs[i]);
            s1 = vmlaq_n_f32(s1, block(wp.add((i + 1) * BLOCK + 2), qp.add((i + 1) * 32)), ws[i + 1] * qs[i + 1]);
            i += 2;
        }
        let mut sum = vaddvq_f32(s0) + vaddvq_f32(s1);
        if i < nb {
            sum += vaddvq_f32(block(wp.add(i * BLOCK + 2), qp.add(i * 32))) * ws[i] * qs[i];
        }
        sum
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dot_q8(w: &[u8], ws: &[f32], q: &[i8], qs: &[f32]) -> f32 {
    let mut sum = 0.0;
    for b in 0..ws.len() {
        let mut s = 0i32;
        for i in 0..32 {
            s += (w[b * BLOCK + 2 + i] as i8) as i32 * q[b * 32 + i] as i32;
        }
        sum += s as f32 * ws[b] * qs[b];
    }
    sum
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 4];
    let n = a.len() / 4 * 4;
    for i in (0..n).step_by(4) {
        for k in 0..4 {
            s[k] += a[i + k] * b[i + k];
        }
    }
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
    for i in n..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// e to the x, four at a time: the polynomial of llama.cpp's ggml_v_expf, x held to where a float can
/// follow (below -87 the answer is as good as nothing; nothing here goes above 88).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn exp4(x: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    let f = |b: u32| vdupq_n_f32(f32::from_bits(b));
    let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0)), vdupq_n_f32(88.0));
    let r = f(0x4b40_0000); // 1.5 * 2^23: adding it rounds to a whole number
    let z = vfmaq_f32(r, x, f(0x3fb8_aa3b)); // x / ln 2
    let n = vsubq_f32(z, r);
    let b = vfmsq_f32(vfmsq_f32(x, n, f(0x3f31_7200)), n, f(0x35bf_be8e)); // x - n ln 2, ln 2 in two parts
    let e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
    let k = vreinterpretq_f32_u32(vaddq_u32(e, vreinterpretq_u32_f32(vdupq_n_f32(1.0)))); // 2^n
    let u = vmulq_f32(b, b);
    let j = vfmaq_f32(
        vmulq_f32(f(0x3f7f_fff6), b),
        vfmaq_f32(vfmaq_f32(f(0x3eff_fedb), f(0x3e2a_af33), b), vfmaq_f32(f(0x3d2b_9f17), f(0x3c07_2010), b), u),
        u,
    );
    vfmaq_f32(k, j, k)
}

/// For checking: e to the x through the four-at-a-time path.
#[cfg(target_arch = "aarch64")]
pub fn exp_fast(x: f32) -> f32 {
    // SAFETY: NEON is part of every 64-bit ARM processor this is built for
    unsafe { core::arch::aarch64::vgetq_lane_f32(exp4(core::arch::aarch64::vdupq_n_f32(x)), 0) }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn exp_fast(x: f32) -> f32 {
    num::exp(x.max(-87.0))
}

/// One head's attention: its question `q` against the keys of every token so far (one after another,
/// each as long as q), their values mixed by how well each key answered, into `out`. `att` is working
/// room, a number a token.
fn attend(q: &[f32], keys: &[f32], values: &[f32], att: &mut [f32], out: &mut [f32], scale: f32) {
    let (hd, n) = (q.len(), att.len());
    assert!(keys.len() == n * hd && values.len() == n * hd && out.len() == hd && n > 0);
    #[cfg(target_arch = "aarch64")]
    if hd % 32 == 0 {
        use core::arch::aarch64::*;
        // SAFETY: the lengths were checked above; NEON is part of every 64-bit ARM processor this is built for
        unsafe {
            let (qp, kp, vp, ap) = (q.as_ptr(), keys.as_ptr(), values.as_ptr(), att.as_mut_ptr());
            let mut max = f32::NEG_INFINITY;
            for t in 0..n {
                let k = kp.add(t * hd);
                let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let mut i = 0;
                while i < hd {
                    s0 = vfmaq_f32(s0, vld1q_f32(qp.add(i)), vld1q_f32(k.add(i)));
                    s1 = vfmaq_f32(s1, vld1q_f32(qp.add(i + 4)), vld1q_f32(k.add(i + 4)));
                    s2 = vfmaq_f32(s2, vld1q_f32(qp.add(i + 8)), vld1q_f32(k.add(i + 8)));
                    s3 = vfmaq_f32(s3, vld1q_f32(qp.add(i + 12)), vld1q_f32(k.add(i + 12)));
                    i += 16;
                }
                let a = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * scale;
                *ap.add(t) = a;
                max = max.max(a);
            }
            // e to the (each - the largest), and their sum
            let m = vdupq_n_f32(max);
            let mut sum4 = vdupq_n_f32(0.0);
            let whole = n / 4 * 4;
            let mut t = 0;
            while t < whole {
                let e = exp4(vsubq_f32(vld1q_f32(ap.add(t)), m));
                vst1q_f32(ap.add(t), e);
                sum4 = vaddq_f32(sum4, e);
                t += 4;
            }
            let mut sum = vaddvq_f32(sum4);
            if whole < n {
                let mut rest = [max; 4];
                rest[..n - whole].copy_from_slice(&att[whole..]);
                let mut done = [0.0f32; 4];
                vst1q_f32(done.as_mut_ptr(), exp4(vsubq_f32(vld1q_f32(rest.as_ptr()), m)));
                for i in 0..n - whole {
                    att[whole + i] = done[i];
                    sum += done[i];
                }
            }
            // the values mixed, 32 numbers of them at a time kept in the processor's registers
            let inv = 1.0 / sum;
            let mut c = 0;
            while c < hd {
                let z = vdupq_n_f32(0.0);
                let (mut o0, mut o1, mut o2, mut o3, mut o4, mut o5, mut o6, mut o7) = (z, z, z, z, z, z, z, z);
                for t in 0..n {
                    let p = vdupq_n_f32(*ap.add(t) * inv);
                    let v = vp.add(t * hd + c);
                    o0 = vfmaq_f32(o0, vld1q_f32(v), p);
                    o1 = vfmaq_f32(o1, vld1q_f32(v.add(4)), p);
                    o2 = vfmaq_f32(o2, vld1q_f32(v.add(8)), p);
                    o3 = vfmaq_f32(o3, vld1q_f32(v.add(12)), p);
                    o4 = vfmaq_f32(o4, vld1q_f32(v.add(16)), p);
                    o5 = vfmaq_f32(o5, vld1q_f32(v.add(20)), p);
                    o6 = vfmaq_f32(o6, vld1q_f32(v.add(24)), p);
                    o7 = vfmaq_f32(o7, vld1q_f32(v.add(28)), p);
                }
                let o = out.as_mut_ptr().add(c);
                vst1q_f32(o, o0);
                vst1q_f32(o.add(4), o1);
                vst1q_f32(o.add(8), o2);
                vst1q_f32(o.add(12), o3);
                vst1q_f32(o.add(16), o4);
                vst1q_f32(o.add(20), o5);
                vst1q_f32(o.add(24), o6);
                vst1q_f32(o.add(28), o7);
                c += 32;
            }
        }
        return;
    }
    let mut max = f32::NEG_INFINITY;
    for t in 0..n {
        att[t] = dot(q, &keys[t * hd..(t + 1) * hd]) * scale;
        max = max.max(att[t]);
    }
    let mut sum = 0.0f32;
    for a in att.iter_mut() {
        *a = num::exp(*a - max);
        sum += *a;
    }
    out.fill(0.0);
    for t in 0..n {
        let p = att[t] / sum;
        for (o, v) in out.iter_mut().zip(&values[t * hd..(t + 1) * hd]) {
            *o += p * v;
        }
    }
}

/// gate[i] = silu(gate[i]) * up[i]
fn silu_mul(gate: &mut [f32], up: &[f32]) {
    assert!(gate.len() == up.len());
    #[cfg(target_arch = "aarch64")]
    if gate.len() % 4 == 0 {
        use core::arch::aarch64::*;
        // SAFETY: the lengths were checked above
        unsafe {
            let (g, u) = (gate.as_mut_ptr(), up.as_ptr());
            let one = vdupq_n_f32(1.0);
            let mut i = 0;
            while i < gate.len() {
                let x = vld1q_f32(g.add(i));
                let y = vdivq_f32(x, vaddq_f32(one, exp4(vnegq_f32(x))));
                vst1q_f32(g.add(i), vmulq_f32(y, vld1q_f32(u.add(i))));
                i += 4;
            }
        }
        return;
    }
    for (g, u) in gate.iter_mut().zip(up) {
        *g = *g / (1.0 + num::exp(-*g)) * u;
    }
}

fn floats(g: &Gguf, name: &str, n: usize) -> R<Vec<f32>> {
    let t = g.tensor(name).ok_or("model: a tensor is missing")?;
    if t.ty != gguf::F32 || t.data.len() != n * 4 {
        return Err("model: a vector is not what the model's size says");
    }
    Ok(t.data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

/// x scaled to unit root-mean-square, times the layer's own weights.
fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f64 = x.iter().map(|v| (*v * *v) as f64).sum();
    let scale = 1.0 / num::sqrt((ss / x.len() as f64) as f32 + eps);
    for ((o, x), w) in out.iter_mut().zip(x).zip(w) {
        *o = x * scale * w;
    }
}

fn add(x: &mut [f32], h: &[f32]) {
    for (x, h) in x.iter_mut().zip(h) {
        *x += h;
    }
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    q: Q8<'a>,
    k: Q8<'a>,
    v: Q8<'a>,
    /// what is added to each of the three products, in the families that have it (else empty)
    q_bias: Vec<f32>,
    k_bias: Vec<f32>,
    v_bias: Vec<f32>,
    o: Q8<'a>,
    ffn_norm: Vec<f32>,
    gate: Q8<'a>,
    up: Q8<'a>,
    down: Q8<'a>,
}

pub struct Model<'a> {
    pub cfg: Config,
    embd: Q8<'a>,
    layers: Vec<Layer<'a>>,
    out_norm: Vec<f32>,
    /// its own matrix out, when the file has one (else the token matrix serves both ways)
    output: Option<Q8<'a>>,
    /// the processors its work is given out to
    pub par: &'a dyn Par,
}

/// What a conversation has run up: the keys and values of every token so far, and working room.
pub struct Session {
    pub n_ctx: usize,
    pub n_past: usize,
    /// by layer, then by key head, then by token: what a head reads is one stretch of memory
    keys: Vec<f32>,
    values: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    /// a number a token for each head
    att: Vec<f32>,
    mix: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    a_embd: Act,
    a_ff: Act,
    /// (cosine, sine) of each pair's angle at the token's position
    turn: Vec<(f32, f32)>,
    /// how likely each token is to come next, before the softmax: filled by `eval` with `want` true
    pub logits: Vec<f32>,
}

impl<'a> Model<'a> {
    pub fn load(g: &Gguf<'a>) -> R<Model<'a>> {
        // the families whose arithmetic this is: llama's, and Qwen's (the same with three additions)
        let arch = match g.str("general.architecture") {
            Some(a @ ("llama" | "qwen2")) => a,
            _ => return Err("model: only the llama and qwen2 families are in this build"),
        };
        let key = |k: &str| alloc::format!("{arch}.{k}");
        let u = |k: &str| g.uint(&key(k)).map(|v| v as usize);
        let n_embd = u("embedding_length").ok_or("model: no embedding length")?;
        let n_head = u("attention.head_count").ok_or("model: no head count")?;
        // with a matrix of its own for the way out, the token matrix is only looked up, a row a token:
        // it is not laid out again
        let own_out = g.tensor("output.weight");
        let embd = Q8::new(g.tensor("token_embd.weight").ok_or("model: no token matrix")?, own_out.is_none())?;
        let cfg = Config {
            n_layer: u("block_count").ok_or("model: no layer count")?,
            n_embd,
            n_ff: u("feed_forward_length").ok_or("model: no feed-forward length")?,
            n_head,
            n_kv_head: u("attention.head_count_kv").unwrap_or(n_head),
            head_dim: n_embd / n_head.max(1),
            n_vocab: embd.rows,
            n_ctx_train: u("context_length").unwrap_or(2048),
            eps: g.float(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5) as f32,
            rope_base: g.float(&key("rope.freq_base")).unwrap_or(10000.0) as f32,
            rope_halves: arch == "qwen2",
        };
        if cfg.n_head == 0 || cfg.n_kv_head == 0 || n_embd % n_head != 0 || n_head % cfg.n_kv_head != 0 || cfg.head_dim % 2 != 0
            || n_embd % 32 != 0 || cfg.n_ff % 32 != 0 || embd.cols != n_embd
        {
            return Err("model: sizes this build cannot run");
        }
        let kv_dim = cfg.n_kv_head * cfg.head_dim;
        let mut name = alloc::string::String::new();
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let mut t = |what: &str, rows: usize, cols: usize| -> R<Q8<'a>> {
                use core::fmt::Write;
                name.clear();
                let _ = write!(name, "blk.{l}.{what}.weight");
                let q = Q8::new(g.tensor(&name).ok_or("model: a layer's matrix is missing")?, true)?;
                if q.rows != rows || q.cols != cols {
                    return Err("model: a layer's matrix is not the size the model says");
                }
                Ok(q)
            };
            let (q, k, v) = (t("attn_q", n_embd, n_embd)?, t("attn_k", kv_dim, n_embd)?, t("attn_v", kv_dim, n_embd)?);
            let o = t("attn_output", n_embd, n_embd)?;
            let (gate, up, down) = (t("ffn_gate", cfg.n_ff, n_embd)?, t("ffn_up", cfg.n_ff, n_embd)?, t("ffn_down", n_embd, cfg.n_ff)?);
            let norm = |what: &str| floats(g, &alloc::format!("blk.{l}.{what}.weight"), n_embd);
            let bias = |what: &str, n: usize| -> R<Vec<f32>> {
                let name = alloc::format!("blk.{l}.{what}.bias");
                if g.tensor(&name).is_some() { floats(g, &name, n) } else { Ok(Vec::new()) }
            };
            for what in ["attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
                if g.tensor(&alloc::format!("blk.{l}.{what}.bias")).is_some() {
                    return Err("model: an addition this build does not know how to make");
                }
            }
            let (q_bias, k_bias, v_bias) = (bias("attn_q", n_embd)?, bias("attn_k", kv_dim)?, bias("attn_v", kv_dim)?);
            layers.push(Layer { attn_norm: norm("attn_norm")?, q, k, v, q_bias, k_bias, v_bias, o, ffn_norm: norm("ffn_norm")?, gate, up, down });
        }
        let output = match own_out {
            Some(t) => Some(Q8::new(t, true)?),
            None => None,
        };
        Ok(Model { out_norm: floats(g, "output_norm.weight", n_embd)?, cfg, embd, layers, output, par: &Alone })
    }

    /// Work to time, each returning something so that it is done: the token matrix times a vector (the
    /// largest product of a token), a vector rounded 1000 times, 100,000 exponentials, 100,000 sines, one
    /// small matrix 2000 times (it stays in the processor's near memory), every layer's matrices once.
    pub fn bench(&self, s: &mut Session, what: usize) -> f32 {
        for (i, v) in s.h.iter_mut().enumerate() {
            *v = (i % 13) as f32 - 6.0;
        }
        for (i, v) in s.gate.iter_mut().enumerate() {
            *v = (i % 13) as f32 - 6.0;
        }
        s.a_embd.set(&s.h);
        s.a_ff.set(&s.gate);
        match what {
            0 => {
                mul_all(self.par, &s.a_embd, &[&self.embd], &mut [&mut s.logits]);
                s.logits[1]
            }
            1 => {
                for _ in 0..1000 {
                    s.a_embd.set(&s.h);
                }
                s.a_embd.scale[0]
            }
            2 => (0..100_000).map(|i| num::exp(-(i % 97) as f32 * 0.1)).sum(),
            3 => (0..100_000).map(|i| num::sin(i as f32 * 0.37)).sum(),
            4 => {
                for _ in 0..2000 {
                    mul_all(self.par, &s.a_embd, &[&self.layers[0].q], &mut [&mut s.q]);
                }
                s.q[1]
            }
            _ => {
                for l in &self.layers {
                    mul_all(self.par, &s.a_embd, &[&l.q, &l.k, &l.v], &mut [&mut s.q, &mut s.k, &mut s.v]);
                    mul_all(self.par, &s.a_embd, &[&l.o], &mut [&mut s.q]);
                    mul_all(self.par, &s.a_embd, &[&l.gate, &l.up], &mut [&mut s.gate, &mut s.up]);
                    mul_all(self.par, &s.a_ff, &[&l.down], &mut [&mut s.q]);
                }
                s.q[1]
            }
        }
    }

    /// Room for a conversation of `n_ctx` tokens.
    pub fn session(&self, n_ctx: usize) -> Session {
        let c = &self.cfg;
        let kv_dim = c.n_kv_head * c.head_dim;
        Session {
            n_ctx,
            n_past: 0,
            keys: vec![0.0; c.n_layer * n_ctx * kv_dim],
            values: vec![0.0; c.n_layer * n_ctx * kv_dim],
            x: vec![0.0; c.n_embd],
            h: vec![0.0; c.n_embd],
            q: vec![0.0; c.n_embd],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            att: vec![0.0; c.n_head * n_ctx],
            mix: vec![0.0; c.n_embd],
            gate: vec![0.0; c.n_ff],
            up: vec![0.0; c.n_ff],
            a_embd: Act::new(c.n_embd),
            a_ff: Act::new(c.n_ff),
            turn: vec![(1.0, 0.0); c.head_dim / 2],
            logits: vec![0.0; c.n_vocab],
        }
    }

    /// The next token of the conversation taken in. With `want`, `s.logits` is filled: what may follow it.
    #[cfg_attr(feature = "prof", allow(unused_assignments))]
    pub fn eval(&self, s: &mut Session, token: u32, want: bool) -> R<()> {
        let c = &self.cfg;
        if s.n_past >= s.n_ctx {
            return Err("model: the conversation is as long as its room");
        }
        if token as usize >= c.n_vocab {
            return Err("model: no such token");
        }
        #[cfg(feature = "prof")]
        let mut last = clock();
        let (pos, n_ctx) = (s.n_past, s.n_ctx);
        let (hd, nkv) = (c.head_dim, c.n_kv_head);
        let group = c.n_head / nkv;
        self.embd.row(token as usize, &mut s.x);

        // the turning of each pair of numbers by the position, as llama.cpp builds it
        let theta_scale = num::pow(c.rope_base, -2.0 / hd as f32);
        let mut theta = pos as f32;
        for cs in s.turn.iter_mut() {
            *cs = (num::cos(theta), num::sin(theta));
            theta *= theta_scale;
        }
        let turn = core::mem::take(&mut s.turn);
        let halves = c.rope_halves;
        let rotate = |v: &mut [f32]| {
            for head in v.chunks_exact_mut(hd) {
                if halves {
                    let (lo, hi) = head.split_at_mut(hd / 2);
                    for ((a, b), (cos, sin)) in lo.iter_mut().zip(hi.iter_mut()).zip(&turn) {
                        let (x, y) = (*a, *b);
                        *a = x * cos - y * sin;
                        *b = x * sin + y * cos;
                    }
                } else {
                    for (pair, (cos, sin)) in head.chunks_exact_mut(2).zip(&turn) {
                        let (a, b) = (pair[0], pair[1]);
                        pair[0] = a * cos - b * sin;
                        pair[1] = a * sin + b * cos;
                    }
                }
            }
        };
        let att_scale = 1.0 / num::sqrt(hd as f32);
        tick!(last, 6);

        for (l, layer) in self.layers.iter().enumerate() {
            // attention
            rms_norm(&s.x, &layer.attn_norm, c.eps, &mut s.h);
            s.a_embd.set(&s.h);
            tick!(last, 0);
            mul_all(self.par, &s.a_embd, &[&layer.q, &layer.k, &layer.v], &mut [&mut s.q, &mut s.k, &mut s.v]);
            if !layer.q_bias.is_empty() {
                add(&mut s.q, &layer.q_bias);
            }
            if !layer.k_bias.is_empty() {
                add(&mut s.k, &layer.k_bias);
            }
            if !layer.v_bias.is_empty() {
                add(&mut s.v, &layer.v_bias);
            }
            rotate(&mut s.q);
            rotate(&mut s.k);
            for kvh in 0..nkv {
                let at = ((l * nkv + kvh) * n_ctx + pos) * hd;
                s.keys[at..at + hd].copy_from_slice(&s.k[kvh * hd..(kvh + 1) * hd]);
                s.values[at..at + hd].copy_from_slice(&s.v[kvh * hd..(kvh + 1) * hd]);
            }
            tick!(last, 1);
            {
                let n = pos + 1;
                let (q, keys, values) = (&s.q[..], &s.keys[..], &s.values[..]);
                let (att, mix) = (Out(s.att.as_mut_ptr()), Out(s.mix.as_mut_ptr()));
                // a head over 256 tokens is about a microsecond and a half
                self.par.run(c.n_head, (256 / n).max(1), &|from, to| {
                    let (att, mix) = (&att, &mix);
                    for head in from..to {
                        let at = (l * nkv + head / group) * n_ctx * hd;
                        // SAFETY: each head has its own stretch of `att` and of `mix`, and no other piece has this head
                        let (a, o) = unsafe {
                            (core::slice::from_raw_parts_mut(att.0.add(head * n_ctx), n), core::slice::from_raw_parts_mut(mix.0.add(head * hd), hd))
                        };
                        attend(&q[head * hd..(head + 1) * hd], &keys[at..at + n * hd], &values[at..at + n * hd], a, o, att_scale);
                    }
                });
            }
            tick!(last, 2);
            s.a_embd.set(&s.mix);
            tick!(last, 0);
            mul_all(self.par, &s.a_embd, &[&layer.o], &mut [&mut s.h]);
            add(&mut s.x, &s.h);
            tick!(last, 1);
            // feed-forward: silu(gate) * up, then down
            rms_norm(&s.x, &layer.ffn_norm, c.eps, &mut s.h);
            s.a_embd.set(&s.h);
            tick!(last, 0);
            mul_all(self.par, &s.a_embd, &[&layer.gate, &layer.up], &mut [&mut s.gate, &mut s.up]);
            tick!(last, 3);
            silu_mul(&mut s.gate, &s.up);
            tick!(last, 4);
            s.a_ff.set(&s.gate);
            tick!(last, 0);
            mul_all(self.par, &s.a_ff, &[&layer.down], &mut [&mut s.h]);
            add(&mut s.x, &s.h);
            tick!(last, 3);
        }
        s.turn = turn;
        s.n_past += 1;
        if want {
            rms_norm(&s.x, &self.out_norm, c.eps, &mut s.h);
            s.a_embd.set(&s.h);
            tick!(last, 0);
            mul_all(self.par, &s.a_embd, &[self.output.as_ref().unwrap_or(&self.embd)], &mut [&mut s.logits]);
            tick!(last, 5);
        }
        Ok(())
    }
}

/// The likeliest token; of equals the first.
pub fn greedy(logits: &[f32]) -> u32 {
    // The largest value first, eight running maxima at a time (a loop the compiler turns into the
    // processor's own four-at-once compares; a vocabulary of 250,000 takes a fifth of a millisecond one
    // by one), then the first place that holds it.
    let mut m = [f32::NEG_INFINITY; 8];
    let whole = logits.len() / 8 * 8;
    for c in logits[..whole].chunks_exact(8) {
        for i in 0..8 {
            if c[i] > m[i] {
                m[i] = c[i];
            }
        }
    }
    let mut top = f32::NEG_INFINITY;
    for v in m.iter().chain(&logits[whole..]) {
        if *v > top {
            top = *v;
        }
    }
    logits.iter().position(|v| *v == top).unwrap_or(0) as u32
}

/// A token drawn from the likeliest: among the 40 likeliest, those that together make `top_p` of the
/// chance, each in proportion to its share at this `temperature` (0: the likeliest, always). `rng` is the
/// state of the dice (never 0).
pub fn sample(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> u32 {
    if temperature <= 0.0 {
        return greedy(logits);
    }
    const K: usize = 40;
    let mut top: [(f32, u32); K] = [(f32::NEG_INFINITY, 0); K];
    for (i, v) in logits.iter().enumerate() {
        if *v > top[K - 1].0 {
            let mut at = K - 1;
            while at > 0 && top[at - 1].0 < *v {
                top[at] = top[at - 1];
                at -= 1;
            }
            top[at] = (*v, i as u32);
        }
    }
    let n = K.min(logits.len());
    let mut p = [0.0f32; K];
    let mut sum = 0.0;
    for i in 0..n {
        p[i] = num::exp((top[i].0 - top[0].0) / temperature);
        sum += p[i];
    }
    let (mut kept, mut mass) = (0, 0.0);
    while kept < n {
        mass += p[kept] / sum;
        kept += 1;
        if mass >= top_p {
            break;
        }
    }
    let total: f32 = p[..kept].iter().sum();
    // xorshift64*
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let u = ((rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32) * total;
    let mut acc = 0.0;
    for i in 0..kept {
        acc += p[i];
        if u < acc {
            return top[i].1;
        }
    }
    top[kept - 1].1
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    /// Numbers that look random and are the same every time.
    fn dice(seed: &mut u64) -> u64 {
        *seed ^= *seed >> 12;
        *seed ^= *seed << 25;
        *seed ^= *seed >> 27;
        seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33
    }

    /// A Q8_0 matrix of `rows` x `cols` as a file would hold it.
    fn matrix(rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
        let mut data = Vec::new();
        for _ in 0..rows * cols / 32 {
            data.extend_from_slice(&num::f32_to_f16(0.001 + (dice(seed) % 1000) as f32 * 1e-5).to_le_bytes());
            for _ in 0..32 {
                data.push((dice(seed) % 255) as u8);
            }
        }
        data
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn four_rows_together_give_what_a_row_at_a_time_gives() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for (rows, cols) in [(8usize, 64usize), (12, 96), (4, 32), (20, 1536)] {
            let data = matrix(rows, cols, &mut seed);
            let t = Tensor { name: "t", dims: vec![cols, rows], ty: gguf::Q8_0, data: &data };
            DOTPROD.store(false, Relaxed);
            let plain = Q8::new(&t, true).unwrap();
            DOTPROD.store(true, Relaxed);
            let fast = Q8::new(&t, true).unwrap();
            assert!(plain.four.is_empty() && fast.four.len() == rows / 4 * cols / 32);
            let x: Vec<f32> = (0..cols).map(|_| (dice(&mut seed) % 2001) as f32 / 100.0 - 10.0).collect();
            let mut a = Act::new(cols);
            a.set(&x);
            let (mut one, mut four) = (vec![0.0f32; rows], vec![0.0f32; rows]);
            plain.mul_plain(&Alone, &a, &mut one);
            mul_all(&Alone, &a, &[&fast], &mut [&mut four]);
            // the same whole-number sums, exactly, by a sum of our own
            for r in 0..rows {
                let mut want = 0.0f64;
                for b in 0..cols / 32 {
                    let at = (r * (cols / 32) + b) * BLOCK;
                    let int: i32 = (0..32).map(|i| (data[at + 2 + i] as i8) as i32 * a.q[b * 32 + i] as i32).sum();
                    want += int as f64 * half_at(&data, r * (cols / 32) + b) as f64 * a.scale[b] as f64;
                }
                let near = |got: f32| ((got as f64 - want) / want.abs().max(1e-3)).abs() < 1e-4;
                assert!(near(one[r]) && near(four[r]), "row {r} of {rows} x {cols}: {} and {} for {want}", one[r], four[r]);
            }
        }
    }

    #[test]
    fn a_block_is_rounded_as_llama_cpp_rounds_it() {
        let mut seed = 77u64;
        for _ in 0..200 {
            let x: Vec<f32> = (0..32).map(|_| (dice(&mut seed) % 20001) as f32 / 1000.0 - 10.0).collect();
            let mut q = [0i8; 32];
            let scale = round_block(&x, &mut q);
            let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            assert_eq!(scale, num::f16_to_f32(num::f32_to_f16(d)));
            for i in 0..32 {
                assert_eq!(q[i], libm::rintf(x[i] * (1.0 / d)) as i8, "number {i}: {}", x[i]);
            }
        }
        let mut q = [1i8; 32];
        assert_eq!(round_block(&[0.0; 32], &mut q), 0.0);
        assert_eq!(q, [0i8; 32]);
    }

    #[test]
    fn the_fast_exponential_is_the_exponential() {
        let mut x = -86.9f32;
        while x < 20.0 {
            let (got, want) = (exp_fast(x) as f64, (x as f64).exp());
            assert!(((got - want) / want).abs() < 1e-6, "e to the {x}: {got} for {want}");
            x += 0.0731;
        }
        assert!(exp_fast(-500.0) < 1e-37 && exp_fast(-500.0) >= 0.0);
    }

    #[test]
    fn a_head_attends_as_the_plain_sum_says() {
        let mut seed = 5u64;
        for (hd, n) in [(64usize, 1usize), (64, 7), (32, 9), (64, 130), (10, 5)] {
            let mut f = |k: usize| -> Vec<f32> { (0..k).map(|_| (dice(&mut seed) % 2001) as f32 / 500.0 - 2.0).collect() };
            let (q, keys, values) = (f(hd), f(n * hd), f(n * hd));
            let (mut att, mut out) = (vec![0.0f32; n], vec![0.0f32; hd]);
            attend(&q, &keys, &values, &mut att, &mut out, 0.125);
            let score: Vec<f64> = (0..n).map(|t| (0..hd).map(|i| q[i] as f64 * keys[t * hd + i] as f64).sum::<f64>() * 0.125).collect();
            let max = score.iter().cloned().fold(f64::MIN, f64::max);
            let p: Vec<f64> = score.iter().map(|s| (s - max).exp()).collect();
            let sum: f64 = p.iter().sum();
            for i in 0..hd {
                let want: f64 = (0..n).map(|t| p[t] / sum * values[t * hd + i] as f64).sum();
                assert!((out[i] as f64 - want).abs() < 1e-4, "{hd} wide, {n} tokens, number {i}: {} for {want}", out[i]);
            }
        }
    }

    #[test]
    fn silu_times_up() {
        let gate: Vec<f32> = (0..40).map(|i| i as f32 * 0.7 - 14.0).collect();
        let up: Vec<f32> = (0..40).map(|i| 1.5 - i as f32 * 0.1).collect();
        for n in [40usize, 37] {
            let mut g = gate[..n].to_vec();
            silu_mul(&mut g, &up[..n]);
            for i in 0..n {
                let want = gate[i] as f64 / (1.0 + (-gate[i] as f64).exp()) * up[i] as f64;
                assert!((g[i] as f64 - want).abs() < 1e-5 * want.abs().max(1.0), "number {i} of {n}: {} for {want}", g[i]);
            }
        }
    }
    #[test]
    fn greedy_is_the_first_of_the_largest() {
        let mut l: Vec<f32> = (0..1003).map(|i| ((i * 37 % 101) as f32) * 0.25 - 7.0).collect();
        let plain = |l: &[f32]| {
            let mut best = 0;
            for (i, v) in l.iter().enumerate() {
                if *v > l[best] {
                    best = i;
                }
            }
            best as u32
        };
        assert_eq!(greedy(&l), plain(&l));
        for at in [0usize, 7, 8, 500, 999, 1002] {
            l[at] = 99.0;
            assert_eq!(greedy(&l), plain(&l), "the largest at {at}");
            l[at] = -50.0;
        }
        // equals: the first wins
        l[640] = 77.0;
        l[13] = 77.0;
        assert_eq!(greedy(&l), 13);
        assert_eq!(greedy(&[f32::NEG_INFINITY; 5]), 0);
        assert_eq!(greedy(&[1.0, 3.0, 2.0]), 1);
    }

}
