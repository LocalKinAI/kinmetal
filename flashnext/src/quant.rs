//! Every kind of weight Flash-Next's files hold, as numbers: the rules of llama.cpp's `dequantize_row_*`
//! (ggml/src/ggml-quants.c, b11998), with the arithmetic in the same order, so that a tensor decoded here is,
//! bit for bit, the tensor that library decodes (checked over the whole file: tools/ggml_hash.c).
use crate::grids::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_IQ4NL};

/// A half-precision number as a float (exact).
#[inline]
pub fn half(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    let bits = match (e, m) {
        (0, 0) => s << 31,
        (0, _) => {
            // a subnormal half: a normal float
            let lead = m.leading_zeros() - 22; // zeros before the first one among the 10 bits
            let m = (m << (lead + 1)) & 1023;
            (s << 31) | ((127 - 15 - lead) << 23) | (m << 13)
        }
        (31, _) => (s << 31) | (255 << 23) | (m << 13),
        _ => (s << 31) | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[inline]
fn h(b: &[u8], at: usize) -> f32 {
    half(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// a * b - c for the 4- and 5-bit K kinds. The library's arm64 build may fuse it into one operation, and it
/// makes no difference: a is a half (11 bits) times a 6-bit scale, b at most 5 bits, so the product is exact
/// in a float either way (checked on two million values both ways).
#[inline]
fn mul_sub(a: f32, b: f32, c: f32) -> f32 {
    a * b - c
}

#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

#[inline]
fn sign(bits: u8, j: usize) -> f32 {
    if bits & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// `src` holds whole blocks of `kind`; `out` takes their weights, in order.
pub fn decode(kind: u32, src: &[u8], out: &mut [f32]) {
    match kind {
        0 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        1 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = half(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        30 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            }
        }
        8 => {
            for (b, y) in src.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = h(b, 0);
                for j in 0..32 {
                    y[j] = (b[2 + j] as i8) as f32 * d;
                }
            }
        }
        42 => {
            // 64 weights of 2 bits, the first in a byte's low bits: 0, 1, 2, 3 are -1, 0, +1, +2 times the scale
            for (b, y) in src.chunks_exact(18).zip(out.chunks_exact_mut(64)) {
                let d = h(b, 0);
                for j in 0..64 {
                    let q = (b[2 + j / 4] >> ((j % 4) * 2)) & 3;
                    y[j] = (q as i32 - 1) as f32 * d;
                }
            }
        }
        12 => {
            for (b, y) in src.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
                let (d, min) = (h(b, 0), h(b, 2));
                let (scales, qs) = (&b[4..16], &b[16..144]);
                for g in 0..4 {
                    let (sc, m) = scale_min_k4(2 * g, scales);
                    let (d1, m1) = (d * sc as f32, min * m as f32);
                    let (sc, m) = scale_min_k4(2 * g + 1, scales);
                    let (d2, m2) = (d * sc as f32, min * m as f32);
                    let q = &qs[32 * g..32 * g + 32];
                    for l in 0..32 {
                        y[64 * g + l] = mul_sub(d1, (q[l] & 0xF) as f32, m1);
                        y[64 * g + 32 + l] = mul_sub(d2, (q[l] >> 4) as f32, m2);
                    }
                }
            }
        }
        13 => {
            for (b, y) in src.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
                let (d, min) = (h(b, 0), h(b, 2));
                let (scales, qh, qs) = (&b[4..16], &b[16..48], &b[48..176]);
                for g in 0..4 {
                    let (sc, m) = scale_min_k4(2 * g, scales);
                    let (d1, m1) = (d * sc as f32, min * m as f32);
                    let (sc, m) = scale_min_k4(2 * g + 1, scales);
                    let (d2, m2) = (d * sc as f32, min * m as f32);
                    let (u1, u2) = (1u8 << (2 * g), 2u8 << (2 * g));
                    let ql = &qs[32 * g..32 * g + 32];
                    for l in 0..32 {
                        let a = (ql[l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 };
                        let c = (ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                        y[64 * g + l] = mul_sub(d1, a as f32, m1);
                        y[64 * g + 32 + l] = mul_sub(d2, c as f32, m2);
                    }
                }
            }
        }
        14 => {
            for (b, y) in src.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
                let d = h(b, 208);
                for n in 0..2 {
                    let (ql, qh, sc) = (&b[64 * n..64 * n + 64], &b[128 + 32 * n..128 + 32 * n + 32], &b[192 + 8 * n..192 + 8 * n + 8]);
                    let y = &mut y[128 * n..128 * n + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 as i32 - 32;
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        22 => {
            // IQ2_S: d, 32 bytes of places in the table, 32 of signs, 8 of the places' high bits, 8 of scales
            for (b, y) in src.chunks_exact(82).zip(out.chunks_exact_mut(256)) {
                let d = h(b, 0);
                let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
                for ib in 0..8 {
                    let db = [d * (0.5 + (scales[ib] & 0xf) as f32) * 0.25, d * (0.5 + (scales[ib] >> 4) as f32) * 0.25];
                    for l in 0..4 {
                        let dl = db[l / 2];
                        let at = qs[4 * ib + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
                        let grid = IQ2S_GRID[at].to_le_bytes();
                        let sg = signs[4 * ib + l];
                        for j in 0..8 {
                            y[32 * ib + 8 * l + j] = dl * grid[j] as f32 * sign(sg, j);
                        }
                    }
                }
            }
        }
        18 => {
            // IQ3_XXS: d, 64 bytes of places in the table, then 8 words: 4 x 7 bits of signs and 4 of scale
            for (b, y) in src.chunks_exact(98).zip(out.chunks_exact_mut(256)) {
                let d = h(b, 0);
                let (qs, ss) = (&b[2..66], &b[66..98]);
                for ib in 0..8 {
                    let aux = u32::from_le_bytes([ss[4 * ib], ss[4 * ib + 1], ss[4 * ib + 2], ss[4 * ib + 3]]);
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let sg = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                        let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize].to_le_bytes();
                        for j in 0..4 {
                            y[32 * ib + 8 * l + j] = db * g1[j] as f32 * sign(sg, j);
                            y[32 * ib + 8 * l + j + 4] = db * g2[j] as f32 * sign(sg, j + 4);
                        }
                    }
                }
            }
        }
        21 => {
            // IQ3_S: d, 64 bytes of places, 8 of their ninth bits, 32 of signs, 4 of scales (two a byte)
            for (b, y) in src.chunks_exact(110).zip(out.chunks_exact_mut(256)) {
                let d = h(b, 0);
                let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
                for ib in 0..8 {
                    let sc = if ib % 2 == 0 { scales[ib / 2] & 0xf } else { scales[ib / 2] >> 4 };
                    let db = d * (1 + 2 * sc as i32) as f32;
                    for l in 0..4 {
                        let g1 = IQ3S_GRID[qs[8 * ib + 2 * l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 256)].to_le_bytes();
                        let g2 = IQ3S_GRID[qs[8 * ib + 2 * l + 1] as usize | (((qh[ib] as usize) << (7 - 2 * l)) & 256)].to_le_bytes();
                        let sg = signs[4 * ib + l];
                        for j in 0..4 {
                            y[32 * ib + 8 * l + j] = db * g1[j] as f32 * sign(sg, j);
                            y[32 * ib + 8 * l + j + 4] = db * g2[j] as f32 * sign(sg, j + 4);
                        }
                    }
                }
            }
        }
        20 => {
            for (b, y) in src.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = h(b, 0);
                for j in 0..16 {
                    y[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xf) as usize] as f32;
                    y[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
                }
            }
        }
        23 => {
            // IQ4_XS: d, 16 bits of the scales' high parts, 4 bytes of their low parts, 128 bytes of places
            for (b, y) in src.chunks_exact(136).zip(out.chunks_exact_mut(256)) {
                let d = h(b, 0);
                let sh = u16::from_le_bytes([b[2], b[3]]) as u32;
                let (sl, qs) = (&b[4..8], &b[8..136]);
                for ib in 0..8 {
                    let ls = ((sl[ib / 2] as u32 >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
                    let dl = d * (ls as i32 - 32) as f32;
                    for j in 0..16 {
                        y[32 * ib + j] = dl * KVALUES_IQ4NL[(qs[16 * ib + j] & 0xf) as usize] as f32;
                        y[32 * ib + j + 16] = dl * KVALUES_IQ4NL[(qs[16 * ib + j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        16 => {
            // IQ2_XXS: d, then for each 32 weights two words: four places in a table of 256 eights, and 4 x 7 bits
            // of signs with 4 of scale
            for (b, y) in src.chunks_exact(66).zip(out.chunks_exact_mut(256)) {
                let d = h(b, 0);
                for ib in 0..8 {
                    let w = |i: usize| u32::from_le_bytes([b[2 + 8 * ib + 4 * i], b[3 + 8 * ib + 4 * i], b[4 + 8 * ib + 4 * i], b[5 + 8 * ib + 4 * i]]);
                    let (a0, a1) = (w(0), w(1));
                    let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        let grid = IQ2XXS_GRID[((a0 >> (8 * l)) & 255) as usize].to_le_bytes();
                        let sg = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            y[32 * ib + 8 * l + j] = db * grid[j] as f32 * sign(sg, j);
                        }
                    }
                }
            }
        }
        17 => {
            // IQ2_XS: d, 32 halves (9 bits of place in a table of 512 eights, 7 of signs), 8 bytes of scales
            for (b, y) in src.chunks_exact(74).zip(out.chunks_exact_mut(256)) {
                let d = h(b, 0);
                for ib in 0..8 {
                    let sc = b[66 + ib];
                    let db = [d * (0.5 + (sc & 0xf) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
                    for l in 0..4 {
                        let q = u16::from_le_bytes([b[2 + 8 * ib + 2 * l], b[3 + 8 * ib + 2 * l]]) as usize;
                        let grid = IQ2XS_GRID[q & 511].to_le_bytes();
                        let sg = KSIGNS_IQ2XS[q >> 9];
                        for j in 0..8 {
                            y[32 * ib + 8 * l + j] = db[l / 2] * grid[j] as f32 * sign(sg, j);
                        }
                    }
                }
            }
        }
        29 => {
            // IQ1_M: 32 bytes of places' low bits, 16 of their high bits and shifts, 8 of scales whose top
            // nibbles make up d; the table's eights are -1, 0, +1, each moved by an eighth
            for (b, y) in src.chunks_exact(56).zip(out.chunks_exact_mut(256)) {
                let (qs, qh) = (&b[0..32], &b[32..48]);
                let sc: Vec<u16> = (0..4).map(|i| u16::from_le_bytes([b[48 + 2 * i], b[49 + 2 * i]])).collect();
                let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                let d = half(bits);
                for ib in 0..8 {
                    let s = sc[ib / 2] as u32 >> (6 * (ib % 2));
                    let dl = [d * (2 * (s & 7) + 1) as f32, d * (2 * ((s >> 3) & 7) + 1) as f32];
                    let (h0, h1) = (qh[2 * ib] as usize, qh[2 * ib + 1] as usize);
                    let idx = [qs[4 * ib] as usize | ((h0 << 8) & 0x700), qs[4 * ib + 1] as usize | ((h0 << 4) & 0x700), qs[4 * ib + 2] as usize | ((h1 << 8) & 0x700), qs[4 * ib + 3] as usize | ((h1 << 4) & 0x700)];
                    let delta = [h0 & 0x08, h0 & 0x80, h1 & 0x08, h1 & 0x80].map(|f| if f != 0 { -0.125f32 } else { 0.125 });
                    for l in 0..4 {
                        let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                        for j in 0..8 {
                            y[32 * ib + 8 * l + j] = dl[l / 2] * (grid[j] as i8 as f32 + delta[l]);
                        }
                    }
                }
            }
        }
        k => panic!("a tensor of kind {k}: not decoded here"),
    }
}

/// How a run of numbers is summed up for comparing with another program's: each number's 32 bits, in order.
pub const SEED: u64 = 0xcbf2_9ce4_8422_2325;
#[inline]
pub fn mix(hh: u64, w: u32) -> u64 {
    (hh ^ w as u64).wrapping_mul(0x0000_0100_0000_01b3)
}
pub fn hash(xs: &[f32]) -> u64 {
    xs.iter().fold(SEED, |a, x| mix(a, x.to_bits()))
}
