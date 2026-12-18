//! Decode-only Q4_1, Q5_0 and Q5_1 against llama.cpp's `dequantize_row_q4_1`, `dequantize_row_q5_0` and
//! `dequantize_row_q5_1`, ggml-org/llama.cpp `9d57ce456c94d241dde672b2db9cf18879766568`.
//!
//! The decoders live in this test file on purpose: they turn stored blocks into f32 and nothing else. The stored
//! scale `d` and min `m` are applied exactly as written; there is no encoder, no calibration and no arithmetic on
//! packed data. Each vector is 512 pseudo-random blocks (`tools/golden/gen_iq_blocks.py`, finite f16 `d` and `m`);
//! the expected output is ggml's, from `tools/golden/iq_dequant_reference.c` (CI re-runs it and compares).
//!
//! Layouts (block of 32 elements, little endian): Q4_1 `d:f16 m:f16 qs[16]` (20 bytes); Q5_0 `d:f16 qh[4] qs[16]`
//! (22 bytes); Q5_1 `d:f16 m:f16 qh[4] qs[16]` (24 bytes). Element `j` of the low half is the low nibble of `qs[j]`,
//! element `j+16` the high nibble; the fifth bit comes from bit `j` (low half) or `j+16` (high half) of `qh`.

use half::f16;

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn h(b: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()
}

fn q4_1(blocks: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for b in blocks.as_chunks::<20>().0 {
        let (d, m, qs) = (h(&b[0..2]), h(&b[2..4]), &b[4..20]);
        let mut y = [0f32; 32];
        for j in 0..16 {
            y[j] = f32::from(qs[j] & 0x0f) * d + m;
            y[j + 16] = f32::from(qs[j] >> 4) * d + m;
        }
        out.extend_from_slice(&y);
    }
    out
}

/// The fifth bits of the two halves for element `j`.
fn high_bits(qh: u32, j: usize) -> (u8, u8) {
    let lo = ((qh >> j) & 1) as u8;
    let hi = ((qh >> (j + 16)) & 1) as u8;
    (lo << 4, hi << 4)
}

fn q5_0(blocks: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for b in blocks.as_chunks::<22>().0 {
        let d = h(&b[0..2]);
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let qs = &b[6..22];
        let mut y = [0f32; 32];
        for j in 0..16 {
            let (h0, h1) = high_bits(qh, j);
            y[j] = (i32::from((qs[j] & 0x0f) | h0) - 16) as f32 * d;
            y[j + 16] = (i32::from((qs[j] >> 4) | h1) - 16) as f32 * d;
        }
        out.extend_from_slice(&y);
    }
    out
}

fn q5_1(blocks: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for b in blocks.as_chunks::<24>().0 {
        let (d, m) = (h(&b[0..2]), h(&b[2..4]));
        let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let qs = &b[8..24];
        let mut y = [0f32; 32];
        for j in 0..16 {
            let (h0, h1) = high_bits(qh, j);
            y[j] = f32::from((qs[j] & 0x0f) | h0) * d + m;
            y[j + 16] = f32::from((qs[j] >> 4) | h1) * d + m;
        }
        out.extend_from_slice(&y);
    }
    out
}

fn same(name: &str, got: &[f32], want_bytes: &[u8]) {
    let want = f32s(want_bytes);
    assert_eq!(got.len(), want.len(), "{name} length");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{name} element {i}");
    }
}

#[test]
fn q4_1_matches_ggml_bit_for_bit() {
    same(
        "q4_1",
        &q4_1(include_bytes!("golden/q4_1.blocks.bin")),
        include_bytes!("golden/q4_1.deq.f32"),
    );
}

#[test]
fn q5_0_matches_ggml_bit_for_bit() {
    same(
        "q5_0",
        &q5_0(include_bytes!("golden/q5_0.blocks.bin")),
        include_bytes!("golden/q5_0.deq.f32"),
    );
}

#[test]
fn q5_1_matches_ggml_bit_for_bit() {
    same(
        "q5_1",
        &q5_1(include_bytes!("golden/q5_1.blocks.bin")),
        include_bytes!("golden/q5_1.deq.f32"),
    );
}

/// Control: the vectors reach every nibble value in both halves, both settings of every fifth bit, and both signs
/// of `d` and `m`, so a wrong shift, a wrong half or a missing `-16` is caught.
#[test]
fn vectors_cover_every_nibble_fifth_bit_and_sign() {
    let q4 = include_bytes!("golden/q4_1.blocks.bin");
    let q50 = include_bytes!("golden/q5_0.blocks.bin");
    let q51 = include_bytes!("golden/q5_1.blocks.bin");
    let (mut lo, mut hi) = ([false; 16], [false; 16]);
    for b in q4.as_chunks::<20>().0 {
        for &q in &b[4..20] {
            lo[usize::from(q & 15)] = true;
            hi[usize::from(q >> 4)] = true;
        }
    }
    assert!(lo.iter().chain(&hi).all(|&x| x));
    let mut bits = [[false; 2]; 32];
    for (blocks, size, off) in [(&q50[..], 22, 2), (&q51[..], 24, 4)] {
        for b in blocks.chunks_exact(size) {
            let qh = u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
            for (k, slot) in bits.iter_mut().enumerate() {
                slot[((qh >> k) & 1) as usize] = true;
            }
        }
    }
    assert!(bits.iter().flatten().all(|&x| x));
    let neg = |blocks: &[u8], size: usize, o: usize| {
        blocks.chunks_exact(size).any(|b| b[o + 1] & 0x80 != 0)
    };
    let pos = |blocks: &[u8], size: usize, o: usize| {
        blocks.chunks_exact(size).any(|b| b[o + 1] & 0x80 == 0)
    };
    assert!(neg(q4, 20, 0) && pos(q4, 20, 0) && neg(q4, 20, 2) && pos(q4, 20, 2));
    assert!(neg(q50, 22, 0) && pos(q50, 22, 0));
    assert!(neg(q51, 24, 0) && pos(q51, 24, 0) && neg(q51, 24, 2) && pos(q51, 24, 2));
}
