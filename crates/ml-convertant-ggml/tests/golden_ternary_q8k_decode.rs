//! Decode-only TQ1_0, TQ2_0 and Q8_K against llama.cpp's `dequantize_row_tq1_0`, `dequantize_row_tq2_0` and
//! `dequantize_row_q8_K`, ggml-org/llama.cpp `9d57ce456c94d241dde672b2db9cf18879766568`.
//!
//! The decoders live in this test file on purpose: they turn stored blocks into f32 and nothing else (no encoder, no
//! calibration, no arithmetic on packed data). Each vector is 64 pseudo-random 256-element blocks
//! (`tools/golden/gen_iq_blocks.py`, modes `tail` and `f32d`: every byte random except the finite scale); the expected
//! output is ggml's, from `tools/golden/iq_dequant_reference.c` (CI re-runs it and compares).
//!
//! Layouts (little endian, 256 elements): TQ1_0 `qs[48] qh[4] d:f16` (54 bytes), five base-3 digits per `qs` byte
//! (most significant first, found by multiplying by `3^n` mod 256 and taking `(q*3)>>8`), four per `qh` byte; TQ2_0
//! `qs[64] d:f16` (66 bytes), element `32*l + m` of each 128 is bits `2l..2l+2` of `qs[m]`, value minus one; Q8_K
//! `d:f32 qs[256]:i8 bsums[16]:i16` (292 bytes), `d * qs[j]` (`bsums` is not read). Q8_1 is not here: llama.cpp at
//! this commit has no `dequantize_row_q8_1` (its declaration is commented out in `ggml-quants.h`), so there is no
//! reference to differ against.

use half::f16;

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];

/// One base-3 digit of a TQ1_0 byte, as ggml reads it: `((byte * 3^n mod 256) * 3) >> 8`, minus one.
fn trit(byte: u8, n: usize) -> i16 {
    let q = byte.wrapping_mul(POW3[n]);
    ((u16::from(q) * 3) >> 8) as i16 - 1
}

fn tq1_0(blocks: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for b in blocks.as_chunks::<54>().0 {
        let (qs, qh) = (&b[0..48], &b[48..52]);
        let d = f16::from_bits(u16::from_le_bytes([b[52], b[53]])).to_f32();
        let split = qs.len() - qs.len() % 32;
        for (start, width) in [(0, 32), (split, 16)] {
            let mut j = start;
            while j < if width == 32 { split } else { qs.len() } {
                for n in 0..5 {
                    for m in 0..width {
                        out.push(f32::from(trit(qs[j + m], n)) * d);
                    }
                }
                j += width;
            }
        }
        for n in 0..4 {
            for &byte in qh {
                out.push(f32::from(trit(byte, n)) * d);
            }
        }
    }
    out
}

fn tq2_0(blocks: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for b in blocks.as_chunks::<66>().0 {
        let qs = &b[0..64];
        let d = f16::from_bits(u16::from_le_bytes([b[64], b[65]])).to_f32();
        for half in qs.as_chunks::<32>().0 {
            for l in 0..4 {
                for &byte in half {
                    out.push(f32::from(i16::from((byte >> (2 * l)) & 3) - 1) * d);
                }
            }
        }
    }
    out
}

fn q8_k(blocks: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for b in blocks.as_chunks::<292>().0 {
        let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        out.extend(b[4..260].iter().map(|&q| d * f32::from(q as i8)));
    }
    out
}

fn same(name: &str, got: &[f32], want_bytes: &[u8]) {
    let want = f32s(want_bytes);
    assert_eq!(got.len(), want.len(), "{name} length");
    assert_eq!(want.len(), 64 * 256, "control: {name} covers 64 blocks");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{name} element {i}");
    }
}

#[test]
fn tq1_0_matches_ggml_bit_for_bit() {
    same(
        "tq1_0",
        &tq1_0(include_bytes!("golden/tq1_0.blocks.bin")),
        include_bytes!("golden/tq1_0.deq.f32"),
    );
}

#[test]
fn tq2_0_matches_ggml_bit_for_bit() {
    same(
        "tq2_0",
        &tq2_0(include_bytes!("golden/tq2_0.blocks.bin")),
        include_bytes!("golden/tq2_0.deq.f32"),
    );
}

#[test]
fn q8_k_matches_ggml_bit_for_bit() {
    same(
        "q8_k",
        &q8_k(include_bytes!("golden/q8_k.blocks.bin")),
        include_bytes!("golden/q8_k.deq.f32"),
    );
}

/// Control: the vectors reach every case the decoders branch on, so a wrong digit order, shift, split point or
/// sign is caught: all three trits at every digit position of `qs` and `qh`, all four 2-bit values at every shift,
/// every i8 value, and both signs of every scale.
#[test]
fn vectors_cover_every_digit_shift_value_and_sign() {
    let t1 = include_bytes!("golden/tq1_0.blocks.bin");
    let mut seen = [[false; 3]; 5];
    let mut seen_qh = [[false; 3]; 4];
    for b in t1.as_chunks::<54>().0 {
        for &q in &b[0..48] {
            for (n, row) in seen.iter_mut().enumerate() {
                row[(trit(q, n) + 1) as usize] = true;
            }
        }
        for &q in &b[48..52] {
            for (n, row) in seen_qh.iter_mut().enumerate() {
                row[(trit(q, n) + 1) as usize] = true;
            }
        }
    }
    assert!(seen.iter().chain(&seen_qh).flatten().all(|&x| x));
    let t2 = include_bytes!("golden/tq2_0.blocks.bin");
    let mut two = [[false; 4]; 4];
    for b in t2.as_chunks::<66>().0 {
        for &q in &b[0..64] {
            for (l, row) in two.iter_mut().enumerate() {
                row[usize::from((q >> (2 * l)) & 3)] = true;
            }
        }
    }
    assert!(two.iter().flatten().all(|&x| x));
    let k = include_bytes!("golden/q8_k.blocks.bin");
    let mut vals = [false; 256];
    for b in k.as_chunks::<292>().0 {
        for &q in &b[4..260] {
            vals[usize::from(q)] = true;
        }
    }
    assert!(vals.iter().all(|&x| x));
    let f16_sign = |blocks: &[u8], size: usize, want_neg: bool| {
        blocks
            .chunks_exact(size)
            .any(|b| (b[size - 1] & 0x80 != 0) == want_neg)
    };
    for neg in [false, true] {
        assert!(f16_sign(t1, 54, neg) && f16_sign(t2, 66, neg));
        assert!(
            k.as_chunks::<292>()
                .0
                .iter()
                .any(|b| (b[3] & 0x80 != 0) == neg),
            "q8_k scale sign {neg}"
        );
    }
}
