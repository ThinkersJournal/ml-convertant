//! Decode-only bitsandbytes FP4 and LLM.int8() against bitsandbytes' own CPU kernels, bitsandbytes-foundation/
//! bitsandbytes `833649043474794b8fe7a4136e0c40faf077b2e0` (`tools/golden/gen_bnb_dequant.py` runs
//! `dequantize_4bit(.., "fp4")` and `int8_vectorwise_dequant` on random stored bytes).
//!
//! The decoders live in this test file: they turn stored bytes into f32 and nothing else. Stored block scales
//! (`absmax`, `SCB`) are applied as written; nothing is quantized, calibrated, searched or accumulated, and the
//! LLM.int8() outlier-column path is not touched.
//!
//! FP4: the 16-entry code is the table in `functional.py::get_4bit_type("fp4")` divided by its largest magnitude
//! (12); the high nibble of each byte is the even-indexed element; one `absmax` per `blocksize` elements, the last
//! block possibly short. LLM.int8(): `value = int8 * SCB[row] * (1/127 as the f64 constant 7.874015718698502e-3)`.

use std::fs;
use std::path::PathBuf;

fn golden(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name);
    fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn fp4_code() -> [f32; 16] {
    let raw: [f32; 16] = [
        0.0, 0.0625, 8.0, 12.0, 4.0, 6.0, 2.0, 3.0, 0.0, -0.0625, -8.0, -12.0, -4.0, -6.0, -2.0,
        -3.0,
    ];
    raw.map(|v| v / 12.0)
}

fn fp4_decode(packed: &[u8], absmax: &[f32], blocksize: usize, n: usize) -> Vec<f32> {
    let code = fp4_code();
    (0..n)
        .map(|i| {
            let byte = packed[i / 2];
            let nib = if i % 2 == 0 { byte >> 4 } else { byte & 0x0f };
            code[usize::from(nib)] * absmax[i / blocksize]
        })
        .collect()
}

fn same(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name} length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{name} element {i}");
    }
}

const N: usize = 8192 + 40;

fn check_fp4(blocksize: usize) {
    let packed = golden(&format!("fp4_b{blocksize}.packed.bin"));
    let absmax = f32s(&golden(&format!("fp4_b{blocksize}.absmax.f32")));
    let want = f32s(&golden(&format!("fp4_b{blocksize}.out.f32")));
    assert_eq!(absmax.len(), N.div_ceil(blocksize));
    same(
        &format!("fp4_b{blocksize}"),
        &fp4_decode(&packed, &absmax, blocksize, N),
        &want,
    );
    // Control: every nibble value occurs in both positions, and one block has a zero scale.
    let (mut hi, mut lo) = ([false; 16], [false; 16]);
    for &b in &packed {
        hi[usize::from(b >> 4)] = true;
        lo[usize::from(b & 15)] = true;
    }
    assert!(hi.iter().chain(&lo).all(|&x| x));
    assert!(absmax.contains(&0.0));
}

#[test]
fn fp4_blocksize_64_matches_bitsandbytes() {
    check_fp4(64);
}

#[test]
fn fp4_blocksize_256_matches_bitsandbytes() {
    check_fp4(256);
}

#[test]
fn llm_int8_matches_bitsandbytes() {
    let cb = golden("int8.cb.bin");
    let scb = f32s(&golden("int8.scb.f32"));
    let want = f32s(&golden("int8.out.f32"));
    let cols = cb.len() / scb.len();
    assert_eq!(cb.len(), scb.len() * cols);
    let got: Vec<f32> = cb
        .iter()
        .enumerate()
        .map(|(i, &q)| f32::from(q as i8) * scb[i / cols] * (7.874015718698502e-3_f64 as f32))
        .collect();
    same("int8", &got, &want);
    // Control: the stored weights span the whole i8 range.
    assert!(cb.iter().any(|&q| q as i8 == -128) && cb.iter().any(|&q| q as i8 == 127));
}
