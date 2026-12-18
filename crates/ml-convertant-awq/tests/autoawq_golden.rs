//! Differential against AutoAWQ 0.2.9's own dequantization.
//!
//! `golden/autoawq_*.bin` hold random packed layers (HuggingFace GEMM layout) and the f16 weights that AutoAWQ's `dequantize_gemm` (run as is) produced for them
//! (`tools/golden/gen_autoawq_gptq_dequant.py`; AutoAWQ 0.2.9, MIT, sdist sha256 f3397687118c7d23c769de0de05ff1dca8950a2644acbe1b6eb1399c691fe7ee). Our `unpack_hf` + `dequantize_logical` must reproduce every
//! output element bit for bit. Random words exercise every nibble value and every zero point (including the stored-minus-one
//! wrap for GPTQ); real-checkpoint layout checks stay in `tests/real_checkpoints.rs`.

use half::f16;
use ml_convertant_awq::{HfAwq, dequantize_logical, unpack_hf};

fn words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn halves(b: &[u8]) -> Vec<f16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
        .collect()
}

fn check(
    ic: usize,
    oc: usize,
    group_size: usize,
    qweight: &[u8],
    qzeros: &[u8],
    scales: &[u8],
    out: &[u8],
) {
    let hf = HfAwq {
        ic,
        oc,
        group_size,
        qweight: words(qweight),
        qzeros: words(qzeros),
        scales: halves(scales),
    };
    let ours = dequantize_logical(&unpack_hf(&hf).unwrap()).unwrap();
    let want = halves(out);
    assert_eq!(ours.len(), want.len());
    assert_eq!(
        want.len(),
        ic * oc,
        "control: the golden covers the whole layer"
    );
    let bad = ours
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != f32::from(**b).to_bits())
        .count();
    assert_eq!(
        bad,
        0,
        "{bad} of {} elements differ from AutoAWQ 0.2.9",
        want.len()
    );
    // Control: the golden is not degenerate (many distinct values, not all zero).
    let mut distinct: Vec<u16> = want.iter().map(|h| h.to_bits()).collect();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(
        distinct.len() > 100,
        "degenerate golden: {} distinct values",
        distinct.len()
    );
}

#[test]
fn matches_autoawq_g64() {
    check(
        128,
        64,
        64,
        include_bytes!("golden/autoawq_g64_qweight.bin"),
        include_bytes!("golden/autoawq_g64_qzeros.bin"),
        include_bytes!("golden/autoawq_g64_scales.bin"),
        include_bytes!("golden/autoawq_g64_out.bin"),
    );
}

#[test]
fn matches_autoawq_g128() {
    check(
        256,
        64,
        128,
        include_bytes!("golden/autoawq_g128_qweight.bin"),
        include_bytes!("golden/autoawq_g128_qzeros.bin"),
        include_bytes!("golden/autoawq_g128_scales.bin"),
        include_bytes!("golden/autoawq_g128_out.bin"),
    );
}
