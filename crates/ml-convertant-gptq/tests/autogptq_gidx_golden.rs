//! Activation-order (`g_idx`) differential against AutoGPTQ 0.7.1's own dequantization.
//!
//! `golden/autogptq_gidx_*.bin` hold random packed 4-bit layers whose `g_idx` is a shuffled `r / group_size`, and the f16
//! weights that AutoGPTQ's pure-torch 4-bit branch (`qlinear_cuda.py` `QuantLinear.forward`, transcribed, the file that
//! reads `g_idx`) produced for them (`tools/golden/gen_autogptq_gidx_dequant.py`; AutoGPTQ 0.7.1, MIT, sdist sha256
//! 5c61ad380e9b4c603757c254765e9083a90a820cd0aff1b5d2c6f7fd96c85e80). Stored zero nibbles are 0..14: that file adds 1 after
//! masking, so a stored 15 gives 16 there and 0 in `qlinear_cuda_old.py`; the golden asks only what both agree on.

use half::f16;
use ml_convertant_gptq::{GptqError, HfGptq, dequantize_logical, to_awq_logical, unpack_hf};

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

fn check(ic: usize, oc: usize, group_size: usize, files: [&[u8]; 5]) {
    let [qweight, qzeros, scales, g_idx, out] = files;
    let g_idx: Vec<i32> = words(g_idx).into_iter().map(|w| w as i32).collect();
    assert_eq!(g_idx.len(), ic);
    assert!(
        g_idx
            .iter()
            .enumerate()
            .any(|(r, g)| *g as usize != r / group_size),
        "control: the golden is in activation order, not sequential"
    );
    let hf = HfGptq {
        bits: 4,
        ic,
        oc,
        group_size,
        qweight: words(qweight),
        qzeros: words(qzeros),
        scales: halves(scales),
        g_idx: Some(g_idx),
    };
    let logical = unpack_hf(&hf).unwrap();
    let ours = dequantize_logical(&logical).unwrap();
    let want = halves(out);
    assert_eq!(
        want.len(),
        ic * oc,
        "control: the golden covers the whole layer"
    );
    assert_eq!(ours.len(), want.len());
    let bad = ours
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != f32::from(**b).to_bits())
        .count();
    assert_eq!(
        bad,
        0,
        "{bad} of {} elements differ from AutoGPTQ 0.7.1",
        want.len()
    );
    // Control: ignoring g_idx (sequential groups) must NOT reproduce the golden, or the test cannot see g_idx.
    let mut sequential = logical.clone();
    sequential.g_idx = None;
    let seq = dequantize_logical(&sequential).unwrap();
    let same = seq
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() == f32::from(**b).to_bits())
        .count();
    assert!(
        same < want.len() / 2,
        "g_idx barely matters here ({same} of {} equal without it)",
        want.len()
    );
    // The conversion to AWQ must refuse this layer rather than drop the order.
    assert!(matches!(
        to_awq_logical(&logical),
        Err(GptqError::ActivationOrder)
    ));
}

#[test]
fn matches_autogptq_gidx_g64() {
    check(
        128,
        64,
        64,
        [
            include_bytes!("golden/autogptq_gidx_g64_qweight.bin"),
            include_bytes!("golden/autogptq_gidx_g64_qzeros.bin"),
            include_bytes!("golden/autogptq_gidx_g64_scales.bin"),
            include_bytes!("golden/autogptq_gidx_g64_g_idx.bin"),
            include_bytes!("golden/autogptq_gidx_g64_out.bin"),
        ],
    );
}

#[test]
fn matches_autogptq_gidx_g128() {
    check(
        256,
        64,
        128,
        [
            include_bytes!("golden/autogptq_gidx_g128_qweight.bin"),
            include_bytes!("golden/autogptq_gidx_g128_qzeros.bin"),
            include_bytes!("golden/autogptq_gidx_g128_scales.bin"),
            include_bytes!("golden/autogptq_gidx_g128_g_idx.bin"),
            include_bytes!("golden/autogptq_gidx_g128_out.bin"),
        ],
    );
}
