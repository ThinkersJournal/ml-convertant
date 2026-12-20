//! 2-, 3- and 8-bit differential against AutoGPTQ 0.7.1's own dequantization, in activation order.
//!
//! `golden/autogptq_b{2,3,8}_*.bin` hold random packed layers (`g_idx` a shuffled `r / group_size`) and the f16 weights that
//! AutoGPTQ's pure-torch branch for that width (`qlinear_cuda.py` `QuantLinear.forward`, transcribed) produced for them
//! (`tools/golden/gen_autogptq_bits_dequant.py`; AutoGPTQ 0.7.1, MIT, sdist sha256
//! 5c61ad380e9b4c603757c254765e9083a90a820cd0aff1b5d2c6f7fd96c85e80). Stored zero values stay below `2^bits - 1`: that file
//! adds 1 after masking, `qlinear_cuda_old.py` masks after the +1. The 3-bit branch is the one where a code straddles two words.

use half::f16;
use ml_convertant_gptq::{
    GptqError, HfGptq, LogicalGptq, dequantize_logical, pack_hf, to_awq_logical, unpack_hf,
};

const IC: usize = 128;
const OC: usize = 64;
const GS: usize = 32;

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

fn check(bits: u8, files: [&[u8]; 5]) {
    let [qweight, qzeros, scales, g_idx, out] = files;
    let g_idx: Vec<i32> = words(g_idx).into_iter().map(|w| w as i32).collect();
    assert!(
        g_idx.iter().enumerate().any(|(r, g)| *g as usize != r / GS),
        "control: shuffled g_idx"
    );
    let hf = HfGptq {
        bits,
        ic: IC,
        oc: OC,
        group_size: GS,
        qweight: words(qweight),
        qzeros: words(qzeros),
        scales: halves(scales),
        g_idx: Some(g_idx),
    };
    assert_eq!(
        hf.qweight.len(),
        IC * usize::from(bits) / 32 * OC,
        "control: golden sized for {bits} bits"
    );
    let logical = unpack_hf(&hf).unwrap();
    let ours = dequantize_logical(&logical).unwrap();
    let want = halves(out);
    assert_eq!(
        want.len(),
        IC * OC,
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
        "{bad} of {} elements differ from AutoGPTQ 0.7.1 at {bits} bits",
        want.len()
    );
    // Controls: the golden is not degenerate, and ignoring g_idx does not reproduce it.
    let mut distinct: Vec<u16> = want.iter().map(|h| h.to_bits()).collect();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(
        distinct.len() > 8,
        "degenerate golden: {} distinct values",
        distinct.len()
    );
    let seq = dequantize_logical(&LogicalGptq {
        g_idx: None,
        ..logical.clone()
    })
    .unwrap();
    let same = seq
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() == f32::from(**b).to_bits())
        .count();
    assert!(
        same < want.len() / 2,
        "g_idx barely matters ({same} of {} equal without it)",
        want.len()
    );
    // Packing the logical layer again gives the stored words back (stored zeros stay below maxq, so no wrap).
    assert_eq!(
        pack_hf(&logical).unwrap(),
        hf,
        "pack(unpack(x)) != x at {bits} bits"
    );
    // Only 4-bit layers have an AWQ layout.
    assert_eq!(to_awq_logical(&logical), Err(GptqError::BadBits(bits)));
}

macro_rules! width {
    ($name:ident, $bits:literal) => {
        #[test]
        fn $name() {
            check(
                $bits,
                [
                    include_bytes!(concat!("golden/autogptq_b", $bits, "_qweight.bin")),
                    include_bytes!(concat!("golden/autogptq_b", $bits, "_qzeros.bin")),
                    include_bytes!(concat!("golden/autogptq_b", $bits, "_scales.bin")),
                    include_bytes!(concat!("golden/autogptq_b", $bits, "_g_idx.bin")),
                    include_bytes!(concat!("golden/autogptq_b", $bits, "_out.bin")),
                ],
            );
        }
    };
}

width!(matches_autogptq_2bit, 2);
width!(matches_autogptq_3bit, 3);
width!(matches_autogptq_8bit, 8);
