//! Real IQ1_S, IQ1_M and IQ2_S tensors, vendored: our decode against llama.cpp's own and against Fuel's.
//!
//! Six single-tensor GGUF shards (about 7.3 MB in all; two per type) of
//! `Thireus/Qwen3.5-0.8B-THIREUS-{IQ1_S,IQ1_M,IQ2_S}-SPECIAL_SPLIT` (MIT; revisions and SHA-256 in `THIRD-PARTY-NOTICES.md` and
//! `tests/fixtures/iqshards/SHA256SUMS`) live under `tests/fixtures/iqshards/`, so this test runs on every CI, no corpus needed.
//! Same two oracles as `tests/real_iq2xs_fixtures.rs`: `tests/golden/real_iqshards.tsv` holds the SHA-256 of ggml's
//! `dequantize_row_*` output at `9d57ce456c` (regenerate with `tools/golden/gen_real_iq2xs.py`, see its usage line), and
//! Fuel's `to_float` (`fuel-quantized` 0.99.1) must agree bit for bit. Six tensors are a small sample, not a model.

use fuel_quantized::iq_grid_types::{BlockIq1M, BlockIq1S, BlockIq2S};
use fuel_quantized::k_quants::GgmlType;
use ml_convertant_ggml::{dequantize_iq1_m, dequantize_iq1_s, dequantize_iq2_s};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn rd_u32(b: &[u8], o: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
    *o += 4;
    v
}

fn rd_u64(b: &[u8], o: &mut usize) -> u64 {
    let v = u64::from_le_bytes(b[*o..*o + 8].try_into().unwrap());
    *o += 8;
    v
}

fn rd_str(b: &[u8], o: &mut usize) -> String {
    let n = rd_u64(b, o) as usize;
    let s = String::from_utf8_lossy(&b[*o..*o + n]).into_owned();
    *o += n;
    s
}

fn skip_value(b: &[u8], o: &mut usize, t: u32) {
    match t {
        0 | 1 | 7 => *o += 1,
        2 | 3 => *o += 2,
        4..=6 => *o += 4,
        10..=12 => *o += 8,
        8 => {
            rd_str(b, o);
        }
        9 => {
            let et = rd_u32(b, o);
            for _ in 0..rd_u64(b, o) {
                skip_value(b, o, et);
            }
        }
        _ => panic!("bad GGUF value type {t}"),
    }
}

/// (name, ggml type, element count, absolute byte offset) per tensor; the test's own parser.
fn gguf_tensors(b: &[u8]) -> Vec<(String, u32, usize, usize)> {
    assert_eq!(&b[..4], b"GGUF");
    let mut o = 4;
    assert_eq!(rd_u32(b, &mut o), 3);
    let (nt, nkv) = (rd_u64(b, &mut o), rd_u64(b, &mut o));
    let mut align = 32usize;
    for _ in 0..nkv {
        let k = rd_str(b, &mut o);
        let t = rd_u32(b, &mut o);
        if k == "general.alignment" {
            align = rd_u32(b, &mut o) as usize;
        } else {
            skip_value(b, &mut o, t);
        }
    }
    let mut ts = Vec::new();
    for _ in 0..nt {
        let name = rd_str(b, &mut o);
        let nd = rd_u32(b, &mut o);
        let n: u64 = (0..nd).map(|_| rd_u64(b, &mut o)).product();
        let ty = rd_u32(b, &mut o);
        let off = rd_u64(b, &mut o) as usize;
        ts.push((name, ty, n as usize, off));
    }
    let base = o.div_ceil(align) * align;
    ts.into_iter()
        .map(|(n, t, e, off)| (n, t, e, base + off))
        .collect()
}

fn fuel<B: GgmlType>(raw: &[u8], n: usize) -> Vec<f32> {
    let blocks: Vec<B> = bytemuck::pod_collect_to_vec(raw);
    let mut out = vec![0f32; n];
    B::to_float(&blocks, &mut out);
    out
}

#[test]
fn iq1_and_iq2_s_decode_matches_ggml_and_fuel_on_real_shards() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/iqshards");
    let mut checked = std::collections::BTreeMap::<String, usize>::new();
    for line in include_str!("golden/real_iqshards.tsv").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 6, "bad golden row {line}");
        let (file, file_sha, name, kind, n, ggml_sha) =
            (f[0], f[1], f[2], f[3], f[4].parse::<usize>().unwrap(), f[5]);
        let (want_ty, blk_bytes) = match kind {
            "IQ1_S" => (19, 50),
            "IQ1_M" => (29, 56),
            "IQ2_S" => (22, 82),
            _ => panic!("unexpected type {kind}"),
        };
        let bytes = std::fs::read(dir.join(file)).unwrap();
        assert_eq!(
            hex(&Sha256::digest(&bytes)),
            file_sha,
            "{file} is not the pinned shard"
        );
        let ts = gguf_tensors(&bytes);
        assert_eq!(ts.len(), 1, "{file}: one tensor per shard");
        let (tn, ty, tel, off) = &ts[0];
        assert_eq!((tn.as_str(), *ty, *tel), (name, want_ty, n), "{file}");
        let raw = &bytes[*off..*off + n / 256 * blk_bytes];
        let (ours, theirs) = match kind {
            "IQ1_S" => (dequantize_iq1_s(raw).unwrap(), fuel::<BlockIq1S>(raw, n)),
            "IQ1_M" => (dequantize_iq1_m(raw).unwrap(), fuel::<BlockIq1M>(raw, n)),
            _ => (dequantize_iq2_s(raw).unwrap(), fuel::<BlockIq2S>(raw, n)),
        };
        let mut h = Sha256::new();
        for x in &ours {
            h.update(x.to_le_bytes());
        }
        assert_eq!(
            hex(&h.finalize()),
            ggml_sha,
            "{file} {name} ({kind}): ours differs from ggml"
        );
        assert!(
            ours.len() == theirs.len()
                && ours
                    .iter()
                    .zip(&theirs)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{file} {name} ({kind}): ours differs from Fuel's to_float"
        );
        *checked.entry(kind.to_string()).or_default() += 1;
    }
    // Control: two tensors of each type, and exactly six shard files on disk.
    assert_eq!(checked.len(), 3);
    assert!(checked.values().all(|&c| c == 2), "{checked:?}");
    let on_disk = std::fs::read_dir(&dir)
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .path()
                .extension()
                .is_some_and(|x| x == "gguf")
        })
        .count();
    assert_eq!(on_disk, 6);
}
