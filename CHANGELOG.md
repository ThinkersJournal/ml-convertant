# Changelog

All notable changes to this workspace. One version number covers every crate (see `CLAUDE.md`).
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Pre-1.0, a breaking change raises the
second number.

## 0.2.3 - 2026-12-27 (allocated by pm-assist; docs and a test, not breaking)

- Docs: `easyants-card.toml` (the EasyAnts hub card; shows lines 11 to 20 of `examples/quantize_gguf.rs`) and `tests/card.rs`, which fails when the shown lines change.

## 0.2.2 - 2026-12-23 (allocated by pm-assist; docs only, not breaking)

- Docs: ROADMAP row 19 updated.

## 0.2.1 - 2026-12-21 (allocated by pm-assist)

- Tests: TQ1_0, TQ2_0 and Q8_K decode to f32 (decoders in `crates/ml-convertant-ggml/tests/golden_ternary_q8k_decode.rs`, test code only, no encoder) bit-identical to llama.cpp's `dequantize_row_*` on 64 random blocks each; the CI differential job re-runs ggml's functions and compares. Q8_1 has no reference decoder in llama.cpp, so none is tested. `fuel-quantized` moves to `~0.101.1` and `mlmf-*` to `~0.13.1` (no code changes needed).

## 0.2.0 - 2026-12-20 (allocated by pm-assist; Breaking: pre-1.0 minor bump)

- **Breaking:** `HfGptq` and `LogicalGptq` gain a public `bits` field; GPTQ layers of 2, 3, 4 and 8 bits are read, checked against AutoGPTQ's own dequantisation (golden vectors, generator in `tools/golden/`); the zero-point reading is documented.

## 0.1.55 - 2026-12-20 (allocated by pm-assist; tests only, not breaking)

- Tests: GPTQ `g_idx` ordering checked against AutoGPTQ's own dequantisation (golden vectors, generator script in `tools/golden/`); test code only.

## 0.1.54 - 2026-12-19 (allocated by pm-assist; tests only, not breaking)

- Tests: Q4_1, Q5_0 and Q5_1 decode to f32 (decoders in `crates/ml-convertant-ggml/tests/golden_legacy_decode.rs`, test code only, no encoder) bit-identical to llama.cpp's `dequantize_row_*` on 512 random blocks each; the CI differential job re-runs the reference.
- Tests: bitsandbytes FP4 (block sizes 64 and 256, ragged last block) and LLM.int8() decode to f32 (decoders in `crates/ml-convertant-nf4/tests/golden_bnb_decode.rs`, test code only, no encoder) bit-identical to bitsandbytes' own CPU kernels; goldens from `tools/golden/gen_bnb_dequant.py` (provenance in `THIRD-PARTY-NOTICES.md`).

## [0.1.53] - 2026-12-18

- Tests: AutoAWQ 0.2.9 and AutoGPTQ 0.7.1 differentials (`crates/ml-convertant-awq/tests/autoawq_golden.rs`, `crates/ml-convertant-gptq/tests/autogptq_golden.rs`): random packed layers (group 64 and 128) dequantize bit-identical to AutoAWQ's own `dequantize_gemm` (run as is) and to AutoGPTQ's 4-bit pure-torch dequantization (transcribed; sequential groups only, no g_idx). Generator `tools/golden/gen_autoawq_gptq_dequant.py`; both projects MIT, sdist hashes in `THIRD-PARTY-NOTICES.md`.
- Tests: real IQ1_S, IQ1_M and IQ2_S tensors (two shards of each, MIT, 7.3 MB, provenance and SHA-256 in `THIRD-PARTY-NOTICES.md`) vendored under `tests/fixtures/iqshards/`; `tests/real_iq_shards.rs` decodes them bit-identical to llama.cpp `9d57ce456c` and to Fuel 0.99.1's `BlockIq1S` / `BlockIq1M` / `BlockIq2S`, on every CI run (a mutated golden digest fails it). Every IQ type we decode now has a real file; `tools/golden/gen_real_iq2xs.py` takes a fixtures directory and output file.

## [0.1.51] - 2026-12-17

- Docs: a private file was removed.

## [0.1.52] - 2026-12-17

- Dependencies: `mlmf-core`, `mlmf-ggml`, `mlmf-gguf`, `mlmf-safetensors`, `mlmf-bnb` `~0.11.29` -> `~0.12.5`; dev-dependency `fuel-quantized` `~0.47.32` -> `~0.99.1` (the real-file decode checks pass against it); `ml-convertant-calibrate`'s path-dependency minimums `0.1.30` -> the workspace version (0.1.51).
- Tests: three real IQ2_XS tensors (shards of `Thireus/Qwen3.5-0.8B-THIREUS-IQ2_XS-SPECIAL_SPLIT`, MIT, 4.7 MB) vendored under `tests/fixtures/iq2xs/` with licence, source revision and SHA-256 (`THIRD-PARTY-NOTICES.md`); `tests/real_iq2xs_fixtures.rs` decodes them bit-identical to llama.cpp `9d57ce456c` and to Fuel's `BlockIq2Xs`, on every CI run, no corpus needed. `tools/golden/gguf_dequant_reference.c` gains IQ2_XS and IQ2_S. mlmf has no IQ2_XS decoder to compare. Only IQ2_XS: IQ2_S and IQ1_M still have no real file.
- Docs: ROADMAP row 19 drafted (differential for further formats).

## [0.1.50] - 2026-12-17

- CI: the `deny` job runs cargo-deny from the checksummed release binary of CodeRipper's composite action (no Docker Hub pull).

## [0.1.49] - 2026-11-22

### Added

- Real-weight imatrix encode check: IQ4_NL, IQ4_XS, IQ3_S weighted encode byte-identical to ggml on 27 row groups of SmolLM2-135M-Instruct with bartowski's imatrix (`tests/real_iq_imatrix.rs`; corpus job, UNVERIFIED by CI until the corpus runner exists). Test only.

## [0.1.48]

### Added

- ggml IQ1_S / IQ1_M decode (no encoder); tests, docs and CI. Allocated by pm-assist 2026-11-21.

## [0.1.47]

### Added
- `ml-convertant-ggml`: IQ1_S and IQ1_M decode (`dequantize_iq1_s`, `dequantize_iq1_m`, `IQ1_S_BLOCK_BYTES`, `IQ1_M_BLOCK_BYTES`, `QK_IQ1_S`, `QK_IQ1_M`), bit-identical to llama.cpp `9d57ce456c`'s `dequantize_row_iq1_s` / `_m` on 768 random blocks each covering all 2048 grid points and both shift signs. Decode only; `iq1s_grid` vendored in `iq_tables.rs` (licence and pin in `THIRD-PARTY-NOTICES.md`); CI regenerates the table and reproduces both vectors. Coverage: random-block bit-identity to ggml for both; IQ1_S also on a real file (below); no real IQ1_M file tested. Same patent release gate as the other IQ formats.
- Test: `tests/real_iq_files.rs` now also decodes a real IQ1_S GGUF (`Ffftdtd5dtft/TinyLlama-1.1B-Chat-v1.0-IQ1_S-GGUF`, Apache-2.0, 269967072 bytes, sha256 `c138e16b03d5d8c7b2012578da3be3634b683943bd9dc3c1f539dc9530dbd7db`): 108 IQ1_S tensors (and 22 IQ2_XXS) bit-identical to llama.cpp `9d57ce456c`'s dequantize; Fuel has no IQ1 decoder, so ggml is the only oracle for IQ1_S. Corpus-gated.
- Test: LoRA merge compared with weights merged by PEFT 0.22.0 itself on a real Qwen3-0.6B projection (`tests/peft_merge.rs`, standard and rsLoRA, max difference below twice our proven bound). Corpus-gated; synthetic adapter values.
- Test: GPTQ activation-order (`desc_act=true`) checked on a real AutoGPTQ checkpoint (`TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ`) against its dense base: non-sequential `g_idx`, AWQ conversion refused, pack round trip, dequantize-with-`g_idx` matches dense (layer-0 q/k_proj have larger weight error, bound 0.5) and is clearly better than ignoring `g_idx`. Corpus-gated; AutoGPTQ's own dequantization not compared.

## [0.1.46]

### Changed
- Docs only: IQ2_* real-file recheck: no small public file; one 1 GB IQ2_XXS candidate noted in HANDOFF.

## [0.1.45]

### Added
- `tests/real_checkpoints.rs` now pins each of its four safetensors checkpoints by size and SHA-256 (`tests/golden/real_checkpoints.tsv`, with licence and source@revision), so a swapped or corrupted file fails.
- `.github/workflows/corpus.yml`: runs the corpus-gated real-file tests on a self-hosted runner labelled `corpus` (push to main or a maintainer `workflow_dispatch` naming a SHA; no PR trigger). `MLCONV_REQUIRE_CORPUS=1` makes a missing file a failure instead of SKIPPED.

## [0.1.44]

### Added
- Test only, no API change: `tests/real_iq_files.rs` now also decodes a real IQ3_XXS GGUF (SmolLM2-135M-Instruct imatrix IQ3_XXS, Apache-2.0, 86958272 bytes, sha256 `603a9e08e15295c0b1ed1501df1da261fd211b46ac0a50a9cdd029356d1c9794`): 30 IQ3_XXS and 180 IQ4_NL tensors, each bit-identical to llama.cpp `9d57ce456c`'s dequantize and to Fuel's `to_float` (fuel-quantized 0.47.32). Corpus-gated (local only, SKIPPED on hosted CI). No real IQ2_XXS / IQ2_XS / IQ2_S file is tested: those remain random-block bit-identity to ggml only.
- `tools/golden/gen_real_iq_dequant.py` / `gguf_dequant_reference.c` handle ggml type 18; the golden TSV file column is now a path under `gguf-corpus`.

## [0.1.43]

### Added
- `ml-convertant-ggml`: IQ2_S decode (`dequantize_iq2_s`, `IQ2_S_BLOCK_BYTES`, `QK_IQ2_S`), bit-identical to llama.cpp `9d57ce456c`'s `dequantize_row_iq2_s` on 512 random blocks covering all 1024 grid points. Decode only. `iq2s_grid` vendored in `iq_tables.rs` (licence and pin in `THIRD-PARTY-NOTICES.md`); CI regenerates and diffs it and reproduces the vector. This completes the decode-only IQ2/IQ3 family (IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S); IQ1_* is not scheduled. Coverage: random-block bit-identity to ggml `9d57ce456c` only; no real IQ2_* file tested (none public found 2026-11-16, rechecked weekly).

## [0.1.42]

### Added
- `ml-convertant-ggml`: IQ2_XS decode (`dequantize_iq2_xs`, `IQ2_XS_BLOCK_BYTES`, `QK_IQ2_XS`), bit-identical to llama.cpp `9d57ce456c`'s `dequantize_row_iq2_xs` on 256 random blocks covering all 512 grid points and all 128 sign patterns. Decode only. `iq2xs_grid` vendored in `iq_tables.rs` (licence and pin in `THIRD-PARTY-NOTICES.md`); CI regenerates and diffs it and reproduces the vector.

## [0.1.41]

### Added
- `ml-convertant-ggml`: IQ2_XXS decode (`dequantize_iq2_xxs`, `IQ2_XXS_BLOCK_BYTES`, `QK_IQ2_XXS`), bit-identical to llama.cpp `9d57ce456c`'s `dequantize_row_iq2_xxs` on 64 random blocks covering all 256 grid points and all 128 sign patterns. Decode only. `iq2xxs_grid` vendored in `iq_tables.rs` (licence and pin in `THIRD-PARTY-NOTICES.md`); CI regenerates and diffs it and reproduces the vector.

## [0.1.40]

### Added
- `ml-convertant-ggml`: IQ3_XXS decode (`dequantize_iq3_xxs`, `IQ3_XXS_BLOCK_BYTES`, `QK_IQ3_XXS`), bit-identical to llama.cpp `9d57ce456c`'s `dequantize_row_iq3_xxs` on 64 random blocks covering all 256 grid points and all 128 sign patterns. Decode only (PM 2026-11-16: dequantize/convert only; no encoder). The tables `iq3xxs_grid`, `ksigns_iq2xs`, `kmask_iq2xs` are vendored with ggml's MIT licence and commit pin (`THIRD-PARTY-NOTICES.md`), generated by `tools/golden/gen_iq_tables.py`; CI regenerates and diffs them and reproduces the vector from the pinned reference (`tools/golden/iq_dequant_reference.c`).

## [0.1.39]

### Added
- Test only: `tests/real_iq_files.rs`, corpus-gated. Decodes all 420 IQ4_NL / IQ4_XS / IQ3_S tensors of two published SmolLM2-135M-Instruct GGUFs (IQ3_XS and IQ4_XS files; sha-pinned) and compares bit for bit with (1) llama.cpp `9d57ce456c`'s own `dequantize_row_*` (`tools/golden/gguf_dequant_reference.c`, hashes in `tests/golden/real_iq_dequant.tsv`, regenerated by `tools/golden/gen_real_iq_dequant.py`) and (2) Fuel's `to_float` (`fuel-quantized` 0.47.32 from crates.io, dev-dependency; its IQ source equals Fuel `origin/main` 0.49.3 ignoring line endings). All equal. Closes the decode/real-file side of the IQ4_NL, IQ4_XS and IQ3_S checks.

## [0.1.38]

### Added
- `ml-convertant-ggml`: IQ3_S (`quantize_iq3_s`, `quantize_iq3_s_weighted`, `dequantize_iq3_s`, `Iq3S`, `IQ3_S_BLOCK_BYTES`, `QK_IQ3_S`): ggml's `quantize_iq3_s` (256-element blocks of 110 bytes, a fixed grid of 512 four-element points, 4-bit sub-block scales, optional importance vector) reproduced in f32, byte-identical to llama.cpp `9d57ce456c` on the committed vectors (with and without an importance vector) and on random data; the CI differential gains `iq3_s`. The grid `iq3s_grid` is vendored with ggml's MIT licence and commit pin (`THIRD-PARTY-NOTICES.md`) and generated from the pinned checkout by `tools/golden/gen_iq3s_grid.py`, which also checks it against ggml's `kgrid_512`; CI regenerates it and diffs. The report is measured error only (no proven bound). `convert_file` gains `iq3_s`.
- **Deliberate difference from ggml:** for a block whose 32-element sub-block is exactly zero while a later one is not, ggml `9d57ce456c` mis-places the later sub-blocks' grid indices and signs (its `continue` skips the output-pointer advance), so its own decode of that block is wrong; we write each sub-block where the decoder reads it. Bytes differ from ggml's only on such blocks (`golden_iq3_s.rs`, `iq3_s.rs` docs).

## [0.1.37]

### Added
- `ml-convertant-ggml`: IQ4_XS (`quantize_iq4_xs`, `quantize_iq4_xs_weighted`, `dequantize_iq4_xs`, `Iq4Xs`, `IQ4_XS_BLOCK_BYTES`, `QK_IQ4_XS`): ggml's `quantize_iq4_xs` (256-element blocks of 136 bytes: f16 `d`, 6-bit sub-block scales, IQ4_NL's table; `ntry = 7`, optional importance vector) reproduced in f32, byte-identical to llama.cpp `9d57ce456c` on the committed vectors (with and without an importance vector, including sub-block scales that fall exactly half-way) and on five random seeds of 640000 values both ways locally; the CI differential gains `iq4_xs`. The report carries a proven per-element bound (IQ4_NL's per sub-block, with scale `d * l`); an overflowing scale is an error. `convert_file` gains `iq4_xs`. IQ3_S follows.

## [0.1.36]

### Added
- `ml-convertant-ggml`: IQ4_NL (`quantize_iq4_nl`, `quantize_iq4_nl_weighted`, `dequantize_iq4_nl`, `iq4_nl_block_bound`, `Iq4Nl`, `Iq4Error`, `KVALUES_IQ4NL`): ggml's `quantize_iq4_nl` (the `llama-quantize` encoder, `ntry = 7`, optional importance vector) reproduced in f32, byte-identical to llama.cpp `9d57ce456c` on the committed vectors (with and without an importance vector) and in the CI differential on random data. The report carries a proven per-element bound; a block whose scale overflows f32 is an error. `convert_file` gains `iq4_nl` and an optional importance file. IQ4_XS and IQ3_S follow.

## [0.1.35]

### Added
- `docs/IQ-DESIGN.md`: design note for ROADMAP row 18 (IQ4_NL, IQ4_XS, IQ3_S, GGUF on-disk layouts, no kernel).

## [0.1.34]

### Added
- `tests/real_checkpoints.rs`: `awq_pack_order_against_dense` (written by the mlmf lane) correlates dequantized AWQ rows of the real Qwen3-0.6B-AWQ with the dense Qwen3-0.6B weights: median row correlation 0.97 to 0.995; with `HF_AWQ_PACK_ORDER` mutated to identity about 0.24 and the test fails. This **supersedes** the 0.1.33 note that the pack order could not be seen: it is now checked against a real checkpoint's meaning, **not against AutoAWQ's code**. `gptq_real_checkpoint_against_dense` (also from mlmf) unpacks a real GPTQ checkpoint (SmolLM2-360M-Instruct, group size 64, asymmetric; Intel AutoRound's export in AutoGPTQ v1 format, not AutoGPTQ's own output) and correlates it with the dense weights: 28 layers, median row correlation 0.986 to 0.996, relative rmse 0.09 to 0.125; dropping the `+1` zero offset or reversing the nibble order makes it fail (re-run here). Still no real activations.

## [0.1.33]

### Added
- `tests/real_checkpoints.rs` (by the mlmf lane, corpus-gated: prints SKIPPED when `C:/Models` is absent): real Qwen3-0.6B-AWQ layers (196) round-trip through `pack_hf`/`unpack_hf` and the kernel repack with bit-identical dequantized values; real SmolLM2-360M weights through `rtn_awq` and `search_awq` with SYNTHETIC activations. These cannot see a consistent column permutation: the AWQ pack order against AutoAWQ is still not verified, and no real GPTQ checkpoint or real activations were used.

## [0.1.32]

### Added
- `ml-convertant-calibrate`: `search_awq` (AWQ-style scale search: per-input-channel `s_i = mean|x_i|^alpha`, alpha on a 20-point grid, least output error on the calibration activations wins, alpha 0 is round to nearest so it is never worse), with `AwqSearch`, `Searched` (the quantized `W s`, the channel scales the caller folds into the preceding op, and weight, output and baseline reports). Output error is measured; the weight bound is proven for the effective weights.
- `docs/CALIBRATION-DESIGN.md`: corrected (the channel scale cannot be folded into the per-group AWQ scale; it is returned for the caller).

## [0.1.31]

### Added
- `ml-convertant-calibrate` (new): `rtn_awq`, round-to-nearest quantization of `[OC, IC]` weights into the AWQ layout, with a weight `ErrorReport` carrying a proven per-group bound and, given a `CalibrationSet`, a measured output-error report. Bit-identical to the LoRA AWQ requantizer on shared inputs. The AWQ-style scale search is the next release. Re-exported by the facade as `calibrate`.

## [0.1.30]

### Changed

## [0.1.29]

### Added
- `ml-convertant-gptq` (new): AutoGPTQ v1 4-bit layers (`qweight`, `qzeros` stored minus one, `scales`, optional `g_idx`): `unpack_hf`, `pack_hf`, `dequantize_logical`, `to_awq_logical` and the `GptqToAwq` conversion, lossless with a zero-error report. Activation-order layers dequantize but are refused by the AWQ conversion. Re-exported by the facade as `gptq`. The Marlin repack stays in baracuda.
- `THIRD-PARTY-NOTICES.md`: AutoGPTQ (MIT) layout entry.

## [0.1.28]

### Added
- `ml-convertant-lora`: `merge_lora_into_nf4` (NF4 base, same block size, f32 absmax out) and `merge_lora_into_awq` (AWQ layer in the logical layout; group-wise min/max round-to-nearest requantizer with f16 scale rounded up, not AWQ's activation-aware search). Each reports the chain's error against the exact f64 merge of the dequantized base with a proven bound. New `AwqRequantError`; the crate now depends on `ml-convertant-nf4`, `ml-convertant-awq` and `half`.

## [0.1.27]

### Added
- `ml-convertant-mlmf`: `convert_safetensors` reads a safetensors file (dense F32/F16/BF16 tensors) and writes a GGUF with the selected tensors quantized, same `Plan`, per-tensor `ErrorReport` and outcomes as `convert_gguf`. Dimensions are reversed to GGUF `ne`, a scalar becomes a one-element vector, the caller supplies the GGUF metadata (`general.architecture` is required by MLMF's encoder), safetensors names are carried over unchanged. New `GlueError::Safetensors`. The GGUF path is refactored onto the same per-tensor helper with its tests unchanged.

## [0.1.26]

### Changed
- `ROADMAP.md` and `HANDOFF.md` current after the first release and both 421 rulings.

## [0.1.25]

### Added
- `ml-convertant-lora`: `LoraAdapter::with_strength` adjusts an adapter's strength after load and before merge (ruling 421 Q2): `scale` times a factor, rounded once; `0.0` leaves the base bit-identical, a negative factor subtracts the adapter. Works for `merge_lora` and `merge_lora_into_quantized`.

## [0.1.24]

### Added
- `ml-convertant-names`: rename LoRA adapter tensors between the PEFT and GGUF forms, both directions, for the Llama-style layout (CireSnave ruling 421, 2026-11-12); unmeasured names refused with a typed error; reports when an embedding's data must be transposed.

### Changed

## [0.1.23]

### Changed
- `mlmf-core`, `mlmf-ggml`, `mlmf-gguf`, `mlmf-bnb`, `mlmf-safetensors` pins raised from `~0.7.x` to `~0.11.29` (crates.io latest); workspace builds and tests pass.
- `HANDOFF.md` rewritten without the release hold.

## [0.1.22]

### Changed
- Docs only: HANDOFF and ROADMAP record the first-release hold (board item 307).

## [0.1.21]

### Added
- `examples/quantize_gguf.rs` and a README hello (GGUF in, Q8_0 or Q4_0 out, error per tensor).

### Changed

## [0.1.20]

### Changed
- Docs only: HANDOFF and ROADMAP brought current (rows 8 and 11 done).

## [0.1.19]

### Added
- `ml-convertant-lora`: merge into a quantized base (`merge_lora_into_quantized`, `QuantFormat`, `RequantError`) for Q8_0, Q4_0 and
  Q2_K to Q6_K: dequantize, merge in f32, requantize; error of the chain against an f64 reference of the exact merge of the
  dequantized base, with a proven bound (merge bound + the format's requantization bound).

## [0.1.18]

### Changed
- `HANDOFF.md` rewritten for the throttle boundary.

## [0.1.17]

### Added
- `ml-convertant-mlmf`: GGUF in, GGUF out (`convert_gguf`, `Plan`, `Target`): reads with `mlmf-gguf`, converts the selected
  dense F32/F16/BF16 tensors to Q8_0, Q4_0 or Q2_K to Q6_K with a per-tensor error report, and writes with MLMF's encoder.
  Metadata and unselected tensors are carried over unchanged; a file MLMF cannot fully describe is refused;
  `general.quantization_version` (2) is added, and reported, when something was converted and the input lacked it.

## [0.1.15]

### Changed
- `ROADMAP.md` statuses brought current (rows 0, 6, 7, 7b, 10-10d done; rows 8 and 11 open with an owner).

## [0.1.14]

### Added
- CI differential extended to the K-quants Q2_K to Q6_K: the pinned llama.cpp reference is built with `-DNDEBUG` and
  compared byte for byte on seeded random input; `ml-convertant-kquants` example `convert_kquants_file`.

## [0.1.13]

### Added
- `ml-convertant-kquants`: Q2_K and Q3_K (`quantize_q2_k`, `quantize_q3_k` and their dequantizers, bounds and `Q2K`, `Q3K`),
  bit-exact against ggml's reference on 60 super-blocks each. All of ggml's K-quants Q2 to Q6 are now covered.

## [0.1.12]

### Added
- `ml-convertant-kquants`: Q6_K (`quantize_q6_k`, `dequantize_q6_k`, `q6_k_bound`, `Q6K`), bit-exact against ggml's reference
  on 60 super-blocks.

## [0.1.11]

### Added
- `ml-convertant-kquants`: Q5_K (`quantize_q5_k`, `dequantize_q5_k`, `q5_k_bound`, `Q5K`), bit-exact against ggml's reference
  on 60 super-blocks; the Q4_K/Q5_K scale search is shared.

## [0.1.10]

### Added
- `ml-convertant-kquants`: Q4_K (`quantize_q4_k`, `dequantize_q4_k`, `q4_k_bound`, `Q4K`), bit-exact against ggml's
  reference at llama.cpp `9d57ce456c` on 60 super-blocks; per-input error bound.

## [0.1.9]

### Added
- `ml-convertant-lora`: offline LoRA merge (`merge_lora`, `LoraAdapter`, `LoraMerge`, `lora_merge_bound`) in f32 with a
  fixed accumulation order, reported against an f64 reference with a proven bound. Not compared against PEFT-merged weights.

## [0.1.8]

### Added

## [0.1.7]

### Added
- `.github/workflows/differential.yml`: on hosted ubuntu and windows runners, builds ggml's reference from the
  pinned llama.cpp commit (`9d57ce456c`) and compares Q8_0 and Q4_0 byte for byte on seeded random input;
  `ml-convertant-ggml` example `convert_file`; `tools/golden/gen_random_f32.py`.

## [0.1.6]

### Added
- `ml-convertant-awq`: AWQ (GEMM) unpack, pack and OC-major kernel repack (`unpack_hf`, `pack_hf`,
  `repack_for_kernel`, `HfToKernel`); lossless, reported as zero error; word-identical to Fuel's repack on
  seeded layers. Not checked against a real AWQ checkpoint's bytes.

## [0.1.5]

### Added
- `ml-convertant-nf4`: double quantization of the per-block absmax (`dynamic_map_8bit_signed`,
  `quantize_absmax`, `quantize_absmax_with_offset`, `DoubleQuant`); the dynamic map and the 8-bit codes
  are bit-identical to a real bitsandbytes checkpoint.

## [0.1.4]

### Added
- `ml-convertant-nf4`: bitsandbytes NF4 encode/decode (`quantize_nf4`, `dequantize_nf4`,
  `dequantize_nested_absmax`, `Nf4`), byte-exact against a real bitsandbytes checkpoint slice; proven
  error bound; fixture and provenance under `tests/fixtures/bnb_double_quant/`.

## [0.1.3]

### Added
- `ml-convertant-ggml`: Q4_0 (`quantize_q4_0`, `dequantize_q4_0`, `Q4_0`), bit-exact against llama.cpp
  `9d57ce456c`; shared `BlockError` (`Q8_0Error`/`Q4_0Error` are aliases).

## [0.1.2]

### Added
- `ml-convertant-ggml`: Q8_0 (`quantize_q8_0`, `dequantize_q8_0`, `Q8_0`), bit-exact against llama.cpp
  `9d57ce456c`; proven error bound.

## [0.1.1]

### Added
- `.github/CODEOWNERS`.

### Changed
- `cargo-deny-action` pinned to its commit SHA rather than the annotated tag object.

## [0.1.0]

### Added
- `ml-convertant-core`: `ErrorReport` (the measured-error contract), `Conversion`, `Converted`.
- Workspace and the `ml-convertant` facade crate.

## [0.0.1]

### Added
- CI on hosted runners (fmt, clippy, tests, doc, cargo-deny, cargo-audit), branch protection,
  `docs/DESIGN.md`, repository agreements.

## [0.0.0]

- Name reservation.
