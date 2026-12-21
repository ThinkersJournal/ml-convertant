# Third-party notices

## ggml / llama.cpp (MIT)

- Origin: https://github.com/ggml-org/llama.cpp, commit `9d57ce456c94d241dde672b2db9cf18879766568`.
  Licence: MIT, Copyright (c) 2023-2026 The ggml authors; text in `tools/golden/LICENSE-ggml-MIT`.
- What we use: the Q8_0 and Q4_0 block layouts and reference algorithms (`quantize_row_q8_0_ref`,
  `dequantize_row_q8_0`, `quantize_row_q4_0_ref`, `dequantize_row_q4_0` in `ggml/src/ggml-quants.c`). `ml-convertant-ggml` is our own implementation
  of that layout and arithmetic; no ggml source is in the crate.
- Test vectors: `crates/ml-convertant-ggml/tests/golden/q{8,4}_0.{in.f32,out.bin,deq.f32}`. `out.bin` and
  `deq.f32` are the output of ggml's reference functions compiled unmodified from that commit
  (`tools/golden/q{8,4}_0_reference.c` are our harnesses, with three stub symbols for functions it never
  calls); `in.f32` comes from our `tools/golden/gen_q{8,4}_0_inputs.py`. Regenerate with MSVC
  `cl /O2 /fp:precise` plus ggml's `ggml-quants.c` and headers from that commit.

## bitsandbytes (MIT)

- Origin: https://github.com/bitsandbytes-foundation/bitsandbytes, commit
  `833649043474794b8fe7a4136e0c40faf077b2e0`. Licence: MIT (its `LICENSE` at that commit).
- What we use: the NF4 codebook values (`bitsandbytes/functional.py`, `get_4bit_type("nf4")`), and
  the documented algorithm of the reference `quantize_4bit` / `dequantize_4bit` / `dequantize_blockwise`
  in `bitsandbytes/backends/default/ops.py`: block absmax, scaling, nearest-code by midpoints, nibble
  order, and the double-quantized absmax decode; and from `functional.py` the documented
  `create_dynamic_map(signed=True)` construction and `quantize_4bit(compress_statistics=True)` (offset =
  mean absmax, blockwise 8-bit quantization of `absmax - offset`). `ml-convertant-nf4` is our own Rust implementation;
  no bitsandbytes source is copied. The codebook is checked equal to the checkpoint's own `quant_map`.
- FP4 and LLM.int8() decode goldens (`crates/ml-convertant-nf4/tests/golden/fp4_*`, `int8.*`): produced by
  `tools/golden/gen_bnb_dequant.py`, which runs bitsandbytes' own CPU kernels (`dequantize_4bit` with `fp4`,
  `int8_vectorwise_dequant`) from the commit's source archive (sha256
  `27a8f7f7a0c78abcb436fc6c7c6be69fb8f410abf06e7d2e16446f47ec428cd6`; `functional.py` sha256
  `520a9e9d3afba11124734df60e48a27e38b6389305df888834405b435e285817`, `backends/default/ops.py` sha256
  `e39afd16dca6e6f34a14305ade0ba4acbb49dc2c7a9baf937341d7e33b682819`) with torch 2.16.0 (CPU) on random stored bytes.
  The FP4 code table in `tests/golden_bnb_decode.rs` is the commit's `get_4bit_type("fp4")` values, normalized as
  there. The inputs are random; no bitsandbytes file is copied.

## Qwen3-0.6B / unsloth bnb fixture (Apache-2.0)

- Origin: `Qwen/Qwen3-0.6B` rev `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0, Copyright 2024
  Alibaba Cloud) and its bitsandbytes quantization `unsloth/Qwen3-0.6B-unsloth-bnb-4bit` rev
  `e86f5289a2ca40ab7114071959dc2079cf97cb3c` (Apache-2.0).
- Used by: `crates/ml-convertant-nf4/tests/fixtures/bnb_double_quant/` (a 16-row excerpt of one weight
  matrix in quantized and original form, modified as listed in that directory's `PROVENANCE.md`).
  Copied from the Fuel repository's identical fixture (`fuel-tensor/tests/fixtures/bnb_double_quant/`,
  at Fuel origin/main `d02dc578a7a7`, last changed by Fuel commit `54676bbcd4d2`, fetched 2026-10-25;
  Fuel's own origin line for it is its `THIRD-PARTY-NOTICES.md`, which credits the same two upstream repositories
  above under Apache-2.0); the SHA-256 digests in `PROVENANCE.md` were re-checked against our copies.
  The licence text is `LICENSE-Qwen3-0.6B-Apache-2.0.txt` beside it.

## AutoAWQ (MIT)

- Origin: https://github.com/casper-hansen/AutoAWQ, commit `88e4c76b20755db275574e6a03c83c84ba3bece5`.
  Licence: MIT.
- What we use: the documented packing layout and order (`awq/modules/linear/gemm.py`
  `WQLinear_GEMM.from_linear`, `order_map = [0, 2, 4, 6, 1, 3, 5, 7]`) and the unpack/dequantize
  formulation in `awq/utils/packing_utils.py` (`AWQ_REVERSE_ORDER`, `dequantize_gemm`).
  `ml-convertant-awq` is our own implementation; no AutoAWQ source is copied. Its tests re-derive
  the unpacking with AutoAWQ's reverse-order formulation as an independent check.

## AutoGPTQ (MIT)

- Origin: https://github.com/AutoGPTQ/AutoGPTQ, commit `9f7d37072917` (main as read 2026-11-15; the project is
  unmaintained). Licence: MIT, Copyright (c) 2023 William.
- What we use: the documented 4-bit layout in `auto_gptq/nn_modules/qlinear/qlinear_cuda_old.py` (buffer shapes in
  `__init__`, the `pack` method's packing order, `zeros -= 1` on pack and `zeros + 1` masked on read).
  `ml-convertant-gptq` is our own implementation; no AutoGPTQ source is copied. Its tests re-implement `pack`
  independently as the check.
- Test data, not committed: `tests/real_checkpoints.rs` reads a real GPTQ checkpoint from the local corpus
  (`C:/Models/SmolLM2-360M-Instruct-GPTQ-gs64-asym`), which is Intel AutoRound's export in AutoGPTQ v1 format
  (`fbaldassarri/HuggingFaceTB_SmolLM2-360M-Instruct-auto_gptq-int4-gs64-asym` at revision
  `f3e7f293740f7b8c7b88858d4a879a90acf47b67`), against the dense `HuggingFaceTB/SmolLM2-360M-Instruct`. No weight bytes are copied into this repository.
- Same, activation order: `C:/Models/TinyLlama-1.1B-Chat-v1.0-GPTQ-actorder` is `TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ` (AutoGPTQ, Apache-2.0 per its model card) at revision `9d4580af0f21bccafd762dcc50d0c7bac6273584`, checked against the dense `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (Apache-2.0, local clone at `fe8a4ea1ffedaf415f4da2f062534de366a451e6`). Sizes and SHA-256 are pinned in `tests/golden/real_checkpoints.tsv`; no weight bytes are committed.

## Fuel awq_repack output (own code, MIT OR Apache-2.0)

- `crates/ml-convertant-awq/tests/golden/fuel_repack.bin` records the output of Fuel's
  `fuel-quantized/src/awq_repack.rs` (Fuel origin/main `d02dc578a7a7`, file last changed by Fuel commit
  `35d8d966f7f1`) on seeded random input; generator and format in `tools/golden/fuel_awq/`. Output data
  only; none of Fuel's code is copied here. Fuel's own origin note for that file: written against
  AutoAWQ's GEMM layout and baracuda's `Int4AwqGemmArgs` documentation.

## PEFT (Apache-2.0)

- Origin: https://github.com/huggingface/peft, commit `7d6315ae910bf62b6044a7ca917bccf5881f5e43`.
  Licence: Apache-2.0.
- What we use: the documented LoRA merge formula and tensor layouts
  (`src/peft/tuners/lora/layer.py`: `get_delta_weight` = `(lora_B.weight @ lora_A.weight) * scaling`,
  `merge` adds it to the base weight; scaling `lora_alpha / r`, or `lora_alpha / sqrt(r)` with
  `use_rslora`). `ml-convertant-lora` is our own implementation; no PEFT source is copied.
- Comparison data: `tests/golden/peft_merge/` holds weights merged by PEFT 0.22.0 (`merge_and_unload`) on Qwen3-0.6B (Apache-2.0) layer-0 `v_proj`, derived data, generated by `tools/golden/gen_peft_merge.py` (dev-only venv; no runtime dependency). Adapter values are seeded random, ours.

## ggml IQ4_NL (MIT), `ml-convertant-ggml`

- Origin: https://github.com/ggml-org/llama.cpp, commit `9d57ce456c94d241dde672b2db9cf18879766568`
  (`ggml/src/ggml-quants.c`: `quantize_iq4_nl`, `quantize_row_iq4_nl_impl`, `best_index_int8`, `dequantize_row_iq4_nl`;
  `ggml/src/ggml-common.h`: `block_iq4_nl`, `kvalues_iq4nl`). Licence: MIT, Copyright (c) 2023-2026 The ggml authors; text in
  `tools/golden/LICENSE-ggml-MIT`.
- What we use: the block layout, the sixteen-entry table `kvalues_iq4nl` (`-127 ... 113`, copied as data) and the encoder's algorithm.
  `ml-convertant-ggml`'s `iq4_nl.rs` is our own implementation of that arithmetic; no ggml source file is in the crate.
- Verification of our copy against the origin: the table and the encoder are checked byte for byte by compiling ggml's own functions from that
  commit (`tools/golden/iq4_nl_reference.c`) and comparing: committed vectors `crates/ml-convertant-ggml/tests/golden/iq4_nl*`
  (every one of the sixteen nibble values occurs in them, so every table entry is exercised), and the CI differential on random data.
  The vectors were produced with gcc 13.3 (`-O2 -DNDEBUG -ffp-contract=off`) on Ubuntu 24.04.

## ggml IQ4_XS (MIT), `ml-convertant-ggml`

- Origin: https://github.com/ggml-org/llama.cpp, commit `9d57ce456c94d241dde672b2db9cf18879766568`
  (`ggml/src/ggml-quants.c`: `quantize_iq4_xs`, `quantize_row_iq4_nl_impl` with `QK_K` blocks, `dequantize_row_iq4_xs`;
  `ggml/src/ggml-common.h`: `block_iq4_xs`). Licence: MIT, Copyright (c) 2023-2026 The ggml authors; text in
  `tools/golden/LICENSE-ggml-MIT`. The sixteen-entry table is the one of the IQ4_NL section above.
- What we use: the block layout and the encoder's algorithm. `ml-convertant-ggml`'s `iq4_xs.rs` is our own implementation; no ggml source file is in the crate.
- Verification of our copy against the origin: the encoder and decoder are checked byte for byte by compiling ggml's own functions from that
  commit (`tools/golden/iq4_xs_reference.c`) and comparing: committed vectors `crates/ml-convertant-ggml/tests/golden/iq4_xs*`
  (all sixteen nibble values and both ends of the 6-bit scale range occur in them), and the CI differential on random data.
  The vectors were produced with gcc 13.3 (`-O2 -DNDEBUG -ffp-contract=off`) on Ubuntu 24.04.

## ggml IQ3_S (MIT), `ml-convertant-ggml`

- Origin: https://github.com/ggml-org/llama.cpp, commit `9d57ce456c94d241dde672b2db9cf18879766568`
  (`ggml/src/ggml-quants.c`: `quantize_iq3_s`, `quantize_row_iq3_s_impl`, `iq3xs_init_impl`, `iq3_find_best_neighbour`, `dequantize_row_iq3_s`;
  `ggml/src/ggml-common.h`: `block_iq3_s`, the 512-entry table `iq3s_grid`, `kmask_iq2xs`). Licence: MIT, Copyright (c) 2023-2026 The ggml authors; text in
  `tools/golden/LICENSE-ggml-MIT`.
- What we use: the block layout, the table `iq3s_grid` (512 `u32`, copied as data into `crates/ml-convertant-ggml/src/iq3s_grid.rs`, a generated file that
  carries this origin in its header) and the encoder's algorithm. `iq3_s.rs` is our own implementation; no ggml source file is in the crate.
- Verification of our copy against the origin: `tools/golden/gen_iq3s_grid.py` extracts `iq3s_grid` from the pinned `ggml-common.h`, checks every entry against
  ggml's own `kgrid_512` (the table `iq3xs_init_impl` builds its encoder grid from) and writes the Rust file; CI re-runs it on the pinned checkout and diffs the result
  against the committed file. The encoder and decoder are checked byte for byte by compiling ggml's own functions from that commit (`tools/golden/iq3_s_reference.c`):
  committed vectors `crates/ml-convertant-ggml/tests/golden/iq3_s*` and the CI differential on random data. The vectors were produced with gcc 13.3
  (`-O2 -DNDEBUG -ffp-contract=off`) on Ubuntu 24.04. The one block shape where we differ from ggml on purpose is recorded in `CHANGELOG.md` and `iq3_s.rs`.

## ggml IQ3_XXS decode (MIT), `ml-convertant-ggml`

- Origin: https://github.com/ggml-org/llama.cpp, commit `9d57ce456c94d241dde672b2db9cf18879766568`
  (`ggml/src/ggml-quants.c`: `dequantize_row_iq3_xxs`; `ggml/src/ggml-common.h`: `block_iq3_xxs`, the tables `iq3xxs_grid` (256 `u32`), `ksigns_iq2xs` (128 `u8`), `kmask_iq2xs` (8 `u8`)). Licence: MIT, Copyright (c) 2023-2026 The ggml authors; text in
  `tools/golden/LICENSE-ggml-MIT`.
- What we use: the block layout, the three tables (copied as data into `crates/ml-convertant-ggml/src/iq_tables.rs`, a generated file that carries this origin in its header) and the decode arithmetic. `iq3_xxs.rs` is our own implementation; no ggml source file is in the crate. Decode only: no encoder.
- Verification of our copy against the origin: `tools/golden/gen_iq_tables.py` extracts the tables from the pinned `ggml-common.h` (length checked against the declaration) and writes the Rust file; CI re-runs it on the pinned checkout and diffs the result against the committed file. The decoder is checked bit for bit by compiling ggml's own `dequantize_row_iq3_xxs` (`tools/golden/iq_dequant_reference.c`) on 64 random blocks that use every grid point and every sign pattern: `crates/ml-convertant-ggml/tests/golden/iq3_xxs*`, reproduced by CI. Produced with gcc 13.3 (`-O2 -DNDEBUG -ffp-contract=off`) on Ubuntu 24.04.

## ggml IQ2_XXS decode (MIT), `ml-convertant-ggml`

- Origin: https://github.com/ggml-org/llama.cpp, commit `9d57ce456c94d241dde672b2db9cf18879766568`
  (`ggml/src/ggml-quants.c`: `dequantize_row_iq2_xxs`; `ggml/src/ggml-common.h`: `block_iq2_xxs`, the table `iq2xxs_grid` (256 `u64`), plus `ksigns_iq2xs` and `kmask_iq2xs` as for IQ3_XXS). Licence: MIT, Copyright (c) 2023-2026 The ggml authors; text in
  `tools/golden/LICENSE-ggml-MIT`.
- What we use: the block layout, the table (copied as data into `crates/ml-convertant-ggml/src/iq_tables.rs`, generated, carrying this origin in its header) and the decode arithmetic. `iq2_xxs.rs` is our own implementation; no ggml source file is in the crate. Decode only.
- Verification: as for IQ3_XXS above: `tools/golden/gen_iq_tables.py` is re-run by CI on the pinned checkout and diffed against the committed file; ggml's own `dequantize_row_iq2_xxs` (`tools/golden/iq_dequant_reference.c`) is compared bit for bit on 64 random blocks covering every grid point and sign pattern (`crates/ml-convertant-ggml/tests/golden/iq2_xxs*`), reproduced by CI. gcc 13.3 (`-O2 -DNDEBUG -ffp-contract=off`), Ubuntu 24.04.

## ggml IQ2_XS decode (MIT), `ml-convertant-ggml`

- Origin: https://github.com/ggml-org/llama.cpp, commit `9d57ce456c94d241dde672b2db9cf18879766568`
  (`ggml/src/ggml-quants.c`: `dequantize_row_iq2_xs`; `ggml/src/ggml-common.h`: `block_iq2_xs`, the table `iq2xs_grid` (512 `u64`), plus `ksigns_iq2xs` and `kmask_iq2xs` as for IQ3_XXS). Licence: MIT, Copyright (c) 2023-2026 The ggml authors; text in
  `tools/golden/LICENSE-ggml-MIT`.
- What we use: the block layout, the table (copied as data into `crates/ml-convertant-ggml/src/iq_tables.rs`, generated, carrying this origin in its header) and the decode arithmetic. `iq2_xs.rs` is our own implementation; no ggml source file is in the crate. Decode only.
- Verification: as for IQ3_XXS above: `tools/golden/gen_iq_tables.py` is re-run by CI on the pinned checkout and diffed against the committed file; ggml's own `dequantize_row_iq2_xs` (`tools/golden/iq_dequant_reference.c`) is compared bit for bit on 256 random blocks covering every grid point and sign pattern (`crates/ml-convertant-ggml/tests/golden/iq2_xs*`), reproduced by CI. gcc 13.3 (`-O2 -DNDEBUG -ffp-contract=off`), Ubuntu 24.04.

## ggml IQ2_S decode (MIT), `ml-convertant-ggml`

- Origin: https://github.com/ggml-org/llama.cpp, commit `9d57ce456c94d241dde672b2db9cf18879766568`
  (`ggml/src/ggml-quants.c`: `dequantize_row_iq2_s`; `ggml/src/ggml-common.h`: `block_iq2_s`, the table `iq2s_grid` (1024 `u64`), plus `kmask_iq2xs`). Licence: MIT, Copyright (c) 2023-2026 The ggml authors; text in
  `tools/golden/LICENSE-ggml-MIT`.
- What we use: the block layout, the table (copied as data into `crates/ml-convertant-ggml/src/iq_tables.rs`, generated, carrying this origin in its header) and the decode arithmetic. `iq2_s.rs` is our own implementation; no ggml source file is in the crate. Decode only.
- Verification: as for IQ3_XXS above: `tools/golden/gen_iq_tables.py` is re-run by CI on the pinned checkout and diffed against the committed file; ggml's own `dequantize_row_iq2_s` (`tools/golden/iq_dequant_reference.c`) is compared bit for bit on 512 random blocks covering every grid point (`crates/ml-convertant-ggml/tests/golden/iq2_s*`), reproduced by CI. gcc 13.3 (`-O2 -DNDEBUG -ffp-contract=off`), Ubuntu 24.04.

## ggml IQ1_S and IQ1_M decode (MIT), `ml-convertant-ggml`

- Origin: https://github.com/ggml-org/llama.cpp, commit `9d57ce456c94d241dde672b2db9cf18879766568`
  (`ggml/src/ggml-quants.c`: `dequantize_row_iq1_s`, `dequantize_row_iq1_m`; `ggml/src/ggml-common.h`: `block_iq1_s`, `block_iq1_m`, `IQ1S_DELTA`, the table `iq1s_grid` (2048 `u64`)). Licence: MIT, Copyright (c) 2023-2026 The ggml authors; text in
  `tools/golden/LICENSE-ggml-MIT`.
- What we use: the block layouts, the table (copied as data into `crates/ml-convertant-ggml/src/iq_tables.rs`, generated, carrying this origin in its header) and the decode arithmetic. `iq1_s.rs` and `iq1_m.rs` are our own implementations; no ggml source file is in the crate.
- Verification: `tools/golden/gen_iq_tables.py` is re-run by CI on the pinned checkout and diffed against the committed file; ggml's own `dequantize_row_iq1_s` / `_m` (`tools/golden/iq_dequant_reference.c`) are compared bit for bit on 768 random blocks each (`crates/ml-convertant-ggml/tests/golden/iq1_*.blocks.bin`, made by `tools/golden/gen_iq_blocks.py`), covering all 2048 grid points. No real IQ1_* file is tested.

## ggml TQ1_0, TQ2_0 and Q8_K decode (MIT), test code only

llama.cpp (ggml-org/llama.cpp `9d57ce456c94d241dde672b2db9cf18879766568`, MIT, credit to Georgi Gerganov and the ggml authors). The decoders in `crates/ml-convertant-ggml/tests/golden_ternary_q8k_decode.rs` are written from the layouts in `ggml-common.h` and the behaviour of `dequantize_row_tq1_0`, `dequantize_row_tq2_0` and `dequantize_row_q8_K`; no ggml source is copied. They are checked bit for bit against ggml's own functions (`tools/golden/iq_dequant_reference.c`, compiled against the pinned `ggml-quants.c`) on 64 random blocks each (`crates/ml-convertant-ggml/tests/golden/{tq1_0,tq2_0,q8_k}.*`, made by `tools/golden/gen_iq_blocks.py`), reproduced by CI. gcc 13.3 (`-O2 -DNDEBUG -ffp-contract=off`), Ubuntu 24.04. Q8_1 has no reference: `dequantize_row_q8_1` is commented out in that commit's `ggml-quants.h`.

## ggml K-quants (MIT), `ml-convertant-kquants`

- Origin: https://github.com/ggml-org/llama.cpp, commit `9d57ce456c94d241dde672b2db9cf18879766568`
  (`ggml/src/ggml-quants.c`, `ggml/src/ggml-common.h`). Licence: MIT, Copyright (c) 2023-2026 The ggml
  authors; text in `tools/golden/LICENSE-ggml-MIT`.
- What we derive: the Q2_K, Q3_K, Q4_K, Q5_K and Q6_K algorithms (`quantize_row_q2_K_ref`, `quantize_row_q3_K_ref`, `dequantize_row_q2_K`, `dequantize_row_q3_K`, `make_q3_quants`, `quantize_row_q4_K_ref`, `quantize_row_q5_K_ref`, `quantize_row_q6_K_ref`, `dequantize_row_q5_K`, `dequantize_row_q6_K`, `make_qx_quants`, `make_qkx2_quants`, `nearest_int`,
  `get_scale_min_k4`, `dequantize_row_q4_K`). `crates/ml-convertant-kquants/src/lib.rs` is a Rust
  translation of that published algorithm that follows the source operation for operation (the bytes must
  be identical), so it is a derivative work of the MIT-licensed source and carries that credit and licence.
- Test vectors: `crates/ml-convertant-kquants/tests/golden/q{2,3,4,5,6}_k.{in.f32,out.bin,deq.f32}`: `out.bin` and
  `deq.f32` come from ggml's functions compiled unmodified from that commit with `tools/golden/q{2,3,4,5,6}_k_reference.c`
  (our harness; built with `-DNDEBUG` as llama.cpp does); `in.f32` from `tools/golden/gen_q{2,3,4,5,6}_k_inputs.py`.
- Not copied: Fuel's `k_quants.rs` (candle-derived, see `docs/DESIGN.md` §5); we translated from ggml directly.

## half (MIT OR Apache-2.0)

Dependency of `ml-convertant-ggml` and `ml-convertant-awq` (and dev-dependency of the NF4 tests) for f16/bf16 conversion, from crates.io.

## mlmf (MIT OR Apache-2.0)

`ml-convertant-mlmf` depends on `mlmf-core`, `mlmf-ggml` and `mlmf-gguf` (tilde-pinned, crates.io) to read and write GGUF.
Dev-dependencies of `ml-convertant-nf4` tests (`mlmf-bnb`, `mlmf-core`, `mlmf-safetensors`, tilde-pinned, crates.io) to read the fixture.

## llama.cpp adapter tensor naming (MIT), `ml-convertant-names`

- Origin: https://github.com/ggml-org/llama.cpp, commit `9d57ce456c94d241dde672b2db9cf18879766568`
  (`gguf-py/gguf/tensor_mapping.py`, `convert_lora_to_gguf.py`). Licence: MIT, Copyright (c) 2023-2026 The ggml
  authors; text in `tools/golden/LICENSE-ggml-MIT`.
- What we use: the facts that a Llama-style Hugging Face module maps to a GGUF stem (`self_attn.q_proj` is `attn_q`, ... `lm_head` is
  `output`, `model.embed_tokens` is `token_embd`), that an adapter factor is named `<base>.weight.lora_a` / `.lora_b`, that
  `.base_layer.weight` is skipped, and that `token_embd`'s `lora_a` is transposed. `crates/ml-convertant-names/src/lib.rs` is our own
  table of seven module names and two globals; no llama.cpp source is copied.
- Checked against: real adapter tensor names recorded in MLMF's `lora-measurements.tsv` (a llama GGUF adapter; PEFT Llama, Gemma 2,
  Qwen-style adapters); see the crate docs for what is refused.

Each future entry must give origin (URL + commit), licence, what we copied or derived, and which
files use it. See `docs/DESIGN.md` §5.

## Real IQ3_XXS file used by `tests/real_iq_files.rs` (not vendored)

`smollm2-135m-instruct-iq3_xxs-imat.gguf` from Hugging Face `nns-hashtags/SmolLM2-135M-Instruct-IQ3_XXS-GGUF`, a quantization of `HuggingFaceTB/SmolLM2-135M-Instruct` (Apache-2.0). 86958272 bytes, sha256 `603a9e08e15295c0b1ed1501df1da261fd211b46ac0a50a9cdd029356d1c9794`. Read from the local corpus only; no weight bytes are copied into this repository, only per-tensor SHA-256 digests of ggml's decode (`tests/golden/real_iq_dequant.tsv`).

## Safetensors checkpoints used by `tests/real_checkpoints.rs` (not vendored)

Pinned by size and SHA-256 in `tests/golden/real_checkpoints.tsv`; read from the local corpus only, no weight bytes are copied into this repository. `Orion-zhen/Qwen3-0.6B-AWQ` at `9f607bee5fca19cba0bd2b383ba804c89385ea18` (GPL-3.0, quantization of `Qwen/Qwen3-0.6B`); `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0); `HuggingFaceTB/SmolLM2-360M-Instruct` (Apache-2.0; local copy has no recorded revision, so only its hash identifies it); `fbaldassarri/HuggingFaceTB_SmolLM2-360M-Instruct-auto_gptq-int4-gs64-asym` at `f3e7f293740f7b8c7b88858d4a879a90acf47b67` (Apache-2.0).

## Real IQ2_XXS file used by `tests/real_iq_files.rs` (not vendored)

`phi-3-mini-128k-instruct-iq2_xxs-imat.gguf` from Hugging Face `Ffftdtd5dtft/Phi-3-mini-128k-instruct-IQ2_XXS-GGUF` at revision `6f9062cabf5c9efcf3db5e9788bf3558c13f84a0` (https://huggingface.co/Ffftdtd5dtft/Phi-3-mini-128k-instruct-IQ2_XXS-GGUF): a GGUF-my-repo (llama.cpp) conversion of `microsoft/Phi-3-mini-128k-instruct`, uploaded by a **third party, not Microsoft**; licence MIT per its model card (Phi-3 itself is MIT). 1042936512 bytes, sha256 `40404c1b8b92c9e7430f117b78273981ca876f4134992cea433b6e4034fbd36a` (matches Hugging Face's own LFS hash). 124 IQ2_XXS, 5 Q2_K, 1 Q5_K and 67 F32 tensors. Read from the local corpus only; never committed; only per-tensor SHA-256 digests of ggml's decode are kept (`tests/golden/real_iq_dequant.tsv`).

## Real IQ1_S file used by `tests/real_iq_files.rs` (not vendored)

`tinyllama-1.1b-chat-v1.0-iq1_s-imat.gguf` from Hugging Face `Ffftdtd5dtft/TinyLlama-1.1B-Chat-v1.0-IQ1_S-GGUF` at revision `fc49f963a202539c8e256d7c395182705e47f369` (https://huggingface.co/Ffftdtd5dtft/TinyLlama-1.1B-Chat-v1.0-IQ1_S-GGUF): a GGUF-my-repo (llama.cpp) imatrix conversion of `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, uploaded by a **third party, not the TinyLlama authors**; licence Apache-2.0 per its model card (the base model is Apache-2.0). 269967072 bytes, sha256 `c138e16b03d5d8c7b2012578da3be3634b683943bd9dc3c1f539dc9530dbd7db` (pinned in `tests/golden/real_iq_dequant.tsv`). Read from the local corpus only; no weight bytes are copied into this repository.

## SmolLM2-135M-Instruct weights and bartowski imatrix (test data, not committed)

- `tests/real_iq_imatrix.rs` reads, from the local corpus, `HuggingFaceTB/SmolLM2-135M-Instruct` at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac` (`model.safetensors`, Apache-2.0 per its model card and the Hub API `license` field, read 2026-11-21) and `SmolLM2-135M-Instruct.imatrix` from `bartowski/SmolLM2-135M-Instruct-GGUF` at revision `09816acd5d99df7be770d85ea30822623dab342c` (model card `license: apache-2.0`; the file records its calibration text as `calibration_datav3.txt`, bartowski's own). Sizes and SHA-256 are pinned (`tests/golden/real_checkpoints.tsv` and the test). No weight or imatrix bytes are committed; `tests/golden/real_iq_imatrix.tsv` holds only SHA-256 digests of ggml's output.

## Real IQ2_XS shards used by `tests/real_iq2xs_fixtures.rs` (VENDORED in `tests/fixtures/iq2xs/`)

Three shards, copied byte for byte, of `Thireus/Qwen3.5-0.8B-THIREUS-IQ2_XS-SPECIAL_SPLIT` at revision `a11a0016163ccd173794a7b034dcaaf2d10ef6d1` (https://huggingface.co/Thireus/Qwen3.5-0.8B-THIREUS-IQ2_XS-SPECIAL_SPLIT): `Qwen3.5-0.8B-THIREUS-IQ2_XS-SPECIAL_TENSOR-{00009,00013,00023}-of-00321.gguf`, each one IQ2_XS tensor (`blk.0.attn_qkv.weight`, `blk.0.ffn_down.weight`, `blk.1.attn_qkv.weight`). Author and uploader: Thireus (not the Qwen team); licence MIT per the repository's model card (`license: mit`, Hub API read 2026-12-17); the quantized tensors derive from `Qwen/Qwen3.5-0.8B` (Apache-2.0 per its model card, Hub API read 2026-12-17). The MIT licence text is kept in `tests/fixtures/iq2xs/LICENSE-MIT-Thireus.txt`. Sizes 1818816, 1061056 and 1818816 bytes; SHA-256 in `tests/fixtures/iq2xs/SHA256SUMS`, each equal to the Hub's own LFS hash of the file at that revision (compared 2026-12-17). The test pins them again in `tests/golden/real_iq2xs.tsv`.

## Real IQ1_S, IQ1_M and IQ2_S shards used by `tests/real_iq_shards.rs` (VENDORED in `tests/fixtures/iqshards/`)

Six shards, copied byte for byte, shards 00009 (`blk.0.attn_qkv.weight`) and 00013 (`blk.0.ffn_down.weight`) of each of three repositories (author and uploader Thireus, not the Qwen team; each `license: mit`, ungated, Hub API read 2026-12-17; tensors derive from `Qwen/Qwen3.5-0.8B`, Apache-2.0): `Thireus/Qwen3.5-0.8B-THIREUS-IQ1_S-SPECIAL_SPLIT` at revision `3c4697634ef6e50c9202a30bcdf4ef5f00469703`, `Thireus/Qwen3.5-0.8B-THIREUS-IQ1_M-SPECIAL_SPLIT` at `06a862e16ec20db8323a562362e9785c80d4bb5a`, `Thireus/Qwen3.5-0.8B-THIREUS-IQ2_S-SPECIAL_SPLIT` at `4fd444f4db287faf994773334f73027e8fc39a45` (https://huggingface.co/Thireus/<repository>). Sizes 1228992 and 716992 (IQ1_S), 1376448 and 803008 (IQ1_M), 2015424 and 1175744 (IQ2_S) bytes; SHA-256 in `tests/fixtures/iqshards/SHA256SUMS`, each equal to the Hub's own LFS hash at that revision (compared 2026-12-17). Licence note: `tests/fixtures/iqshards/LICENSE-MIT-Thireus.txt`. Pinned again in `tests/golden/real_iqshards.tsv`.

## AutoAWQ and AutoGPTQ dequantization goldens (numbers only, no source copied)

`crates/ml-convertant-awq/tests/golden/autoawq_*.bin` and `crates/ml-convertant-gptq/tests/golden/autogptq_*.bin` hold random packed layers generated by `tools/golden/gen_autoawq_gptq_dequant.py` and the f16 weights that the reference code produced for them. AutoAWQ 0.2.9 (MIT, https://github.com/casper-hansen/AutoAWQ, archived; sdist from PyPI, sha256 `f3397687118c7d23c769de0de05ff1dca8950a2644acbe1b6eb1399c691fe7ee`): `awq/utils/packing_utils.py` (sha256 `65eab3eabe3f55e300ffbab5feac59c49322d985f42dcda4e2288859fb9a4abe`) imported and `dequantize_gemm` run as is. AutoGPTQ 0.7.1 (MIT, https://github.com/AutoGPTQ/AutoGPTQ, archived; sdist from PyPI, sha256 `5c61ad380e9b4c603757c254765e9083a90a820cd0aff1b5d2c6f7fd96c85e80`): the 4-bit pure-torch branch of `auto_gptq/nn_modules/qlinear/qlinear_cuda_old.py` (file sha256 `c2fe306955c023e6d4bc6f290b27785a6922e687b4bb87d67b16e611018ae0d9`, lines 292-349) transcribed into the generator, same torch calls in the same order, credit to the AutoGPTQ authors. Neither file is copied into this repository as a source file.

Activation order: `crates/ml-convertant-gptq/tests/golden/autogptq_gidx_*.bin` come from `tools/golden/gen_autogptq_gidx_dequant.py`, which transcribes the 4-bit pure-torch branch of AutoGPTQ 0.7.1 `auto_gptq/nn_modules/qlinear/qlinear_cuda.py` (file sha256 `5a6a483784adc7d9ee55e62f6dc4fdaf3a642f56796d2a6b8afea0b2364d751d`; same sdist as above), the file that reads `g_idx` (`qlinear_cuda_old.py` does not). Credit to the AutoGPTQ authors; no source file is copied into this repository.

Other bit widths: `crates/ml-convertant-gptq/tests/golden/autogptq_b{2,3,8}_*.bin` come from `tools/golden/gen_autogptq_bits_dequant.py`, which transcribes the 2-, 3- and 8-bit pure-torch branches (including the 3-bit `wf` table) of the same `qlinear_cuda.py` (file sha256 `5a6a483784adc7d9ee55e62f6dc4fdaf3a642f56796d2a6b8afea0b2364d751d`). Credit to the AutoGPTQ authors; no source file is copied into this repository.
