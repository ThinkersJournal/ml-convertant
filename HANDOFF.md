# HANDOFF (lane ml-convertant)

State 2026-12-20 (main 0.2.0 after #58). FULL SPEED (THROTTLE.md). Timers die at restart: re-arm every WAIT with CronCreate on start (local tz UTC-7). Box-memory rule: CARGO_BUILD_JOBS=2; run cargo through build-slot.py (it queued me up to ~110 min on 2026-12-19; run long cargo in the background).

**On main (0.1.50; 0.1.31 is the latest published and tagged, read crates.io 2026-11-19):** core, ggml (Q8_0, Q4_0, IQ4_NL, IQ4_XS, IQ3_S encode/decode; IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M DECODE only), kquants (Q2_K..Q6_K), nf4, awq, gptq, calibrate, lora, mlmf glue, names; CI differential vs llama.cpp. Rows 1 to 18 done. IQ3_S: ggml mis-places blocks with an exactly-zero sub-block, we keep our correct placement; upstream llama.cpp#32401 open, 0 comments 2026-12-17. One PR per project per day (CLAUDE.md s9); pm-assist allocates the version.

**In flight / next:** row 19 DONE (main 0.2.0 after #58: g_idx and 2/3/4/8-bit GPTQ vs AutoGPTQ 0.7.1; zero-point reading documented). Branch `docs-row19-1220` (worktree `ml-convertant-wt-docs`) is this docs-only update. Row 20 DONE (#60, main 0.2.1: TQ1_0/TQ2_0/Q8_K decode differentials; fuel-quantized ~0.101.1, mlmf-* ~0.13.1; Q8_1 declined, no ggml reference). This PR (#59) is held by pm-assist to the next UTC day (one PR per day): when it merges remove the worktree and branch. Open: weekly real-IQ-file check (WAIT), weekly private re-sweep due on or after 2026-12-24 (private notes only), pm-routed database search (private notes). MXFP4 held; AWQ-side widths not planned. Run clippy on new test files before READY; build-slot waits reached 55 min, run cargo in the background.

**Standing conditions and open waits for this lane live in the private notes beside the other project records: `C:/Projects/*-records/ml-convertant/CONDITIONS.md` (read it on start).**

**OCP MX spec (pm-kernels 2026-12-17):** a subagent fetched the PDF by mistake; I deleted both copies unopened (identical hashes, tool-results dir read back empty). No lane reads the MX spec until CireSnave answers; MXFP4 continues only from MIT sources (llama.cpp, bitsandbytes). Subagent briefs: "fetch only the exact URLs I name, none other".

**Real IQ coverage:** every IQ type we decode has a real tensor now: IQ2_XXS and IQ1_S (corpus files), IQ2_XS, IQ2_S, IQ1_M (vendored Thireus shards, MIT). Remaining honest limit: small samples (two or three tensors per type) for the vendored ones.

WAIT: named wait on pm (see the private notes) | check: read the private notes | wake: 2026-12-20T16:00:00Z
WAIT: PM message "corpus runner online" | check: gh api repos/ThinkersJournal/ml-convertant/actions/runners --jq .total_count | wake: 2026-12-20T16:00:00Z
WAIT: maintainer reply on llama.cpp#32401 (baseline: 1 comment, pm disclosure by ciresnave-bot; act on any other author) | check: gh issue view 32401 --repo ggml-org/llama.cpp --json comments --jq '.comments|length' | wake: 2026-12-20T16:00:00Z
WAIT: weekly check for more real IQ files and the weekly private-notes duties | check: gh api -X GET search/repositories -f q=IQ2_S+gguf --jq .total_count (plain -f makes it a POST and 404s); last run 2026-12-20, nothing to add: every decoded IQ type already has a real tensor in tests | wake: 2026-12-21T16:41:00Z

**Facts worth keeping:** Q8_0..Q6_K, IQ4_NL, IQ4_XS, IQ3_S byte-identical to ggml's own code (llama.cpp `9d57ce456c`); IQ3_XXS/IQ2_*/IQ1_* decode bit-identical on random blocks. NF4 reproduces a real bitsandbytes checkpoint. AWQ pack order checked against dense Qwen3-0.6B (not AutoAWQ code); GPTQ against one AutoRound-exported and one AutoGPTQ act-order checkpoint; LoRA merge vs PEFT 0.22.0 (synthetic adapter). IQ4_NL, IQ4_XS, IQ3_S decode checked on 420 real SmolLM2-135M tensors; encode byte-identical to ggml on real Qwen3-0.6B tensors and, with imatrix, on SmolLM2-135M row groups (tests/real_iq_imatrix.rs). Corpus-job tests (peft_merge, real_iq_imatrix) UNVERIFIED by CI until a runner exists.

**Reference harness (WSL):** build `tools/golden/<fmt>_reference.c` with `wsl.exe -d Ubuntu-24.04` gcc against llama.cpp at the pinned commit (`-O2 -DNDEBUG -ffp-contract=off`; checkout `/root/llama.cpp`); put commands in a script file, run with `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/...`. Harnesses writing binaries need O_BINARY on Windows. `iq_tables.rs` carries `#[rustfmt::skip]`. MSVC vcvars hangs.

**Shell traps:** write files with Write, run Python from a file in the scratchpad; worktree files are CRLF (edit in Python with newline=''); `git grep '<<<<<<<'` before pushing; `gh pr create` can 504 (re-check `gh pr list --head`); never grep across `C:\Projects`; worktrees `ml-convertant-wt-*` beside the primary, which stays on `main`; repo is ThinkersJournal/ml-convertant.
