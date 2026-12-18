# HANDOFF (lane ml-convertant)

State 2026-12-17 (main 0.1.51 after #53). FULL SPEED (THROTTLE.md). Timers die at restart: re-arm every WAIT with CronCreate on start (local tz UTC-7). Box-memory rule: CARGO_BUILD_JOBS=2, one cargo build at a time; run cargo through build-slot.py (it can queue for an hour).

**On main (0.1.50; 0.1.31 is the latest published and tagged, read crates.io 2026-11-19):** core, ggml (Q8_0, Q4_0, IQ4_NL, IQ4_XS, IQ3_S encode/decode; IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M DECODE only), kquants (Q2_K..Q6_K), nf4, awq, gptq, calibrate, lora, mlmf glue, names; CI differential vs llama.cpp. Rows 1 to 18 done. IQ3_S: ggml mis-places blocks with an exactly-zero sub-block, we keep our correct placement; upstream llama.cpp#32401 open, 0 comments 2026-12-17. One PR per project per day (CLAUDE.md s9); pm-assist allocates the version.

**In flight:** #53 and #54 merged (0.1.52). Branch `iq-shards-1218` (worktree `ml-convertant-wt-shards`, rebased on origin/main, NOT yet a PR): real IQ1_S/IQ1_M/IQ2_S shards + AutoAWQ/AutoGPTQ differentials, CHANGELOG under Unreleased. Full workspace test was running in background; re-run `cargo test --locked --workspace --tests` if unsure. Then `git push --force-with-lease -u origin iq-shards-1218` and OPEN its PR on 2026-12-18 (not 11:00-12:30Z), READY to pm-assist cc pm-kernels. NEXT row 19: decode-only Q4_1/Q5_0/Q5_1 vs llama.cpp 9d57ce456c, bnb FP4/int8; MXFP4 held.

**Standing conditions and open waits for this lane live in the private notes beside the other project records: `C:/Projects/*-records/ml-convertant/CONDITIONS.md` (read it on start).**

**OCP MX spec (pm-kernels 2026-12-17):** a subagent fetched the PDF by mistake; I deleted both copies unopened (identical hashes, tool-results dir read back empty). No lane reads the MX spec until CireSnave answers; MXFP4 continues only from MIT sources (llama.cpp, bitsandbytes). Subagent briefs: "fetch only the exact URLs I name, none other".

**Real IQ coverage:** every IQ type we decode has a real tensor now: IQ2_XXS and IQ1_S (corpus files), IQ2_XS, IQ2_S, IQ1_M (vendored Thireus shards, MIT). Remaining honest limit: small samples (two or three tensors per type) for the vendored ones.

WAIT: named wait on pm (see the private notes) | daily
WAIT: PM message "corpus runner online" | check: gh api repos/ThinkersJournal/ml-convertant/actions/runners --jq ".total_count" (0 on 2026-12-17; CireSnave 2026-11-21: wait for AntSpawn automation, never register one myself, never write C:/Models) | daily
WAIT: maintainer reply on llama.cpp#32401 | check: gh issue view 32401 --repo ggml-org/llama.cpp --json comments --jq '.comments|length' | daily
WAIT: weekly check for more real IQ files (a whole small IQ2_S / IQ1_M GGUF would let the corpus job cover them), weekly private-notes duties | Mondays

**Facts worth keeping:** Q8_0..Q6_K, IQ4_NL, IQ4_XS, IQ3_S byte-identical to ggml's own code (llama.cpp `9d57ce456c`); IQ3_XXS/IQ2_*/IQ1_* decode bit-identical on random blocks. NF4 reproduces a real bitsandbytes checkpoint. AWQ pack order checked against dense Qwen3-0.6B (not AutoAWQ code); GPTQ against one AutoRound-exported and one AutoGPTQ act-order checkpoint; LoRA merge vs PEFT 0.22.0 (synthetic adapter). IQ4_NL, IQ4_XS, IQ3_S decode checked on 420 real SmolLM2-135M tensors; encode byte-identical to ggml on real Qwen3-0.6B tensors and, with imatrix, on SmolLM2-135M row groups (tests/real_iq_imatrix.rs). Corpus-job tests (peft_merge, real_iq_imatrix) UNVERIFIED by CI until a runner exists.

**Reference harness (WSL):** build `tools/golden/<fmt>_reference.c` with `wsl.exe -d Ubuntu-24.04` gcc against llama.cpp at the pinned commit (`-O2 -DNDEBUG -ffp-contract=off`; checkout `/root/llama.cpp`); put commands in a script file, run with `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/...`. Harnesses writing binaries need O_BINARY on Windows. `iq_tables.rs` carries `#[rustfmt::skip]`. MSVC vcvars hangs.

**Shell traps:** write files with Write, run Python from a file in the scratchpad; worktree files are CRLF (edit in Python with newline=''); `git grep '<<<<<<<'` before pushing; `gh pr create` can 504 (re-check `gh pr list --head`); never grep across `C:\Projects`; worktrees `ml-convertant-wt-*` beside the primary, which stays on `main`; repo is ThinkersJournal/ml-convertant.
