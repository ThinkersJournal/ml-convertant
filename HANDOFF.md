# HANDOFF (lane ml-convertant)

State 2026-12-17 (main 0.1.50 after #52). FULL SPEED (THROTTLE.md). Timers die at restart: re-arm every WAIT with CronCreate on start (local tz UTC-7). Box-memory rule: CARGO_BUILD_JOBS=2, one cargo build at a time.

**On main (0.1.50; 0.1.31 is the latest published and tagged, read crates.io 2026-11-19):** core, ggml (Q8_0, Q4_0, IQ4_NL, IQ4_XS, IQ3_S encode/decode; IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M DECODE only), kquants (Q2_K..Q6_K), nf4, awq, gptq, calibrate, lora, mlmf glue, names; CI differential vs llama.cpp. Rows 1 to 18 done. IQ3_S: ggml mis-places blocks with an exactly-zero sub-block, we keep our correct placement; upstream llama.cpp#32401 open, 0 comments 2026-12-17. One PR per project per day (CLAUDE.md s9); pm-assist allocates the version.

**In flight (pm-kernels TASK 2026-12-17):** (1) weekly patent re-sweep DONE 2026-12-17 (thin: four web queries, no database; recorded privately); (2) board 635/639 hygiene: branch `hygiene-1217` (worktree `ml-convertant-wt-hygiene`) removes the patent records and identifiers from the public tree; private copies and the standing conditions are in `C:/Projects/patent-records/ml-convertant/` (CONDITIONS.md, docs/). Open the PR when the UTC day allows, then [READY] to pm-assist cc pm-kernels.

**RELEASE GATE and standing conditions:** see the private CONDITIONS.md. Blocker for the CPC/assignee database search: no permitted route (reported to pm-kernels 2026-12-17).

**Real IQ2_* coverage:** only IQ2_XXS (a Phi-3 file). No real IQ2_XS / IQ2_S file tested; smallest public ones are 8B+. Say "random-block bit-identity to ggml 9d57ce456c only; no real IQ2_XS / IQ2_S file tested" in every PR until one is found.

WAIT: database search (needs a browser session) | owner: pm, asked 2026-12-17T13:00Z via pm-kernels | check: pm-kernels message | daily
WAIT: PM message "corpus runner online" | check: gh api repos/ThinkersJournal/ml-convertant/actions/runners --jq ".total_count" (0 on 2026-12-17; CireSnave 2026-11-21: wait for AntSpawn automation, never register one myself, never write C:/Models) | daily
WAIT: maintainer reply on llama.cpp#32401 | check: gh issue view 32401 --repo ggml-org/llama.cpp --json comments --jq '.comments|length' | daily
WAIT: weekly check for a small public IQ2_XXS/IQ2_XS/IQ2_S GGUF, then extend tests/real_iq_files.rs; weekly patent re-sweep (record privately) | Mondays

**Facts worth keeping:** Q8_0..Q6_K, IQ4_NL, IQ4_XS, IQ3_S byte-identical to ggml's own code (llama.cpp `9d57ce456c`); IQ3_XXS/IQ2_*/IQ1_* decode bit-identical on random blocks. NF4 reproduces a real bitsandbytes checkpoint. AWQ pack order checked against dense Qwen3-0.6B (not AutoAWQ code); GPTQ against one AutoRound-exported and one AutoGPTQ act-order checkpoint; LoRA merge vs PEFT 0.22.0 (synthetic adapter). IQ4_NL, IQ4_XS, IQ3_S decode checked on 420 real SmolLM2-135M tensors; encode byte-identical to ggml on real Qwen3-0.6B tensors and, with imatrix, on SmolLM2-135M row groups (tests/real_iq_imatrix.rs). Corpus-job tests (peft_merge, real_iq_imatrix) UNVERIFIED by CI until a runner exists.

**Reference harness (WSL):** build `tools/golden/<fmt>_reference.c` with `wsl.exe -d Ubuntu-24.04` gcc against llama.cpp at the pinned commit (`-O2 -DNDEBUG -ffp-contract=off`; checkout `/root/llama.cpp`); put commands in a script file, run with `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/...`. Harnesses writing binaries need O_BINARY on Windows. `iq_tables.rs` carries `#[rustfmt::skip]`. MSVC vcvars hangs.

**Shell traps:** write files with Write, run Python from a file in the scratchpad; worktree files are CRLF (edit in Python with newline=''); `git grep '<<<<<<<'` before pushing; `gh pr create` can 504 (re-check `gh pr list --head`); never grep across `C:\Projects`; worktrees `ml-convertant-wt-*` beside the primary, which stays on `main`; repo is ThinkersJournal/ml-convertant.
