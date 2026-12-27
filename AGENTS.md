# Working on abliter8-ai/basalt

Read [the README](./README.md), [the measured project record](./docs/abliter8/repo.json) and [CONTRIBUTING.md](./CONTRIBUTING.md) before changing code or benchmarking.

Basalt is a local inference engine built for NVIDIA Blackwell (`sm_120` on desktop x64 and `sm_121` on integrated Arm64 DGX / RTX Spark) on Linux and Windows. A model runs on one Blackwell GPU, optionally with peer GPUs and system RAM for mixture-of-experts spill. The C++/CUDA engine lives in `src/` and `include/`, each model's code under `src/models/<model>`, and the OpenAI/Anthropic Python server in `serve/`.

## What this fork adds over upstream `jesdga95/basalt`

1. **Mistral 5 Nano EXL3 v8** (`src/models/mistral5/`): mixed-width EXL3 routed experts (type IDs `162..176`), native EXL3 dense projections, 5-draft `s125` MTP (`--spec 6`) and unpacked BF16 Pixtral vision (`--vision dynamic`).
2. **Native FITQ 2.0 execution** (type IDs `224..239`): portable SWAR/AVX2/scalar CPU kernels (`include/basalt/kernels/cpu/fitq2_*.{h,hpp,cuh}`) and CUDA `M=16` single-read IMMA + coalesced prefill kernels (`src/kernels/cuda/fitq2_dense.cu`, `src/models/mistral5/fitq2_dispatch.cu`, `src/models/inkling2/fitq2_experts.cu`, `src/models/gemma4/`, `src/models/museglimmer/`, `src/dense/`).
3. **Per-request runtime abliteration** (`src/models/mistral5/ablate.{hpp,cpp}`, `src/models/mistral5/kernels/ablate.cu`): `--ablate` and `--ablate-mode request|all` operating on the post-`o_proj` residual stream with KV-cache isolation across aligned and `-ablit` requests.
4. **Opt-in kittyCart v2.3 integration** (`serve/`): split-turn prefix caching and overlays (`--kittycart-*`, inactive unless configured).
5. **Prebuilt fork releases** (`.github/workflows/release.yml`, `tools/package_release.py`, `tools/release_manifest.py`): builds `linux-x64`, `linux-arm64`, `windows-x64` and `windows-arm64` archives with `release.json` and `SHA256SUMS` for `v<major>.<minor>.<patch>-abliter8.<n>` tags.

## Repository rules (preserved from upstream)

[CONTRIBUTING.md](CONTRIBUTING.md) applies in full: scope, platform and model layering, one fast path, benchmark hygiene, commits and docs.

- **Design the end state first.** Read similar code before writing new code. Reuse shared kernel/layout logic across models.
- **Flag odd numbers.** Sanity-check every benchmark against weight size, bandwidth, run-to-run spread and prior revisions; report anomalies with suspected cause.
- **Read before answering.** Verify flags in `data/flags.toml` and pack formats in `src/models/<model>/pack.cpp` before making claims.
- **Preserve cross-platform builds.** Every prebuilt release compiles on Linux x64/Arm64 (`GCC 13+`, `CUDA 13.0`) and Windows x64/Arm64 (`MSVC`, `CUDA 13.0 / 13.5`). Guard AVX2/NEON/CUDA-only code cleanly and keep `tools/flags/gen.py --check` passing.
- **No amends, no force-pushes.** Always make new commits.
- **Do not push or publish** to GitHub or Hugging Face without explicit user approval.
- **Do not write tools nobody asked for.**

## Model and runtime work

A successful load is the baseline. Match the exact device, workload, required features, input length, reply reserve and concurrency to the engine and weight format. Count shared memory once. Check revisions, hashes, tokenizer, draft heads and licence terms before downloading.

- Reproduce benchmark controls for comparisons. For normal use, verify the release card’s sampling, stopping rules, chat template and actual server behaviour. Keep supported tools, reasoning, audio and vision available. Test each through the intended interface.
- Evaluate credible hardware-specific engines alongside general runtimes. Separate engine gains from changes in quantisation. If a kernel is missing, identify the operation, shape, type, dispatch and build target. Check flags, drivers and upstream patches. When in scope, build or tune it, verify dispatch and compare correctness and speed to a reference.
- Inspect cache and recurrent state layout. Reserve working buffers, other requests and headroom. Test Q8 or FP8 cache against a reference where viable. Separate allocated capacity, actual input and tested recall. A short launch test sets no context ceiling.
- For mixtures of experts, measure routing during prompt processing and generation before fixing placement. Check how many fit, transfers, hit rates, stalls and contention. Consider CPU, GPU and NPU splits including their transfer costs.
- Compare plain decoding with supported multi-token prediction (MTP) and compatible draft heads such as DFlash or DSpark. Inspect the checkpoint, conversion and tokenizer first. Record acceptance, output agreement, memory and end-to-end speed.
- Repeat close results. Retest the best combination with required features together. Report time to first token, prompt and generation rates separately, peak memory, useful context and quality. For concurrent users, include queueing and latency per user alongside aggregate throughput.

## Hand off

**What useful capability or performance did we leave on the table, and what evidence justifies that choice?**

Give the user measured alternatives for speed, concurrency, capability and efficiency. Explain quality or feature costs (for example, RAM-spill latency at high concurrency, upstream `v0.10.0` base drift, or abliteration's effect on unanswerable questions) and let them decide before accepting a trade-off. Report exact commands, verified revisions, failed checks and remaining hardware uncertainty (such as CI-built Windows archives not yet benchmarked locally).
