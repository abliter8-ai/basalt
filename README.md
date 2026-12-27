**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![abliter8-ai/basalt: NVIDIA Blackwell inference engine fork with native EXL3 v8, FITQ 2.0, Pixtral vision and per-request runtime abliteration.](./docs/abliter8/hero.png)

# Basalt (abliter8 fork)

Run compressed EXL3 v8 and native FITQ 2.0 models on NVIDIA Blackwell hardware (RTX 50-series, RTX PRO Blackwell, DGX Spark and RTX Spark) from one prebuilt binary, with optional per-request runtime abliteration and zero weight duplication.

Requires an NVIDIA Blackwell primary GPU (compute capability 12.0 or 12.1) and an R580+ driver with CUDA 13 cuBLAS; Ampere and Ada cards are not supported as the primary GPU. Linux archives require glibc 2.38 or newer, Windows archives require the CUDA 13 cuBLAS DLLs and Visual C++ v14 Redistributable, and this fork tracks upstream Basalt v0.10.0 rather than later upstream-only releases.

This repository is the **abliter8.ai** fork of [jesdga95/basalt](https://github.com/jesdga95/basalt). Every prebuilt release archive ships **both native EXL3 v8 and native FITQ 2.0 kernels together with per-request runtime abliteration (`--ablate`)**, alongside all standard upstream Basalt formats (MXFP4, NVFP4, GGUF and STQ).

## Why this fork is needed

If you try to load an `abliter8-ai` **EXL3** or **FITQ 2.0** `.basalt` pack — or pass `--ablate` for Mistral 5 Nano — with upstream `jesdga95/basalt`, loading fails immediately:

```text
error: Mistral-5-Nano did not load: mistral5: experts.layout: bad line '0 168 168 0 3165184 168'
```

In that message, `168` is Basalt type ID `EXL3_4` (4-bit EXL3 routed experts). Upstream `jesdga95/basalt` restricts Mistral 5 Nano routed experts strictly to `MXFP4` in `src/models/mistral5/pack.cpp` and does not include native FITQ 2.0 kernels or Mistral 5 `--ablate` runtime steering.

| Capability | Upstream `jesdga95/basalt` | This fork (`abliter8-ai/basalt`) |
| --- | --- | --- |
| **Mistral 5 Nano EXL3 v8 packs** (`2.18` / `3.02` / `3.16 bpw`) | Rejected (`MXFP4` experts only) | Native EXL3 dense + SMEM-`u4` MoE kernels, 5-draft `s125` MTP (`--spec 6`) and unpacked BF16 Pixtral vision (`--vision dynamic`) |
| **Native FITQ 2.0 packs** (type IDs `224..239`) | Not supported | Native CUDA single-read `M=16` IMMA + coalesced prefill and AVX2/scalar CPU offload across Mistral 5 Nano, Qwen3.8-27B, Gemma 4 (12B and 31B), Inkling 2 Mini (`Q8_0` trunk) and Muse Glimmer 1.5 30B |
| **Per-request abliteration (`--ablate`)** | Not present for Mistral 5 Nano | Loads a 1.01 MiB rank-3 residual-stream sidecar (`abliteration_edit.safetensors`) with zero weight duplication and isolated KV caches across aligned and `-ablit` requests |
| **kittyCart v2.3 context engine** | Not present | Opt-in split-turn prefix caching and overlays (`--kittycart-*`; off unless enabled) |
| **Upstream MXFP4 / NVFP4 / GGUF / STQ packs** | Latest upstream `main` | Supported (forked from upstream `v0.10.0`) |

**When to use upstream instead:** If you only run upstream `jesdga/*` MXFP4, NVFP4, GGUF or STQ packs and do not need EXL3 Mistral 5, FITQ 2.0 or `--ablate`, use [upstream `jesdga95/basalt`](https://github.com/jesdga95/basalt) to get newer upstream-only changes.

## Install from a prebuilt release (no compiler needed)

Prebuilt archives are published under [GitHub Releases](https://github.com/abliter8-ai/basalt/releases) for four targets:

| Platform | Target hardware | Archive |
| --- | --- | --- |
| **Linux x64** (`glibc 2.38+`, Ubuntu 24.04+) | RTX 5060 Ti / 5070 Ti / 5080 / 5090 / RTX PRO Blackwell (`sm_120`) | `basalt-<tag>-linux-x64.tar.gz` |
| **Linux Arm64** (`glibc 2.38+`) | NVIDIA DGX Spark / GB10 (`sm_121`) | `basalt-<tag>-linux-arm64.tar.gz` |
| **Windows x64** (Windows 10 1903+ / 11) | RTX 50-series / RTX PRO Blackwell (`sm_120`) | `basalt-<tag>-windows-x64.zip` |
| **Windows Arm64** | RTX Spark laptop / N1X (`sm_121`, CUDA 13.4+) | `basalt-<tag>-windows-arm64.zip` |

Each release includes `SHA256SUMS` and `release.json` so you can verify downloads before unpacking.

### Prerequisites before first launch

- **NVIDIA driver:** R580 branch or newer on all platforms.
- **CUDA 13 cuBLAS:** Basalt loads cuBLAS at run time.
  - **Linux:** Install the CUDA 13 toolkit or `libcublas-13-0`.
  - **Windows:** Either install the CUDA 13 toolkit, or download NVIDIA's CUDA 13 `libcublas` redistributable zip (`windows-x86_64/` or `windows-arm64/`) and place `cublas64_13.dll` and `cublasLt64_13.dll` beside `bin\basalt.exe`. Also install the matching [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) (x64 or Arm64) if `basalt.exe doctor` exits silently.
- **Python environment manager:** [uv](https://docs.astral.sh/uv/getting-started/installation/) (`uv sync` creates `.venv` with the exact server dependencies pinned in `uv.lock`).

### Check your machine first

Unpack the matching prebuilt archive from [Releases](https://github.com/abliter8-ai/basalt/releases) (or build from source), install [uv](https://docs.astral.sh/uv/getting-started/installation/), and run inside the unpacked folder containing `pyproject.toml` and `uv.lock`.

```sh
uv sync
./bin/basalt doctor
```

Reports your NVIDIA driver, Blackwell GPU (`sm_120` or `sm_121`), CUDA 13 cuBLAS library and Python environment with zero errors before downloading model weights. On Windows PowerShell, run `.\bin\basalt.exe doctor`. [Check the source](https://github.com/abliter8-ai/basalt/blob/7096f58500d13490493fe8cd40d04f87bbdd0dbd/docs/install.md)

Want automated hardware detection, weight downloads and launcher generation across engines? Use [abliter8-ai/euroKitty](https://github.com/abliter8-ai/euroKitty).

## Run EXL3 v8 and per-request abliteration

All three NemoChonk Nano 95B packs in [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt) (`2.18 bpw` 30.36 GiB, `3.02 bpw` 40.04 GiB, `3.16 bpw` 41.30 GiB) ship **stock (aligned)** weights with the 3.11 GiB BF16 Pixtral vision encoder and 5-draft `s125` MTP head bundled inside one `.basalt` file.

### 1. Download one pack (not all three)

```sh
uv tool run --from huggingface-hub hf download \
  abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt \
  nemochonk-nano-gsq-rco-exl3-2.18bpw.basalt SHA256SUMS \
  --local-dir models
```

### 2. Serve stock (aligned, vision + 5-draft MTP)

```sh
./bin/basalt serve models/nemochonk-nano-gsq-rco-exl3-2.18bpw.basalt \
  --vision dynamic \
  --kv fp8 \
  --spec 6 \
  --max-context 131072 \
  --host 127.0.0.1 \
  --port 8080
```

On Windows PowerShell, replace `./bin/basalt` with `.\bin\basalt.exe` and use backtick line continuations (`` ` ``). Drop `--vision dynamic` if you want text-only residency (saves ~3.11 GiB).

### 3. Add live per-request abliteration (`--ablate`)

The `.basalt` weights are **not** pre-abliterated. To enable abliterated output without a second 30–41 GiB checkpoint, download the 1.01 MiB `abliteration_edit.safetensors` sidecar from [abliter8-ai/nemochonk-abliteration-sidecar](https://github.com/abliter8-ai/nemochonk-abliteration-sidecar) (sourced from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`) and pass it to `serve`:

```sh
./bin/basalt serve models/nemochonk-nano-gsq-rco-exl3-2.18bpw.basalt \
  --vision dynamic \
  --ablate models/abliteration_edit.safetensors \
  --ablate-mode request \
  --kv fp8 \
  --spec 6 \
  --max-context 131072 \
  --host 127.0.0.1 \
  --port 8080
```

- `--ablate-mode request` (default under `serve`) exposes both the aligned base model ID and the `-ablit` / `-abliterated` aliases on `/v1/models` against one resident set of weights, with separate KV-cache isolation so aligned and abliterated conversations cannot contaminate one another.
- `--ablate-mode all` applies the edit unconditionally to every request.
- Because `--ablate` acts on Mistral 5 Nano's post-`o_proj` residual stream, the same 1.01 MiB sidecar works identically on **EXL3**, **FITQ 2.0** and **MXFP4** Mistral 5 Nano packs.
- **Measured trade-off:** Abliteration removes refusal behaviour, and upstream OpenUncensored testing reported higher willingness to answer unanswerable questions (42 vs 36 out of 100 on the earlier weight-merged edit).

Verify the server is live and inspect the advertised model IDs:

```sh
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/v1/models
```

Recommended Mistral 5 Nano sampling: `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, with per-request `reasoning_effort` (`low`, `high` or `max`).

## Run native FITQ 2.0 packs

This fork executes FITQ 2.0 packs directly from their compressed trellis layout (no FP8 or NVFP4 re-expansion) using specialised CUDA `M=16` IMMA / coalesced prefill kernels and AVX2 / scalar CPU expert offload.

| Model | Format | File size | Fits on | Hugging Face repository |
| --- | --- | ---: | --- | --- |
| **NemoChonk Nano 95B** | EXL3 v8 (`2.18` / `3.02` / `3.16 bpw`) | `30.4`–`41.3 GiB` | 16 GB Blackwell + RAM, or DGX Spark | [`NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt) |
| **NemoChonk Nano 95B** | FITQ 2.0 (`1.9` / `3.15 bpw`) | `27`–`41 GB` | 16 GB Blackwell + RAM, or DGX Spark | [`FITQ2-1.9bpw-BASALT`](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-BASALT) · [`FITQ2-3.15bpw-BASALT`](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-BASALT) |
| **Gemma 4 31B Heretic** | FITQ 2.0 (`3.0 bpw` + assistant) | `15.41 GB` | Single 16 GB RTX 5070 Ti (`14.1 GiB` VRAM) or DGX Spark | [`Gemma-4-31B-it-Heretic-FITQ2-3.0bpw-BASALT`](https://huggingface.co/abliter8-ai/Gemma-4-31B-it-Heretic-FITQ2-3.0bpw-BASALT) |
| **Gemma 4 12B** | FITQ 2.0 (`2.5` / `3.5 bpw` + assistant) | `6.67` / `8.03 GB` | Any 12–16 GB Blackwell card or DGX Spark | [`FITQ2-2.5bpw-BASALT`](https://huggingface.co/abliter8-ai/Gemma-4-12B-it-FITQ2-2.5bpw-BASALT) · [`FITQ2-3.5bpw-BASALT`](https://huggingface.co/abliter8-ai/Gemma-4-12B-it-FITQ2-3.5bpw-BASALT) |
| **Qwen3.8-27B Heretic** | FITQ 2.0 (`2.5` / `3.5 bpw` + DFlash 2) | `14.81` / `17.87 GB` | Single 16 GB card (`2.5 bpw`), dual 16 GB or DGX Spark (`3.5 bpw`) | [`FITQ2-2.5bpw-BASALT`](https://huggingface.co/abliter8-ai/Qwen3.8-27B-Heretic-FITQ2-2.5bpw-BASALT) · [`FITQ2-3.5bpw-BASALT`](https://huggingface.co/abliter8-ai/Qwen3.8-27B-Heretic-FITQ2-3.5bpw-BASALT) |
| **Inkling 2 Mini** | FITQ 2.0 (`3.5 bpw` + `Q8_0` trunk + DFlash 2) | `13.64 GB` | Single 16 GB Blackwell card or DGX Spark | [`Inkling-2-Mini-abliterated-FITQ2-3.5bpw-BASALT`](https://huggingface.co/abliter8-ai/Inkling-2-Mini-abliterated-FITQ2-3.5bpw-BASALT) |

Example — run **Gemma 4 31B Heretic** (`3.0 bpw` FITQ 2.0 + 4-layer assistant drafter) on a single 16 GB RTX 5070 Ti:

```sh
./bin/basalt serve models/Gemma-4-31B-it-Heretic-FITQ2-3.0bpw-BASALT.basalt \
  --kv fp8 \
  --vram-reserve-mib 128 \
  --spec 8 \
  --max-context 8192 \
  --host 127.0.0.1 \
  --port 8080
```

## Measured performance

### EXL3 v8 on a 16 GB RTX 5070 Ti under load

Measured on one 16 GB RTX 5070 Ti (14.3 GiB VRAM used at 131K context, remaining experts in DDR4 host RAM) with llama-benchy, 128-token replies, verify-window 4 and --ablate-mode request. The 1-request point used 512-token prompts; 2, 4 and 8 concurrent requests used 2,048-token prompts. Values are total tokens/s from the first token of the first request to the last token of the last request, which includes prompt reading for concurrent requests.

![On a 16 GB RTX 5070 Ti with RAM offload, the 2.18 bpw EXL3 pack held 89.4 to 92.2 tokens/s total from 1 to 4 concurrent requests and 80.4 at 8. The 3.16 bpw pack ranged from 80.9 at 1 request down to 58.6 at 8.](./docs/abliter8/exl3_scaling.png)

| Concurrent requests | 2.18 bpw (30.4 GiB) total (tokens/s) | 3.16 bpw (41.3 GiB) total (tokens/s) |
| --- | --- | --- |
| 1 | 89.4 | 80.9 |
| 2 | 89.1 | 65.6 |
| 4 | 92.2 | 66.8 |
| 8 | 80.4 | 58.6 |

A single 16 GB card runs a 95B mixture-of-experts model at 80–92 tokens/s total across up to four requests by spilling cold experts to host RAM. Under heavier queueing, host-memory traffic caps aggregate throughput and increases per-request latency. [NemoChonk EXL3-Basalt card](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-Basalt/blob/a484bd5ff9294c73c357ecb252f6f8ec639d68a1/README.md)

On a single-stream Cheblan `P1–P6` greedy run (`T=0`, `131K` context, `--spec 6`), the same EXL3 v8 packs reached **110.5 tok/s** (`2.18 bpw`) and **84.8 tok/s** (`3.16 bpw`) on DGX Spark (`GB10`), and **107.0 tok/s** (`2.18 bpw`) and **78.1 tok/s** (`3.16 bpw`) on a 16 GB RTX 5070 Ti (`5,090–5,095 tok/s` cold 32K prompt reading). Live `--ablate` toggling measured `-0.20%` to `-0.25%` overhead on DGX Spark with zero KV-cache bleed.

### Native FITQ 2.0 single-stream speed on DGX Spark

Measured on one NVIDIA GB10 DGX Spark (sm_121) running abliter8-ai/basalt commit 7096f5850 with single-read M=16 FITQ 2.0 IMMA kernels and 128-byte coalesced prefill. Each speculative bar is the mean of prose, code and JSON single-stream runs with each model's bundled drafter (--spec 16 for Inkling 2 Mini, Muse Glimmer 1.5 and Qwen3.8-27B; --spec 8 for Gemma 4 12B and 31B). Plain bars use --spec 0.

![With speculative decoding enabled on one DGX Spark, native FITQ 2.0 single-stream generation rose from 8.3–33.9 tokens/s plain to 30.6–70.2 tokens/s across five models, led by Inkling 2 Mini at 70.2 and Gemma 4 12B at 60.8.](./docs/abliter8/spark_fitq2.png)

| Model (FITQ 2.0) | With drafter (tok/s) | Plain (--spec 0) (tok/s) | Drafter |
| --- | --- | --- | --- |
| Inkling 2 Mini · 3.5 bpw | 70.2 | 33.9 | DFlash 2 (--spec 16) |
| Gemma 4 12B · 3.5 bpw | 60.8 | 21.3 | Assistant (--spec 8) |
| Muse Glimmer 1.5 30B · 6.0 bpw | 40.6 | 8.3 | NVFP4 DFlash 2 (--spec 16) |
| Qwen3.8-27B Heretic · 3.5 bpw | 38.0 | 10.2 | DFlash 2 (--spec 16) |
| Gemma 4 31B Heretic · 3.0 bpw | 30.6 | 8.8 | Assistant (--spec 8) |

Bundled draft heads and single-read M=16 FITQ 2.0 kernels lift single-stream generation by 2.1x to 4.9x on unified memory without re-quantising weights to FP8 or NVFP4. [abliter8-ai/basalt @ 7096f5850](https://github.com/abliter8-ai/basalt/tree/7096f58500d13490493fe8cd40d04f87bbdd0dbd)

On a single 16 GB RTX 5070 Ti (`896 GB/s` GDDR7), the same FITQ 2.0 packs with speculative decoding measured **52.9 prose / 62.3 code tok/s** on Gemma 4 31B Heretic (`3.0 bpw`, `--spec 8`, `38/40 = 95.0%` on 4x10 quality), **54.1 prose / 66.0 code tok/s** on Qwen3.8-27B Heretic (`2.5 bpw`, `--spec 8`, `38/40 = 95.0%`), and **115.1 prose / 150.1 code tok/s** on Inkling 2 Mini (`3.5 bpw`, `--spec 4`, `35/40 = 87.5%`).

## Building from source

Build every model (including EXL3, FITQ 2.0 and `--ablate`) with CMake 3.30+, CUDA 13 and Ninja (Linux, GCC 13+) or Visual Studio 2022+ (Windows):

```sh
git clone https://github.com/abliter8-ai/basalt.git
cd basalt
cmake --workflow --preset release
```

To compile only one model family (for example, Mistral 5 Nano):

```sh
cmake --preset release -DBASALT_MODELS=mistral5
cmake --build --preset release
```

The release preset creates `bin/basalt`, `bin/basalt-bench`, `bin/basalt-device`, `bin/basalt-vision` and `.venv`. Detailed build options, Dockerfiles and platform notes remain in [docs/building.md](docs/building.md), [docs/install.md](docs/install.md), [docs/platforms.md](docs/platforms.md) and [docs/arm64.md](docs/arm64.md).

## Documentation

- **Setup and running:** [installation guide](docs/install.md), [running](docs/running.md), [configuration](docs/configuration/index.md), [example configurations](docs/configuration/examples.md), [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md), [diagnostics](docs/configuration/diagnostics.md), [API](docs/api.md).
- **Models and formats:** [all models](docs/models/index.md), [Mistral 5 Nano](docs/models/mistral5.md), [Gemma 4](docs/models/gemma4.md), [Inkling 2 Mini](docs/models/inkling2.md), [Qwen3.8-27B](docs/models/qwen38-27b.md), [Muse Glimmer 1.5](docs/models/museglimmer.md), [the `.basalt` container](docs/model-file.md).
- **Companion repositories:** [abliter8-ai/nemochonk-abliteration-sidecar](https://github.com/abliter8-ai/nemochonk-abliteration-sidecar) (1.01 MiB sidecar + engine compatibility matrix) and [abliter8-ai/euroKitty](https://github.com/abliter8-ai/euroKitty) (automated installer and hardware matrix).

## Support, credits and licence

- **Issues with EXL3 packs, FITQ 2.0 packs, `--ablate` or fork releases:** open an issue on [abliter8-ai/basalt](https://github.com/abliter8-ai/basalt/issues) with the output of `bin/basalt doctor`, your release tag or commit SHA, GPU/RAM configuration and exact launch flags.
- **Upstream Basalt:** Built on [jesdga95/basalt](https://github.com/jesdga95/basalt) (MIT, [basaltllm.com](https://basaltllm.com), [upstream Discord](https://discord.gg/HMakYWw9G6)). Upstream credits [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0). Fork extensions build on [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [FITQ 2.0](https://github.com/Morrowmake/fitq) and the rank-3 residual sidecar from [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored).
- **Licence:** MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Model weights and draft heads remain under their own Hugging Face licences.
