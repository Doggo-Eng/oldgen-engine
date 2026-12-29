# Model benchmark matrix

Measured results for OldGen Engine. Every row is a real run with its exact command and hardware beside it. We do not publish guesses, estimates, or placeholder speeds.

> Status: measured. The 2026-12-28 workstation rows run on `og-unified` (commits `235c5eaa1..a1f5c0156`). Rotated Network-Attached Storage (NAS) packs (Hy4.1 and DeepSeek-V3.2 685B), the Kimi K3.1 Pro baseline, and the RTX 4090 cloud rows keep their original 2026-12-25 dates and build notes. Runs that failed a check or hit a context cap stay in the failures table below.

Abbreviations used in this matrix:

- Mixture-of-Experts (MoE): models storing many expert sub-networks that route each token through a small subset.
- Tokens per second (tok/s): generation or prompt-processing throughput.
- Video RAM (VRAM): memory on the graphics card itself.
- Bits per weight (bpW): average storage size per model weight.
- Resident Set Size (RSS): actual system RAM held by the process (on 64 GB RAM with 96 GiB VRAM, the 671B `1.95 bpW` sidecar shows `38.9-40.1 GiB` demand-paged active RSS).
- Fast Walsh-Hadamard Transform (FWHT): lightweight rotation used by FITQ 2.0.
- Structure-of-Arrays (SoA): memory layout grouping matching fields together for parallel GPU reads.
- Non-Uniform Memory Access (NUMA): multi-controller memory layout where `numactl --interleave=all` spreads reads across channels.
- Core Complex Die (CCD, AMD's CPU core chiplets): silicon tiles holding CPU cores on Threadripper Pro chips.
- GPT-Generated Unified Format (GGUF): standard single-file or sharded model format for `llama.cpp`.
- Peripheral Component Interconnect Express (PCIe): slot link connecting a GPU to the CPU and system RAM.
- Kullback-Leibler Divergence (KLD): metric measuring how far a compressed model's token probabilities drift from the original.

Plain-English guide to flags and OldGen internals in these tables:

- `-ncmoe N` keeps `N` MoE layers in system RAM rather than GPU VRAM (`-ncmoe 99` or `999` keeps all MoE layers in system RAM).
- `-cmoe` is the `llama-server` shorthand to run MoE layers on CPU.
- `C1` is OldGen's multi-channel CPU MoE engine for DDR4 workstations.
- `OG33MIX1` is OldGen's mixed-bit sidecar table format for cold experts.
- `ESE` is `expert-streaming-engine`, the hot-expert GPU cache and streaming path.
- `MADV_DONTNEED` is the Linux hint that immediately releases superseded base-model RAM pages after a smaller sidecar takes over.

---

## Row shape

Every measured row uses the same seven columns, with offload flags recorded in the GPU cell whenever the run is not plain full offload.

| Model (params / active) | Quant | Host CPU + RAM | GPU + VRAM | Prefill tok/s | Decode tok/s | Command |
|---|---|---|---|---|---|---|

## Column definitions

| Column | What goes in it |
|---|---|
| Model (params / active) | Public model name, total parameters, and active parameters per token. |
| Quant | Exact quantization recipe, mixed-bit sidecar profile, or FITQ 2.0 code set (`fq1p75`, `fq2p5`, and so on). |
| Host CPU + RAM | CPU model, core count, RAM size and channel population, and whether `numactl --interleave=all` was active. |
| GPU + VRAM | Card model, VRAM, backend or Compute Unified Device Architecture (CUDA) compute capability, and offload flags. |
| Prefill tok/s | Prompt processing rate from the engine's own timing lines at the stated prompt length (`pp512` means 512 prompt tokens). |
| Decode tok/s | Generation rate from the engine's own timing lines at the stated decode length (`tg128` means 128 generated tokens). |
| Command | Clean public reproduction command matching the binary and model flags used for the row. |

## Rules for every row

1. Same commit base, same flags, and same hardware for any before/after pair.
2. Prefill and decode reported separately from the engine's own timing lines.
3. Context or prompt length is stated beside every tok/s figure.
4. Raw `llama-bench` or server timing output stays in the evidence pack (`docs/EVIDENCE_PACK_TEMPLATE.md`).
5. Runs that fail a quality gate (perplexity, KLD, or tool-call JavaScript Object Notation (JSON)) stay in the table labeled as negative results.
6. Numbers measured on different silicon never get subtracted as a delta; they get separate rows.

---

## Threadripper PRO 3995WX + 2x RTX A4000 (`og-unified`, `235c5eaa1..a1f5c0156`, 2026-12-28)

Host: AMD Ryzen Threadripper PRO 3995WX (64 cores, Zen 2), two NVIDIA RTX A4000 16 GB cards (`sm_86`, 32 GiB VRAM total, PCIe x16, 115 W cap), run under `numactl --interleave=all`. Because the 2026-12-28 rerun ran on 7 of 8 populated DDR4-3200 channels (440 GiB active RAM), CPU-MoE rows sit slightly below full 8-channel bandwidth.

On AMD Zen 1 and Zen 2 (`__znver1__`/`__znver2__`), `235c5eaa1` avoids slow microcoded `_pdep_u64` in `IQ1_S`/`IQ1_M` decoding, caches FWHT/`A8` input rotations per call without locks, dispatches live `FITQ 2.0` packs via `GGML_C1_FITQ2_DIR` with per-expert fallback to `GGML_C1_MIXED_TABLE`, and uses `c1_mixed_gemm_1xN` (`mr <= 8`) for single-DDR4-read speculative verification. Superseded base-GGUF pages drop through `MADV_DONTNEED`, while non-superseded tensors like `engram.*` stay warm with `POSIX_MADV_WILLNEED`.

| Model (params / active) | Quant | Host CPU + RAM | GPU + VRAM | Prefill tok/s | Decode tok/s | Command |
|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1214 (671B) | 474 GiB UD-Q8_K_XL base, NoSpec baseline | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all` | 2x RTX A4000 16 GB, `sm_86` | pp512 62.1 (2026-12-25 base) | 8.95 NoSpec | `numactl --interleave=all ./build-cuda/bin/llama-bench -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf -t 64 -ngl 99 -ncmoe 999 -p 512 -n 128` |
| DeepSeek-V4.1-Flash-1214 (671B) | 474 GiB base + 124 GiB 1.95 bpW OG33MIX1 + FITQ 2.0 `ds1214-l04-fq2p5` | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all`, 69.8 GiB RSS | 2x RTX A4000 16 GB, `sm_86`, `-cmoe` | pp 83.80 (5.05x vs pre-fix) | 25.01-25.31 HTTP (+ Tundra + DSpark, 86.0% accept 160/186) | `GGML_C1_MIXED_TABLE=/models/ds1214/mixed195.table GGML_C1_FITQ2_DIR=/models/fitq2/ds1214-l04-fq2p5 numactl --interleave=all ./build-cuda/bin/llama-server -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf -t 64 -ngl 99 -cmoe --spec-type tundra-suffix,draft-dspark` |
| DeepSeek-V4.1-Flash-1214 (671B) | 474 GiB base + 156 GiB 2.45 bpW OG33MIX1 + FITQ 2.0 `ds1214-l04-fq2p5` | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all`, 86.4 GiB RSS | 2x RTX A4000 16 GB, `sm_86`, `-cmoe` | pp 77.97-84.95 | 20.74 HTTP (+ Tundra + DSpark, 79.5% accept 155/195) | `GGML_C1_MIXED_TABLE=/models/ds1214/mixed.table GGML_C1_FITQ2_DIR=/models/fitq2/ds1214-l04-fq2p5 numactl --interleave=all ./build-cuda/bin/llama-server -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf -t 64 -ngl 99 -cmoe --spec-type tundra-suffix,draft-dspark` |
| DeepSeek-V4.1-Flash-1214 (671B) | 474 GiB base + 195 GiB OG33MIX1 + FITQ 2.0 `ds1214-l04-fq2p5` (96 hot 2.5-bit proj) | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all`, 165.3 GiB RSS | 2x RTX A4000 16 GB, `sm_86`, `-cmoe` | not separately listed | 9.14 HTTP (+ Tundra + DSpark, 11,248 tile dispatches) | `GGML_C1_MIXED_TABLE=/models/ds1214/mixed295.table GGML_C1_FITQ2_DIR=/models/fitq2/ds1214-l04-fq2p5 numactl --interleave=all ./build-cuda/bin/llama-server -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf -t 64 -ngl 99 -cmoe --spec-type tundra-suffix,draft-dspark` |
| Qwen4-35B-A3B (35B / 3B active) | UD-IQ4_XS (29.8 GiB), 100% VRAM | 3995WX 64c, 440 GiB DDR4 (7/8 ch) | 2x RTX A4000 16 GB, `sm_86`, `-ngl 99` | not separately listed | 76.70 NoSpec, 110.52 (+ Dec-7 Multi-Token Prediction (MTP) + Tundra-Suffix) | `numactl --interleave=all ./build-cuda/bin/llama-server -m /models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -ngl 99 --spec-type tundra-suffix,draft-mtp` |
| Qwen4-35B-A3B (35B / 3B active) | UD-IQ4_XS (29.8 GiB), ESE Zipf GPU+CPU hybrid | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all` | 2x RTX A4000 16 GB, `sm_86`, `-ot ".ffn_.*_exps.=CPU"` | pp512 520.13 | tg128 57.78 | `numactl --interleave=all ./build-cuda/bin/llama-bench -m /models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -t 64 -ngl 99 -ot ".ffn_.*_exps.=CPU" -p 512 -n 128` |
| Qwen4-35B-A3B (35B / 3B active) | UD-IQ4_XS (29.8 GiB), pure C1 CPU MoE | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all` | 2x RTX A4000 16 GB, `sm_86`, `-ncmoe 99` | pp512 574.22 | tg128 59.13 | `numactl --interleave=all ./build-cuda/bin/llama-bench -m /models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -t 64 -ngl 99 -ncmoe 99 -p 512 -n 128` |
| Qwen4-35B-A3B (35B / 3B active) | UD-IQ4_XS + FITQ 2.0 `qwen4-1.75` (30,720 bound 1.75-bit proj) | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all`, 17.96 GiB HTTP RSS | 2x RTX A4000 16 GB, `sm_86`, `-ncmoe 99` | pp512 530.48 | tg128 53.83 (41.35 HTTP + Tundra + DFlash, 46,800 tile dispatches) | `GGML_C1_FITQ2_DIR=/models/fitq2/qwen4-1.75 numactl --interleave=all ./build-cuda/bin/llama-bench -m /models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -t 64 -ncmoe 99 -p 512 -n 128` |
| Qwen4-35B-A3B (35B / 3B active) | GSQ-RCO-IQ3_XXS (15-52.6 GiB `qwen4exp`) | 3995WX 64c, 440 GiB DDR4 (7/8 ch) | 2x RTX A4000 16 GB, `sm_86` | pp512 1875.98 | tg128 76.52 (62.21-83.93 HTTP + Tundra + DFlash) | `numactl --interleave=all ./build-cuda/bin/llama-bench -m /models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf -t 64 -ngl 99 -p 512 -n 128` |
| NemoChonk-95B-A7B (95B / 7B active) | MXFP4 (49.7 GiB), pure C1 CPU MoE | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all` | 2x RTX A4000 16 GB, `sm_86`, `-ncmoe 99` | pp2048 556.55 | tg128 30.45 | `numactl --interleave=all ./build-cuda/bin/llama-bench -m /models/nemochonk/NemoChonk-Nano-95B-A7B-MXFP4.gguf -t 64 -ngl 99 -ncmoe 99 -p 2048 -n 128` |
| NemoChonk-95B-A7B (95B / 7B active) | UD-Q4_K_XL (49.7 GiB) | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all`, 35.16 GiB RSS | 2x RTX A4000 16 GB, `sm_86`, `-ncmoe 28` | pp512 339.88 | tg64 25.77 | `numactl --interleave=all ./build-cuda/bin/llama-bench -m /models/nemochonk/NemoChonk-Nano-95B-A7B-UD-Q4_K_XL-00001-of-00002.gguf -t 64 -ngl 99 -ncmoe 28 -p 512 -n 64` |
| NVIDIA Nemotron-3.5-Super-VL-120B-A12B (120B / 12B active) | Q4_0 (67.1 GiB), pure C1 CPU MoE | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all` | 2x RTX A4000 16 GB, `sm_86`, `-ncmoe 99` | pp512 126.55 | tg64 12.81 (up from 11.59) | `numactl --interleave=all ./build-cuda/bin/llama-bench -m /models/nemotron/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf -t 64 -ngl 99 -ncmoe 99 -p 512 -n 64` |
| NVIDIA Nemotron-3.5-Super-VL-120B-A12B (120B / 12B active) | Q4_0 (67.1 GiB), ESE hybrid + MTP + Tundra | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all` | 2x RTX A4000 16 GB, `sm_86`, ESE hybrid | pp2048 354.32 | tg 18.84 HTTP | `numactl --interleave=all ./build-cuda/bin/llama-server -m /models/nemotron/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf -md /models/drafters/mtp-NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf -t 64 -ngl 99 -ngld 99 --spec-type tundra-suffix,draft-mtp` |
| GPT-2 (0.1B dense, legacy baseline) | Q4_K_M (108 MiB) | 3995WX 64c, 440 GiB DDR4 | 2x RTX A4000 16 GB, `sm_86`, `-ngl 99` | pp512 58327.70 | tg128 910.17 | `./build-cuda/bin/llama-bench -m /models/gpt2/gpt2.Q4_K_M.gguf -ngl 99 -p 512 -n 128` |
| OLMoE-1B-7B-0924 (7B / 1B active) | Q8_0 (7.0 GiB) | 3995WX 64c, 440 GiB DDR4 | 2x RTX A4000 16 GB, `sm_86`, `-ngl 99` | pp512 9564.86 | tg128 225.66 (246.61 HTTP + Tundra-Suffix, 71.7% accept 86/120) | `./build-cuda/bin/llama-bench -m /models/olmoe/olmoe-1b-7b-0924-instruct-q8_0.gguf -ngl 99 -p 512 -n 128` |
| Qwen3-8B-Speciale-Distill (8B dense) | Q4_K_M (4.7 GiB) | 3995WX 64c, 440 GiB DDR4 | 2x RTX A4000 16 GB, `sm_86`, `-ngl 99` | pp512 3076.16 | tg128 68.56 (98.06 HTTP + Tundra-Suffix, 86.1% accept 62/72) | `./build-cuda/bin/llama-bench -m /models/qwen3-8b/Qwen3-8B-Speciale-Distill.q4_k_m.gguf -ngl 99 -p 512 -n 128` |
| Qwen3-14B (14B dense) | Q4_K_M (8.4 GiB) | 3995WX 64c, 440 GiB DDR4 | 2x RTX A4000 16 GB, `sm_86`, `-ngl 99` | pp512 1705.96 | tg128 39.10 (42.90 HTTP + Tundra-Suffix) | `./build-cuda/bin/llama-bench -m /models/qwen3-14b/Qwen3-14B-Q4_K_M.gguf -ngl 99 -p 512 -n 128` |
| Qwen3.8-27B-Heretic (27B dense) | Q4_K_M (16.0 GiB) | 3995WX 64c, 440 GiB DDR4 | 2x RTX A4000 16 GB, `sm_86`, `-ngl 99` | pp512 893.91 | tg128 21.82 (20.45 HTTP thinking trace) | `./build-cuda/bin/llama-bench -m /models/qwen3.8-27b/Qwen3.8-27B-Heretic-Q4_K_M.gguf -ngl 99 -p 512 -n 128` |
| Meta Muse Glimmer 1.5 30B (dense + DFlash) | INT4-Q4_K (14.6 GiB) | 3995WX 64c, 440 GiB DDR4 | 2x RTX A4000 16 GB, `sm_86`, `-ngl 99` | pp512 950.17 | tg128 22.74 (61.09 + DFlash; 63.37-116.87 + Tundra + DFlash) | `./build-cuda/bin/llama-server -m /models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -ngl 99 --spec-type tundra-suffix,draft-dflash` |
| GLM-5.3 (744B, `glm-dsa`) | UD-IQ3_XXS (262.3 GiB) | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all`, 258.2 GiB RSS | 2x RTX A4000 16 GB, `sm_86`, `-ncmoe 999` | pp256 22.65 | tg64 4.24 (4.12 HTTP + Tundra-Suffix) | `numactl --interleave=all ./build-cuda/bin/llama-bench -m /models/glm53/GLM-5.3-UD-IQ3_XXS-00001-of-00007.gguf -t 64 -ngl 99 -ncmoe 999 -p 256 -n 64` |
| GLM-5.4-chonk (754B, `glm-loop`) | IQ2_XS (233.1 GiB) + FITQ 2.0 `glm54-l03-fq2p5` (32 experts / 96 matrices) | 3995WX 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all` | 2x RTX A4000 16 GB, `sm_86`, `-ngl 50 -ncmoe 999` | see 2026-12-25 note below | tg64 1.72 (+ Tundra-Suffix, 10,080 tile dispatches) | `GGML_C1_FITQ2_DIR=/models/fitq2/glm54-l03-fq2p5 numactl --interleave=all ./build-cuda/bin/llama-bench -m /models/glm54/GLM-5.4-IQ2_XS-BF16p-00001-of-00007.gguf -t 64 -ngl 50 -ncmoe 999 -n 64` |

The `glm54-l03-fq2p5` pack was GPU-encoded in 84.92 s on the two RTX A4000 cards (Mean Squared Error (`mse`) = `1.74e-5`, cosine similarity (`cos`) = `0.9502`).

---

## Native Intel Xe2 SYCL workstation (`oneAPI 2026.3.0` + Level-Zero V2 `1.14.37020`, `235c5eaa1..a1f5c0156`, 2026-12-28)

Host: AMD Ryzen Threadripper PRO 5975WX (32 cores, 4 CCDs), 1.0 TiB 8-channel DDR4-3200, three Intel Arc Pro B65 GPUs (96 GiB VRAM total). SYCL is the cross-vendor GPU programming layer used for Intel Arc cards. `build-sycl` runs with `source /opt/intel/oneapi/setvars.sh` and `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`, using Explicit Single Instruction Multiple Data (ESIMD) Xe Matrix Extensions (XMX) grouped matrix-multiply (GEMM) (`M >= 9` on `Q4_K`/`MXFP4`) and multi-workgroup fused MoE matrix-vector quantized kernels (MMVQ, `MMVQ_MOE_MAX_BATCH_SIZE=64`, `n_tokens` in `block_nums(0)`). Vulkan runs on the same host and weights for direct comparison.

| Model (params / active) | Quant & backend | Host CPU + RAM | GPU + VRAM | Prefill tok/s | Decode tok/s | Command |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (35B / 3B active) | UD-IQ4_XS (29.83 GiB), Vulkan baseline | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200 | 1x Arc Pro B65 32 GiB, Vulkan `-sm none -mg 0` | pp512 815.19 (DFlash M=17: 299.66) | tg128 58.26 (DFlash M=17: 36.49) | `./build-vk/bin/llama-bench -m /models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -sm none -mg 0 -ngl 99 -p 512 -n 128` |
| Qwen4-35B-A3B (35B / 3B active) | UD-IQ4_XS (29.83 GiB), Xe2 SYCL | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200 | 1x Arc Pro B65 32 GiB, SYCL `-sm none -mg 0` | pp512 1709.91 (`llama-bench`, 2.10x Vulkan; DFlash M=17: 716.74) | tg128 60.54 (`llama-bench`; 59.00 HTTP NoSpec; 52.78 DFlash; 64.99 Tundra+DFlash; 66.72 Tundra+MTP, 45.2% accept 109/241) | bench: `ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/bin/llama-bench -m /models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -sm none -mg 0 -ngl 99 -p 512 -n 128`; server: `ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/bin/llama-server -m /models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -sm none -mg 0 -ngl 99 --spec-type tundra-suffix,draft-mtp` |
| NemoChonk-95B-A7B (95B / 7B active) | MXFP4_MOE (51.4 GiB), Vulkan baseline | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200 | 3x Arc Pro B65 96 GiB, Vulkan | pp512 337.63 | tg128 19.25 | `./build-vk/bin/llama-bench -m /models/nemochonk/NemoChonk-Nano-95B-A7B-MXFP4.gguf -ngl 99 -p 512 -n 128` |
| NemoChonk-95B-A7B (95B / 7B active) | MXFP4_MOE (51.4 GiB), Xe2 SYCL (XMX + planar SoA) | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200, 2.09 GiB HTTP RSS | 3x Arc Pro B65 96 GiB, SYCL | pp512 824.34 (`llama-bench`, 2.44x Vulkan) | tg128 41.08 (`llama-bench`, 2.13x Vulkan); 62.90 HTTP (+ Tundra-Suffix, 3.27x Vulkan, 82.4% accept 108/131) | bench: `ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/bin/llama-bench -m /models/nemochonk/NemoChonk-Nano-95B-A7B-MXFP4.gguf -ngl 99 -p 512 -n 128`; server: `ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/bin/llama-server -m /models/nemochonk/NemoChonk-Nano-95B-A7B-MXFP4.gguf -ngl 99 --spec-type tundra-suffix` |
| NVIDIA Nemotron-3.5-Super-VL-120B-A12B (120B / 12B active) | Q4_0 (67.1 GiB), Vulkan baseline | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200 | 3x Arc Pro B65 96 GiB, Vulkan | pp512 261.18 | tg128 19.96 | `./build-vk/bin/llama-bench -m /models/nemotron/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf -ngl 99 -p 512 -n 128` |
| NVIDIA Nemotron-3.5-Super-VL-120B-A12B (120B / 12B active) | Q4_0 (67.1 GiB), Xe2 SYCL (`a1f5c0156`, `reorder_qw_q4_0_moe` planar SoA) | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200 | 3x Arc Pro B65 96 GiB, SYCL | pp512 582.84 (`llama-bench`, 2.23x Vulkan) | tg128 31.03 (`llama-bench`, 1.55x Vulkan); 30.93 HTTP NoSpec; 37.58 HTTP (+ Tundra-Suffix + MTP, 1.88x Vulkan, 57.5% accept 103/179) | bench: `ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/bin/llama-bench -m /models/nemotron/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf -ngl 99 -p 512 -n 128`; server: `ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/bin/llama-server -m /models/nemotron/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf -md /models/drafters/mtp-NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf -ngl 99 -ngld 99 --spec-type tundra-suffix,draft-mtp` |
| GLM-5.3-Flash (355B) | UD-Q4_K_XL (186 GiB), Vulkan baseline | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200, 110.1 GiB RSS | 3x Arc Pro B65 96 GiB, Vulkan `-ncmoe 28` | pp512 83.81 | tg64 6.56 | `./build-vk/bin/llama-bench -m /models/glm53-flash/GLM-5.3-Flash-UD-Q4_K_XL.gguf -t 32 -ngl 99 -ncmoe 28 -p 512 -n 64` |
| GLM-5.3-Flash (355B) | UD-Q4_K_XL (186 GiB), Xe2 SYCL | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200, 110.1 GiB RSS | 3x Arc Pro B65 96 GiB, SYCL `-ncmoe 28` | pp512 154.99 (1.85x Vulkan) | tg64 13.01 (1.98x Vulkan; 12.01 HTTP + Tundra-Suffix) | `ONEAPI_DEVICE_SELECTOR=level_zero:gpu numactl --interleave=all ./build-sycl/bin/llama-bench -m /models/glm53-flash/GLM-5.3-Flash-UD-Q4_K_XL.gguf -t 32 -ngl 99 -ncmoe 28 -p 512 -n 64` |
| DeepSeek-V4.1-Flash-1214 (671B) | 474 GiB lossless UD-Q8_K_XL, Vulkan baseline | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200 | 3x Arc Pro B65 96 GiB, Vulkan `-ncmoe 999` | not separately listed | 8.61 HTTP (+ Tundra + DSpark) | `numactl --interleave=all ./build-vk/bin/llama-server -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf -t 32 -ngl 99 -ncmoe 999 --spec-type tundra-suffix,draft-dspark` |
| DeepSeek-V4.1-Flash-1214 (671B) | 474 GiB lossless UD-Q8_K_XL, Xe2 SYCL pure CPU MoE | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200, 271.1 GiB RSS | 3x Arc Pro B65 96 GiB, SYCL `-ncmoe 999` | pp 59.13 | 15.57 HTTP (+ Tundra + DSpark, 72.3% accept 149/206) | `ONEAPI_DEVICE_SELECTOR=level_zero:gpu numactl --interleave=all ./build-sycl/bin/llama-server -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf -t 32 -ngl 99 -ncmoe 999 --spec-type tundra-suffix,draft-dspark` |
| DeepSeek-V4.1-Flash-1214 (671B) | 474 GiB lossless UD-Q8_K_XL, Xe2 SYCL hybrid (8 MoE layers in VRAM) | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200, 217.5 GiB RSS | 3x Arc Pro B65 96 GiB, SYCL `-ncmoe 32` | pp 63.08-64.87 | 16.40-16.63 HTTP (+ Tundra + DSpark, +93.1% vs Vulkan) | `ONEAPI_DEVICE_SELECTOR=level_zero:gpu numactl --interleave=all ./build-sycl/bin/llama-server -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf -t 32 -ngl 99 -ncmoe 32 --spec-type tundra-suffix,draft-dspark` |
| DeepSeek-V4.1-Flash-1214 (671B) | 474 GiB base + 2.45 bpW OG33MIX1 + 1xN verify, Xe2 SYCL hybrid (9 base-quant MoE layers in VRAM, `GGML_SYCL_SIDE_MOE=0`) | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200, 74.5 GiB RSS | 3x Arc Pro B65 96 GiB, SYCL `-ncmoe 31` | pp 70.51 | 19.50 HTTP (2.26x vs Vulkan, 79.9% accept 155/194) | `ONEAPI_DEVICE_SELECTOR=level_zero:gpu GGML_SYCL_SIDE_MOE=0 GGML_C1_MIXED_TABLE=/models/ds1214/mixed.table GGML_C1_MIXED_DATA=/models/ds1214/mixed.data numactl --interleave=all ./build-sycl/bin/llama-server -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf -t 32 -ngl 99 -ncmoe 31 --spec-type tundra-suffix,draft-dspark` |
| DeepSeek-V4.1-Flash-1214 (671B) | 474 GiB base + 1.95 bpW OG33MIX1 direct SYCL VRAM offload (`4a9ccdb91`, 21 of 40 MoE layers in 96 GiB VRAM) | 5975WX 32c, 1.0 TiB 8-ch DDR4-3200, 38.9-40.1 GiB active RSS | 3x Arc Pro B65 96 GiB, SYCL contiguous 3-block `-ot` | not separately listed | 20.37-20.46 HTTP (2.38x vs Vulkan, 85.1-85.6% accept (160/187)) | `ONEAPI_DEVICE_SELECTOR=level_zero:gpu GGML_LAYER_SPLIT_ALT=0 GGML_C1_MIXED_TABLE=/models/ds1214/mixed195.table GGML_C1_MIXED_DATA=/models/ds1214/mixed195.data numactl --interleave=all ./build-sycl/bin/llama-server -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf -md /models/drafters/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf -t 32 -ngl 99 -ngld 99 -ot "blk\.([1-8]\|1[4-8]\|2[7-9]\|3[0-2])\.ffn_(up\|down\|gate)_exps=CPU" --spec-type tundra-suffix,draft-dspark` |

Two notes on the Xe2 SYCL rows above:

- Direct `OG33MIX1` GPU-VRAM offload (`4a9ccdb91`, default `GGML_SYCL_SIDE_MOE=1`) packs mixed-bit `1.95 bpW` expert slices (about 3.085 GiB per layer instead of 7.80 GiB in `UD-Q8_K_XL`) straight into Arc Pro B65 GDDR6 VRAM and runs a 3-codec (`IQ1_S`/`IQ1_M`/`IQ2_XXS`), 4-row-per-subgroup SYCL MMVQ kernel. Fitting 21 of 40 MoE layers in 96 GiB VRAM instead of 9 raised `1.95 bpW` decode on the 4-CCD 5975WX from 15.89 tok/s (69.4 GiB RSS) to 20.46 tok/s while dropping active host RAM to 38.9-40.1 GiB RSS (12.2x smaller than the 474 GiB base GGUF).
- On `NVIDIA Nemotron-3.5-Super-VL-120B-A12B` (`Q4_0`, 67.1 GiB across 3x B65), commit `a1f5c0156` added planar Structure-of-Arrays (SoA) expert reordering for 4-bit `Q4_0` MoE tensors (`reorder_qw_q4_0_moe`). That fixed the pre-`a1f5c0156` 13.30 tok/s slowdown from strided `block_q4_0` reads, lifting `llama-bench` `tg128` to 31.03 tok/s (1.55x Vulkan) and `pp512` to 582.84 tok/s (2.23x Vulkan), while `llama-server` HTTP with `Tundra-Suffix` plus external MTP drafter (`-md`) reached 37.58 tok/s (1.88x Vulkan, 57.5% draft acceptance `103/179`).

---

## Earlier 2026-12-25 fleet rows (3995WX, 1007 GiB DDR4, `-t 96`, no `numactl`)

These three models were not part of the 2026-12-28 440 GiB rerun (Hy4.1 and DeepSeek-V3.2 685B rotated from NAS onto local Non-Volatile Memory Express (NVMe) storage for the 2026-12-25 sweep and were removed afterward; Kimi K3.1 Pro ran `-ngl 0`). They stay here under their original test conditions.

| Model (params / active) | Quant | Host CPU + RAM | GPU + VRAM | Prefill tok/s | Decode tok/s | Command |
|---|---|---|---|---|---|---|
| Tencent Hunyuan 4.1 Flash (Hy4.1) | Q4_K_M GGUF, 2 shards (156.79 GiB) | 3995WX 64c, 1007 GiB DDR4, `-t 96`, no `numactl` | 2x RTX A4000 16 GB, `sm_86`, `-ncmoe 999` | pp512 111.4, pp2048 110.5, pp8192 111.0 | tg128 14.4 | `./build-cuda/bin/llama-bench -m /models/hy41/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf -t 96 -r 1 -ngl 99 -ncmoe 999 -p 512,2048,8192 -n 128 -o json` |
| DeepSeek-V3.2 685B DSA MoE (37B active) | UD-IQ2_XXS GGUF, 5 shards (202.22 GiB) | 3995WX 64c, 1007 GiB DDR4, `-t 96`, no `numactl` | 2x RTX A4000 16 GB, `sm_86`, `-ncmoe 999` | pp512 43.5, pp2048 43.5, pp8192 40.3 | tg128 7.6 | `./build-cuda/bin/llama-bench -m /models/ds685/DeepSeek-V3.2-UD-IQ2_XXS-00001-of-00005.gguf -t 96 -r 1 -ngl 99 -ncmoe 999 -p 512,2048,8192 -n 128 -o json` |
| Kimi K3.1 Pro 2.8T (KLX) | KLX-IQ1_M GGUF, 15 shards | 3995WX 64c, 1007 GiB DDR4, `-t 96`, no `numactl` | 2x RTX A4000 16 GB (unused: `-ngl 0`) | pp512 14.7, pp2048 14.8, pp8192 14.0 | tg128 0.6 | `./build-cuda/bin/llama-bench -m /models/kimi-k31/Kimi-K3.1-Pro-KLX-IQ1_M-00001-of-00015.gguf -t 96 -r 1 -ngl 0 -p 512,2048,8192 -n 128 -o json` |

## GLM-5.4-chonk: same weights, two flag sets

Both rows below use the 7-shard `IQ2_XS-BF16p` pack (233.147 GiB, Secure Hash Algorithm 256 (SHA-256) verified). `-ngl 99 -ncmoe 999` cannot load on two 16 GB cards because the dense share asks 16993.31 MiB on CUDA0 against 15974 MiB available. `-ngl 50 -ncmoe 999` is the highest GPU layer count that loads, and its tool-call JSON check passes (`get_weather` with `{"city":"Tokyo"}`).

| Flags | pp64 | pp256 | pp512 | tg32 | tg64 | tg128 | Notes |
|---|---|---|---|---|---|---|---|
| `-ngl 0 -t 96` (CPU lane) | 10.34 | 14.66 | not probed | 1.26 | not probed | not probed | earlier `4fc090e4f` probe |
| `-ngl 50 -ncmoe 999` | not probed | not probed | 29.2 | not probed | not probed | 2.2 | 2026-12-25 merged trunk (`c3f23229d`) |
| `-ngl 50 -ncmoe 999` + `FITQ 2.0` `glm54-l03-fq2p5` | not probed | not probed | not probed | not probed | 1.72 | not probed | 2026-12-28 `og-unified` (`235c5eaa1`), 10,080 tile dispatches |

## Named failures and limitations

| Model | Check / limit | Detail |
|---|---|---|
| OLMoE-1B-7B-Instruct (7B / 1B active) | Tool-call JSON check FAIL | Returns prose with a Python snippet instead of `tool_calls` on `tool_choice=auto`. |
| `gpt2` 0.1B dense | Context limit (`n_ctx_train=1024`) | `pp2048` and `pp8192` exceed the 1024-row position embedding and abort with `GGML_ASSERT(i01 >= 0 && i01 < ne01)`; `pp512` and `pp1024` pass. |
| `gpt2` 0.1B dense | Tool-call JSON check FAIL | Does not emit `tool_calls` on `tool_choice=auto`. |
| DeepSeek-V3.2 685B DSA MoE | Tool-call JSON check FAIL (`auto`/`none`) | Emits DSML text that the peg-native parser rejects with HTTP 500 on `auto` and `none`. Passes with `tool_choice=required` (`get_weather` with `{"city":"Tokyo"}`, HTTP 200). |
| GLM-5.4-chonk 754B `glm-loop` | Long-prompt time box | On `-ngl 50 -ncmoe 999`, `pp2048` and `pp8192` ran past the 10-minute bench limit and were skipped. |

---

## Single RTX 4090 cloud rows (2026-12-25)

Source tree `977614eaa`, built for `glibc` compatibility with `CMAKE_CUDA_ARCHITECTURES="70;89"` and `GGML_CUDA_FA=OFF`.

| Model (params / active) | Quant | Host CPU + RAM | GPU + VRAM | Prefill tok/s | Decode tok/s | Command |
|---|---|---|---|---|---|---|
| OLMoE-1B-7B-0924-Instruct (1B / 1.7B active) | Q8_0 GGUF | AMD Ryzen 9 7950X, 16c/32t, 192 GB, 1 NUMA node | RTX 4090 24 GB, `sm_89`, PCIe x16 | 29985.92 (pp512) | 509.48 (tg128) | `./build-cuda/bin/llama-bench -m /models/OLMoE-1B-7B-0924-Instruct-Q8_0.gguf -ngl 99 -p 512 -n 128 -r 2 -o json` |
| Qwen3-14B (14B dense) | Q4_K_M GGUF | AMD Ryzen 9 7950X, 16c/32t, 192 GB, 1 NUMA node | RTX 4090 24 GB, `sm_89`, PCIe x16 | 6411.09 (pp512) | 94.93 (tg128) | `./build-cuda/bin/llama-bench -m /models/Qwen3-14B-Q4_K_M.gguf -ngl 99 -p 512 -n 128 -r 2 -o json` |
| Qwen4-35B-A3B (35B / 3B active, RAM-streamed experts) | UD-Q4_K_M GGUF, `-ncmoe 99` | AMD Ryzen 9 7950X, 16c/32t, 192 GB, 1 NUMA node | RTX 4090 24 GB, `sm_89`, PCIe x16 | 595.04 (pp512) | 17.24 (tg128) | `./build-cuda/bin/llama-bench -m /models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -ngl 99 -ncmoe 99 -p 512 -n 128 -r 2 -o json` |

Ada L2 persistence on that host: `l2CacheSize=72 MiB`, `accessPolicyMaxWindowSize=128 MiB`. `c1_fitq_l2_persist` attached an 8 MiB window (`attached=1`), and `FITQ_TEST` passed with `l2_persist=1`, `gpu_bad=0`, `max_diff=0`. With `FITQ_FORCE_DP4A=1` on the same GPU, `path=__dp4a` passed `FITQ_TEST` with `Mean KLD 0.000000 +/- 0.000001` and `Maximum KLD 0.000055`.
