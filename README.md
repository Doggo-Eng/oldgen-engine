# OldGen Engine

Run 30B to 2.8T open language models on older DDR3/DDR4 system RAM and budget 6-48 GB GPUs.

[![CI](https://github.com/Doggo-Eng/oldgen-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Doggo-Eng/oldgen-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

OldGen Engine is a public fork of `ggml` and `llama.cpp` built for hardware most inference stacks treat as obsolete: 48 GB laptops, 32-64 GB desktops, 8-channel DDR3 Xeon E5 v2 servers, 4-chiplet Threadripper Pro boards, and used GPUs in the 6-48 GB range (Tesla P40, Arc B580, RTX 3060, 2x A4000, 3x Arc Pro B65, 2x A6000). The goal is keeping large Mixture-of-Experts (MoE) models usable when their weights do not fit in Video RAM (VRAM) or even in system RAM.

You do not need a server rack to read these docs or run the smaller models. Every abbreviation is spelled out on first use inside each file, every flag gets explained in plain words beside it, and `docs/HARDWARE_BUYERS_GUIDE.md` starts with a 48 GB laptop section.

Here is what this fork adds beyond upstream `llama.cpp`:

- For older CPUs built before Advanced Vector Extensions 2 (AVX2) (Sandy Bridge, Ivy Bridge, Xeon E5 v2), the cores are too slow to handle MoE matrix-vector math (GEMV) alone. OldGen pushes that math to the GPU and lets the CPU stream compressed weight slices over Peripheral Component Interconnect Express (PCIe). `--ddr3-gpu-stream` flips on automatically when AVX2 is missing. A pre-AVX2 machine with no GPU gains very little here, and the preflight script warns you upfront.
- Across mismatched or budget graphics cards, hot experts stay in VRAM while cold experts stream from pinned host RAM. A Least Frequently Used / Segmented Least Recently Used (LFU-SLRU) VRAM cache tracks active experts inside Compute Unified Device Architecture (CUDA) graphs, and CUDA Virtual Memory Management (VMM) frees temporary scratch memory right after prompt processing (prefill). Those pieces come from `expert-streaming-engine` (ESE) v2.8.1 under the MIT license.
- Frequently used (hot) experts keep high precision in the main GPT-Generated Unified Format (GGUF) file. Rarely used (cold) experts pack into a smaller sidecar beside it using OldGen's mixed-bit sidecar format (`OG33MIX1`) or FITQ 2.0. With 16 bit-width codes (`fq0p5` through `fq6`, plus `plain8`), FITQ 2.0 lets each layer take the precision it needs rather than cramming everything into two or three coarse buckets.
- Cold-expert pages can stream directly off a Non-Volatile Memory Express (NVMe) solid-state drive in 4 KB blocks using direct input/output (`O_DIRECT`, which bypasses the OS page cache) over the Linux asynchronous I/O ring (`io_uring`). That is how models larger than your system RAM still load and run, though the hot working set still needs to fit.
- GLM-5.4 (`glm_loop`) model support comes straight from upstream `llama.cpp` pull request (PR) #35707 (MIT).
- An Intel Xe2 SYCL backend (SYCL is the cross-vendor GPU programming layer used for Intel Arc cards) runs on `oneAPI 2026.3.0` and Level-Zero V2 (`1.14.37020`) across Arc B-series and Pro B65 GPUs. It adds direct `OG33MIX1` sidecar upload into GPU VRAM, fitting 21 of 40 MoE layers of a 671B model across 3x Arc Pro B65 (96 GiB VRAM) at 20.37-20.46 tokens per second (tok/s) and 38.9-40.1 GiB active Resident Set Size (RSS, the actual system RAM the process holds). It also brings multi-token speculative verification and planar Structure-of-Arrays (SoA) expert reordering for 4-bit `Q4_0` MoE weights (commit `a1f5c0156`).
- Chained speculative drafting starts with `Tundra-Suffix`, an online suffix-tree drafter that predicts upcoming tokens from recent context using no extra GPU VRAM. It feeds neural block drafters (`DSpark`, `DFlash`, and Multi-Token Prediction (MTP)) with automatic draft-horizon sizing (8 chained, 12 standalone, 16 `DFlash`, 5 `DSpark`).
- OldGen's multi-channel CPU MoE engine (`C1`) adds `c1_mixed_gemm_1xN`, a matrix-multiply (GEMM) kernel that reads each DDR4 weight row once while verifying up to 8 draft tokens (`mr <= 8`) for `IQ2_XXS`, `IQ3_XXS`, `IQ1_S`, and `Q4_K`. On AMD Zen 1 and Zen 2 CPUs (`__znver1__` / `__znver2__`), it also sidesteps the slow microcoded `PDEP` instruction when decoding `IQ1_S` and `IQ1_M`.

Clone:

```sh
git clone https://github.com/Doggo-Eng/oldgen-engine.git
cd oldgen-engine
```

---

## Who this is for

| You have | What to expect |
|---|---|
| 48 GB laptop (44.7 GiB usable) | 35B-class MoE models around 30 GiB (like `Qwen4-35B-A3B` at 29.8 GiB) fit directly in memory with room left for the OS and context. Sizing guidance: 120B-235B models need 1.75-2.45 bits per weight (bpW) sidecars or NVMe streaming (not yet a measured laptop row). |
| 64 GB desktop (59.6 GiB usable) | 95B models (`49.7-51.4 GiB`) fit tightly, leaving roughly 8.2 GiB inside 59.6 GiB for the OS and browser. Pairing 64 GB RAM with 96 GiB VRAM holds the 671B DeepSeek-V4.1-Flash-1214 `1.95 bpW` sidecar at 38.9-40.1 GiB demand-paged active RSS. |
| 2x Xeon E5 v2, 8-channel DDR3, 128-256 GB RAM, one $120 Tesla P40 | 30B-235B MoE at usable decode speed via the DDR3 GPU-stream path. |
| sWRX8 Threadripper Pro 3975WX/5975WX (on WRX80 motherboards), DDR4-3600, 1-2 budget GPUs | 235B-700B class MoE with mixed-bit sidecars. |
| Lenovo P620 (locked Basic Input/Output System (BIOS)) vs unlocked ASUS/ASRock board | See `docs/HARDWARE_BUYERS_GUIDE.md`; Transparent Secure Memory Encryption (TSME) on or off is a 15-25% speed swing. |
| 2x RTX A6000 (48 GB each) or 3x Arc Pro B65 (32 GB each), 96 GB VRAM total | 1T+ class MoE with expert pooling and the NVMe engram layer. |

Concrete parts, used prices, BIOS settings, and the traps that burn a weekend live in `docs/HARDWARE_BUYERS_GUIDE.md`.

---

## Run hardware preflight first

Before spending an hour compiling, run the dependency-free Python script that inspects your machine and prints the build and launch command for it:

```sh
python3 scripts/oldgen-preflight.py --model /path/to/model.gguf
```

If Linux or a driver hides a detail, the script prints `unreadable:<reason>` rather than inventing a value. It checks five things in order:

- CPU Instruction Set Architecture (ISA): flags pre-AVX2 (Sandy/Ivy Bridge, which enables `--ddr3-gpu-stream`), AVX2, or AVX-512. AVX-512 stays out of CPU MoE objects because it causes register spills there.
- Memory generation: reads DDR3 or DDR4 from Desktop Management Interface (DMI) tables when readable, otherwise prints a labeled era heuristic.
- Chiplet and Non-Uniform Memory Access (NUMA) topology: reports Core Complex Die (CCD, AMD's CPU core chiplets) count (2-CCD, the 4-CCD sweet spot, or 8-CCD), NUMA node count with `numactl --interleave=all` advice, TSME state (BIOS-controlled; Linux cannot toggle it at runtime), and 2 MB HugePages allocation.
- GPU family: identifies `sm_61` Pascal (P40 / 1080 Ti), `sm_75` Turing, `sm_80`/`sm_86` Ampere, `sm_89` Ada, `sm_120` Blackwell, and Intel Xe2 (B65 / B60 / B580).
- PCIe link: reads negotiated generation and lane width per GPU and flags x4 or x1 risers. A narrow riser works for a display card, not for streaming experts.

The output ends with `BUILD:` and `LAUNCH:` lines plus one `OLDGEN_PREFLIGHT_SUMMARY` line. Exit codes are `0` (report complete), `2` (bad model path), and `3` (report could not be assembled).

---

## Quickstarts (three paths)

### A. CUDA build, Pascal through Blackwell (`sm_61;70;75;80;86;89;120`)

```sh
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="61;70;75;80;86;89;120" \
  -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build-cuda --parallel "$(nproc)" --target llama-server llama-bench

./build-cuda/bin/llama-server -m /path/to/model.gguf -ngl 99 -c 8192
```

If your board exposes two NUMA nodes, prefix the launch with `numactl --interleave=all`. On smaller GPUs, `-ngl` (number of GPU layers) decides how much lives in VRAM; keep `-ngl` at what your card holds and let cold experts stream from host RAM over PCIe.

### B. DDR3 pre-AVX2 host (Sandy/Ivy Bridge, Xeon E5 v2) plus one GPU

Build with AVX2, Fused Multiply-Add (FMA), and AVX-512 off, matching the CUDA architecture of your card (`61` for a Tesla P40 or GTX 1080 Ti):

```sh
cmake -S . -B build-gpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="61" \
  -DGGML_NATIVE=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_AVX512=OFF \
  -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build-gpu --parallel "$(nproc)" --target llama-server

./build-gpu/bin/llama-server -m /path/to/model.gguf --ddr3-gpu-stream -ngl 99 -c 8192
```

That flag enables itself on a pre-AVX2 host, and stays written out above so nothing happens silently. Do not expect much from a pre-AVX2 CPU without a GPU; pair it with a cheap card. Continuous Integration (CI) runs the DDR3 self-test under `qemu-x86_64 -cpu IvyBridge` and fails on any illegal instruction (`SIGILL`).

### C. Intel Xe2 SYCL (Arc B580 / B60 / Pro B65, `oneAPI 2026.3.0`)

```sh
source /opt/intel/oneapi/setvars.sh
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu

cmake -S . -B build-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_SYCL=ON -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build-sycl --parallel "$(nproc)" --target llama-server llama-bench
./build-sycl/bin/llama-server -m /models/model.gguf -ngl 99 -c 8192
```

We verified this path on `oneAPI 2026.3.0` (`icpx`) with Level-Zero V2 (`1.14.37020`) across three Arc Pro B65 cards (96 GiB VRAM). Pick `build-sycl` over Vulkan for `Q4_K`, `Q4_0`, `MXFP4`, and multi-token speculative verify. On our 3x Arc Pro B65 workstation, SYCL ran 1.85x to 2.44x faster on prefill and 1.55x to 3.27x faster on decode than Vulkan across the same weights.

---

## Architecture overview

| Layer | What it does | Where it is documented |
|---|---|---|
| CPU ISA dispatch | AVX2, AVX-512, and SSE4.2+AVX1 lanes; AVX-512 stays out of CPU MoE objects (zero-`zmm` guard in CI) | this file, `.github/workflows/ci.yml` |
| DDR3 GPU-stream lane | Pre-AVX2 GEMV streamed to the GPU so Sandy/Ivy Bridge avoids illegal instructions | Quickstart B, `scripts/oldgen-preflight.py` |
| GPU expert pool | Hot experts stay in VRAM, split by layer across cards; pinned host memory streams the cold tail | `docs/HARDWARE_BUYERS_GUIDE.md` |
| Mixed-bit and FITQ 2.0 sidecars | Per-expert sensitivity ranking; cold experts packed into sidecars beside the GGUF | `docs/MIXED_BIT_AND_FITQ_SIDECARS.md` |
| NVMe engram streaming | Cold-expert pages read with 4 KB `O_DIRECT` and `io_uring` so the OS page cache stays clean | `docs/NVME_ENGRAM_STREAMING.md` |
| Release and evidence tooling | Hardware auto-tuner plus a mechanical pre-publish hygiene gate | `scripts/`, CI job `hygiene` |

These tiers stack cleanly: a CPU-only rig still builds the AVX2 lane, a pre-AVX2 rig still passes the DDR3 self-test, and a modest GPU keeps hot experts while cold experts stream from RAM or NVMe.

---

## Benchmarks

Full measured tables live in `docs/MODEL_BENCHMARK_MATRIX.md`. Every speed number sits next to the exact command and hardware that produced it.

The tables track the unified trunk (`og-unified`, `235c5eaa1..a1f5c0156`, 2026-12-28) across two workstations (a 64-core Threadripper PRO 3995WX with two RTX A4000 16 GB cards, and a 32-core Threadripper PRO 5975WX with three Intel Arc Pro B65 32 GB cards running native Xe2 SYCL), plus earlier 2026-12-25 RTX 4090 cloud rows and rotated Network-Attached Storage (NAS) packs. One caveat on the 2026-12-28 3995WX rerun: it ran on 7 of 8 populated DDR4-3200 channels (440 GiB active RAM), so treat its CPU-MoE speeds as slightly below full 8-channel bandwidth. In the commands below, `-ncmoe N` keeps `N` MoE layers in system RAM rather than GPU VRAM (`-ncmoe 99` or `999` keeps all MoE layers in RAM), and `-cmoe` is the `llama-server` shorthand for keeping MoE layers on CPU.

| Model (params / active) | Quant | Host CPU + RAM | GPU + VRAM | Prefill tok/s | Decode tok/s | Command |
|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1214 (671B) | 474 GiB UD-Q8_K_XL base + 1.95 bpW OG33MIX1 + FITQ 2.0 `ds1214-l04-fq2p5` | Threadripper PRO 3995WX, 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all` | 2x RTX A4000 16 GB, `sm_86` | pp 83.80 | 25.01-25.31 HTTP (+ Tundra + DSpark, 86.0% accept, 69.8 GiB RSS) | `GGML_C1_MIXED_TABLE=/models/ds1214/mixed195.table GGML_C1_FITQ2_DIR=/models/fitq2/ds1214-l04-fq2p5 numactl --interleave=all ./build-cuda/bin/llama-server -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf -t 64 -ngl 99 -cmoe --spec-type tundra-suffix,draft-dspark` |
| DeepSeek-V4.1-Flash-1214 (671B) | 474 GiB UD-Q8_K_XL base + 1.95 bpW OG33MIX1 direct SYCL VRAM offload (21 of 40 MoE layers in VRAM) | Threadripper PRO 5975WX, 32c, 1.0 TiB 8-ch DDR4-3200, `numactl --interleave=all` | 3x Intel Arc Pro B65 96 GiB VRAM, Xe2 SYCL | not separately listed | 20.37-20.46 HTTP (+ Tundra + DSpark, 85.1-85.6% accept (160/187), 38.9-40.1 GiB RSS) | `ONEAPI_DEVICE_SELECTOR=level_zero:gpu GGML_LAYER_SPLIT_ALT=0 GGML_C1_MIXED_TABLE=/models/ds1214/mixed195.table GGML_C1_MIXED_DATA=/models/ds1214/mixed195.data numactl --interleave=all ./build-sycl/bin/llama-server -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf -md /models/drafters/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf -t 32 -ngl 99 -ngld 99 -ot "blk\.([1-8]\|1[4-8]\|2[7-9]\|3[0-2])\.ffn_(up\|down\|gate)_exps=CPU" --spec-type tundra-suffix,draft-dspark` |
| NVIDIA Nemotron-3.5-Super-VL-120B-A12B (120B / 12B active) | Q4_0 (67.1 GiB), Xe2 SYCL (`a1f5c0156` planar SoA reorder) | Threadripper PRO 5975WX, 32c, 1.0 TiB 8-ch DDR4-3200 | 3x Intel Arc Pro B65 96 GiB VRAM, Xe2 SYCL | pp512 582.84 (`llama-bench`, 2.23x Vulkan) | tg128 31.03 (`llama-bench`, 1.55x Vulkan); 37.58 HTTP (+ Tundra + MTP, 1.88x Vulkan) | bench: `ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/bin/llama-bench -m /models/nemotron/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf -ngl 99 -p 512 -n 128`; server: `ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/bin/llama-server -m /models/nemotron/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf -md /models/drafters/mtp-NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf -ngl 99 -ngld 99 --spec-type tundra-suffix,draft-mtp` |
| Qwen4-35B-A3B (35B / 3B active) | UD-IQ4_XS + FITQ 2.0 `qwen4-1.75` (30,720 projections) | Threadripper PRO 3995WX, 64c, 440 GiB DDR4 (7/8 ch), `numactl --interleave=all` | 2x RTX A4000 16 GB, `sm_86` | pp512 530.48 | tg128 53.83 (41.35 HTTP + Tundra + DFlash, 17.96 GiB RSS) | bench: `GGML_C1_FITQ2_DIR=/models/fitq2/qwen4-1.75 numactl --interleave=all ./build-cuda/bin/llama-bench -m /models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -t 64 -ncmoe 99 -p 512 -n 128`; server: `GGML_C1_FITQ2_DIR=/models/fitq2/qwen4-1.75 numactl --interleave=all ./build-cuda/bin/llama-server -m /models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -t 64 -ncmoe 99 --spec-type tundra-suffix,draft-dflash` |
| NemoChonk-95B-A7B (95B / 7B active) | MXFP4_MOE (51.4 GiB) | Threadripper PRO 5975WX, 32c, 1.0 TiB 8-ch DDR4-3200 | 3x Intel Arc Pro B65 96 GiB VRAM, Xe2 SYCL | pp512 824.34 (`llama-bench`) | tg128 41.08 (`llama-bench`); 62.90 HTTP (+ Tundra-Suffix, 2.09 GiB RSS) | bench: `ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/bin/llama-bench -m /models/nemochonk/NemoChonk-Nano-95B-A7B-MXFP4.gguf -ngl 99 -p 512 -n 128`; server: `ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/bin/llama-server -m /models/nemochonk/NemoChonk-Nano-95B-A7B-MXFP4.gguf -ngl 99 --spec-type tundra-suffix` |

Commit `a1f5c0156` added planar Structure-of-Arrays (SoA) expert reordering for 4-bit `Q4_0` MoE tensors (`reorder_qw_q4_0_moe`). On Nemotron-3.5-Super-VL-120B across 3x Arc Pro B65, `llama-bench` `tg128` decode jumped from 13.30 to 31.03 tok/s (1.55x faster than Vulkan's 19.96 tok/s), `pp512` prefill hit 582.84 tok/s (2.23x Vulkan's 261.18 tok/s), and `llama-server` HTTP with `Tundra-Suffix` plus external MTP drafter (`-md`) reached 37.58 tok/s. Every model in the Xe2 SYCL matrix now beats Vulkan on both prefill and decode.

The 156.79 GiB Hy4.1 pack and the 202.22 GiB DeepSeek-V3.2 685B pack come from the 2026-12-25 sweep (rotated onto local NVMe and removed afterward): Hy4.1 hit 111.4 tok/s prefill at 512 tokens and 14.4 tok/s decode, while DeepSeek-V3.2 685B hit 43.5 tok/s prefill and 7.6 tok/s decode. `gpt2` carries a 1024-token context limit, OLMoE fails the tool-call JavaScript Object Notation (JSON) check, and DeepSeek-V3.2 685B fails that check on `tool_choice=auto` (it passes on `tool_choice=required`). All rows live in `docs/MODEL_BENCHMARK_MATRIX.md`.

Every benchmark row follows five rules:

1. Any before/after pair uses the same commit base, the same flags, and the same hardware.
2. Prefill and decode are reported separately from the engine's own timing lines.
3. Every tok/s figure includes its context or prompt length.
4. Raw `llama-bench` or server timing output stays in the evidence pack (`docs/EVIDENCE_PACK_TEMPLATE.md`).
5. Runs that fail a quality gate (perplexity or Kullback-Leibler Divergence (KLD)) stay in the table labeled as negative results.

---

## Documentation map

| Path | Contents |
|---|---|
| `docs/HARDWARE_BUYERS_GUIDE.md` | What fits on a 48 GB laptop; which CPU, board, RAM generation, and GPU to buy at each budget; TSME and BIOS traps; riser and PCIe gotchas. |
| `docs/MIXED_BIT_AND_FITQ_SIDECARS.md` | Sensitivity ranking, packing cold experts into FITQ 2.0 sidecar codes, running with sidecars, quality gates. |
| `docs/NVME_ENGRAM_STREAMING.md` | Preparing the NVMe device and running the engram streaming layer. |
| `docs/MODEL_BENCHMARK_MATRIX.md` | Full measured benchmark matrix (prefill, decode, VRAM, command per row). |
| `docs/EVIDENCE_PACK_TEMPLATE.md` | The bundle attached to measured results and upstream PRs. |
| `CONTRIBUTING.md` | Evidence-first rules for contributing under the OldGen Engine name. |
| `docs/COMMIT_CONVENTIONS.md` | Commit message style, Developer Certificate of Origin (DCO) `Signed-off-by:`, AI attribution trailers, copyright headers. |
| `docs/UPSTREAM_PLAYBOOK.md` | How a verified finding becomes a clean upstream PR, start to finish. |
| `.github/PULL_REQUEST_TEMPLATE.md` | PR description skeleton with upstream-specific checklists. |
| `THIRD_PARTY_PORTS.md` | Attribution and license for every upstream project this engine builds on. |
| `scripts/verify-public-hygiene.py` | Mechanical pre-publish gate run in CI on every push. |

---

## Identity, scope, and governance

The public engineering identity is OldGen Engine (`Doggo-Eng` at <https://github.com/Doggo-Eng/oldgen-engine>). Bug reports and questions go through GitHub Issues, and security reports go through GitHub Private Vulnerability Reporting under the repository's Security tab.

What belongs here:

- Bug fixes with a reproducible stack trace or a regression test, like Remote Procedure Call (RPC) lost-message deadlocks, loader schema or shape mismatches, and AMD Heterogeneous-compute Interface for Portability (HIP) build fixes.
- Validated hardware recipes and benchmark evidence packs recording the exact command, hardware, and commit base.
- Small, scoped feature or backend follow-ups that reuse existing code.

What stays out:

- Unverified fixes, speculative speedups without before/after numbers, and pure-agent ("AI-slop") PRs.
- Bundled multi-concern branches merging a model, a backend, the server, and a release tag in one PR.
- Busywork such as a single typo, isolated formatting, or a rename.
- Fleet ops secrets, internal IPs, internal hostnames, or private notes paths in public PR bodies. `scripts/verify-public-hygiene.py` checks this tree mechanically and CI runs it on every push.

Governance is simple: a human signs off before any public `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, or `gh issue create`. Automated agents may draft, analyze, and assemble evidence locally, but they never post publicly without explicit per-action approval. No PR leaves the project on theory, memory, or "it compiled"; see `CONTRIBUTING.md`.

### How a finding becomes an upstream PR

1. Capture the finding with the exact commit Secure Hash Algorithm (SHA), hardware, command, and output (or stack trace).
2. Search upstream issues, PRs, and discussions before writing code so you do not duplicate an active PR. The `#32187` and `#32205` contrast below shows why.
3. Choose between a discussion and a PR using `docs/UPSTREAM_PLAYBOOK.md`. Features, large refactors, new command-line interface (CLI) tools, and new quantization types need an issue or Request for Comments (RFC) first.
4. Assemble `docs/EVIDENCE_PACK_TEMPLATE.md` from real runs. If a gate fails, keep it as a negative result instead of opening a partial PR.
5. Keep one concern per PR and the smallest change that works. Follow `docs/COMMIT_CONVENTIONS.md` for DCO `Signed-off-by:` and for `Assisted-by:` versus `Co-authored-by:` per upstream.
6. Run the upstream self-review checks and a maintainer review pass before submitting.
7. Fill `.github/PULL_REQUEST_TEMPLATE.md`, strip internal details, get explicit maintainer approval, submit, and enable "Allow edits by maintainers".

---

## Lineage and lessons that shaped the rules

A Strix Halo (Radeon 8060S, 64 GB) vLLM / AMD Radeon Open Compute (ROCm) Activation-aware Weight Quantization (AWQ) run passed 5 of 6 registry gates and failed on speed: 10.9 tok/s against a 15.0 floor, MTP-AWQ down at 1.7 tok/s, and a Generalized Post-Training Quantization (GPTQ) variant that crashed at load with `zp shape mismatch`. We banked that negative evidence instead of shipping a partial recipe.

When an RPC pair deadlocked, we captured both endpoints' stacks (showing `tcp_recvmsg` on both ends) and correlated them with server Process IDs (PIDs), build SHA, and flags before blaming the driver stack. Evidence before blame is a project rule written into `CONTRIBUTING.md`.

Two prior upstream PRs against `ggml-org/llama.cpp` illustrate why we keep diffs small:

- PR `#32187` (`model: add Inkling 2`, stacked on `#25731`) closed unmerged on 2026-11-26. It spanned 35 commits and 76 files (`+7178/-119`), stacked on another PR, added a custom op instead of extending flash attention, and left `maintainer_can_modify: false`. Member PR `#32205` superseded it.
- PR `#32218` merged on 2026-11-24 (`33aeb17f8586`): 7 commits, 16 files, `+692/-74`, one scoped feature.

---

## License

MIT, see `LICENSE`. Third-party code and specifications are attributed in `THIRD_PARTY_PORTS.md` (`ggml` / `llama.cpp`, `ik_llama.cpp`, `expert-streaming-engine`, `buun-llama-cpp`, `fitq`, TensorFold FITQ 2.0, Tundra-Suffix / Strata / project-maya speculative helpers, and upstream GLM-5.4 support from `llama.cpp` PR #35707).

Contributions come in under the same MIT terms. DCO sign-off and attribution rules are in `docs/COMMIT_CONVENTIONS.md`.
