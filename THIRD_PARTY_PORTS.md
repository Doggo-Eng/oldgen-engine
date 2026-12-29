# Third-party ports and attribution

OldGen Engine builds on `ggml` and `llama.cpp`, carrying ported code, kernels, and one file-format spec from the upstream projects below. This file tracks what came from where, under which license, and what notice obligations travel with each port.

Three rules govern the tree:

- Upstream code keeps its original license and copyright notices. The root `LICENSE` (MIT) covers only original OldGen Engine additions.
- We distribute under MIT (`outbound = inbound`), so no copyleft-licensed code enters the source tree.
- Upstream copyright holder names stay exactly as those upstream `LICENSE` files record them.

## Summary

| Upstream | License | What OldGen Engine takes from it |
|---|---|---|
| `ggml-org/llama.cpp` (`ggml`) | MIT | Base engine: GPT-Generated Unified Format (GGUF) loading, quantized matrix-vector math (GEMV), matrix-multiply math (GEMM), server, backends, and GLM-5.4 (`glm_loop`) support from pull request (PR) #35707. |
| `ikawrakow/ik_llama.cpp` | MIT | Quantization-kernel ideas and CPU matrix-multiply optimizations adapted into the mixed-bit expert path. |
| `xero00000/expert-streaming-engine` (ESE v2.8.1) | MIT | Zero-Sync Least Frequently Used / Segmented Least Recently Used (LFU-SLRU) GPU expert cache and Compute Unified Device Architecture (CUDA) Virtual Memory Management (VMM) scratch reclamation for cold-expert streaming. |
| `spiritbuun/buun-llama-cpp` | MIT | Mixture-of-Experts (MoE) serving and sharded-model handling folded into the launch path. |
| `Morrowmake/fitq` | Apache-2.0 (code) + Creative Commons Attribution 4.0 (CC BY 4.0) (spec) | FITQ sidecar format, v1.0 spec text, and the FITQ 2.0 code table. |
| `ashhart/TensorFold` | Apache-2.0 | Normative FITQ 2.0 decoder, code tables, and golden fixtures (PR #11425). |
| `Tundra-Suffix` / `Strata` (`Tundra v0.1.0` / `Strata 0.2.43` / `project-maya v1.1.17`) | MIT (with `Tundra-Suffix` noted as permissive) | Online suffix-tree speculative drafter using zero extra Video RAM (VRAM) (`common/tundra-suffix-drafter.{h,cpp}`) and workstation MoE cache-floor gate (`src/tundra-cache-floor.h`), crediting Alexey Fateev (`@superalesha`), `Niko1221` and Strata contributors, and Peasant Smith (`mw00`). |

---

## 1. `ggml` / `llama.cpp` (`ggml-org/llama.cpp`), MIT

Upstream: <https://github.com/ggml-org/llama.cpp> (MIT; copyright belongs to Georgi Gerganov and the `ggml` / `llama.cpp` authors as recorded in the upstream `LICENSE`).

OldGen Engine is a downstream fork of `llama.cpp`. The GGUF loader, the `ggml` tensor library, quantization types, the `llama-bench` / `llama-perplexity` / `llama-server` binaries, and the CPU, CUDA, Vulkan, and Intel `ggml-sycl` (SYCL cross-vendor GPU programming) backends all originate upstream. We credit Georgi Gerganov, the `ggml` / `llama.cpp` contributors, and the upstream Intel `ggml-sycl` contributors for that foundation.

GLM-5.4 support (`model_type: glm_loop`, a 2-cycle weight-shared loop transformer) arrives through upstream PR <https://github.com/ggml-org/llama.cpp/pull/35707> authored by Nikita, merged as commit `800edf7afb` under MIT. That work is upstream, not an OldGen Engine addition. Upstream speculative-decoding and DeepSeek-V4.1 paths (`DFlash`, `DFlash2`, `DSpark`, `DeepSeek-V4.1`) also build on contributions from Ruixiang Wang, Aman Gupta, Piotr Wilkin (`ilintar`), and Xuan-Son Nguyen.

We preserve the upstream MIT copyright and permission notice in distributed source trees, label our own changes clearly so they are never confused with upstream work, and use upstream names only to describe provenance and compatibility. No endorsement is implied.

## 2. `ik_llama.cpp` (`ikawrakow/ik_llama.cpp`), MIT

Upstream: <https://github.com/ikawrakow/ik_llama.cpp>, by Iwan Kawrakow (`ikawrakow`), under MIT.

The mixed-bit expert path adapts low-bit expert-row dot products and cache-friendly weight layout ideas from `ik_llama.cpp`. Ported kernel files retain upstream MIT notice lines where present; where a routine is a rewrite rather than a copy, this file is the attribution of record.

## 3. `expert-streaming-engine` (`xero00000/expert-streaming-engine`), MIT, v2.8.1

Upstream: <https://github.com/xero00000/expert-streaming-engine> (MIT), audited at commit `0fea006892f759d1e66fecb180da3a8097a108de`, tag v2.8.1.

Cold MoE weights live in host memory or on Peripheral Component Interconnect Express (PCIe) devices, and compressed expert slices stream to the GPU instead of parking whole experts in VRAM. Both the cold-expert PCIe path and the Non-Volatile Memory Express (NVMe) engram streaming layer follow that design.

Two subsystems are ported at the Application Programming Interface (API) level:

- The Zero-Sync LFU-SLRU GPU expert cache uses a one-warp CUDA-graph resolve kernel for lookup and eviction without a host round trip, plus an eight-Cooperative Thread Array (CTA) auxiliary stream gathering slices through Unified Virtual Addressing (UVA).
- CUDA VMM scratch reclamation (`--auto-vram`) frees the post-prefill scratch window through the virtual memory manager instead of copying it back over PCIe.

We keep the upstream MIT notice in ported streaming components and credit the streaming design upstream here and in source headers.

## 4. `buun-llama-cpp` (`spiritbuun/buun-llama-cpp`), MIT

Upstream: <https://github.com/spiritbuun/buun-llama-cpp> (MIT).

MoE serving and multi-shard GGUF handling improvements fold into the launch path, and the `--shard` model-package loading style traces back to this work. Ported components keep the upstream MIT notice.

## 5. `fitq` (`Morrowmake/fitq`), Apache-2.0 (code) + CC BY 4.0 (spec)

Upstream: <https://github.com/Morrowmake/fitq>, by Morrowmake / Mia-AiLab. Code is Apache-2.0 (with upstream `LICENSE` and `NOTICE`, copyright 2026 Morrowmake / Mia-AiLab); specification text `FORMAT.md` is CC BY 4.0. Public reference shards: `Qwen4-35B-A3B-FITQ2`.

The FITQ sidecar format (`docs/MIXED_BIT_AND_FITQ_SIDECARS.md`) uses `fitq_manifest.json` (`version: 2`, `tile_order: "input_major"`) plus aligned `.safetensors` shards carrying Secure Hash Algorithm 256 (SHA-256) digests. Its code table has 16 entries: 15 packed trellis codes from `fq0p5` (0.50 bits per weight (bpW)) through `fq6`, plus `plain8` for 8-bit rows. Codes `fq0p5..fq4p5` decode to `q_max <= 57`, allowing Advanced Vector Extensions 2 (AVX2) `vpmaddubsw` and CUDA `__dp4a` to consume signed bytes directly without a high-bit split. Matrices are stored as 16x16 tiles (`[K/16, N/16, W]`), decoded with a 32-bit floating-point (FP32) `s_row` scale and optional two-sided Fast Walsh-Hadamard Transform (FWHT) rotation (`rot_in = 128`, `rot_out = 1 | 128`) with Least Significant Bit (LSB)-first sign streams.

Apache-2.0 code files keep `SPDX-License-Identifier: Apache-2.0`, the upstream copyright line, and the Apache-2.0 `NOTICE` and appendix text. Spec text is quoted or linked as "FITQ specification, `Morrowmake/fitq`, CC BY 4.0" and is never relicensed here. Apache-2.0 stays marked separately and is compatible with distributing the MIT-licensed project as a whole.

## 6. FITQ 2.0 decoder and golden fixtures (`ashhart/TensorFold`), Apache-2.0

Upstream: <https://github.com/ashhart/TensorFold>, PR <https://github.com/ashhart/TensorFold/pull/11425> by `cantkow`, merge commit `ece48e23341a` (Apache-2.0).

`zig/src/core/fitq2.zig` and `zig/src/core/fitq2_codes.zig` are the normative decoder and code table; `zig/tests/fixtures/fitq2_golden/mixed16/` is the binary conformance fixture our `FITQ 2.0` reader tests against. Having that public Apache-2.0 fixture lets us verify bit-exact conformance instead of reverse-engineering the format from checkpoints. The Apache-2.0 notice and copyright travel with any copied fixture or code table, and the fixture remains under its own `LICENSE`, not MIT.

## 7. `Tundra-Suffix` / `Strata` (`Tundra v0.1.0` / `Strata 0.2.43`), MIT

Source headers in `common/tundra-suffix-drafter.{h,cpp}` and `src/tundra-cache-floor.h` credit three MIT upstreams:

- Alexey Fateev (`@superalesha`), <https://github.com/alesha-pro/Tundra> (`Tundra v0.1.0`, MIT, `Copyright (c) 2026 Alexey Fateev`).
- `Niko1221` and Strata contributors, <https://github.com/Niko1221/Strata> (`Strata 0.2.43`, commit `5a390ff9c`, MIT, `Copyright (c) 2026 Niko1221 and Strata contributors`).
- Peasant Smith (`mw00`), <https://github.com/mw00/project-maya> (`project-maya v1.1.17`, MIT), noted in Tundra's `downstream/pr_harvest/cache_floor.hpp`.

Carried components are `common/tundra-suffix-drafter.{h,cpp}` (`--spec-type tundra-suffix`, an 8-way `3/6-gram` online suffix-tree and degree-2 polynomial progression drafter using zero extra VRAM with a `< 0.25` `SilenceTracker` gate) and `src/tundra-cache-floor.h` (`TUNDRA_CACHE_FLOOR`, enabling decode `moe_cache` only when VRAM surplus covers at least 35% of host MoE weights on 24+ core hosts). `Tundra-Suffix` chains ahead of neural block drafters (`DSpark`, `DFlash`, Multi-Token Prediction (MTP)) with automatic parse-time draft horizon sizing (8 chained, 12 standalone, 16 `DFlash`, 5 `DSpark`). Original MIT notices remain in the source headers.

## 8. Research, quantization, and checkpoint acknowledgments

We copied no source code from the projects below, and credit them here for the methods, quantizations, and public checkpoints evaluated in our benchmarks:

- Z-Lab (`z-lab/dflash`) for the DFlash block diffusion speculative decoding method that `Tundra-Suffix` chains ahead of (`DFlash` / `DSpark`).
- `ISTA-DASLab` and `TJM8874` for public `GSQ-RCO`, `DFlash-2`, and `DSpark` checkpoints in the benchmark matrix.
- Unsloth (`unslothai`) for `UD-*` Dynamic 2.0 GGUF quantizations across the suite.
- DeepSeek-AI for the `Engram` conditional-memory and MTP architectures targeted by host-tiering and speculative paths.

---

## Trademarks

NVIDIA, AMD, Intel, and their product names in `docs/HARDWARE_BUYERS_GUIDE.md` are trademarks of their respective owners. This project is not affiliated with, endorsed by, or sponsored by any hardware vendor.

## License of this file

This attribution file is part of OldGen Engine and is distributed under the project's MIT license (see `LICENSE`). Descriptions of upstream licenses are informational; the upstream licenses themselves govern upstream material.
