# Third-Party Open-Source Ports & Attribution (`OldGen Engine`)

All third-party algorithms and microkernels incorporated into `OldGen Engine` are cleanly permissively licensed (**MIT** or **Apache-2.0**, zero copyleft/AGPL/GPL).

## 1. `ggml-org/llama.cpp` (MIT License)
- Base runtime, GGUF loader, `ggml` backends (`ggml-cpu`, `ggml-cuda`, `ggml-vulkan`, `ggml-sycl`), speculative decoding framework (`common/speculative.cpp`, `draft-mtp`, `draft-dflash`, `draft-dspark`, `draft-eagle3`).

## 2. `alesha-pro/Tundra` (`v0.1.0`, MIT License) & `Niko1221/Strata` (`0.2.43`, MIT License)
- **Authors:** Alexey Fateev (`@superalesha`, `https://github.com/alesha-pro/Tundra`) and Niko1221 (`https://github.com/Niko1221/Strata`), incorporating `mw00/project-maya` (`v1.1.17`, MIT, Peasant Smith).
- **Ported Components (MIT):**
  - `common/tundra-suffix-drafter.{h,cpp}` (`--spec-type tundra-suffix`): 8-way `3-gram + 6-gram` open-addressing token suffix table with forward-cursor proximity re-lock, degree `0..2` finite-difference polynomial `numeric_progression_draft` column predictor, and MoE-safe `<0.25` `SilenceTracker` yield gate (adapted from `engine/src/spec/suffix_drafter.cpp`).
  - `src/tundra-cache-floor.h`: Mandatory post-cache VRAM floor and auto-sizing rule (`compute_auto_moe_cache_bytes` / `shrink_allowed`) preventing GPU expert-cache allocation from starving prefill/KV `graph_reserve` buffers (adapted from `downstream/pr_harvest/cache_floor.hpp`).

## 3. `xero00000/llama.cpp-ese` (`ESE v2.8.1` / `v2.12.2`, MIT License)
- **Author:** `xero00000` (`https://github.com/xero00000/llama.cpp-ese`).
- **Ported Components (MIT):**
  - `ggml/src/ggml-cuda/ese-port.{cu,cuh}` & `src/llama-moe-cache.cpp`: GPU LFU-SLRU MoE expert cache, `ese_count_ubatch` 1-warp shared-atomic device routing histogram, CUDA VMM `cuMemUnmap` zero-PCIe prefill scratch reclaim (`ese_vmm_slab`), and time-budgeted Zipf hybrid CPU+GPU prefill split (`ese_prefill_cpu_share`).

## 4. `unprintable123/FITQ` (`FITQ 2.0`, Apache-2.0 License)
- **Author:** `unprintable123` (`https://github.com/unprintable123/FITQ`, commit `4e562e6`).
- **Ported Components (Apache-2.0):**
  - `third_party/fitq/` (`fitq2_cpu_avx2.c`, `fitq2_cuda.cu`, `fitq2_sidecar.c`): 16-code (`fq0p5..fq6`) mixed-precision sub-byte to 6-bit MoE expert quantization format, AVX2 nibble/RANS unpackers, and CUDA `dp4a`/`mma` kernels.

## 5. `buun-ch/buun-llama-cpp` (`glm-loop` Architecture, MIT License)
- **Author:** `buun-ch` (`https://github.com/buun-ch/buun-llama-cpp`).
- **Ported Components (MIT):**
  - `src/models/glm-loop.cpp`: `GLM-5.4` looped MLA + MoE + `NextN` dense-MLA tail architecture graph builder.
