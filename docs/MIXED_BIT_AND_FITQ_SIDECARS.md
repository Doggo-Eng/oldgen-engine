# Mixed-bit experts and FITQ 2.0 sidecars

When a Mixture-of-Experts (MoE) model will not fit in Video RAM (VRAM) at full precision, OldGen Engine ranks each expert by sensitivity and packs the rarely used (cold) experts into FITQ 2.0 sidecar files beside the main GPT-Generated Unified Format (GGUF) file.

The FITQ sidecar format comes from `Morrowmake/fitq` (Apache-2.0 code, CC BY 4.0 spec), and the FITQ 2.0 decoder plus golden fixtures come from `ashhart/TensorFold` pull request (PR) #11425 (Apache-2.0). See `THIRD_PARTY_PORTS.md` for notice obligations.

> Command-line interface (CLI) note: the flags below match this draft build. Run `llama-server --help` on your binary for the authoritative flag list.

---

## 1. The idea in one page

A MoE model stores many expert sub-networks per layer, yet each token only touches a handful of them. On real models, a small slice of experts handles most of the traffic.

We exploit that in two steps. First, sensitivity ranking scores every expert by how much output quality (measured as Kullback-Leibler Divergence (KLD)) drops when its weights lose precision. Sensitivity spans roughly three orders of magnitude across experts, and the ranking stays stable once your calibration text is halfway decent.

Second, high-sensitivity (hot) experts keep high-precision rows in the main GGUF while low-sensitivity (cold) experts get repacked at lower bit widths into a FITQ sidecar beside it. At runtime, cold rows load from the sidecar on demand, either from host RAM or straight off a Non-Volatile Memory Express (NVMe) drive (`docs/NVME_ENGRAM_STREAMING.md`). The hot path stays fast and sharp while the cold tail shrinks.

## 2. FITQ 2.0 container and code table

When you pack a model, five details of the FITQ 2.0 container matter:

- The container is `fitq_manifest.json` (`version: 2`, `tile_order: "input_major"`) plus aligned `.safetensors` shards carrying Secure Hash Algorithm 256 (SHA-256) digests.
- The code table holds 16 entries: 15 packed trellis codes (`fq0p5`, `fq0p75`, `fq1`, `fq1p25`, `fq1p5`, `fq1p75`, `fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4`, `fq4p5`, `fq5`, `fq5p5`, `fq6`) plus `plain8` for 8-bit rows. One expert can sit at `fq1p75` while its neighbor sits at `fq3p5`.
- Matrices store 16x16 tiles in `[K/16, N/16, W]` order, `4 * W` bytes per tile, with a 32-bit floating-point (FP32) `s_row` scale per row.
- MoE expert matrices carry two-sided Fast Walsh-Hadamard Transform (FWHT) rotation (`rot_in = 128`, `rot_out = 1 | 128`) and Least Significant Bit (LSB)-first sign streams (`sign_in`, `out_signs`). A decoder that drops `rot_out` returns numbers that look plausible and are quietly wrong.
- Codes `fq0p5` through `fq4p5` decode to `q_max <= 57`, so x86 Advanced Vector Extensions 2 (AVX2) `vpmaddubsw` and Compute Unified Device Architecture (CUDA) `__dp4a` consume the signed bytes directly with no high-bit split. Only `fq5` and `fq6` need that split.

Test any reader against `zig/tests/fixtures/fitq2_golden/mixed16/` in `ashhart/TensorFold`, using `zig/src/core/fitq2.zig` as the normative decoder.

## 3. What you need

Gather a MoE GGUF (or sharded model-package directory; see `--shard` below), a sensitivity ranking (section 4), disk space beside the model for the sidecar shards, and a FITQ 2.0 reader verified against the `mixed16` fixture. Always verify the reader before burning a night packing a 280 GB model.

## 4. Build a sensitivity ranking

1. Build a plain-text calibration corpus. A few thousand short-to-medium lines of real domain text beat generic Wikipedia filler.
2. Measure per-expert KLD drift as each expert's rows are downgraded:

   ```sh
   llama-perplexity -m model.gguf --rank-sensitivity corpus.txt \
       --rank-out model.sensitivity.json
   ```

3. Inspect the JavaScript Object Notation (JSON) output before trusting it. A good candidate for mixed-bit packing shows a long low-sensitivity tail. If every expert scores equally sensitive, keep more experts hot instead of forcing aggressive compression.

## 5. Pack cold experts into FITQ 2.0 sidecars

1. Pick your cut line from the ranking. Experts above the hot percentile stay in the main GGUF; the rest get repacked.
2. Run the packer:

   ```sh
   python3 tools/fitq_sidecar.py --model model.gguf \
       --sensitivity model.sensitivity.json \
       --hot-percentile 80 \
       --out model.fitq2
   ```

   This writes `fitq_manifest.json` and aligned `.safetensors` shards under `model.fitq2`, recording a SHA-256 digest per shard.
3. The packer leaves the main GGUF untouched. Keep the GGUF and sidecar directory together wherever you move or distribute them.

## 6. Run with sidecars (runtime path in `og-unified`)

`FITQ 2.0` sidecars mount inside `llama-server` and `llama-bench` via `GGML_C1_FITQ2_DIR` (`ggml/src/ggml-cpu/c1-fitq2-moe.{h,cpp}`). Pass one or more colon-separated directories (`<dir1>[:<dir2>...]`) for full-model packs (`fq1p75`, `fq2p75`) or sparse hot-expert packs (`fq2p5`). When both `GGML_C1_FITQ2_DIR` and `GGML_C1_MIXED_TABLE` (OldGen's mixed-bit sidecar table format, `OG33MIX1`) are set, OldGen's multi-channel CPU MoE engine (`C1`) checks `FITQ 2.0` first and falls back per expert to `OG33MIX1`.

Three runtime details keep memory and decode speed honest:

- Superseded base-GGUF expert pages drop immediately with `MADV_DONTNEED` (a Linux hint letting the kernel reclaim unused pages) after the sidecar mounts, while non-superseded tensors like `engram.*` stay warm via `POSIX_MADV_WILLNEED`. On the 474 GiB DeepSeek-V4.1-Flash-1214 model with a 1.95 bits per weight (bpW) sidecar, Resident Set Size (RSS, the actual system RAM held by the process) drops to 69.8 GiB.
- Input FWHT/`A8` rotation buffers are cached per call without locks, avoiding mutex contention across 64 cores.
- Speculative verification uses a single-DDR4-read multi-token matrix-multiply (GEMM) kernel (`c1_mixed_gemm_1xN`, `mr <= 8`) for `IQ2_XXS`, `IQ3_XXS`, `IQ1_S`, and `Q4_K`. On AMD Zen 1 and Zen 2 (`__znver1__`/`__znver2__`), the engine skips microcoded `PDEP` on `IQ1_S`/`IQ1_M`. On a Threadripper PRO 3995WX (Zen 2, 7 of 8 DDR4 channels active during the 2026-12-28 rerun), that raised prefill 5.05x and `1.95 bpW` decode 2.3x.

```sh
# Full-model FITQ 2.0 sidecar on CPU MoE (Qwen4-35B-A3B, 30,720 projections):
# -ncmoe 99 keeps all MoE layers in system RAM rather than GPU VRAM.
GGML_C1_FITQ2_DIR=/models/fitq2/qwen4-1.75 \
  numactl --interleave=all ./build-cuda/bin/llama-bench \
  -m /models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -t 64 -ncmoe 99 -p 512 -n 128

# Simultaneous OG33MIX1 + FITQ 2.0 hot-expert pack with Tundra-Suffix + DSpark:
# -cmoe is the llama-server shorthand to keep MoE layers on CPU.
GGML_C1_MIXED_TABLE=/models/ds1214/mixed195.table \
GGML_C1_FITQ2_DIR=/models/fitq2/ds1214-l04-fq2p5 \
  numactl --interleave=all ./build-cuda/bin/llama-server \
  -m /models/ds1214/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf \
  -t 64 -ngl 99 -cmoe --spec-type tundra-suffix,draft-dspark
```

Measured proofs on `og-unified` (`235c5eaa1..a1f5c0156`, Threadripper PRO 3995WX, 2x RTX A4000 16 GB, 440 GiB / 7 of 8 DDR4 channels active):

- Qwen4-35B-A3B with `qwen4-1.75` (30,720 bound 1.75-bit projections) hit 53.83 tokens per second (tok/s) `tg128` (`pp512 = 530.48`) in `llama-bench` and 41.35 tok/s over HTTP with `Tundra-Suffix + DFlash` at 17.96 GiB RSS (46,800 128-row tile dispatches).
- DeepSeek-V4.1-Flash-1214 with `1.95 bpW` `OG33MIX1` plus `ds1214-l04-fq2p5` and `Tundra-Suffix + DSpark` moved from 8.95 tok/s NoSpec to 25.01-25.31 tok/s (`pp = 83.80 tok/s`, 86.0% acceptance `160/186`, 69.8 GiB RSS). The `2.45 bpW` pack ran at 20.74 tok/s (86.4 GiB RSS).
- GLM-5.4-chonk (754B, 233 GiB `IQ2_XS`) with GPU-encoded `glm54-l03-fq2p5` (32 experts / 96 matrices encoded in 84.92 s on 2x RTX A4000, Mean Squared Error `mse = 1.74e-5`, cosine similarity `cos = 0.9502`, 10,080 tile dispatches) ran at 1.72 tok/s `tg64`.

Earlier draft CLI forms (`--fitq`, `--shard`) remain in the source notes; check `llama-server --help` for the exact flags built into your binary. On multi-node Non-Uniform Memory Access (NUMA) systems, keep `numactl --interleave=all`. On pre-AVX2 hosts, `--ddr3-gpu-stream` flips on automatically. On Ada (`sm_89`) cards with 24 MiB or more of L2 cache, set the L2 persisting-cache window.

## 7. Quality gates before you trust a packed model

Run the same checks you would for any quantization change, on identical hardware and commit base: decode the `mixed16` golden fixture with zero differences against the reference, measure perplexity and KLD against the unpacked baseline with sidecars on and off, and run a generation smoke test in the model's own task format. The engine rejects non-finite outputs and missing stats.

If a gate fails, raise the hot percentile so more experts stay hot, repack, and retest. The ranking names the exact layer and expert to promote next, so you are iterating on data rather than guessing.

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Sidecar ignored at load | `--fitq` or `GGML_C1_FITQ2_DIR` path wrong, or manifest not beside its shards | Check the load log line naming the sidecar; use absolute paths. |
| Decoded output is subtly wrong, KLD barely moved | Reader skipped `rot_out` or the sign streams (classic FITQ 2.0 bug) | Run the `mixed16` fixture; if non-zero, fix the reader before touching the pack. |
| KLD blew up against baseline | Hot percentile too aggressive | Raise the percentile, repack, retest. |
| Slow cold-expert fetches | Sidecar on a slow disk or bypassing direct I/O (`O_DIRECT`) | Move the sidecar to NVMe; see the NVMe streaming guide. |
| Out of host memory | Too many experts marked hot for your RAM | Lower the percentile or add RAM. |
