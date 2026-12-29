# Hardware buyer's guide

Practical buying advice for running 30B to 2.8T open models on laptops, desktops, and secondhand workstations. Every pick below traces back to real hardware runs with measured tokens per second (tok/s), pass/fail gates, and the exact Basic Input/Output System (BIOS) and operating system settings used. When a number applies to only one platform, the text says so.

Run `python3 scripts/oldgen-preflight.py --model <path>` before shopping or compiling. It reads your CPU Instruction Set Architecture (ISA), chiplet and Non-Uniform Memory Access (NUMA) layout, memory encryption state, GPU family, and Peripheral Component Interconnect Express (PCIe) link, then prints the build and launch command for that machine.

---

## 1. The short version

| Budget | What to buy | Why |
|---|---|---|
| Already own a 48 GB laptop (44.7 GiB usable) | Keep it and start with a 35B-class model (~30 GiB) | Section 1a covers what fits with OS headroom and what needs sidecars or Non-Volatile Memory Express (NVMe) streaming. |
| Already own a 64 GB desktop (59.6 GiB usable) | Keep it; 95B fits tightly (~8.2 GiB left) | Pairing 64 GB RAM with 96 GiB Video RAM (VRAM) holds the 671B `1.95` bits per weight (bpW) sidecar at 38.9-40.1 GiB demand-paged active Resident Set Size (RSS, actual system RAM held). |
| ~$600-900, CPU first | Used sWRX8 4-chiplet Threadripper Pro + 256 GB DDR4 | Best tok/s per dollar for big Mixture-of-Experts (MoE) models across 8 memory channels. |
| ~$1200+, CPU + GPU | Same board, plus a $120 Tesla P40 or a $250 Arc B580 / RTX 3060 | The GPU handles MoE matrix-vector math (GEMV) while the CPU streams cold experts. |
| ~$2000-3000 | 2x RTX A4000 (16 GB each) or 1-3x Arc Pro B65 (32 GB each) + big DDR4 board | Attention and hot experts sit in VRAM (up to 96 GiB across 3x B65); cold experts run on CPU. |
| $4000+ | 2x RTX A6000 (48 GB each) or Ada | 96 GB VRAM total lets most experts stay on GPU so streaming becomes rare. |
| Legacy, near-free | 8-channel DDR3 Xeon E5 v2 box | Runs 30B+ models at usable speed through the DDR3 cold-expert path. |

---

## 1a. Starting on a 48 GB laptop (or a 32-64 GB desktop)

You do not need a dual-socket server or three workstation GPUs to get started. That said, binary GiB math matters when you are close to the ceiling: 48 GB is 44.70 GiB, and 64 GB is 59.60 GiB.

- On a 48 GB laptop, 35B-class MoE models around 30 GiB (`Qwen4-35B-A3B` at 29.8 GiB) fit directly in memory with room left for your OS, browser, and prompt context. Published 95B `NemoChonk-95B-A7B` packs (`49.7-51.4 GiB`) do not fit in 48 GB.
- On a 64 GB desktop, those 95B packs fit tightly (`51.4 GiB` leaves roughly `8.2 GiB` inside `59.6 GiB` for the OS and context). Pairing 64 GB of system RAM with 96 GiB of VRAM runs the 671B DeepSeek-V4.1-Flash-1214 `1.95 bpW` sidecar at 38.9-40.1 GiB demand-paged active RSS.
- Sizing guidance for 120B-235B MoE models on 48 GB laptops: use a FITQ 2.0 or OldGen mixed-bit sidecar format (`OG33MIX1`) sidecar at 1.75-2.45 bpW (`docs/MIXED_BIT_AND_FITQ_SIDECARS.md`) to shrink rarely used cold experts while keeping hot experts sharp. We have not yet logged a measured 48 GB laptop benchmark row for 120B-235B, so treat this as sizing guidance rather than a speed claim.
- For models much bigger than your RAM, keep only the hot working set in memory and stream cold experts in 4 KB blocks from a local NVMe solid-state drive (`docs/NVME_ENGRAM_STREAMING.md`).

On a 48 GB machine, leave 8-12 GB for the operating system, browser, and prompt context buffer, and size the model (or hot working set plus sidecar) inside the remaining 36-40 GB.

---

## 2. CPU and memory channels: Threadripper Pro (sWRX8) tiers

The AMD sWRX8 CPU socket (used on WRX80 motherboards) is the reference platform here because it wires up an 8-channel DDR4 memory bus (204.8 GB/s theoretical peak at DDR4-3200). Two things decide how much of that bus reaches your MoE decode loop: how many RAM channels you populate, and how many Core Complex Dies (CCDs, AMD's CPU core chiplets) pull from them.

On Zen 2 and Zen 3 Threadripper Pro chips, each CCD gets one GMI2 Infinity Fabric read link (32 bytes per cycle at fabric clock (FCLK)) into the central I/O die. Filling all 8 memory slots does not give a 2-CCD or 4-CCD CPU full 8-channel read speed, because the chiplets run out of fabric links before the Dual In-line Memory Modules (DIMMs) run out of bandwidth:

- 2-CCD parts (3945WX, 5955WX, 16 cores) top out around 65-75 GB/s of sustained host-RAM reads, under half of an 8-channel DDR4 bus. They work fine for 30B-100B models or GPU-heavy splits, but 600B+ CPU-resident MoE layers hit that wall immediately.
- 4-CCD parts (3975WX, 5975WX, 24 to 32 cores) hit the price-to-performance sweet spot on used sWRX8 boards at roughly 120-130 GB/s (about 62% of an 8-channel DDR4-3200 bus). Pair a 5975WX with 96 GiB of GPU VRAM so the cards hold 21 of 40 compressed MoE layers on 671B DeepSeek-V4.1-Flash-1214 via direct `OG33MIX1` SYCL (the cross-vendor GPU programming layer used for Intel Arc cards) VRAM offload, and decode hits 20.46 tok/s at 38.9 GiB active host RSS. Leaving 31 of 40 layers on the 4-CCD CPU drops that same 8-channel box to 15.89 tok/s.
- 8-CCD parts (3995WX, 5995WX, 64 cores) wire up all eight GMI2 read links and saturate the 8-channel bus (about 170-195 GB/s sustained). Even with 7 of 8 populated channels, Transparent Secure Memory Encryption (TSME) locked on, and only 32 GiB of GPU VRAM, an 8-CCD 3995WX still hit 25.31 tok/s on the same 671B `1.95 bpW` model. A Zen 3 5995WX on all 8 channels with TSME off adds faster Instructions Per Clock (IPC) and 1-cycle hardware Bit Manipulation Instruction Set 2 (BMI2) `PDEP`.

Below the CCD ceiling, channel count scales nearly linearly. Dropping from 8 populated channels to 7 costs 12.5% of peak bandwidth and breaks clean 8-way interleaving across NUMA nodes; dropping to 4 channels cuts host MoE decode roughly in half (90-100 GB/s ceiling even on an 8-CCD chip). Buy eight matched DIMMs (one per channel, `A1` through `H1` on most WRX80 boards) before paying extra for higher memory clocks.

BIOS and OS settings worth checking on these boards:

- Run DDR4-3200 or DDR4-3600 at 1:1 with FCLK on Zen 2 and Zen 3. Pushing past 1:1 decouples FCLK, and the latency penalty eats the raw MT/s bump.
- Run `dmidecode -t memory` or `oldgen-preflight.py` after every DIMM swap to confirm all 8 channels trained. Four-rank (`4Rx4` Load-Reduced DIMM (LRDIMM) / Registered DIMM (RDIMM)) and two-rank (`2Rx4`) DIMMs pace differently under interleaved gather reads, so keep rank geometries matched across channels.
- Older `IQ1_S`/`IQ1_M` decoders that call `_pdep_u64` crawl on Zen 1 and Zen 2 CPUs (3975WX, 3995WX) because `PDEP` is microcoded there. `og-unified` (`>= 235c5eaa1`) disables `PDEP` on `__znver1__`/`__znver2__`, which raised prefill 5.05x and `1.95 bpW` decode 2.3x on a 3995WX.
- Allocate 2 MB HugePages before long runs: check `HugePages_Total` in `/proc/meminfo` and set `sysctl vm.nr_hugepages=<n>`.
- On 2-node or 4-node splits (NPS2 or NPS4), launch under `numactl --interleave=all` so streamed expert slices spread evenly across memory controllers instead of piling onto one node.

## 3. Memory encryption (TSME) costs 15-25 percent

AMD Transparent Secure Memory Encryption (TSME) is a BIOS-controlled memory encryption mode. Every memory read and write pays the encryption tax, and Linux cannot turn it off at runtime.

Lenovo WRX80 boards (the P620 and its siblings) ship with TSME locked on and no BIOS toggle to disable it. On streaming-heavy MoE workloads, that tax has measured 15-25% of decode throughput compared with the same silicon on a board where TSME is off. ASUS and ASRock WRX80 boards let you toggle TSME off (`TSME=OFF`, and leave Secure Memory Encryption (SMEE) off where offered).

`oldgen-preflight.py` reports `tsme_state=ON`, `tsme_state=ON_PRESUMED_LENOVO_LOCKED`, `tsme_state=OFF`, or `UNKNOWN` along with the evidence source. If you are shopping used WRX80 boards at similar prices, skip the locked Lenovo.

## 4. The legacy line: 8-channel DDR3 Xeon E5 v2

Do not throw out dual-socket Xeon E5 v2 (Ivy Bridge-EP) servers yet. They bring 8 or more DDR3 channels on CPUs built before Advanced Vector Extensions 2 (AVX2), which is what the engine's DDR3 cold-expert path targets.

Because those cores are too slow for MoE GEMV, the engine detects the pre-AVX2 state and ships the expert math to the GPU. The old CPU cores just copy compressed slices for active experts over PCIe Gen 3 (PCIe 3.0). Two sockets of DDR3 still move 80-90 GB/s total even though per-core vector math runs roughly 3x slower than Zen 3.

On DDR3, PCIe bites before RAM does. One PCIe 3.0 x16 slot gives about 12.5 GB/s per direction, so a single Tesla P40 on one socket hits the link ceiling before filling VRAM. Keep cards in CPU-attached x16 slots, skip PLX bridge risers, and prefer two cheap cards on separate root ports over one behind a switch. Continuous Integration (CI) runs the DDR3 self-test under `qemu-x86_64 -cpu IvyBridge` and fails on any illegal instruction (`SIGILL`).

Pair an E5 v2 box with a $120 Pascal card and 4x or 8x 8 GB DDR3-1600/1866 registered DIMMs (more channels beat faster clocks). DDR4 Xeon E5 v3/v4 (Haswell/Broadwell-EP) adds AVX2 so the CPU can run GEMV directly at DDR4 bandwidth. Between the two, E5 v2 plus a $120 GPU usually costs less, while E5 v3/v4 is simpler and quieter because it runs without a GPU.

## 5. GPU pairings

The GPU handles mixed-bit dequantization and matrix math for hot experts, while the CPU or an NVMe stream feeds cold experts over PCIe. Raw VRAM size matters less than memory bandwidth, slot placement, and driver stability.

| GPU | ~Street price | Compute capability | Verdict |
|---|---|---|---|
| Tesla P40 (Pascal) | $120 | `sm_61` (6.1) | Best $/GB (24 GB); integer dot-product (`dp4a`) path; needs passive-cooling care. Default legacy pick. |
| GTX 1080 Ti (Pascal) | ~$150-200 used | `sm_61` | Same `dp4a` path, 11 GB, active cooling. |
| RTX 3060 12 GB | ~$250 | `sm_86` (8.6) | Cheap, quiet, 12 GB; a solid first GPU. |
| Arc B580 | ~$250 | Intel Xe2 | Verified SYCL build (`oneAPI 2026.3.0`, Level-Zero V2); good memory bandwidth for the class. |
| RTX A4000, 2x | ~$550-650 each | `sm_86` | 16 GB each, compact, blower cooling; our 2x workhorse pair. |
| Arc Pro B65 | ~$600-700 | Intel Xe2 | 32 GB VRAM cards in our measured 3x (96 GiB) workstation; verified multi-GPU SYCL (`oneAPI 2026.3.0`, Level-Zero V2). |
| RTX A6000 (Ampere), 2x | ~$2000+ each | `sm_86` | 48 GB each; hot-expert-resident territory. |
| RTX 5090 (Blackwell) | $2000+ | `sm_120` (12.0) | Fastest single card if budget is open; overkill for streaming-first rigs. |

Generation notes:

- `sm_61` Pascal (P40, 1080 Ti) gets the explicit `dp4a` mixed-bit path, which is why a $120 P40 stays useful.
- `sm_75` Turing and `sm_80`/`sm_86` Ampere are the mainstream supported range; pick by VRAM and price.
- `sm_89` Ada cards with 24 MiB or more of L2 cache benefit from the L2 persisting-cache window (preflight prints the advisory). Smaller Ada cards notice PCIe limits long before L2 policy.
- `sm_120` Blackwell builds with `CMAKE_CUDA_ARCHITECTURES=120`.
- Intel Xe2 (B65 / B60 / B580) is verified multi-GPU through SYCL on `oneAPI 2026.3.0` (`icpx`) and Level-Zero V2 (`1.14.37020`), including `-ncmoe` (number of MoE layers kept in CPU RAM) hybrid VRAM offload and multi-token speculative verification (`MMVQ_MOE_MAX_BATCH_SIZE=64`). On our 3x Arc Pro B65 box (96 GiB VRAM), SYCL delivered 1.85x to 2.44x faster prefill and 1.55x to 3.27x faster decode than Vulkan. See Quickstart C in `README.md`.

## 6. PCIe links and risers

The streaming path lives and dies on PCIe latency and lane width. Preflight reads the negotiated link for each GPU and warns on x4 and x1. An x16 Gen 3 or Gen 4 slot is the reference, x8 loses a few percent, and x4 or x1 (chipset slots or cheap risers) belong on a display card rather than an expert stream. If you have to use a riser, wire it to a CPU-attached slot.

## 7. What to skip

- Top-bin 8-CCD CPUs if you plan to run CPU-only inference without matching VRAM or use cases.
- Lenovo WRX80 boards with TSME locked on when memory encryption overhead matters to you.
- Single-channel consumer boards for anything 30B or larger, because memory channels cap decode speed long before core count does.
- Quadro-style branding markups for the same silicon as GeForce or RTX A-series equivalents.

Run `oldgen-preflight.py` on the machine you already own before ordering parts. Power draw, fan noise, and case fit depend on your chassis.
