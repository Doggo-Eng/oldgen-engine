# Solid-state (NVMe) engram streaming with 4 KB direct reads

The engram layer streams rarely used (cold) Mixture-of-Experts (MoE) weight pages straight from a Non-Volatile Memory Express (NVMe) solid-state drive into the GPU path without polluting the operating-system page cache. Reads move through the Linux asynchronous I/O ring (`io_uring`) in fixed 4 KB blocks using direct input/output (`O_DIRECT`, bypassing the OS page cache), so only the active (hot) working set has to fit in RAM.

For background on mixed-bit sidecars and FITQ 2.0 packing, read `docs/MIXED_BIT_AND_FITQ_SIDECARS.md`.

> Command-line interface (CLI) note: the flags below match this draft build. Run `llama-server --help` on your binary for the authoritative list.

---

## 1. Requirements

You need Linux 5.10 or newer with `io_uring`, a build with `engram=on` (the default on CPU and Compute Unified Device Architecture (CUDA) builds), a local NVMe drive running a normal filesystem (no raw-device setup needed), and 4 KB end-to-end alignment (every modern NVMe drive reports a 4096-byte logical block size).

Check the basics first:

```sh
uname -r                  # >= 5.10
ls /dev/nvme*n            # device present
cat /sys/block/nvme0n1/queue/logical_block_size   # 4096 expected
```

## 2. Prepare the streaming device

1. Place cold data on the NVMe drive (usually the FITQ sidecar shards and any GPT-Generated Unified Format (GGUF) layer shards you do not want sitting in RAM):

   ```sh
   mkfs.xfs /dev/nvme0n1        # or reuse an existing filesystem
   mount -o noatime /dev/nvme0n1 /mnt/engram
   cp -r model.fitq2 /mnt/engram/
   ```

2. Leave the OS page cache to the hot path. Because the engram reader opens sidecars with `O_DIRECT`, running `cat` to warm the file wastes RAM that hot experts need and does nothing for fetch speed.
3. Keep the drive quiet. Expert streaming reacts badly to queue contention, and a competing writer roughly doubles latency; a backup job pointed at the same drive is the usual culprit behind sudden cold-path stalls.

## 3. Run with the engram layer

Point the engine at the sidecar on the NVMe mount:

```sh
llama-server -m /mnt/engram/model.gguf \
    --fitq /mnt/engram/model.fitq2/fitq_manifest.json \
    --engram-device /dev/nvme0n1 \
    -c 8192 -ngl 99
```

The engine detects the 4 KB block size and activates the `io_uring` `O_DIRECT` reader automatically when the device supports it, printing the negotiated block size and queue depth in the load log. `-ngl 99` (number of GPU layers) still applies: whatever fits goes to Video RAM (VRAM), and the engram layer feeds the rest.

## 4. Tuning

| Knob | Effect | Sensible start |
|---|---|---|
| Queue depth | In-flight `O_DIRECT` reads per device | Let the engine negotiate. Raise it only if `iostat -x` shows the drive sitting idle during cold fetches. |
| 4 KB block size | Fixed by the format | Leave it alone. |
| `numactl --interleave=all` | Spreads streamed slices across Non-Uniform Memory Access (NUMA) nodes | Use on 2-node (NPS2) and multi-node systems. |
| HugePages pool (`vm.nr_hugepages`) | 2 MB pages for host-side staging buffers | Allocate before long runs; check `HugePages_Total`. |
| Peripheral Component Interconnect Express (PCIe) link | Latency floor for a cold-expert fetch | Preflight warns on x4 and x1 risers; keep streaming cards in CPU-attached slots. |

To measure the cold path honestly, run the exact same prompt set once with the sidecar on NVMe and once from RAM on the same commit, and report both `llama-bench` numbers side by side.

## 5. How it works

Every read is a fixed 4 KB direct-I/O request aligned to the device block size, so the kernel never buffers cold pages or evicts your hot page cache. A submission and completion ring issues reads asynchronously: the CPU queues batches of 4 KB fetches while the GPU dequantizes the previous slice, hiding drive latency behind compute.

The CPU only moves pointers. Compressed slices land in host-pinned memory, and the GPU runs dequantization and matrix-vector math (GEMV). On older CPUs lacking Advanced Vector Extensions 2 (AVX2), that keeps the DDR3 host from choking because the CPU never unpacks a weight itself.

Cold-expert rows sit on disk as 4 KB pages addressed by `(layer, expert)`, while the tiny routing table stays in RAM. FITQ 2.0 stores matrices as 16x16 tiles, so page boundaries align cleanly on whole tiles.

## 6. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `engram=off` at load | `io_uring` unavailable or kernel too old | Update the kernel; check `sysctl kernel.io_uring_disabled` restrictions. |
| `EINVAL` on open | `O_DIRECT` unsupported on this filesystem or mount | Use ext4 or XFS directly on NVMe rather than a network mount. |
| `EFAULT` or short reads | Unaligned buffer or block size mismatch | Verify `logical_block_size` is 4096; avoid 512-byte-emulation drives. |
| Cold fetches slower than expected | Drive shared with another writer, or GPU on an x1/x4 riser | Check `iostat -x` for competing writers; move the card to a CPU-attached slot. |
| RAM still filling up | Sidecar bypassed `O_DIRECT` (wrong file or mount) | Confirm the load log names the NVMe path for the sidecar. |

## 7. Honest limits

This layer helps when the hot working set fits in RAM plus VRAM and only the cold tail streams. If the hot set itself overflows memory, streaming will not save you: lower the context, pick a smaller model, or add RAM.

Network block devices are out of scope because network latency kills a 4 KB page stream. Spinning hard drives, whether Shingled Magnetic Recording (SMR) or Conventional Magnetic Recording (CMR), cannot keep up either. Stick to local NVMe solid-state storage.
