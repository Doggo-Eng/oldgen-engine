# Evidence pack template (OldGen Engine)

Attach or embed this bundle with every OldGen Engine pull request (PR) or upstream bug report (wrap it inside a `<details>` block when it runs long). Scrub credentials, tokens, private mesh IPs, and unrelated logs before publishing.

---

## 1. Identity and context

| Field | Value |
|---|---|
| PR or issue target | `<owner/repo>#<number or draft>` |
| Internal tracking ref (internal only, never published) | `<internal tracker id>` |
| Date (Coordinated Universal Time (UTC)) | `<YYYY-MM-DDTHH:MM:SSZ>` |
| Upstream base commit Secure Hash Algorithm (SHA) | `<full 40-char sha>` |
| Patched commit SHA (if after base) | `<full 40-char sha>` |
| Status | `<READY_FOR_PR / BLOCKED_PARTIAL_GATES / REPRO_ONLY>` |

## 2. Environment

| Field | Value |
|---|---|
| Hardware / Accelerated Processing Unit (APU) / GPU | `<AMD Ryzen AI MAX+ 395 / Radeon 8060S (gfx1151), 128 GB unified>` |
| OS / kernel | `<Linux <uname -r>>` |
| Driver / runtime | `<AMD Radeon Open Compute (ROCm) 10.1 (libamdhip64.so.7, librocblas.so.5) or Compute Unified Device Architecture (CUDA) xx.y>` |
| Container or image (if any) | `<ryai-vllm:latest (vLLM 0.27.1 rocm) or bare-metal build>` |
| Build flags / CMake | `<exact cmake flags, e.g. -DGGML_HIP=ON -DLLAMA_USE_PREBUILT_UI=OFF>` |
| Linked runtime libs verified | `<ldd /proc/<pid>/exe output or maps count>` |
| Model / quant / weights pin | `<repo>@<sha> (exact filename and quant, e.g. IQ2_XXS or Activation-aware Weight Quantization (AWQ) W4A16)>` |

## 3. Exact reproduction commands

```sh
# 1. Build / install
<exact command>

# 2. Launch / server (redact secrets and private IPs)
<exact command with flags>

# 3. Trigger / probe / benchmark
<exact command>
```

## 4. Measured results (unedited summary)

Benchmarks, speed, and quality in tokens per second (tok/s), perplexity (PPL), and Kullback-Leibler Divergence (KLD):

| Run | Variant / state | Prompt / ctx | Gen tokens | Prefill tok/s | Decode tok/s | Wall (s) | PPL / KLD (if applicable) |
|---|---|---:|---:|---:|---:|---:|---|
| Baseline | `<pre-patch>` | `<n>` | `<n>` | `<val>` | `<val>` | `<val>` | `<val or n/a>` |
| Patched | `<post-patch>` | `<n>` | `<n>` | `<val>` | `<val>` | `<val>` | `<val or n/a>` |

Gates and test suites:

| Check / gate | Command | Result | Notes |
|---|---|---|---|
| `<load / chat / reasoning / tools / context / speed>` | `<cmd>` | `<PASS / FAIL>` | `<exact metric vs floor>` |
| `<test-backend-ops>` | `<cmd>` | `<PASS / FAIL>` | `<e.g. 47/47>` |
| `<pytest>` | `<cmd>` | `<PASS / FAIL>` | `<exact summary line and duration>` |

## 5. Failure forensics (bug fixes and wedges)

| Field | Value |
|---|---|
| Failure signature | `<exact error string, exit code, or hang duration>` |
| Frequency / window | `<N events across M runs in T hours>` |
| Discriminating test | `<what ruled out other causes, e.g. mainline vs PR schema mismatch>` |

Paste captured stack traces from both ends if the failure is Remote Procedure Call (RPC) or distributed:

```text
<gdb / py-spy / kernel stack excerpt>
```

## 6. Artifacts manifest (local or attached files)

| Filename | SHA-256 or size | Description |
|---|---|---|
| `<proof.json>` | `<sha256>` | `<raw metrics JavaScript Object Notation (JSON)>` |
| `<bench-before.txt>` | `<sha256>` | `<full unedited llama-bench output>` |
| `<bench-after.txt>` | `<sha256>` | `<full unedited llama-bench output>` |

## 7. Honest negative findings and limits

| Field | Value |
|---|---|
| What did not work or was not tested | `<state it plainly, e.g. "not tested on CUDA"; "speed gate 10.9 < 15.0 floor, recipe not PR'd">` |
| Rollback | `<how to revert cleanly, if it applies>` |

---

### Filled example references

- A 5-of-6 gates negative result from a local lab run on Radeon 8060S (64 GB, vLLM/ROCm AWQ, 128k context): 10.9 tok/s on AWQ, 1.7 tok/s on Multi-Token Prediction (MTP)-AWQ, and a Generalized Post-Training Quantization (GPTQ) load failure with `zp shape mismatch`. We banked it as a negative result and opened no upstream PR.
- ROCm 10.1 rebuild check: upstream HEAD `a45f662666294b48e2c9a344903dde268d27a99e` verified at 12.41 tok/s for 64 tokens on ROCm 10.1, with 114 core-10.1 maps and 0 core-10.0 maps.
