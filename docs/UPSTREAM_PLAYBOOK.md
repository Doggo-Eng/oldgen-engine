# Upstream contribution playbook (OldGen Engine)

This workflow takes a verified finding from local reproduction to a merged upstream pull request (PR). Most rejected PRs we have seen skipped step 2 or step 3.

## Step 1: pick the right upstream

Make sure you are filing against the repository that owns the defect or feature:

- `ggml-org/llama.cpp` (MIT): GPT-Generated Unified Format (GGUF) loader, model architectures, `ggml` operations and backends (CPU, Compute Unified Device Architecture (CUDA), AMD Heterogeneous-compute Interface for Portability (HIP), Vulkan, Metal), `tools/server`, `tools/rpc` (Remote Procedure Call (RPC)), and `common/jinja`.
- `vllm-project/vllm` (Apache-2.0 plus Developer Certificate of Origin (DCO)): Python, C++, AMD Radeon Open Compute (ROCm) and CUDA serving code, quantization loaders (Activation-aware Weight Quantization (AWQ), Generalized Post-Training Quantization (GPTQ)), attention backends, and parsers.
- `sybil-solutions/local-ai-registry`: validated per-hardware recipes backed by 6-gate JavaScript Object Notation (JSON) artifacts.
- Vendor or fork layers (such as a Halo OS container wrapping vLLM or vendor ROCm packages): when a bug lives inside a vendor-pinned build (like missing speculative flags in vLLM 0.27.1), reproduce it on upstream `main` before filing there.

## Step 2: read the upstream's current docs every time

Before touching code, read the live files on the target branch: `CONTRIBUTING.md` (or `docs/contributing/README.md` for vLLM), `AGENTS.md` or `AI_POLICY.md` if present (`llama.cpp` keeps strict rules in `AGENTS.md` and `skills/code-review/SKILL.md`), the PR template, `LICENSE` and `DCO`, `CODEOWNERS` for the files you plan to touch, and the last 20 commits on those files (`git log --oneline -n 20 -- <file>`) to see what maintainers asked for recently.

## Step 3: duplicate-work check

```sh
gh issue list --repo <owner/repo> --state all --search "<keywords>"
gh pr list --repo <owner/repo> --state all --search "<keywords>"
gh pr list --repo <owner/repo> --author @me --state all
```

If an open PR already covers the issue, offer a review, a reproducer, or Strix Halo benchmark numbers there instead of opening a duplicate. `llama.cpp` PR `#32187` closed unmerged because member PR `#32205` already covered it. Respect new-contributor caps too: one open PR on `llama.cpp`, six on vLLM.

## Step 4: discussion or issue versus a direct PR

| Change type | Path |
|---|---|
| Small, obvious bugfix with a clear repro and regression test | Direct PR (link the issue if one exists) |
| Bug you can reproduce without knowing the preferred fix | Issue first, with stack trace, environment, and repro |
| New feature, new model architecture, or architecture change | Issue or Request for Comments (RFC) first (vLLM requires one over 500 Lines of Code (LOC); `llama.cpp` rejects large un-discussed PRs) |
| New command-line interface (CLI) binary, new `ggml_type`, or core Application Programming Interface (API) change | Maintainer discussion first, mandatory |
| Hardware validation where all gates pass | Recipe PR with raw run JSON attached |
| Hardware validation where a gate fails (5 of 6, for instance) | Do not PR; keep it as a negative result and open an issue only if it exposes a concrete upstream bug |

## Step 5: branch, patch, and local Continuous Integration (CI) checks

Branch off the fresh upstream default branch (`master` for `llama.cpp`, `main` for vLLM) instead of stacking on unmerged PRs unless a maintainer asks you to. Keep one logical change per PR and the diff as small as possible.

Run local CI checks before proposing a push:

- `llama.cpp`: follow `ci/README.md`, `code-style.yml`, `editorconfig.yml`, `python-type-check.yml` if Python changed, `test-backend-ops` if `ggml` changed, and `llama-bench` / `llama-perplexity` for speed or quantization changes.
- vLLM: run `pre-commit run` on staged files, a targeted `pytest -s -v tests/<path>`, and `ty` where it applies.

Leave "Allow edits by maintainers" turned on (`maintainer_can_modify: true`).

## Step 6: CI expectations on GitHub

`llama.cpp` runs CI automatically on PRs; wait for green checks before asking for merge, and add `[no release]` to the squash title only if a maintainer requests it.

vLLM does not auto-trigger full Buildkite CI on every push. A reviewer with write access (or the author after approval or the `ready` label) comments `/ci run` or `/amd-ci run`. Your branch must sit level with the target branch (zero commits behind) or the bot refuses. Changes to `docker/Dockerfile.rocm_base` or `tools/vllm-rocm/therock_wheels.py` must also pass the `ROCm image cache` step.

## Step 7: review etiquette

Answer every review comment with either a fix commit or a short technical explanation. Skip unsolicited third-party bot reviews and noise comments (`llama.cpp/AGENTS.md` bans them explicitly). On vLLM, expect updates every 2 to 3 days; a polite ping after 7 days is fine. Take architectural redirects without arguing: if a maintainer asks you to reuse an existing op or split CUDA kernels into a follow-up PR, do it. Never force-push away reviewer context without explaining what changed.

## Step 8: follow-up and maintenance

After merge or close, watch CI and post-merge issues for regressions on the path you touched. If you contributed substantial code in an area maintainers cannot test locally (AMD `gfx1151`, for example), stay available to validate follow-up fixes on real hardware. Only volunteer for `CODEOWNERS` when the maintainer approves the ongoing commitment. Record the PR URL, merge Secure Hash Algorithm (SHA) or close reason, and lessons learned in your project notes or issue tracker so the next PR starts from facts rather than memory.
