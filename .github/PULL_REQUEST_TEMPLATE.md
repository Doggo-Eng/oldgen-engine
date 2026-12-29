# Pull request (PR) description template (OldGen Engine)

Keep each section short. On `ggml-org/llama.cpp`, follow `AGENTS.md`: open with two plain sentences saying what changed and why, skip emoji and walls of bullets, and put logs and benchmarks inside `<details>` blocks. On `vllm-project/vllm`, preserve the `Motivation / Modifications / Result / Details` headings and checklist from `.github/PULL_REQUEST_TEMPLATE.md`.

---

## Title

- `llama.cpp` style: `<module> : <concise imperative summary>`, for example `rpc : avoid deadlock when peer disconnects mid-recv`.
- vLLM style: `[Type][Scope] <concise summary>`, for example `[Bugfix][ROCm] Fix zero-point shape handling for AutoRound GPTQ` (AMD Radeon Open Compute (ROCm), Generalized Post-Training Quantization (GPTQ)).
- Conventional Commits, where required: `<type>(<scope>): <summary>`.

---

## Problem and motivation

<Two short sentences: what broke or is missing, and the root cause you found. Link the issue, Request for Comments (RFC), or discussion (`Fixes #<num>` or `Refs #<num>`) while keeping the summary self-contained.>

## Evidence (before the change)

<Concrete reproduction: the failing command, the exact error or stack trace, or the baseline metric. Include the target commit Secure Hash Algorithm (SHA) and hardware.>

- Upstream base commit: `<sha>`
- Hardware and backend: `<AMD Strix Halo Ryzen AI MAX+ 395, Radeon 8060S (gfx1151), ROCm 10.1>`
- Observed failure or baseline: `<exact error string, hang signature, or measured tokens per second (tok/s) / perplexity (PPL) / Kullback-Leibler Divergence (KLD)>`

<details>
<summary>Baseline command and raw output</summary>

```sh
<exact command>
```

```text
<exact unedited output or stack trace>
```

</details>

## Change and modifications

<List the exact files changed and explain why this is the smallest fix that works, naming which existing helper or op it reuses.>

- `<path/to/file>`: <what changed and why>
- Scope note: <confirm unrelated changes were split into follow-up PRs, or link those follow-up issues>

## Validation numbers (after the change)

<Exact test commands, pass counts, and before/after measurements on the same commit base and hardware. Measured numbers only.>

| Metric / Test | Before | After | Hardware / Backend |
|---|---:|---:|---|
| `<test suite or metric>` | `<value>` | `<value>` | `<hw + backend>` |

<details>
<summary>Validation commands and full output</summary>

```sh
<exact pytest / test-backend-ops / llama-bench / llama-perplexity commands>
```

```text
<exact unedited summary output>
```

</details>

## Limitations and tested scope

- Models and architectures tested: `<explicit list; required when touching shared code>`
- Untested platforms and backends: `<Compute Unified Device Architecture (CUDA) / Metal not tested locally; relies on Continuous Integration (CI)>`
- Known limitations: `<honest notes>`

---

## Upstream-specific checklist

### Common (all upstreams)

- [ ] One logical concern; unrelated changes split out.
- [ ] Checked open PRs and issues for duplicate work.
- [ ] "Allow edits by maintainers" enabled on the fork branch.
- [ ] A human contributor reviewed every changed line and can defend it without AI help.
- [ ] No internal secrets, private mesh IPs, or scratch and debug files in the diff.
- [ ] Evidence pack attached or embedded (see `docs/EVIDENCE_PACK_TEMPLATE.md`).
- [ ] AI usage disclosure filled out truthfully.

### `ggml-org/llama.cpp`

- [ ] Upstream `## Requirements` section in `.github/pull_request_template.md` is intact.
- [ ] `AI usage disclosure:` filled (`YES` or `NO`, plus how AI was used).
- [ ] Commits use `Assisted-by: <model/tool>`, not `Co-authored-by:`.
- [ ] Public agent-drafted text ends with `_Written with <assistant name>_` where `AGENTS.md` requires it.
- [ ] ASCII only in code and comments; no typographic punctuation.
- [ ] New-contributor limit checked: at most one open PR.
- [ ] If `ggml` was touched: `test-backend-ops` run with new test cases for any modified or new op.
- [ ] If shared model, graph, or server code was touched: affected models listed as tested.
- [ ] No new command-line interface (CLI) binary and no per-model CLI flag without prior maintainer discussion.

### `vllm-project/vllm`

- [ ] Every commit has a Developer Certificate of Origin (DCO) `Signed-off-by: Name <email>` (`git commit -s`).
- [ ] AI-assisted commits carry `Co-authored-by:` per vLLM docs and are disclosed in the PR description.
- [ ] `pre-commit run` passes on staged and changed files.
- [ ] Exact `pytest` summary and commit SHA pasted in `Result`.
- [ ] Rendered docs updated if a user-visible CLI flag, config key, or env var changed.
- [ ] Changes over 500 Lines of Code (LOC) (excluding kernel, data, config, and test) have a prior RFC issue.
- [ ] Branch is level with target branch (zero commits behind) before `/ci run` or `/amd-ci run`.
- [ ] Open PR count is 6 or fewer.

### `sybil-solutions/local-ai-registry` (or recipe registries)

- [ ] All 6 validation gates pass (`load`, `chat`, `reasoning`, `tools`, `context`, `speed` at or above the floor).
- [ ] Weights pinned as `<repo>@<sha>`.
- [ ] Run JavaScript Object Notation (JSON) artifact attached unmodified.
