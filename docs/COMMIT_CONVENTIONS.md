# Commit conventions, DCO/CLA, and license headers

## 1. Commit message style

Match the target upstream's convention first; do not force Conventional Commits onto a repo that uses its own format.

| Target | Required or expected format | Example |
|---|---|---|
| Conventional Commits 1.0.0 (default for new repositories we start) | `<type>[optional scope][!]: <description>` | `fix(rpc): bound recv retry on peer disconnect` |
| `ggml-org/llama.cpp` | `<module> : <short imperative title>` (maintainers append `(#PR)` on squash-merge; `[no release]` optional) | `llama : fix KV being cleared during context shift` |
| `vllm-project/vllm` | Concise imperative summary; pull request (PR) title uses `[Type][Scope] <summary>` | `[Bugfix][ROCm] Fix zp shape check in AutoRound GPTQ` (AMD Radeon Open Compute (ROCm), Generalized Post-Training Quantization (GPTQ)) |

Conventional Commits 1.0.0 in brief: `fix:` patches a bug (Semantic Versioning (SemVer) PATCH), `feat:` adds a feature (SemVer MINOR), and a `BREAKING CHANGE:` footer (or `!` after the type or scope) marks SemVer MAJOR. Common extra types are `build:`, `chore:`, `ci:`, `docs:`, `style:`, `refactor:`, `perf:`, `test:`, and `revert:`. Keep the subject imperative with no trailing period, put the rationale after a blank line, and reference issues or PRs in footers as `Fixes #123` or `Refs #123`.

---

## 2. AI attribution trailers (upstream-specific)

Upstreams disagree here, so check before committing.

For `ggml-org/llama.cpp` (per `AGENTS.md` and `skills/code-review/SKILL.md`), use `Assisted-by: <assistant/model name>`. Do not use `Co-authored-by:` for AI tools; that trailer is reserved for human co-authors, and getting it wrong is a blocking review finding.

```text
rpc : abort recv loop on closed peer socket

Assisted-by: <MODEL-NAME>
```

For `vllm-project/vllm` (per `docs/contributing/README.md`), `Co-authored-by:` is recommended alongside `Signed-off-by:`.

```text
[Bugfix][ROCm] Handle transposed zero-point shape

Co-authored-by: <TOOL-OR-MODEL-NAME>
Signed-off-by: <Name> <email>
```

Re-check the target repo's `AGENTS.md` and `CONTRIBUTING.md` before pushing because these policies shift over time.

---

## 3. DCO sign-off versus CLA

Developer Certificate of Origin (DCO 1.1, <https://developercertificate.org/>): adding `Signed-off-by:` certifies that you wrote the work or have the right under an open-source license to submit it publicly under the project's license. `vllm-project/vllm` requires it (see the root `DCO` file). Use `git commit -s` and never spoof someone else's name or email:

```text
Signed-off-by: Doggo-Eng <374419193+Doggo-Eng@users.noreply.github.com>
```

Some Linux Foundation and DCO-gated repositories require a legal name rather than a GitHub handle; confirm the target repository's policy with the maintainer before submitting a DCO-gated PR.

A Contributor License Agreement (CLA, either Individual CLA (ICLA) or Corporate CLA (CCLA)) is separate from a DCO: a DCO certifies origin per commit, whereas a CLA is a legal contract granting a license or copyright assignment. Project rule: stop and check with the maintainer before signing any CLA, and never click through a CLA bot automatically. Neither `ggml-org/llama.cpp` nor `vllm-project/vllm` requires a CLA today.

---

## 4. License headers and copyright lines

Follow the target repository's existing file convention. Do not add headers to a repo that skips them, and do not relicense existing files.

| License | Software Package Data Exchange (SPDX) ID | Where it is common | Header expected? |
|---|---|---|---|
| MIT | `MIT` | `ggml-org/llama.cpp` | Usually root `LICENSE` only, unless the directory already carries per-file headers. |
| Apache-2.0 | `Apache-2.0` | `vllm-project/vllm` | Root `LICENSE`, plus boilerplate or `SPDX-License-Identifier: Apache-2.0` in new files matching neighbors. |
| BSD-3-Clause | `BSD-3-Clause` | Many C and Python infrastructure repos | Match neighboring files and keep existing copyright notices intact. |

### Boilerplate templates

Use these only when the target repo expects per-file headers.

SPDX compact form:

```python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 OldGen Engine Contributors
```

Apache-2.0 standard notice, from the LICENSE appendix:

```text
Copyright 2026 OldGen Engine Contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

### Copyright line rules for project-owned files

Use the year of first creation (`2026`), or a range on modified files only if the repo updates years. Keep one consistent owner string across project-owned files (`OldGen Engine Contributors`). Never remove or overwrite an existing upstream copyright notice, and check license compatibility before copying any external snippet (no copyleft code goes into an MIT or Apache-2.0 project).
