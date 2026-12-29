# Contributing under OldGen Engine

These rules cover code, recipes, and bug reports submitted under the OldGen Engine name to external upstream repositories. A sloppy upstream pull request (PR) wastes maintainer time and burns trust faster than submitting nothing.

## 1. Evidence first

We do not open a PR on theory, memory, or "it compiled."

Bug fixes need a reproducible failure: the minimal command, the exact input, and the captured stack trace or log line. Add a regression test when you can, ideally one that fails before the patch and passes after.

Performance changes need before and after numbers on identical hardware, identical flags, and an identical commit base. Put the commands and raw tool output (`llama-bench`, `llama-perplexity`, or whatever you ran) inside a `<details>` block and name the exact hardware and backend.

Recipes and hardware validations must pass every upstream gate before submission. If one gate fails, keep the run internal.

> Example: a Strix Halo vLLM / AMD Radeon Open Compute (ROCm) Activation-aware Weight Quantization (AWQ) run passed 5 of 6 `local-ai-registry` gates at 10.9 tokens per second (tok/s) against a 15.0 floor. That is why we wait until all 6 pass.

We learned the same lesson from a two-ended Remote Procedure Call (RPC) hang: capture both endpoints' stacks (both showed `tcp_recvmsg`), match them to the `llama-server` Process IDs (PIDs), the build Secure Hash Algorithm (SHA) (`a45f662666294b48e2c9a344903dde268d27a99e`), and the exact client and server flags before blaming ROCm or filing upstream. That habit is far cheaper than retracting a bad issue.

When checking schemas or binary mismatches, inspect the running binary (`/proc/<pid>/exe`, `ldd`, `maps`) and the actual GPT-Generated Unified Format (GGUF) metadata keys (like `inkling2.attention.qk_clip`) rather than guessing from a stale build tree.

## 2. One PR, one concern

Keep diffs small enough that a tired maintainer can review them in one sitting. Split changes by layer following `llama.cpp`'s conventions (and vLLM's 500 Lines of Code (LOC) Request for Comments (RFC) threshold):

- New model support is separate from backend optimizations. CPU operations may ride along with a new model, while Compute Unified Device Architecture (CUDA), ROCm, Vulkan, and Metal go in follow-ups.
- Model support does not mix with `llama-server` changes.
- Jinja engine changes (`common/jinja`) get their own PR.
- Avoid release-tag merges or stacked mega-branches unless a maintainer asks for one.

Reuse existing code before inventing a new op, helper, or binary. On `llama.cpp` PR `#32187`, reviewer `am17an` rejected a standalone banded attention op and asked to extend existing flash attention instead. `#32187` (`+7178/-119`, 76 files) closed unmerged, whereas member PR `#32205` reused existing kernels and `#32218` (`+692/-74`, 16 files) merged cleanly.

Do not open standalone PRs for a single typo, isolated formatting tweak, or rename. Fold minor cleanup into real work.

## 3. Duplicate and roadmap check before coding

Before editing a line of patch code:

1. Search upstream issues, discussions, and open PRs (`gh search issues`, `gh pr list --state open --search`).
2. Check recent commits on the files you plan to touch with `git log --oneline -n 20 -- <file>` and `git blame` so you catch recurring reviewer feedback.
3. Respect new-contributor PR caps: `ggml-org/llama.cpp` allows at most one open PR until you have a merged PR (drafts still count), and `vllm-project/vllm` allows at most six without write access.
4. If someone else already has a PR in flight, do not compete with it. Offer review, hardware testing (like a Strix Halo `gfx1151` bench run), or explain a materially different approach on the issue first.

## 4. Maintainer review before submit

Every OldGen Engine PR clears two checks before touching a public repo.

First, run the automated and upstream self-checks locally:

- Check `git status` and `git diff` against the base to make sure scratch notes, debug logs, and local scripts stayed out.
- Run upstream linters and Continuous Integration (CI) checks (`pre-commit` for vLLM; `ci/README.md`, `code-style.yml`, `editorconfig.yml`, and `test-backend-ops` for `llama.cpp`).
- Walk through the upstream self-review rules. For `llama.cpp`, that is `skills/code-review/SKILL.md`: scope and quick-reject gates, security bounds checks, and shared-caller regressions.
- Scrub private details: mesh IPs, internal machine names, usernames, tokens, and private notes paths.

Second, a maintainer review verifies four things: the problem statement stands on its own, every claim carries attached evidence, the diff is the smallest change that works, and commit trailers plus AI disclosures match the target repo. The maintainer (`Doggo-Eng`) approves before any public `git push`, PR creation, or comment.

## 5. What reviewers reject

- Pure-agent or unreviewed generated diffs, verbose prose stuffed with emoji or walls of bullets, hallucinated APIs (one `llama.cpp` PR referenced a nonexistent "Minja"), or code the human submitter cannot explain.
- Speedup claims without hardware or backend details, missing `pytest` or `test-backend-ops` summaries, or untested shared code paths.
- Scope creep: unrelated refactors, speculative per-model command-line interface (CLI) flags in `llama.cpp`, new CLI binaries without prior maintainer discussion, or skipping an RFC on a vLLM change over 500 LOC.
- Locked contributor branches: leaving `maintainer_can_modify: false` ("Allow edits by maintainers" unchecked) stalls rebases and bot updates.
- Missing legal or AI disclosures: skipping `Signed-off-by:` on Developer Certificate of Origin (DCO) repos (vLLM), or deleting the PR template checklist and AI disclosure section (`llama.cpp`).

## 6. Legal and provenance baseline

Contributions follow `outbound = inbound` under the target repository's license: MIT for `llama.cpp`, Apache-2.0 for vLLM, and check `LICENSE` before sending code anywhere else. Never paste proprietary code, third-party copyleft code, or unverified generated snippets into an MIT or Apache-2.0 project.

See `docs/COMMIT_CONVENTIONS.md` for DCO sign-off, Contributor License Agreement (CLA) checks, license headers, and copyright lines.
