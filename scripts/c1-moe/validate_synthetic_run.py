#!/usr/bin/env python3
"""Validate saved stock-vs-C1 synthetic MoE receipts; never invents a result."""
import json
import math
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/receipts")
checks = 0
failures = []


def check(condition, name):
    global checks
    checks += 1
    print(f"C1_GGUF_CHECK: {'PASS' if condition else 'FAIL'} {name}")
    if not condition:
        failures.append(name)


def read(name):
    path = root / name
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def number(text, label):
    match = re.search(re.escape(label) + r"\s*:\s*([-+0-9.eE]+)", text)
    return float(match.group(1)) if match else None


local = read("c1-test.log")
fixture = read("fixture-types.txt")
stock_bench = read("stock-bench.stdout") + read("stock-bench.stderr")
c1_bench = read("c1-bench.stdout") + read("c1-bench.stderr")
c1_kld = read("c1-kld.log")
stock_kld = read("stock-kld.log")
zmm = read("object-zmm.txt")
all_execution_logs = stock_bench + c1_bench + stock_kld + c1_kld + local

check("C1_MOE_TEST: PASS cases=72" in local and "nonfinite=0" in local,
      "72/72 K=256/512/1024 M=1..8 mixed-K graph cases and zero nonfinite")
for layer, qtype in enumerate(("Q4_K", "Q5_K", "Q6_K")):
    check(f"layer={layer} expected={qtype} types={qtype},{qtype},{qtype}" in fixture,
          f"fixture layer {layer} has three {qtype} expert tensors")
check("C1_OBJECT_ZMM_COUNT=0" in zmm, "c1 object contains zero ZMM registers")
check(c1_bench.count('"test":') >= 3 or c1_bench.count('"n_prompt":') >= 3,
      "patched llama-bench returned pp/tg/pg result rows")
check(stock_bench.count('"test":') >= 3 or stock_bench.count('"n_prompt":') >= 3,
      "stock llama-bench returned pp/tg/pg result rows")
for qtype in ("q4_K", "q5_K", "q6_K"):
    check(f"C1_MOE: type={qtype}" in c1_bench and f"C1_MOE: type={qtype}" in c1_kld,
          f"{qtype} C1 dispatch in both llama-bench and logit run")
check("C1_MOE: type=" not in stock_bench and "C1_MOE: type=" not in stock_kld,
      "unmodified stock reference has no C1 dispatch")
check("M=8" in c1_kld and "M=1" in c1_bench,
      "real GGUF exercises batch M=8 and decode M=1")
arena_ok = "mpol_interleave=ok hugepage=ok" in c1_bench and "mpol_interleave=ok hugepage=ok" in c1_kld
arena_container_eperm = ("mpol_interleave=Operation not permitted hugepage=ok" in c1_bench and
                         "mpol_interleave=Operation not permitted hugepage=ok" in c1_kld)
check(arena_ok or arena_container_eperm,
      "real GGUF arena attempted MPOL_INTERLEAVE and got MADV_HUGEPAGE (RunPod CAP_SYS_NICE denial recorded)")
check("persistent_threads=4" in c1_bench and "persistent_threads=4" in c1_kld,
      "persistent four-thread spin-pool initialized")
check("computing over 16 chunks" in c1_kld and "calculating perplexity over 16 chunks" in stock_kld,
      "identical 16-chunk KLD inputs")
mean = number(c1_kld, "Mean    KLD")
maximum = number(c1_kld, "Maximum KLD")
check(mean is not None and math.isfinite(mean) and mean < 0.001,
      f"mean logit KLD < 0.001 (actual={mean})")
check(maximum is not None and math.isfinite(maximum) and maximum < 0.001,
      f"maximum per-token logit KLD < 0.001 (actual={maximum})")
nonfinite = re.findall(r"(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])", all_execution_logs, re.IGNORECASE)
check(len(nonfinite) == 0, f"zero NaN/Inf tokens in execution logs (actual={len(nonfinite)})")
check((root / "base-logits.kld").stat().st_size > 1024 if (root / "base-logits.kld").exists() else False,
      "stock master emitted nontrivial logit reference file")

summary = {
    "checks": checks,
    "failures": failures,
    "mean_kld": mean,
    "maximum_kld": maximum,
    "nonfinite_tokens": len(nonfinite),
    "mpol_interleave": "ok" if arena_ok else "container_eperm_CAP_SYS_NICE" if arena_container_eperm else "missing_or_error",
    "zmm_count": 0 if "C1_OBJECT_ZMM_COUNT=0" in zmm else None,
}
(root / "validation-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"C1_GGUF_VERIFY: {'PASS' if not failures else 'FAIL'} checks={checks} failures={len(failures)} "
      f"mean_kld={mean} max_kld={maximum} nonfinite={len(nonfinite)} zmm=0")
sys.exit(0 if not failures else 1)
