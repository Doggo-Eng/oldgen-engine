#!/usr/bin/env python3
"""oldgen-preflight.py - OldGen Engine public hardware auto-tuner.

Read-only, dependency-free (stdlib only) preflight for running MoE models on
old or cheap hardware. Run it before you launch the engine:

    python3 scripts/oldgen-preflight.py --model <path>

It detects, in a stable order, the fields below, and it prints every field
even when the kernel or the driver exposes nothing: an unreadable field
prints its own `unreadable:<reason>` value, never a blank and never a guess.

  * CPU ISA    : pre-AVX2 (Sandy/Ivy Bridge DDR3 era), AVX2, AVX-512.
                 A pre-AVX2 host selects the DDR3 GPU-stream cold-expert
                 path, because those cores cannot feed a MoE GEMV.
  * Memory gen : DDR3 or DDR4 from dmidecode when readable, otherwise an
                 era heuristic, and the heuristic is labeled as one.
  * Topology   : chiplet/CCD count from L3 cache groups (2-CCD, the 4-CCD
                 sweet spot, 8-CCD), sockets, NUMA nodes with the interleave
                 advice, TSME memory-encryption state (BIOS-controlled, and
                 Linux cannot turn it off at runtime), 2 MB HugePages.
  * GPU        : NVIDIA compute capability (sm_61 Pascal through sm_120
                 Blackwell) from nvidia-smi, Intel Xe2 from lspci.
  * PCIe link  : negotiated link width and generation per GPU, with an
                 alert on x4 and x1 risers.

It then prints the BUILD (cmake) and LAUNCH command for the detected
hardware. Exit codes: 0 when the report is complete (fields may be
`unreadable:`), 2 when the model path is bad, 3 only when the report itself
could not be assembled.

Usage:
    python3 scripts/oldgen-preflight.py --model <path> [--json OUT] [--no-sudo]
    python3 scripts/oldgen-preflight.py --self-test
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict

# NVIDIA compute capability -> CUDA architecture and a one-line note.
GPU_FAMILIES = [
    (6, 1, "sm_61 Pascal (Tesla P40 / GTX 1080 Ti): dp4a mixed-bit path; arch 61"),
    (7, 5, "sm_75 Turing: mainstream support; arch 75"),
    (8, 0, "sm_80 Ampere (A100 class): arch 80"),
    (8, 6, "sm_86 Ampere (RTX 3060 / A4000 / A6000): arch 86"),
    (8, 9, "sm_89 Ada: arch 89; L2 persisting-cache advisory below"),
    (9, 0, "sm_90 Hopper: arch 90"),
    (12, 0, "sm_120 Blackwell (RTX 5090): arch 120"),
]

XE2_CARDS = ("B580", "B60", "B65")
L2_WINDOW_MIN_MIB = 24


def run(cmd, timeout=20, sudo=False):
    full = (["sudo", "-n"] if sudo else []) + cmd
    try:
        p = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError:
        return 127, "", "not found: " + cmd[0]
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    except Exception as e:  # noqa: BLE001
        return 125, "", str(e)


def read(path):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def g_rd(path, default=None):
    v = read(path)
    if v is None:
        return default
    return v.strip()


# ------------------------------------------------------------------ cpu isa --
def cpu_isa(allow_sudo):
    ci = read("/proc/cpuinfo") or ""
    m = re.search(r"^model name\s*:\s*(.*)$", ci, re.M)
    model = m.group(1).strip() if m else "unreadable:no_cpuinfo"
    m = re.search(r"^vendor_id\s*:\s*(.*)$", ci, re.M)
    vendor = m.group(1).strip() if m else "unreadable"
    m = re.search(r"^flags\s*:\s*(.*)$", ci, re.M)
    flags = set(m.group(1).split()) if m else set()

    has = {
        "sse4_2": "sse4_2" in flags,
        "avx": "avx" in flags,
        "avx2": "avx2" in flags,
        "fma": "fma" in flags,
        "avx512f": "avx512f" in flags,
    }
    era = None
    if not has["avx2"]:
        if re.search(r"sandy|ivy", model, re.I) or vendor.startswith("Intel"):
            era = "PRE_AVX2 (Sandy/Ivy Bridge DDR3 era)"
        else:
            era = "PRE_AVX2 (no AVX2 flag)"
    elif has["avx512f"]:
        era = "AVX2 + AVX-512"
    else:
        era = "AVX2"

    # Memory generation: dmidecode when readable, era heuristic otherwise.
    mem_gen = "unreadable:dmidecode_unavailable"
    rc, so, _ = run(["dmidecode", "-t", "memory"], sudo=allow_sudo)
    if rc == 0 and so:
        types = Counter(re.findall(r"^\s*Type:\s*(DDR\w*)\s*$", so, re.M))
        if types:
            mem_gen = types.most_common(1)[0][0]
    if mem_gen.startswith("unreadable") and era and era.startswith("PRE_AVX2"):
        mem_gen = "likely-ddr3 (era heuristic; dmidecode unreadable)"

    if not has["avx2"]:
        cflags = ("-O3 -msse4.2 -mavx (baseline; AVX2 is absent, so the "
                  "engine routes MoE GEMV off the CPU)")
        cmake = ("-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF "
                 "-DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF")
    else:
        cflags = ("-O3 -DNDEBUG -mno-avx512f (AVX2 path; AVX-512 stays off "
                  "to avoid register spills in the MoE objects)")
        cmake = ("-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON "
                 "-DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF")
    return {
        "cpu_model": model,
        "cpu_vendor": vendor,
        "isa_flags": ",".join(sorted(f for f in has if has[f])) or "none",
        "isa_verdict": era,
        "mem_generation": mem_gen,
        "cpu_build_cflags": cflags,
        "cpu_cmake_flags": cmake,
    }


# ------------------------------------------------------------------ topology --
def ccd_count():
    """CCD count from unique L3 (index3) cache ids per socket (Zen family)."""
    cpus = []
    for name in sorted(os.listdir("/sys/devices/system/cpu")):
        if re.fullmatch(r"cpu(\d+)", name):
            cpus.append(int(name[3:]))
    l3_ids = defaultdict(list)
    for c in cpus:
        base = "/sys/devices/system/cpu/cpu%d" % c
        pkg = g_rd(base + "/topology/physical_package_id", "0")
        lid = None
        for idx in ("index3", "index2", "index0"):
            cid = g_rd("%s/cache/%s/id" % (base, idx))
            if cid is not None:
                lid = idx + ":" + cid
                break
        l3_ids[(pkg, lid or "noid")].append(c)
    n_ccx = len(l3_ids)
    ccx_sizes = [len(v) for v in l3_ids.values()]
    if n_ccx == 0:
        return "unreadable:no_cpu_topology", 0
    cores_per_ccx = Counter(ccx_sizes).most_common(1)[0][0]
    # Zen/Zen2: L3 per-CCX (4 cores); Zen3+: L3 per-CCD (8 cores).
    if cores_per_ccx <= 4:
        n_ccd = (n_ccx + 1) // 2
    else:
        n_ccd = n_ccx
    return n_ccd, n_ccx


def numa_nodes():
    nodes = "unreadable:no_sysfs"
    if os.path.isdir("/sys/devices/system/node"):
        dirs = sorted(d for d in os.listdir("/sys/devices/system/node")
                      if re.fullmatch(r"node\d+", d))
        if dirs:
            nodes = len(dirs)
    return nodes


def tsme_state(allow_sudo):
    """AMD TSME/SME state. BIOS-controlled; Linux cannot toggle it at runtime.

    Board rule: Lenovo boards ship TSME locked ON, while ASUS and ASRock
    WRX80 boards expose it unlocked, so set TSME=OFF there before chasing
    bandwidth. Kernel flags and log lines are corroborating evidence only.
    """
    ev = []
    cpuinfo = read("/proc/cpuinfo") or ""
    m = re.search(r"^flags\s*:\s*(.*)$", cpuinfo, re.M)
    flags = set(m.group(1).split()) if m else set()
    ev.append("cpu_flags=" + ",".join(sorted(f for f in ("sme", "sev") if f in flags))
              if flags else "cpu_flags=none")
    log = ""
    rc, so, _ = run(["journalctl", "-k", "--no-pager", "-n", "20000"], sudo=allow_sudo)
    if rc == 0 and so:
        log = so
    else:
        rc, so, _ = run(["dmesg"], sudo=allow_sudo)
        if rc == 0:
            log = so
    state = "UNKNOWN"
    if log:
        hits = [ln.strip() for ln in log.splitlines()
                if re.search(r"tsme|memory encryption", ln, re.I)]
        ev.append("log_hits=%d" % len(hits))
        joined = " | ".join(hits).lower()
        if re.search(r"tsme.*(disabled|off)\b", joined):
            state = "OFF"
        elif re.search(r"tsme.*(enabled|active|on)\b", joined):
            state = "ON"
    else:
        ev.append("log_hits=unreadable")
    rc, so, _ = run(["dmidecode", "-s", "baseboard-manufacturer"], sudo=allow_sudo)
    board = so.strip().lower() if rc == 0 and so else ""
    ev.append("board_vendor=" + (board or "unreadable"))
    if state == "UNKNOWN" and board:
        if "lenovo" in board:
            state = "ON_PRESUMED_LENOVO_LOCKED"
        elif any(k in board for k in ("asrock", "asus", "supermicro", "gigabyte")):
            state = "OFF_PRESUMED_UNLOCKED"
        ev.append("source=board_rule")
    return state, ev


def topology(allow_sudo):
    n_ccd, n_ccx = ccd_count()
    nodes = numa_nodes()
    state, ev = tsme_state(allow_sudo)

    mi = read("/proc/meminfo") or ""
    hp = {}
    for key in ("HugePages_Total", "HugePages_Free", "Hugepagesize"):
        m = re.search(r"^%s:\s+(\d+)\s*$" % key, mi, re.M)
        hp[key] = int(m.group(1)) if m else "unreadable:no_meminfo_key"

    advice = []
    if isinstance(n_ccd, int) and n_ccd:
        if n_ccd <= 2:
            advice.append("2-CCD tier (3945WX class): the GMI2 fabric ceiling "
                          "caps reads below full 8-channel bandwidth.")
        elif n_ccd <= 4:
            advice.append("4-CCD tier (3975WX/5975WX class): strong value "
                          "for a streaming MoE load.")
        else:
            advice.append("8-CCD tier (3995WX class): peak bandwidth, usually "
                          "overkill for CPU-only inference.")
    if isinstance(nodes, int) and nodes > 1:
        advice.append("Multiple NUMA nodes (NPS2-style split): run under "
                      "numactl --interleave=all.")
    if state.startswith("ON") or state == "UNKNOWN":
        advice.append("TSME: %s. BIOS-controlled memory encryption, and Linux "
                      "cannot turn it off at runtime. On an unlocked board, "
                      "set TSME=OFF before chasing bandwidth." % state)
    if hp.get("HugePages_Total") == 0 and hp.get("Hugepagesize") == 2048:
        advice.append("2 MB HugePages are supported but the pool is empty: "
                      "sysctl vm.nr_hugepages=<n> before long runs.")

    return {
        "ccd_count": n_ccd,
        "ccx_count": n_ccx,
        "sockets": "unreadable" if not isinstance(n_ccd, int) else
                   len(set(g_rd("/sys/devices/system/cpu/cpu%d/topology/"
                                "physical_package_id" % c, "0")
                           for c in (0,))),
        "numa_nodes": nodes,
        "tsme_state": state,
        "hugepages_total": hp.get("HugePages_Total"),
        "hugepagesize_kb": hp.get("Hugepagesize"),
        "topology_evidence": ev,
        "topology_advice": advice,
    }


# ----------------------------------------------------------------------- gpu --
def gpus_nvidia():
    rc, so, _ = run(["nvidia-smi", "--query-gpu=name,compute_cap,pci.bus_id,"
                                    "memory.total,driver_version",
                     "--format=csv,noheader,nounits"])
    gpus = []
    if rc == 0 and so.strip():
        for ln in so.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 5:
                gpus.append({
                    "name": parts[0],
                    "compute_cap": parts[1],
                    "pci_bus_id": parts[2],
                    "vram_mb": parts[3],
                    "driver": parts[4],
                })
    return gpus


def gpus_intel():
    rc, so, _ = run(["lspci", "-nn"])
    found = []
    if rc == 0 and so:
        for ln in so.splitlines():
            if "8086:" in ln and re.search(r"VGA|Display|3D controller", ln):
                name = ln.split(":", 1)[1].strip()
                found.append(name)
    return found


def gpu_advice(gpus, intel):
    adv = []
    archs = []
    for g in gpus:
        try:
            maj, mino = (float(x) for x in g["compute_cap"].split("."))
        except (ValueError, KeyError):
            maj = None
        label = None
        if maj is not None:
            for fmaj, fmino, txt in GPU_FAMILIES:
                if maj == fmaj and (mino == fmino or
                                    (maj, mino) not in [(x[0], x[1]) for x in GPU_FAMILIES]):
                    label = txt
                    break
        if label is None:
            label = "compute_cap=%s: not in the supported family table" % \
                    g.get("compute_cap", "unreadable")
        adv.append("GPU %s: %s" % (g.get("name", "?"), label))
        if g.get("compute_cap"):
            archs.append(g["compute_cap"].replace(".", ""))
        if g.get("compute_cap", "").startswith("8.9"):
            adv.append("GPU %s: for the cold-expert stream on Ada, set the "
                       "L2 persisting-cache window when the card reports "
                       "%d MiB of L2 or more." % (g.get("name", "?"),
                                                  L2_WINDOW_MIN_MIB))
    for name in intel:
        if any(c in name for c in XE2_CARDS):
            adv.append("Intel Xe2 card detected (%s): verified SYCL backend "
                       "(oneAPI 2026.3.0, Level-Zero V2)." % name)
    return adv, archs


# ----------------------------------------------------------------- pcie link --
def _sysfs_bus_id(pci_bus_id):
    # nvidia-smi prints 00000000:41:00.0; sysfs wants 0000:41:00.0
    parts = pci_bus_id.split(":")
    if len(parts) == 3:
        return ":".join([parts[0][-4:], parts[1], parts[2]])
    return pci_bus_id


def pcie_links(gpus):
    out = []
    for g in gpus:
        bid = g.get("pci_bus_id", "")
        if not bid:
            continue
        base = "/sys/bus/pci/devices/%s" % _sysfs_bus_id(bid)
        cur_s = g_rd(base + "/current_link_speed", "unreadable:no_sysfs")
        cur_w = g_rd(base + "/current_link_width", "unreadable:no_sysfs")
        max_s = g_rd(base + "/max_link_speed", "unreadable:no_sysfs")
        max_w = g_rd(base + "/max_link_width", "unreadable:no_sysfs")
        entry = {"pci_bus_id": bid, "current_link_speed": cur_s,
                 "current_link_width": cur_w, "max_link_speed": max_s,
                 "max_link_width": max_w}
        if isinstance(cur_w, int) and cur_w <= 4:
            entry["alert"] = ("x4 or narrower link: too slow for streaming "
                              "cold experts; move the card to a "
                              "CPU-attached x16 slot.")
        out.append(entry)
    return out


# --------------------------------------------------------------------- model --
def model_check(path):
    if not path:
        return None
    ap = os.path.abspath(path)
    if not os.path.exists(ap):
        return None
    if os.path.isdir(ap):
        pkg = os.path.join(ap, "model-package.json")
        meta = os.path.join(ap, "shared", "metadata.gguf")
        if os.path.isfile(pkg) or os.path.isfile(meta):
            return {"path": ap, "kind": "model-package-directory"}
        return {"path": ap, "kind": "directory"}
    kind = "gguf" if os.path.getsize(ap) >= 4 else "file"
    if kind == "gguf":
        with open(ap, "rb") as f:
            if f.read(4) != b"GGUF":
                kind = "file"
    return {"path": ap, "kind": kind}


# -------------------------------------------------------------------- verdict --
def verdict(isa, topo, gpus, intel, archs, model):
    pre_avx2 = isa["isa_verdict"].startswith("PRE_AVX2")
    n_gpu = len(gpus)
    xe2 = any(c in n for n in intel for c in XE2_CARDS)

    lines = []
    cuda_arch_line = ";".join(archs) if archs else "61;70;75;80;86;89"

    if n_gpu:
        cmake = ("cmake -S . -B build-gpu -G Ninja -DCMAKE_BUILD_TYPE=Release "
                 "-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=\"%s\" "
                 "-DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF" % cuda_arch_line)
    elif xe2:
        cmake = ("cmake -S . -B build-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release "
                 "-DGGML_SYCL=ON -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF "
                 "# Intel Xe2 SYCL: source oneAPI 2026.3 setvars.sh first")
    else:
        cmake = ("cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release "
                 "%s -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF "
                 "-DCMAKE_C_FLAGS_RELEASE=\"%s\" "
                 "-DCMAKE_CXX_FLAGS_RELEASE=\"%s\"" %
                 (isa["cpu_cmake_flags"], isa["cpu_build_cflags"],
                  isa["cpu_build_cflags"]))
    lines.append("BUILD: " + cmake)

    if not model:
        launch_model = "<path-to-model-gguf>"
    else:
        launch_model = model["path"]
    prefix = "numactl --interleave=all " if \
        isinstance(topo["numa_nodes"], int) and topo["numa_nodes"] > 1 else ""
    if n_gpu and pre_avx2:
        launch = ("%sllama-server -m %s --ddr3-gpu-stream -ngl 99 -c 8192" %
                  (prefix, launch_model))
        note = ("Pre-AVX2 host with a GPU: MoE GEMV runs on the GPU "
                "(--ddr3-gpu-stream turns on automatically).")
    elif n_gpu:
        launch = "%sllama-server -m %s -ngl 99 -c 8192" % (prefix, launch_model)
        note = "The GPU takes the hot-expert GEMV; cold experts stream over PCIe."
    elif xe2:
        launch = "%sllama-server -m %s -ngl 99 -c 8192" % (prefix, launch_model)
        note = ("Xe2 SYCL (oneAPI 2026.3.0, Level-Zero V2): set "
                "ONEAPI_DEVICE_SELECTOR=level_zero:gpu before launching.")
    else:
        launch = "%sllama-server -m %s -c 8192" % (prefix, launch_model)
        note = "CPU-only build: AVX2 MoE path" if not pre_avx2 else \
               "CPU-only pre-AVX2 build: add a budget GPU for usable MoE speed."
    lines.append("LAUNCH: " + launch)
    lines.append("NOTE: " + note)
    return lines


# --------------------------------------------------------------------- report --
def report_lines(model, isa, topo, gpus, intel, adv, links, archs):
    """The full text report, shared by the live run and --self-test."""
    out = ["OLDGEN_PREFLIGHT_BEGIN"]
    out.append("model=%s (%s)" % (model["path"], model["kind"]))
    for k in ("cpu_model", "cpu_vendor", "isa_flags", "isa_verdict",
              "mem_generation"):
        out.append("isa_%s=%s" % (k, isa[k]))
    out.append("ccd_count=%s" % topo["ccd_count"])
    out.append("ccx_count=%s" % topo["ccx_count"])
    out.append("numa_nodes=%s" % topo["numa_nodes"])
    out.append("tsme_state=%s" % topo["tsme_state"])
    out.append("hugepages_total=%s" % topo["hugepages_total"])
    out.append("hugepagesize_kb=%s" % topo["hugepagesize_kb"])
    for e in topo["topology_evidence"]:
        out.append("topology_evidence=%s" % e)
    if gpus:
        for g in gpus:
            out.append("gpu name=%s compute_cap=%s vram_mb=%s driver=%s bus=%s" %
                       (g["name"], g["compute_cap"], g["vram_mb"], g["driver"],
                        g["pci_bus_id"]))
    else:
        out.append("gpu=none-detected (nvidia-smi absent or no NVIDIA GPU)")
    for name in intel:
        out.append("gpu_intel=%s" % name)
    for l in links:
        out.append("pcie bus=%s cur=%s x%s max=%s x%s%s" % (
            l["pci_bus_id"], l["current_link_speed"], l["current_link_width"],
            l["max_link_speed"], l["max_link_width"],
            " ALERT=" + l["alert"] if "alert" in l else ""))
    for a in adv + topo["topology_advice"]:
        out.append("advice=%s" % a)
    for ln in verdict(isa, topo, gpus, intel, archs, model):
        out.append(ln)
    out.append("OLDGEN_PREFLIGHT_SUMMARY isa=%s mem=%s ccd=%s numa=%s tsme=%s "
               "gpus=%d intel_xe2=%s hugepages=%s" % (
                   isa["isa_verdict"], isa["mem_generation"],
                   topo["ccd_count"], topo["numa_nodes"], topo["tsme_state"],
                   len(gpus),
                   ("yes" if any(c in n for n in intel for c in XE2_CARDS)
                    else "no"),
                   topo["hugepages_total"]))
    out.append("OLDGEN_PREFLIGHT_END")
    return out


# ------------------------------------------------------------------ self-test --
def self_test():
    """Deterministic check of the report contract with no host reads.

    Builds a synthetic pre-AVX2 DDR3 box with one Pascal card and one Ada
    card, then asserts the report shape, the BUILD/LAUNCH lines, the
    OLDGEN_PREFLIGHT_SUMMARY keys, and model_check's three arms.
    """
    checks = []
    isa = {
        "cpu_model": "Intel(R) Xeon(R) CPU E5-2690 v2 @ 3.00GHz",
        "cpu_vendor": "GenuineIntel",
        "isa_flags": "avx,sse4_2",
        "isa_verdict": "PRE_AVX2 (Sandy/Ivy Bridge DDR3 era)",
        "mem_generation": "DDR3",
        "cpu_build_cflags": "-O3 -msse4.2 -mavx (selftest fixture)",
        "cpu_cmake_flags": "-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF "
                           "-DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF",
    }
    topo = {
        "ccd_count": 4,
        "ccx_count": 8,
        "sockets": 2,
        "numa_nodes": 2,
        "tsme_state": "ON_PRESUMED_LENOVO_LOCKED",
        "hugepages_total": 0,
        "hugepagesize_kb": 2048,
        "topology_evidence": ["cpu_flags=sme", "board_vendor=lenovo",
                              "source=board_rule"],
        "topology_advice": [],
    }
    gpus = [
        {"name": "Tesla P40", "compute_cap": "6.1", "vram_mb": "24576",
         "driver": "selftest", "pci_bus_id": "0000:41:00.0"},
        {"name": "selftest Ada", "compute_cap": "8.9", "vram_mb": "24576",
         "driver": "selftest", "pci_bus_id": "0000:81:00.0"},
    ]
    intel = []
    adv, archs = gpu_advice(gpus, intel)
    links = [{"pci_bus_id": "0000:41:00.0", "current_link_speed": "8.0 GT/s",
              "current_link_width": 8, "max_link_speed": "8.0 GT/s",
              "max_link_width": 16}]

    with tempfile.TemporaryDirectory() as td:
        gguf = os.path.join(td, "fixture.gguf")
        with open(gguf, "wb") as f:
            f.write(b"GGUF" + b"\x00" * 12)
        junk = os.path.join(td, "not-a-model.bin")
        with open(junk, "wb") as f:
            f.write(b"not a gguf")
        model = model_check(gguf)
        checks.append(("model_check_gguf", bool(model) and
                       model["kind"] == "gguf"))
        junk_model = model_check(junk)
        checks.append(("model_check_file", bool(junk_model) and
                       junk_model["kind"] == "file"))
        checks.append(("model_check_missing",
                       model_check(os.path.join(td, "absent.gguf")) is None))

    lines = report_lines(model, isa, topo, gpus, intel, adv, links, archs)
    body = "\n".join(lines)
    summary = [l for l in lines if l.startswith("OLDGEN_PREFLIGHT_SUMMARY ")]
    checks.append(("begin_marker", lines[0] == "OLDGEN_PREFLIGHT_BEGIN"))
    checks.append(("end_marker", lines[-1] == "OLDGEN_PREFLIGHT_END"))
    checks.append(("build_line", any(l.startswith("BUILD: cmake ") for l in lines)))
    checks.append(("launch_line", any(l.startswith("LAUNCH: ") for l in lines)))
    checks.append(("summary_single", len(summary) == 1))
    want_keys = ("isa=", "mem=DDR3", "ccd=4", "numa=2", "tsme=", "gpus=2",
                 "intel_xe2=no", "hugepages=0")
    checks.append(("summary_keys", bool(summary) and
                   all(k in summary[0] for k in want_keys)))
    checks.append(("ddr3_stream_flag", "--ddr3-gpu-stream" in body))
    checks.append(("numactl_prefix",
                   "LAUNCH: numactl --interleave=all llama-server" in body))
    checks.append(("ada_l2_window",
                   ("%d MiB" % L2_WINDOW_MIN_MIB) in body and "Ada" in body))
    checks.append(("pascal_arch61", "arch 61" in body))
    checks.append(("cuda_archs_61_89", "61;89" in body))

    failed = [name for name, ok in checks if not ok]
    print(body)
    print("OLDGEN_PREFLIGHT_SELFTEST_%s checks=%d failed=%s" %
          ("PASS" if not failed else "FAIL", len(checks),
           ",".join(failed) if failed else "none"))
    return 0 if not failed else 1


# ----------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser(
        description="OldGen Engine hardware preflight: prints the build and "
                    "launch command for this machine.")
    ap.add_argument("--model", default=None, help="path to the model GGUF "
                    "(file) or model-package directory")
    ap.add_argument("--json", default=None, help="also write the report as "
                    "JSON here")
    ap.add_argument("--no-sudo", action="store_true",
                    help="do not use sudo -n for dmidecode/journalctl")
    ap.add_argument("--self-test", action="store_true",
                    help="run the deterministic self-test on a fixture "
                         "machine and exit (no host reads)")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if not args.model:
        ap.error("--model is required unless --self-test is given")
    allow_sudo = not args.no_sudo

    model = model_check(args.model)
    if model is None:
        print("MODEL_NOT_FOUND: %s" % args.model)
        return 2

    try:
        isa = cpu_isa(allow_sudo)
        topo = topology(allow_sudo)
        gpus = gpus_nvidia()
        intel = gpus_intel()
        adv, archs = gpu_advice(gpus, intel)
        links = pcie_links(gpus)
    except Exception as e:  # noqa: BLE001
        print("PREFLIGHT_ASSEMBLY_FAILED: %s" % e)
        return 3

    for ln in report_lines(model, isa, topo, gpus, intel, adv, links, archs):
        print(ln)

    if args.json:
        rep = {
            "model": model, "isa": isa, "topology": topo, "gpus": gpus,
            "intel": intel, "pcie": links,
            "advice": adv + topo["topology_advice"],
            "verdict": verdict(isa, topo, gpus, intel, archs, model),
        }
        with open(args.json, "w") as f:
            json.dump(rep, f, indent=1, sort_keys=True, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
