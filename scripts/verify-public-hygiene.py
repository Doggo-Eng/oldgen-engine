#!/usr/bin/env python3
"""verify-public-hygiene.py - mechanical pre-publish gate for the OldGen Engine release tree.

Scans every file under the release root (including this script's own source)
for private details and disallowed binaries before anything goes public:

  * TAILSCALE  : four-octet dotted-quad IPv4 literals in the RFC 6598 CGNAT
                 range (named here as a standard range, never written as a
                 private literal, so this file cannot self-trip)
  * HOSTNAMES  : SHA-256 digests of lowercased maintainer host, account, and
                 NAS token identifiers (matched per [A-Za-z0-9_-]+ token)
  * PRIVPATHS  : SHA-256 digests of lowercased private root path segment pairs
                 (matched per a/b pair)
  * TRACKER    : internal ticket / project tokens (one-letter prefix + 8 hex)
  * CREDS      : credential/token literals (PATs, API keys, private keys, ...)
  * QREPOS     : SHA-256 digests of lowercased internal / quarantined repo and
                 workspace names (matched per [A-Za-z0-9_-]+ token)
  * COPYLEFT   : copyleft license identifiers and full legal license names
                 (the release is MIT; prose that merely *warns against*
                 copyleft is not a license string and does not trip)
  * BINARIES   : disallowed archive, object, shared-library, CUDA cubin, or
                 unexpected ELF binaries anywhere in the tree

Private identifiers are stored strictly as SHA-256 hex digests of lowercased
tokens so zero private identifier strings or halves appear in this script.

Usage:
    python3 scripts/verify-public-hygiene.py [ROOT]      # exit 0 = clean
    python3 scripts/verify-public-hygiene.py --self-test # poisoned-fixture check
"""
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile

# ------------------------------------------------------------- digest sets --
# Maintainer-specific private host/repo/path SHA-256 digests are loaded from an
# optional external JSON file (OLDGEN_HYGIENE_DIGESTS_FILE) or JSON env var
# (OLDGEN_HYGIENE_DIGESTS_JSON) so zero dictionary-reversible hashes of private
# names or hostnames are published inside the public repository itself.
def _load_external_digests():
    raw = os.environ.get("OLDGEN_HYGIENE_DIGESTS_JSON", "").strip()
    if not raw:
        p = os.environ.get("OLDGEN_HYGIENE_DIGESTS_FILE", "").strip()
        if p and os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                raw = f.read()
    if not raw:
        return set(), set(), set()
    data = json.loads(raw)
    return (
        set(data.get("hosts", ())),
        set(data.get("qrepos", ())),
        set(data.get("paths", ())),
    )

PRIV_HOSTNAME_SHA256, QREPO_SHA256, PRIV_PATH_PAIR_SHA256 = _load_external_digests()

# Synthetic poison token used only by --self-test so zero private strings live here.
SYNTHETIC_POISON_TOKEN = "oldgen-synthetic-poison-token-test"
SYNTHETIC_POISON_SHA256 = "4b751bd834414b0defd342f991ec99177f1909b4a3a47b7896bae10d6091ac7f"

# ------------------------------------------------------------- regex sets --
TAILSCALE_RX = re.compile(
    r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"
)
TRACKER_RX = re.compile(r"\b[tp]_[0-9a-fx]{8}\b", re.I)
TOKEN_RX = re.compile(r"[A-Za-z0-9_-]+")
PATH_PAIR_RX = re.compile(r"(?:^|/|\b)([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")

CREDS = [
    r"\bgh[pousr]_[A-Za-z0-9]{20,}\b",              # GitHub tokens
    r"\bgithub_pat_[A-Za-z0-9_]{20,}\b",            # fine-grained PATs
    r"\bsk-[A-Za-z0-9_-]{20,}\b",                   # generic sk- API keys
    r"\bAKIA[0-9A-Z]{16}\b",                        # AWS access keys
    r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",            # Slack tokens
    r"\bhf_[A-Za-z0-9]{20,}\b",                     # Hub tokens
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    r"\b(API_?KEY|SECRET|PASSWORD|PASSWD|TOKEN)\s*[=:]\s*[\"'][^\"']{8,}[\"']",
]

COPYLEFT = [
    r"GNU (?:Lesser |Affero General |Affero |General )?Public License",
    r"SPDX-License-Identifier:\s*(?:GPL|LGPL|AGPL|SS?PL)\S*",
    r"\b(?:GPL|LGPL|AGPL)-\d\.\d\b",
    r"\bSS?PL\b",
    r"\bEUPL\b",
    r"\bCDDL\b",
    r"\bMPL-\d\.\d\b",
    r"Commons " r"Clause",  # fragment-concat: must not appear joined in this file
]

# Inherited upstream unit-test / mockup fixtures and dev-dep lockfiles.
ALLOWED_TAILSCALE_PATHS = {
    "tools/server/server-common.cpp",
    "tools/server/tests/unit/test_proxy.py",
    "ui/lib/ui/src/lib/components/mockups/MacMenu.svelte",
}
ALLOWED_CREDS_PATHS = {
    "tools/server/tests/unit/test_security.py",
    # inherited upstream CLI flag-name table and HF-account unit test: the
    # matched strings are a flag name and a dummy token, not credentials
    "ui/apps/chat/src/lib/constants/cli-flags.constants.ts",
    "ui/apps/chat/tests/unit/mcp-hf-account.test.ts",
}
ALLOWED_COPYLEFT_LOCKFILE_RX = re.compile(r"^ui/(?:.*/)?package-lock\.json$")

# Binary-file policy.
FORBIDDEN_BIN_EXTS = (".tar.gz", ".tgz", ".zip", ".cubin", ".so", ".a", ".o")
ALLOWED_BIN_EXTS = (
    ".jar", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp",
    ".woff", ".woff2", ".ttf", ".pdf", ".key", ".webm",
)
ALLOWED_VOCAB_GGUF_RX = re.compile(r"^models/ggml-vocab-[^/]+\.gguf$")
ELF_MAGIC = b"\x7fELF"

SELF_TEST_CLEAN = "\n".join([
    "# clean fixture: none of the gate's groups may match this",
    "MIT License. Copyright (c) 2026 OldGen Engine Contributors",
    "SPDX-License-Identifier: MIT",
    "Apache-2.0 code is fine; so is CC BY 4.0 spec text.",
    "Measured 10.9 tok/s on the reference rig; upstream PR #32187 was closed unmerged.",
    "Clone: git clone https://github.com/Doggo-Eng/oldgen-engine.git",
    "Non-CGNAT address 100.63.0.1 and 100.128.0.1 must not trip.",
    "Never paste proprietary or unverified generated snippets.",
])


def _sha256_hex(value):
    return hashlib.sha256(value.lower().encode("utf-8")).hexdigest()


def _patterns(extra_host_digests=None, extra_qrepo_digests=None, extra_path_digests=None):
    """Build compiled regex checks and digest sets."""
    pats = [
        ("TAILSCALE", TAILSCALE_RX, "RFC 6598 CGNAT dotted-quad IPv4 literal"),
        ("TRACKER", TRACKER_RX, "internal ticket/project token"),
    ]
    for c in CREDS:
        pats.append(("CREDS", re.compile(c), "credential/token literal"))
    for c in COPYLEFT:
        pats.append(("COPYLEFT", re.compile(c, re.I), "copyleft license identifier"))

    host_digests = set(PRIV_HOSTNAME_SHA256)
    if extra_host_digests:
        host_digests.update(extra_host_digests)
    qrepo_digests = set(QREPO_SHA256)
    if extra_qrepo_digests:
        qrepo_digests.update(extra_qrepo_digests)
    path_digests = set(PRIV_PATH_PAIR_SHA256)
    if extra_path_digests:
        path_digests.update(extra_path_digests)
    return pats, host_digests, qrepo_digests, path_digests


def _pattern_count(pats):
    # Count regexes plus the 3 digest sets and the binary-file gate.
    return len(pats) + 4


def _walk(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in (".git", "__pycache__"))
        for name in sorted(filenames):
            yield os.path.join(dirpath, name)


def _is_forbidden_binary_ext(rel_posix):
    low = rel_posix.lower()
    if low.endswith(FORBIDDEN_BIN_EXTS):
        return True
    # Also catch versioned shared objects like libfoo.so.1
    if re.search(r"\.so(?:\.\d+)+$", low):
        return True
    return False


def _is_allowed_binary(rel_posix):
    low = rel_posix.lower()
    if ALLOWED_VOCAB_GGUF_RX.match(low):
        return True
    if low.endswith(ALLOWED_BIN_EXTS):
        return True
    return False


def scan_tree(root, extra_host_digests=None, extra_qrepo_digests=None, extra_path_digests=None):
    """Return (findings, files_checked). finding = (group, path, line, why)."""
    pats, host_digests, qrepo_digests, path_digests = _patterns(
        extra_host_digests, extra_qrepo_digests, extra_path_digests
    )
    findings = []
    files = 0
    for path in _walk(root):
        rel_posix = os.path.relpath(path, root).replace(os.sep, "/")
        if _is_forbidden_binary_ext(rel_posix):
            files += 1
            findings.append(("BINARIES", path, 0, "disallowed binary/archive artifact"))
            continue

        try:
            with open(path, "rb") as f:
                raw = f.read()
        except OSError:
            continue

        files += 1
        if raw.startswith(ELF_MAGIC):
            findings.append(("BINARIES", path, 0, "unexpected ELF binary"))
            continue

        if _is_allowed_binary(rel_posix):
            # Allowed upstream fixture (vocab GGUF / jar / image / font / etc.).
            continue

        if b"\x00" in raw:
            # Skip NUL-containing binary data outside forbidden types.
            continue

        text = raw.decode("utf-8", errors="replace")
        allow_tailscale = rel_posix in ALLOWED_TAILSCALE_PATHS
        allow_creds = rel_posix in ALLOWED_CREDS_PATHS
        allow_copyleft = bool(ALLOWED_COPYLEFT_LOCKFILE_RX.match(rel_posix))

        for lineno, line in enumerate(text.splitlines(), 1):
            for group, rx, why in pats:
                if group == "TAILSCALE" and allow_tailscale:
                    continue
                if group == "CREDS" and allow_creds:
                    continue
                if group == "COPYLEFT" and allow_copyleft:
                    continue
                if rx.search(line):
                    findings.append((group, path, lineno, why))

            # Token digest checks (case-insensitive via lowercased SHA-256).
            hit_host = False
            hit_qrepo = False
            for tok in TOKEN_RX.findall(line):
                dg = _sha256_hex(tok)
                if not hit_host and dg in host_digests:
                    findings.append(("HOSTNAMES", path, lineno, "private host/account token digest match"))
                    hit_host = True
                if not hit_qrepo and dg in qrepo_digests:
                    findings.append(("QREPOS", path, lineno, "internal/quarantined repo token digest match"))
                    hit_qrepo = True

            # Private path segment-pair digest checks.
            for a, b in PATH_PAIR_RX.findall(line):
                if _sha256_hex(a + "/" + b) in path_digests:
                    findings.append(("PRIVPATHS", path, lineno, "private filesystem path digest match"))
                    break

    return findings, files


def self_test():
    """Poison a temp fixture with one violation per group; assert all trip."""
    assert _sha256_hex(SYNTHETIC_POISON_TOKEN) == SYNTHETIC_POISON_SHA256
    synth_path = "synthetic/private-dir"
    synth_path_dg = _sha256_hex(synth_path)

    poison = "\n".join([
        "# poisoned fixture: one violation per group",
        "cgnat host 100." + "64.1.5 was unreachable",
        "host " + SYNTHETIC_POISON_TOKEN + " failed",
        "path /" + synth_path + "/file.txt leaked",
        "see ticket " + "t_" + "1234abcd" + " for context",
        "token " + "ghp_" + "0123456789abcdefghijKLMN" + " leaked",
        "tree " + SYNTHETIC_POISON_TOKEN + " is quarantined",
        "SPDX-License-Identifier: " + "GPL" + "-3.0-only",
    ])
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "poisoned.md")
        with open(bad, "w", encoding="utf-8") as f:
            f.write(poison)
        bad_bin = os.path.join(td, "bad.cubin")
        with open(bad_bin, "wb") as f:
            f.write(b"\x00\x01\x02")
        bad_elf = os.path.join(td, "unexpected_bin")
        with open(bad_elf, "wb") as f:
            f.write(ELF_MAGIC + b"\x02\x01\x01\x00")
        good = os.path.join(td, "clean.md")
        with open(good, "w", encoding="utf-8") as f:
            f.write(SELF_TEST_CLEAN)
        vocab_dir = os.path.join(td, "models")
        os.makedirs(vocab_dir)
        with open(os.path.join(vocab_dir, "ggml-vocab-test.gguf"), "wb") as f:
            f.write(b"GGUF\x03\x00\x00\x00" + SYNTHETIC_POISON_TOKEN.encode("utf-8"))

        findings, files = scan_tree(
            td,
            extra_host_digests={SYNTHETIC_POISON_SHA256},
            extra_qrepo_digests={SYNTHETIC_POISON_SHA256},
            extra_path_digests={synth_path_dg},
        )
        hit_groups = sorted(set(f[0] for f in findings))
        want = ["BINARIES", "COPYLEFT", "CREDS", "HOSTNAMES", "PRIVPATHS", "QREPOS", "TAILSCALE", "TRACKER"]
        ok = True
        print("self-test fixture: %d files, %d findings" % (files, len(findings)))
        for g, path, line, why in findings:
            print("  TRIPPED %s %s line %d: %s" % (g, os.path.basename(path), line, why))
        missing = [g for g in want if g not in hit_groups]
        if missing:
            print("self-test FAIL: groups did not trip: %s" % ",".join(missing))
            ok = False
        if any(os.path.basename(f[1]) in ("clean.md", "ggml-vocab-test.gguf") for f in findings):
            print("self-test FAIL: false positive on clean/allowed fixture")
            ok = False
        print("SELF_TEST_%s hit_groups=%s" % ("PASS" if ok else "FAIL", ",".join(hit_groups)))
        return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", nargs="?", default=None,
                    help="tree to scan (default: the release root above scripts/)")
    ap.add_argument("--self-test", action="store_true",
                    help="verify every group trips on a poisoned fixture")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    root = args.root
    if root is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.abspath(root)

    pats, _h, _q, _p = _patterns()
    findings, files = scan_tree(root)
    for group, path, lineno, why in findings:
        rel = os.path.relpath(path, root)
        print("LEAK %s %s:%d (%s)" % (group, rel, lineno, why))
    if findings:
        print("PUBLIC_HYGIENE_FAIL leaks=%d files=%d" % (len(findings), files))
        return 1
    print("PUBLIC_HYGIENE_PASS files=%d patterns=%d root=%s" % (
        files, _pattern_count(pats), root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
