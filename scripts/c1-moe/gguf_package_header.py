#!/usr/bin/env python3
"""Build a zero-tensor GGUF header view from a model-package metadata.gguf.

Model packages (GLM-5.3-UD-Q4_K_XL) ship shared/metadata.gguf (KVs + a
1809-tensor index that points nowhere) plus one GGUF per layer. llama.cpp can
load that layout unmodified with:

    llama-bench -m <header> --shard <emb>,<out>,<layer-00000>,...,<layer-N>

where the header carries only the KVs (n_tensors=0) and every tensor comes
from an extra shard. This script writes that header non-destructively; it
never touches the package. Pure stdlib.
"""
import struct
import sys

T_STR, T_ARR = 8, 9
FMT = {0: ('<B', 1), 1: ('<b', 1), 2: ('<H', 2), 3: ('<h', 2), 4: ('<I', 4),
       5: ('<i', 4), 6: ('<f', 4), 7: ('<?', 1), 10: ('<Q', 8), 11: ('<q', 8),
       12: ('<d', 8)}


class R:
    def __init__(self, b):
        self.b, self.p = b, 0

    def read(self, n):
        v = self.b[self.p:self.p + n]
        self.p += n
        if len(v) < n:
            raise EOFError
        return v

    def u32(self):
        return struct.unpack('<I', self.read(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.read(8))[0]

    def s(self):
        n = self.u64()
        return self.read(n)

    def skip_val(self, t):
        if t == T_STR:
            n = self.u64()
            self.read(n)
        elif t == T_ARR:
            et = self.u32()
            n = self.u64()
            if et == T_STR:
                for _ in range(n):
                    self.skip_val(T_STR)
            elif et == T_ARR:
                for _ in range(n):
                    self.skip_val(T_ARR)
            else:
                self.read(FMT[et][1] * n)
        else:
            self.read(FMT[t][1])


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: gguf_package_header.py <metadata.gguf> <out-header.gguf>")
    src, dst = sys.argv[1], sys.argv[2]
    b = open(src, 'rb').read()
    r = R(b)
    if r.read(4) != b'GGUF':
        raise SystemExit("not a GGUF: %s" % src)
    ver = r.u32()
    nt = r.u64()
    nkv = r.u64()
    for _ in range(nkv):
        r.s()
        t = r.u32()
        r.skip_val(t)
    kv_end = r.p
    out = bytearray()
    out += b'GGUF'
    out += struct.pack('<I', ver)
    out += struct.pack('<Q', 0)          # n_tensors
    out += struct.pack('<Q', nkv)
    out += b[24:kv_end]
    while len(out) % 32 != 0:
        out += b'\x00'
    open(dst, 'wb').write(out)
    print("GGUF_HEADER_VIEW: src=%s src_tensors=%d out=%s bytes=%d n_kv=%d" %
          (src, nt, dst, len(out), nkv))


if __name__ == "__main__":
    main()
