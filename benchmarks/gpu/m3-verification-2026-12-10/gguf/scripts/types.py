#!/usr/bin/env python3
"""The tensor types of GGUF files, read from each file's header (the tensor table): for each file, every ggml type with the number of tensors of it
and an example tensor's name and shape; the architecture key. Reads the header only.
usage: types.py FILE.gguf..."""
import mmap, os, struct, sys

NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
         14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
         24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4"}
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def table(path):
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    assert m[:4] == b"GGUF"
    _, tensors, keys = struct.unpack_from("<IQQ", m, 4)
    pos = [24]

    def take(fmt):
        v = struct.unpack_from(fmt, m, pos[0])
        pos[0] += struct.calcsize(fmt)
        return v

    def text():
        (n,) = take("<Q")
        pos[0] += n
        return m[pos[0] - n:pos[0]].decode("utf-8", "replace")

    def value(t):
        if t == 8:
            return text()
        if t == 9:
            et, n = take("<IQ")
            for _ in range(n):
                value(et)
            return None
        pos[0] += SIZE[t]
        return m[pos[0] - SIZE[t]:pos[0]]

    meta = {}
    for _ in range(keys):
        k = text()
        meta[k] = value(take("<I")[0])
    out = []
    for _ in range(tensors):
        name = text()
        dims = take("<%dQ" % take("<I")[0])
        ty, off = take("<IQ")
        out.append((name, dims, ty, off))
    return meta, out


for path in sys.argv[1:]:
    meta, ts = table(path)
    by = {}
    for name, dims, ty, _ in ts:
        by.setdefault(ty, []).append((name, dims))
    print("%s: architecture %s, %d tensors" % (os.path.basename(path), meta.get("general.architecture"), len(ts)))
    for ty in sorted(by, key=lambda t: -len(by[t])):
        name, dims = by[ty][0]
        print("  %-6s %4d   e.g. %s %s" % (NAMES.get(ty, "type %d" % ty), len(by[ty]), name, list(dims)))
