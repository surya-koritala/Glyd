#!/usr/bin/env python3
"""The earlier record's cut_blocks.py (../../rtx4080s-gguf-quantized-2026-12-06/scripts/cut_blocks.py) with two choices added: which types to cut, and how
many blocks of a 256-value type a cut takes (2 there; 1 here, to keep the fixture small). A few blocks of each quantized type of a GGUF file, with the
values llama.cpp's own dequantization gives them: the file and the same file rewritten in F32 by llama-quantize (f32.sh). For each type, the first and
the last tensor of that type in the file's table; of each, blocks from its middle. Printed as JSON lines: {"file", "tensor", "type", "first" (the
first value's index in the tensor), "blocks" (hex), "values" (hex, the F32 file's 4 bytes a value, as stored)}.
usage: cut_blocks.py QUANTIZED.gguf F32.gguf [TYPE,TYPE...] [BLOCKS_OF_A_256_VALUE_TYPE]"""
import json, mmap, os, struct, sys

BLOCK = {2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
         10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210)}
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

    align = 32
    for _ in range(keys):
        k = text()
        v = value(take("<I")[0])
        if k == "general.alignment":
            align = struct.unpack("<I", v)[0]
    out = []
    for _ in range(tensors):
        name = text()
        dims = take("<%dQ" % take("<I")[0])
        ty, off = take("<IQ")
        out.append((name, dims, ty, off))
    return m, out, (pos[0] + align - 1) // align * align


q, qt, qd = table(sys.argv[1])
f, ft, fd = table(sys.argv[2])
only = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else None
kblocks = int(sys.argv[4]) if len(sys.argv) > 4 else 2
full = {name: (dims, ty, off) for name, dims, ty, off in ft}
for ty, (tn, values, size) in BLOCK.items():
    if only is not None and tn not in only:
        continue
    of = [t for t in qt if t[2] == ty]
    for name, dims, _, off in ([of[0], of[-1]] if len(of) > 1 else of):
        n = 1
        for d in dims:
            n *= d
        blocks = kblocks if values == 256 else 4
        first = (n // values // 2 + 1) * values
        fdims, fty, foff = full[name]
        assert fty == 0 and fdims == dims, name
        at = qd + off + first // values * size
        print(json.dumps({"file": os.path.basename(sys.argv[1]), "tensor": name, "type": tn, "first": first,
                          "blocks": q[at:at + blocks * size].hex(), "values": f[fd + foff + first * 4:fd + foff + (first + blocks * values) * 4].hex()}))
