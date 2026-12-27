#!/usr/bin/env python3
"""Bit-exact reference for the weight-streaming engine (src/stream_engine.sv).

`SMV Rs` runs the 16-byte descriptor at data-memory address Rs. For every user
u and output o it computes

    y[u][o] = clamp((sum over i of W[o][i] * x[u][i]) >> shift)

with W read from global memory and x, y in data memory. This module builds
the descriptors and the weight images, and computes what a command (or a chain
of them) leaves in data memory.
"""

MAX_IN, MAX_OUT, MAX_USERS = 2048, 512, 4


def pack_weights(W, int8):
    """W[o][i] -> bytes in stream order. 16-byte bursts; burst t*n_out + o
    holds output o's weights for input tile t: 32 int4 (low nibble first) or
    16 int8. Slots past the last input are 0."""
    n_out, n_in, per = len(W), len(W[0]), 16 if int8 else 32
    out = bytearray()
    for t in range(0, n_in, per):
        for o in range(n_out):
            row = list(W[o][t:t + per])
            row += [0] * (per - len(row))
            if int8:
                out += bytes(v & 0xFF for v in row)
            else:
                assert all(-8 <= v <= 7 for v in row), "weight does not fit in int4"
                out += bytes((row[k] & 15) | (row[k + 1] & 15) << 4 for k in range(0, 32, 2))
    return bytes(out)


def descriptor(weights, n_in, n_out, x, y, users=1, int8=False, x_s8=False,
               y_s8=False, stride=0, shift=0, chain=False):
    """The 16 bytes the engine reads. `weights` is a global byte address."""
    assert weights % 16 == 0 and 0 <= weights < 1 << 23
    assert 1 <= n_in <= MAX_IN and 1 <= n_out <= MAX_OUT and 1 <= users <= MAX_USERS
    flags = (users - 1) | int8 << 2 | x_s8 << 3 | y_s8 << 4 | chain << 7
    return (weights.to_bytes(3, "little") + bytes([flags]) + n_in.to_bytes(2, "little")
            + n_out.to_bytes(2, "little") + x.to_bytes(2, "little") + y.to_bytes(2, "little")
            + stride.to_bytes(2, "little") + bytes([shift, 0]))


def interleaved(base, users, u, i):
    """Address of value i of user u: 4 values of user 0, 4 of user 1, ..."""
    return base + (i >> 2) * 4 * users + 4 * u + (i & 3)


def interleaved_len(users, n):
    return ((n + 3) >> 2) * 4 * users


def run(desc, dmem, gmem):
    """Execute the command at `desc`, following its chain. dmem: bytearray
    (changed in place). gmem: anything indexable by global byte address.
    Returns the addresses written."""
    written = []
    while True:
        d = dmem[desc:desc + 16]
        le = lambda a, n: int.from_bytes(d[a:a + n], "little")
        w, flags = le(0, 3), d[3]
        n_in, n_out, x, y, stride, shift = le(4, 2), le(6, 2), le(8, 2), le(10, 2), le(12, 2), d[14]
        users, int8, x_s8, y_s8 = (flags & 3) + 1, flags >> 2 & 1, flags >> 3 & 1, flags >> 4 & 1
        per = 16 if int8 else 32
        res = {}
        for u in range(users):
            xs = [dmem[x + u * stride + i if stride else interleaved(x, users, u, i)] for i in range(n_in)]
            if x_s8:
                xs = [v - 256 if v > 127 else v for v in xs]
            for o in range(n_out):
                acc = 0
                for i, v in enumerate(xs):
                    burst = w + 16 * ((i // per) * n_out + o)
                    if int8:
                        c = gmem[burst + i % 16]
                        c = c - 256 if c > 127 else c
                    else:
                        c = gmem[burst + i % 32 // 2] >> 4 * (i & 1) & 15
                        c = c - 16 if c > 7 else c
                    acc += c * v
                lo, hi = (-128, 127) if y_s8 else (0, 255)
                res[interleaved(y, users, u, o)] = max(lo, min(hi, acc >> shift)) & 0xFF
        for a, v in res.items():
            dmem[a] = v
        written += res
        if not flags >> 7:
            return written
        desc += 16
