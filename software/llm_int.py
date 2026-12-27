#!/usr/bin/env python3
"""stories15M in the decode engine's integers: the specification.

    python3 llm_int.py --fit            fit the integers (a few minutes), write build/llm/int.npz
    python3 llm_int.py --eval           how close they are to the original model
    python3 llm_int.py --image          the SDRAM image the engine runs from (build/llm/engine.bin)

The decode engine (src/llm/llm_engine.sv) runs the whole model by itself:
every matrix product, both halves of attention, and every element-wise step.
This file says exactly what it computes, in integers: `Engine` step by step
from the engine's own SDRAM image, `Fit.run` for whole stories at once. The
engine is checked against `Engine` bit for bit (software/llm_engine.py).

What has to fit, for 8 users in step, in the 8 MB:
  weights      int4, one 8-bit multiplier per row (1 byte), and the common
               3,584 words' score rows int8. 7,000 words in all: the rest
               of the 32,000 get 0.0003% of the probability in these stories.
  key cache    int4. Each head's 48 keys are rotated by a Hadamard matrix
               first (q too, so the scores do not change: it spreads the
               channels that stand out), then get one scale per position.
  value cache  int4, one scale per position and head.
Per user and layer that is 300 bytes a position, 460 KB for 256 positions.

Number formats: x is the residual in 2^-11 units, 18 bits. u are the 8-bit
inputs of a matrix. rshift(v, s) is v / 2^s rounded half up, the only kind of
rounding there is.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llm                                   # noqa: E402  (the model, its tokenizer, the float reference)

I64, F32 = np.int64, np.float32
OUT = llm.OUT
PARAMS = os.path.join(OUT, "int.npz")
D, F, L, H, DH, CTX = 288, 768, 6, 6, 48, 256
VOCAB, COMMON = 7000, 3584                   # words on the chip; the first COMMON have int8 rows
XBITS = 18                                   # residual: 2^-11 units, clipped to 18 bits
XLIM = (1 << (XBITS - 1)) - 1
KV_E0 = 4                                    # scale byte: (mantissa - 16) << 4 | (exponent + KV_E0)
QK_LIM = (1 << 12) - 1                       # keys and queries out of the matrix: 13 bits
H_LIM = (1 << 17) - 1                        # ... and after the Hadamard rotation: 18 bits
DIFF_LIM = (1 << 17) - 1                     # score distances: 18 bits
ACC_LIM = (1 << 17) - 1                      # the attention's weighted sum: 18 bits
# Shifts the engine has as constants (they hardly vary between layers; as
# constants they cost no shifter): the keys' and queries' gains, the shares'
# scale, the attention output.
SK, SQ, SKAP, SO = 19, 21, 21, 20


# ---------------------------------------------------------------- integer arithmetic

def rshift(v, s):
    """v / 2^s, rounded half up. s may be an array; s <= 0 shifts left."""
    v, s = np.asarray(v, I64), np.asarray(s, I64)
    r = np.maximum(s, 0)
    return np.where(s > 0, (v + np.where(s > 0, np.left_shift(I64(1), np.maximum(r - 1, 0)), 0)) >> r, v << np.maximum(-s, 0))


def bitlen(v):
    """Bits of a positive integer (0 for 0), elementwise."""
    v = np.asarray(v, I64)
    out = np.zeros(v.shape, I64)
    for b in range(63, -1, -1):
        out = np.where((out == 0) & (v >> b > 0), b + 1, out)
    return out


def clip(v, lo, hi):
    return np.clip(np.asarray(v, I64), lo, hi)


def matmul(a, b):
    """Integer matrix product through float64: exact while every sum is below 2^53."""
    return np.rint(np.asarray(a, np.float64) @ np.asarray(b, np.float64)).astype(I64)


# ---------------------------------------------------------------- tables (fixed, in the image)

# 17 bits, as the RTL's table: m <= 16 (a sum of squares of 16 or less: a vector of near zeros) would need
# up to 20, and takes 2^17 - 1
RSQRT = np.array([min(round(2 ** 19 / max(m, 1) ** .5), (1 << 17) - 1) for m in range(256)], I64)
EXP2 = np.array([round(2040 * 2 ** (-j / 32)) for j in range(32)], I64)            # 255 * 8 * 2^(-j/32)
RECIP = np.array([round(2 ** 16 / m) if m >= 16 else 0 for m in range(32)], I64)    # mantissas 16..31
SILU = np.array([round((g / 32) / (1 + np.exp(-g / 32)) * 1024) for g in range(-512, 512)], I64)
THETA = 10000. ** (-np.arange(0, DH, 2) / DH)
ROT_C = np.rint(1024 * np.cos(np.arange(CTX)[:, None] * THETA)).astype(I64)       # [pos][pair], 11 bits
ROT_S = np.rint(1024 * np.sin(np.arange(CTX)[:, None] * THETA)).astype(I64)


def hadamard48():
    """H12 (Paley) x H4, entries +-1: H @ H.T = 48."""
    h2 = np.array([[1, 1], [1, -1]], I64)
    qr = {(i * i) % 11 for i in range(1, 11)}
    Q = np.array([[0 if i == j else (1 if (j - i) % 11 in qr else -1) for j in range(11)] for i in range(11)], I64)
    h12 = np.ones((12, 12), I64)
    h12[1:, 1:] = Q + np.eye(11, dtype=I64)
    h12[1:, 0] = -1
    h = np.kron(h12, np.kron(h2, h2))
    assert (h @ h.T == 48 * np.eye(48, dtype=I64)).all()
    return h


HAD = hadamard48()


# ---------------------------------------------------------------- the steps, as the engine does them

def embed(q, M, Ge, she):
    """A word's row (its integers q and multiplier M) back to the residual."""
    return clip(rshift(q * M[..., None] * Ge, she), -XLIM, XLIM)


def norm_scale(x):
    """sum of squares -> (table entry, exponent): 1/sqrt(ss) ~ RSQRT[m] / 2^(19+e)"""
    ss = np.maximum((x * x).sum(-1), 1)
    n = bitlen(ss)
    e = np.where(n <= 8, 0, (n - 7) // 2)
    return RSQRT[ss >> (2 * e)], e


def norm(x, G, s1, s2):
    """RMSNorm and the step to 8 bits: u = x / rms * gain."""
    r, e = norm_scale(x)
    return clip(rshift(rshift(x * G, s1) * r[..., None], s2 + e[..., None]), -127, 127)


def requant(acc, M, sh):
    return rshift(acc * M, sh)


def rotate(y, pos):
    """Rotary rotation of pairs (2j, 2j+1) in each head; pos per row."""
    c, s = np.tile(ROT_C[pos], H), np.tile(ROT_S[pos], H)
    e, o = y[..., 0::2], y[..., 1::2]
    out = np.empty_like(y)
    out[..., 0::2] = rshift(e * c - o * s, 10)
    out[..., 1::2] = rshift(e * s + o * c, 10)
    return out


def hadamard(y):
    """Each head's 48 values through HAD."""
    return (y.reshape(y.shape[:-1] + (H, DH)) @ HAD.T).reshape(y.shape)


def kv_quant(y):
    """Per head: a scale (mantissa m in 16..31, exponent e) and 4-bit values,
    y ~ q * m * 2^e / 16."""
    yh = y.reshape(y.shape[:-1] + (H, DH))
    amax = np.abs(yh).max(-1)
    A = (amax * 4369) >> 11                                    # amax * 32/15: the largest maps to 7.5
    e = np.where(A > 0, bitlen(A) - 5, -KV_E0)
    m = np.where(A > 0, rshift(A, e), 16)
    e = np.where(m == 32, e + 1, e)
    m = np.where(m == 32, 16, m)
    e = clip(e, -KV_E0, 15 - KV_E0)
    q = clip(rshift(yh * RECIP[m][..., None], 12 + e[..., None]), -8, 7)
    return q.reshape(y.shape), m, e


def scores(raw, m, e, EK):
    """q.k with the key's scale m * 2^e, in units of 2^EK (one per layer)."""
    return rshift(raw * m, EK - e)


def weights(a, m, e, EV):
    """A share times the value's scale m * 2^e, in units of 2^(EV+1): 8 bits."""
    return np.minimum(rshift(a * m, 5 + EV - e), 255)


def att_out(acc, tot, Go, so):
    """The weighted sum over the shares' total, times a gain: 8 bits. The sum is clipped to
    18 bits first, as the engine keeps it (on the eval stories it stays under 2^15)."""
    return clip(rshift(clip(acc, -ACC_LIM, ACC_LIM) * ((Go << 11) // tot), so), -127, 127)


def shares(sc, kap, skap):
    """Softmax numerators as u8: 255 * 2^(-d/32), d from the distance to the largest score."""
    diff = np.minimum(sc.max(-1, keepdims=True) - sc, DIFF_LIM)
    d = np.minimum(rshift(diff * kap, skap), 1023)
    return rshift(EXP2[d & 31], (d >> 5) + 3)


def silu_mul(g, w):
    return clip(rshift(SILU[clip(g, -512, 511) + 512] * clip(w, -(1 << 15), (1 << 15) - 1), 14), -127, 127)


# ---------------------------------------------------------------- fitting

def gptq(W, Hs, s, lo, hi):
    """Round W ~ s * Q column by column, spreading each column's error over
    the ones not rounded yet (GPTQ); blocks of 32 for speed."""
    n = len(Hs)
    order = np.argsort(-np.diag(Hs))
    A = Hs + np.eye(n) * .01 * np.trace(Hs) / n
    U = np.linalg.cholesky(np.linalg.inv(A[np.ix_(order, order)])).T.astype(F32)
    W, Q = W[:, order].astype(F32).copy(), np.empty(W.shape, I64)
    for b in range(0, n, 32):
        e = min(b + 32, n)
        E = np.empty((len(W), e - b), F32)
        for i in range(b, e):
            q = np.clip(np.rint(W[:, i] / s), lo, hi)
            Q[:, order[i]] = q
            E[:, i - b] = (W[:, i] - q * s) / U[i, i]
            W[:, i + 1:e] -= np.outer(E[:, i - b], U[i, i + 1:e])
        W[:, e:] -= E @ U[b:e, e:]
    return Q


def fit_rows(W, u, unit, bits):
    """Integers Q and 8-bit multipliers M with one shift, so that
    rshift((u @ Q.T) * M, sh) ~ (u @ W.T) / unit."""
    Hs = (u.T.astype(np.float64) @ u) / len(u)
    top = np.abs(W).max(1) + 1e-20
    hi = 2 ** (bits - 1) - 1
    span = (top / (hi + .5) / unit).max()
    sh = int(np.floor(np.log2(255 / span)))
    best = None
    for f in ((1., .88, .77, .66, .55) if bits < 8 else (1.,)):
        M = np.clip(np.rint(top / (hi + .5) * f / unit * 2. ** sh), 1, 255)
        s = (M * 2. ** -sh * unit).astype(F32)
        q = gptq(W, Hs, s, -hi - 1, hi) if bits < 8 else np.clip(np.rint(W / s[:, None]), -128, 127).astype(I64)
        E = q * s[:, None] - W
        loss = ((E @ Hs.astype(F32)) * E).sum(1)
        if best is None:
            best = [loss, M, q]
        else:
            take = loss < best[0]
            best = [np.where(take, loss, best[0]), np.where(take, M, best[1]), np.where(take[:, None], q, best[2])]
    return dict(q=best[2].astype(I64), M=best[1].astype(I64), sh=sh)


def input_gains(xh, W):
    """Per-element steps for the 8-bit inputs: between one step for all and
    each element its own (SmoothQuant's alpha), whichever loses least."""
    pk = np.quantile(np.abs(xh), .9995, axis=0) + 1e-6
    best = None
    for alpha in (0., .5):
        c = pk ** alpha
        st = c * (pk / c).max() / 127
        u = np.clip(np.rint(xh / st), -127, 127)
        Wu = W * st
        s = np.abs(Wu).max(1) / 7.5 * .77
        loss = ((s ** 2 / 12) / (W ** 2).sum(1)).mean() * np.trace(u.T @ u / len(u)) \
            + (((xh - u * st) @ W[::7].T) ** 2).mean() / (W[::7] ** 2).sum(1).mean()
        if best is None or loss < best[0]:
            best = loss, st
    return best[1].astype(F32)


def norm_params(x, W, st):
    """G, s1, s2 of norm(): u = xh / st with xh = x / rms(x) (x in 2^-11 units)."""
    g = np.sqrt(D) / st
    gs = int(np.floor(np.log2(65535 / g.max())))
    G = np.clip(np.rint(g * 2. ** gs), 1, 65535).astype(I64)
    s1 = 16                                            # x * G >> 16 fits 18 bits: both products fit 18x18
    return dict(G=G, s1=s1, s2=gs + 19 - s1)


def unit_for(G, s1, s2):
    """What one step of norm()'s output is worth, per element, in units of
    x / rms(x): u = x * G * 2^(19-s1-s2) / sqrt(ss) = xh * G * 2^(19-s1-s2) / sqrt(D)."""
    return (np.sqrt(D) / (G * 2. ** (19 - s1 - s2))).astype(F32)


class Fit:
    """Runs the model in the engine's integers over whole stories at once,
    fitting each parameter the first time it is needed, on the inputs that the
    integer layers before it really produce. With p given, nothing is fitted."""

    def __init__(self, m, p=None):
        self.m, self.p, self.fitting = m, ({} if p is None else p), p is None

    def get(self, key, make):
        if key not in self.p:
            assert self.fitting, f"no parameter {key}"
            t = time.time()
            self.p[key] = make()
            print(f"  fitted {key[0]} {key[1] if len(key) > 1 else ''} ({time.time() - t:.0f} s)", flush=True)
        return self.p[key]

    def matrix(self, key, Ws, u, units, bits=4):
        """Matrices sharing the inputs u; each with its output unit. Returns integer outputs."""
        p = self.get(key, lambda: [fit_rows(W, u, unit, bits) for W, unit in zip(Ws, units)])
        acc = matmul(u, np.concatenate([b["q"] for b in p]).T)
        out, at = [], 0
        for b in p:
            n = len(b["q"])
            out.append(requant(acc[:, at:at + n], b["M"], b["sh"]))
            at += n
        return out

    def run(self, text, trace=None):
        """text: (stories, positions) of word rows on the chip (0..VOCAB-1). Returns
        word scores (rows, VOCAB) and, with trace, the residual after each layer."""
        m, p = self.m, self.p
        B, T = text.shape
        rows = text.reshape(-1)
        pos = np.tile(np.arange(T), B)
        if ("emb",) in p:
            e = p["emb",]
            x = np.empty((len(rows), D), I64)
            c = rows < COMMON
            x[c] = embed(e["q_c"][rows[c]], e["M_c"][rows[c]], e["Ge"], e["she_c"])
            x[~c] = embed(e["q_r"][rows[~c] - COMMON], e["M_r"][rows[~c] - COMMON], e["Ge"], e["she_r"])
        else:                                                # before the word table is fitted
            x = clip(np.rint(m.emb[m.keep[rows]] * 2048), -XLIM, XLIM)
        past = np.tril(np.ones((T, T), bool))
        for l in range(L):
            # ---- attention
            W = np.concatenate([m.wk[l], m.wv[l], m.wq[l]]) * m.anorm[l]
            xh = x / np.sqrt((x.astype(np.float64) ** 2).mean(1, keepdims=True))
            n1 = self.get(("n1", l), lambda: norm_params(x, W, input_gains(xh, W)))
            u = norm(x, n1["G"], n1["s1"], n1["s2"])
            st = unit_for(n1["G"], n1["s1"], n1["s2"])
            Wu = W * st
            a = self.get(("att", l), lambda: self.fit_att(l, u, Wu, pos))
            yk, yv, yq = self.matrix(("qkv", l), [Wu[:D], Wu[D:2 * D], Wu[2 * D:]], u, [a["uk"], a["uv"], a["uq"]])
            yk, yq = clip(yk, -QK_LIM, QK_LIM), clip(yq, -QK_LIM, QK_LIM)
            yv = clip(yv, -(1 << 15), (1 << 15) - 1)
            kh = clip(hadamard(rotate(yk, pos)), -H_LIM, H_LIM)
            qh = clip(hadamard(rotate(yq, pos)), -H_LIM, H_LIM)
            k4, km, ke = kv_quant(rshift(kh * a["Ck"], a["sk"]))
            v4, vm, ve = kv_quant(yv)
            q8 = clip(rshift(qh * a["Cq"], a["sq"]), -127, 127)
            hd = lambda z: z.reshape(B, T, H, -1).swapaxes(1, 2)          # (B, H, T, ...)
            q8, k4, v4 = hd(q8), hd(k4), hd(v4)
            km, ke, vm, ve = (z.reshape(B, T, H).swapaxes(1, 2) for z in (km, ke, vm, ve))
            # scores: query position p over key positions t <= p
            raw = matmul(q8, k4.swapaxes(2, 3))                            # (B, H, Tq, Tk)
            sc = scores(raw, km[:, :, None, :], ke[:, :, None, :], a["EK"])
            sc = np.where(past, sc, -(1 << 40))
            sh_ = np.where(past, shares(sc, a["kap"][None, :, None, None], a["skap"]), 0)
            tot = sh_.sum(-1)
            a2 = weights(sh_, vm[:, :, None, :], ve[:, :, None, :], a["EV"])
            acc = matmul(a2, v4)                                           # (B, H, T, DH)
            if "Go" not in a:
                a["Go"], a["so"] = self.fit_go(acc, a["EV"], tot)
            u = att_out(acc, tot[..., None], a["Go"][None, :, None, None], a["so"])
            u = u.swapaxes(1, 2).reshape(-1, D)
            gh = a["Go"] * 2. ** (10 - a["EV"] - a["so"])                    # the gain as the integers give it
            wo = m.wo[l] * (a["uv"] / np.repeat(gh, DH))
            x = clip(x + clip(self.matrix(("wo", l), [wo], u, [F32(1 / 2048)])[0], -XLIM, XLIM), -XLIM, XLIM)
            # ---- feed forward
            W = np.stack([m.w1[l], m.w3[l]], 1).reshape(2 * F, D) * m.fnorm[l]        # rows g0, w0, g1, w1, ...
            xh = x / np.sqrt((x.astype(np.float64) ** 2).mean(1, keepdims=True))
            n2 = self.get(("n2", l), lambda: norm_params(x, W, input_gains(xh, W)))
            u = norm(x, n2["G"], n2["s1"], n2["s2"])
            st = unit_for(n2["G"], n2["s1"], n2["s2"])
            Wu = W * st
            f = self.get(("ffn", l), lambda: self.fit_ffn(l, u, Wu))
            g, w = self.matrix(("w13", l), [Wu[0::2], Wu[1::2]], u, [F32(1 / 32), f["sth"] / 16])
            h = silu_mul(g, w)
            x = clip(x + clip(self.matrix(("w2", l), [m.w2[l] * f["sth"]], h, [F32(1 / 2048)])[0], -XLIM, XLIM), -XLIM, XLIM)
            if trace is not None:
                trace.append(x.copy())
        # ---- word scores
        E = m.emb[m.keep[:VOCAB]] * m.norm
        xh = x / np.sqrt((x.astype(np.float64) ** 2).mean(1, keepdims=True))
        n3 = self.get(("n3",), lambda: norm_params(x, E, input_gains(xh, E)))
        u = norm(x, n3["G"], n3["s1"], n3["s2"])
        st = unit_for(n3["G"], n3["s1"], n3["s2"])
        Eu = E * st
        zc = self.matrix(("common",), [Eu[:COMMON]], u, [F32(1 / 64)], bits=8)[0]
        zr = self.matrix(("rare",), [Eu[COMMON:]], u, [F32(1 / 64)], bits=4)[0]
        if self.fitting and ("emb",) not in p:
            self.fit_emb(st)
        return np.concatenate([zc, zr], 1)

    # -- the fits of single parts
    def fit_att(self, l, u, Wu, pos):
        m = self.m
        y = (u.astype(F32) @ Wu.T).astype(np.float64)                     # real k, v, q
        k, v, q = y[:, :D], y[:, D:2 * D], y[:, 2 * D:]
        per_head = lambda z: np.repeat(np.abs(z).reshape(len(z), H, DH).max((0, 2)), DH)
        uk, uq = per_head(k) / 2 ** 11, per_head(q) / 2 ** 11              # one unit per head: the rotations mix its channels
        uv = (v.std(0) + 1e-9) / 64                                        # per channel: equal spread before the per-head scale
        ik = clip(np.rint(k / uk), -QK_LIM, QK_LIM)
        iq = clip(np.rint(q / uq), -QK_LIM, QK_LIM)
        kh = clip(hadamard(rotate(ik, pos)), -H_LIM, H_LIM).astype(np.float64)
        qh = clip(hadamard(rotate(iq, pos)), -H_LIM, H_LIM).astype(np.float64)
        ck = 64 / (kh.std(0) + 1e-9)                                       # kn about 64 per unit of spread
        sk = SK
        assert ck.max() * 2. ** sk <= 65535, "the keys' gains do not fit 16 bits at the fixed shift"
        Ck = np.clip(np.rint(ck * 2. ** sk), 1, 65535).astype(I64)
        # q8 = qh * lam / Ck': scores then need only the keys' scale per position
        lam = np.quantile(np.abs(qh * (2. ** sk / Ck)).reshape(len(qh), H, DH), .99995, axis=(0, 2))
        lam = 127 / lam
        cq = np.repeat(lam, DH) * 2. ** sk / Ck
        sq = SQ
        assert cq.max() * 2. ** sq <= 65535, "the queries' gains do not fit 16 bits at the fixed shift"
        Cq = np.clip(np.rint(cq * 2. ** sq), 1, 65535).astype(I64)
        # score z = raw * m * 2^e * beta; d = (max - z) * 32 / ln 2
        # qh.kh = raw * m * 2^e / (16 lam); q.k = qh.kh / 48 * uq * uk (the Hadamard's 48)
        beta = uq[::DH] * uk[::DH] / (16 * 48 * lam * np.sqrt(DH))
        # one exponent per layer for the scores and for the value weights: the largest the fit data shows
        _, _, ke = kv_quant(rshift(kh.astype(I64) * Ck, sk))
        _, _, ve = kv_quant(clip(np.rint(v / uv), -(1 << 15), (1 << 15) - 1))
        EK, EV = int(ke.max()), int(ve.max())
        while True:                       # a distance at the cap must still give a share of 0 (d >= 288)
            kap = beta * 2. ** EK * 32 / np.log(2)
            if DIFF_LIM * kap.min() >= 2 * 288:
                break
            EK += 1
        skap = SKAP
        assert kap.max() * 2. ** skap <= 65535, "the shares' scale does not fit 16 bits at the fixed shift"
        Kap = np.clip(np.rint(kap * 2. ** skap), 1, 65535).astype(I64)
        return dict(uk=uk.astype(F32), uv=uv.astype(F32), uq=uq.astype(F32), Ck=Ck, sk=sk, Cq=Cq, sq=sq,
                    kap=Kap, skap=skap, EK=EK, EV=EV)

    def fit_go(self, acc, EV, tot):
        """The attention output's gain per head: its largest value maps to 127.
        u = acc * ((Go << 11) // tot) >> so ~ mean * gh, mean = acc * 2^(EV+1) / tot."""
        mean = acc * 2. ** (EV + 1) / tot[..., None]                       # (B, H, T, DH), in v's units
        gh = 127 / (np.abs(mean).max((0, 2, 3)) * 1.02)
        # Go * 2^11 / 2^so = gh * 2^(EV+1)
        so = SO
        assert gh.max() * 2. ** (so + EV - 10) <= 65535, "the output gain does not fit 16 bits at the fixed shift"
        Go = np.clip(np.rint(gh * 2. ** (so + EV - 10)), 1, 65535).astype(I64)
        return Go, so

    def fit_ffn(self, l, u, Wu):
        m = self.m
        y = (u.astype(F32) @ Wu.T).astype(np.float64)
        g, w = y[:, 0::2], y[:, 1::2]
        h = g / (1 + np.exp(-g)) * w
        pk = np.quantile(np.abs(h), .9995, axis=0) + 1e-6
        c = pk ** .5
        sth = c * (pk / c).max() / 127
        return dict(sth=sth.astype(F32))

    def fit_emb(self, st):
        """Input words from the score rows: x = q * M * Ge >> she."""
        m, p = self.m, self.p
        ge = 1 / (st * m.norm)
        gs = int(np.floor(np.log2(32767 / np.abs(ge).max())))
        Ge = np.rint(ge * 2. ** gs).astype(I64)
        pc, pr = p["common",][0], p["rare",][0]
        # real emb = q * M * 2^-sh / 64 / (st * norm) -> x = emb * 2^11
        p["emb",] = dict(q_c=pc["q"], M_c=pc["M"], q_r=pr["q"], M_r=pr["M"], Ge=Ge,
                         she_c=pc["sh"] + gs - 5, she_r=pr["sh"] + gs - 5)


# ---------------------------------------------------------------- the SDRAM image

USERS = 8
GMEM = 1 << 23
KV_ROW = D // 2                              # bytes of one position's keys (or values): 4 bits each
KV_SC = 2 * H                                # its scale bytes: 6 for the keys' heads, then 6 for the values': 3 words
KV_KROW = KV_SC + KV_ROW                     # in the keys' region a position is its scales, then its keys: 39 words
KV_BLOCK = CTX * KV_KROW + CTX * KV_ROW      # one user and layer: (scales, keys) per position, then values


CHUNK = 1024                                 # rows of a matrix whose multipliers are read ahead of them


def up16(n):
    return -(-n // 16) * 16


def chunks(base, rows, row_bytes):
    """A matrix in the image: chunks of up to CHUNK rows, each its rows'
    8-bit multipliers (padded to 16 bytes) and then the rows.
    Returns (multipliers address, rows address, rows) for each chunk."""
    out, at = [], base
    for r0 in range(0, rows, CHUNK):
        n = min(CHUNK, rows - r0)
        out.append((at, at + up16(n), n))
        at += up16(n) + n * row_bytes
    return out


def mat_bytes(rows, row_bytes):
    c = chunks(0, rows, row_bytes)
    return c[-1][1] + c[-1][2] * row_bytes


def layout():
    """Byte addresses of everything in the image. Every region starts on a
    16-byte burst; a word is 4 bytes, little-endian."""
    lay, at = {}, 0

    def put(name, n):
        nonlocal at
        lay[name] = at
        at += up16(n)
    for l in range(L):
        put(("hdr", l), 32)
        for v in ("G1", "G2", "Ck", "Cq"):
            put((v, l), 2 * D)
        put(("kap", l), 2 * H)
        put(("Go", l), 2 * H)
        for mat, rows, n_in in MATS:
            put((mat, l), mat_bytes(rows, n_in // 2))
    put(("hdr",), 16)
    put(("G3",), 2 * D)
    put(("Ge",), 2 * D)
    put(("cls_c",), mat_bytes(COMMON, D))
    put(("cls_r",), mat_bytes(VOCAB - COMMON, D // 2))
    put(("rot",), CTX * 4 * (DH // 2))
    put(("prompt",), USERS * CTX * 2)
    put(("plen",), USERS * 2)
    lay["weights_end"] = at
    lay["kv"] = at
    at += USERS * L * KV_BLOCK
    lay["end"] = at
    assert at <= GMEM, f"the image needs {at} bytes, {GMEM} there are"
    return lay


MATS = (("qkv", 3 * D, D), ("wo", D, D), ("w13", 2 * F, D), ("w2", D, F))


def kv_addr(lay, u, l):
    k = lay["kv"] + (u * L + l) * KV_BLOCK
    return dict(k=k, v=k + CTX * KV_KROW)


def nibbles(q):
    """int4 rows -> bytes: two values a byte, the first in the low nibble."""
    q = np.asarray(q, I64).reshape(len(q), -1, 2) & 15
    return (q[..., 0] | q[..., 1] << 4).astype(np.uint8).tobytes()


def int8_rows(q):
    """int8 rows -> bytes, as the engine streams them: per 8 values a word of their
    low nibbles (unsigned) and then a word of their high nibbles (signed), value j's
    in nibble j. Every lane then takes byte j of its inputs, as for int4."""
    q = np.asarray(q, I64).reshape(len(q), -1, 8)
    return nibbles(np.stack([q & 15, (q >> 4) & 15], 2).reshape(len(q), -1))


def image(p, prompts=()):
    """The 8 MB the engine runs from. prompts: up to USERS lists of word rows."""
    lay, g = layout(), np.zeros(GMEM, np.uint8)

    def put(name, data, at=None):
        data = np.frombuffer(bytes(data), np.uint8)
        a = lay[name] if at is None else at
        g[a:a + len(data)] = data

    def put_matrix(name, M, rows, row_bytes):
        """rows: bytes of all rows, row_bytes each"""
        for i, (ma, ra, n) in enumerate(chunks(lay[name], len(M), row_bytes)):
            put(None, np.asarray(M[i * CHUNK:i * CHUNK + n]).astype(np.uint8).tobytes(), ma)
            put(None, rows[i * CHUNK * row_bytes:(i * CHUNK + n) * row_bytes], ra)
    u16 = lambda v: np.asarray(v, "<u2").tobytes()
    s16 = lambda v: np.asarray(v, "<i2").tobytes()
    for l in range(L):
        a, n1, n2 = p["att", l], p["n1", l], p["n2", l]
        qkv, wo, w13, w2 = p["qkv", l], p["wo", l][0], p["w13", l], p["w2", l][0]
        put(("hdr", l), [qkv[0]["sh"], qkv[1]["sh"], qkv[2]["sh"], wo["sh"], w13[0]["sh"], w13[1]["sh"], w2["sh"],
                         n1["s1"], n1["s2"], n2["s1"], n2["s2"], a["sk"], a["sq"], a["skap"], a["so"],
                         a["EK"] + 16, a["EV"] + 16])
        assert 0 <= a["EK"] + 16 < 256 and 0 <= a["EV"] + 16 < 256
        assert n1["s1"] == n2["s1"] == 16, "the engine's norm shifts by 16 first (norm_params)"
        assert (a["sk"], a["sq"], a["skap"], a["so"]) == (SK, SQ, SKAP, SO), "the engine has these shifts as constants"
        assert a["EV"] >= 3, "the engine's value weights shift left by at most 3 (EV >= 3)"
        assert 5 <= a["EK"] <= 9, "the engine's score shifts are -6..13 (EK in 5..9)"
        assert all(1 <= m["sh"] <= 16 for m in (*qkv, wo, *w13, w2)), "the engine's row shifts are 1..16"
        assert 10 <= n1["s2"] <= 13 and 10 <= n2["s2"] <= 13, "the engine's norm shifts s2 + e start at 10"
        put(("G1", l), u16(n1["G"]))
        put(("G2", l), u16(n2["G"]))
        put(("Ck", l), u16(a["Ck"]))
        put(("Cq", l), u16(a["Cq"]))
        put(("kap", l), u16(a["kap"]))
        put(("Go", l), u16(a["Go"]))
        put_matrix(("qkv", l), np.concatenate([b["M"] for b in qkv]), nibbles(np.concatenate([b["q"] for b in qkv])), D // 2)
        put_matrix(("wo", l), wo["M"], nibbles(wo["q"]), D // 2)
        put_matrix(("w13", l), np.stack([w13[0]["M"], w13[1]["M"]], 1).reshape(-1),
                   nibbles(np.stack([w13[0]["q"], w13[1]["q"]], 1).reshape(2 * F, D)), D // 2)
        put_matrix(("w2", l), w2["M"], nibbles(w2["q"]), F // 2)
    n3, e, pc, pr = p["n3",], p["emb",], p["common",][0], p["rare",][0]
    assert n3["s1"] == 16 and 10 <= n3["s2"] <= 13
    assert 1 <= pc["sh"] <= 16 and 1 <= pr["sh"] <= 16, "the engine's row shifts are 1..16"
    assert 15 <= e["she_c"] <= 22 and 15 <= e["she_r"] <= 22, "the engine's embedding shifts are 15..22"
    put(("hdr",), [n3["s1"], n3["s2"], pc["sh"], pr["sh"], e["she_c"], e["she_r"]] + [0] * 10)
    put(("G3",), u16(n3["G"]))
    put(("Ge",), s16(e["Ge"]))
    put_matrix(("cls_c",), pc["M"], int8_rows(pc["q"]), D)
    put_matrix(("cls_r",), pr["M"], nibbles(pr["q"]), D // 2)
    put(("rot",), s16(np.stack([ROT_C, ROT_S], -1).reshape(-1)))
    for u, pr_ in enumerate(prompts):
        assert 1 <= len(pr_) <= CTX and all(0 <= r < VOCAB for r in pr_)
        g[lay["prompt",] + u * CTX * 2:][:2 * len(pr_)] = np.frombuffer(u16(pr_), np.uint8)
        g[lay["plen",] + 2 * u:][:2] = np.frombuffer(u16([len(pr_)]), np.uint8)
    return g


def svh(path):
    """src/llm/llm_layout.svh: the image's word addresses for the RTL. Every layer's
    block has the same shape; the engine steps from one to the next."""
    lay = layout()
    w = lambda a: a // 4
    L0, L1 = lay["hdr", 0], lay["hdr", 1]
    for l in range(L):
        for k in ("hdr", "G1", "G2", "Ck", "Cq", "kap", "Go") + tuple(m for m, _, _ in MATS):
            assert lay[k, l] - lay["hdr", l] == lay[k, 0] - L0, "the layers' blocks differ"
        assert lay["hdr", l] == L0 + l * (L1 - L0)
    kv = kv_addr(lay, 0, 0)
    out = ["// Generated by software/llm_int.py (svh): word addresses of the decode engine's image.",
           "// Do not edit; regenerate with `python3 software/llm_int.py --svh`.",
           f"localparam integer LAYER_W = {w(L1 - L0)};        // one layer's block"]
    for k in ("hdr", "G1", "G2", "Ck", "Cq", "kap", "Go") + tuple(m for m, _, _ in MATS):
        out.append(f"localparam integer O_{k.upper()} = {w(lay[k, 0] - L0)};")
    for k in ("hdr", "G3", "Ge", "cls_c", "cls_r", "rot", "prompt", "plen"):
        out.append(f"localparam integer A_{k.upper()} = {w(lay[k,])};")
    out += [f"localparam integer A_LAYER0 = {w(L0)};",
            f"localparam integer A_KV = {w(lay['kv'])};",
            f"localparam integer KV_BLOCK_W = {w(KV_BLOCK)};      // one user and layer",
            f"localparam integer KV_V_OFF = {w(kv['v'] - kv['k'])};",
            f"localparam integer KV_KROW_W = {w(KV_KROW)};       // a position in the keys' region: 3 words of scales, 36 of keys",
            f"localparam integer CHUNK = {CHUNK};",
            f"localparam integer SK = {SK}, SQ = {SQ}, SKAP = {SKAP}, SO = {SO};   // the spec's fixed shifts",
            f"localparam integer IMAGE_END_W = {w(lay['end'])};"]
    # each matrix's stream: its words, and the score table's chunks (the embedding reads single rows)
    for name, rows, rb in (("QKV", 3 * D, D // 2), ("WO", D, D // 2), ("W13", 2 * F, D // 2), ("W2", D, F // 2),
                           ("CLSC", COMMON, D), ("CLSR", VOCAB - COMMON, D // 2)):
        out.append(f"localparam integer W_{name} = {w(mat_bytes(rows, rb))};")
    for name, rows, rb in (("CLSC", COMMON, D), ("CLSR", VOCAB - COMMON, D // 2)):
        c = chunks(0, rows, rb)
        out.append(f"localparam integer {name}_CHUNK_W = {w(c[1][0]) if len(c) > 1 else 0};    // a full chunk")
        out.append(f"localparam integer {name}_LAST = {len(c) - 1};          // the last chunk, and its multipliers' words")
        out.append(f"localparam integer {name}_LAST_MW = {w(c[-1][1] - c[-1][0])};")
    # each user's and layer's cache block, by {user, layer}: a table, where a product would be a chain of adders
    out.append("function automatic [20:0] kv_base(input [5:0] ul);    // {user, layer}")
    out.append("    case (ul)")
    for u in range(USERS):
        for l in range(L):
            out.append(f"        6'd{u * 8 + l}: kv_base = 21'd{w(kv_addr(lay, u, l)['k'])};")
    out.append("        default: kv_base = 21'd0;")
    out.append("    endcase")
    out.append("endfunction")
    open(path, "w").write("\n".join(out) + "\n")
    # the fixed tables, as hex for $readmemh
    d = os.path.dirname(path)
    open(os.path.join(d, "llm_rsqrt.hex"), "w").write("\n".join(f"{v:05x}" for v in RSQRT) + "\n")
    open(os.path.join(d, "llm_silu.hex"), "w").write("\n".join(f"{v & 0xffff:04x}" for v in SILU) + "\n")


# ---------------------------------------------------------------- the engine, one position at a time

class Engine:
    """What src/llm_engine.sv does, step by step, reading only the image (and
    writing its caches into it). It keeps nothing between positions but the
    word each user is at; the caches are in the image."""

    def __init__(self, g, users):
        self.g, self.users, self.lay = g, users, layout()
        self.trace = []
        self.ckpt = []                       # (position, checkpoint id, values): what the RTL's testbench dumps

    def mark(self, pos, cid, v):
        self.ckpt.append((pos, cid, np.asarray(v, I64).reshape(self.users, -1).copy()))

    # -- reading the image
    def b(self, a, n):
        return self.g[a:a + n]

    def u16(self, a, n):
        return self.b(a, 2 * n).view("<u2").astype(I64)

    def s16(self, a, n):
        return self.b(a, 2 * n).view("<i2").astype(I64)

    def int4(self, a, rows, n_in):
        z = self.b(a, rows * n_in // 2).astype(I64)
        q = np.stack([z & 15, z >> 4], -1).reshape(rows, n_in)
        return np.where(q > 7, q - 16, q)

    def int8(self, a, rows, n_in):
        z = self.b(a, rows * n_in).astype(I64)
        q = np.stack([z & 15, z >> 4], -1).reshape(rows, n_in // 8, 2, 8)        # row, 8 values, low/high, value
        return (np.where(q[:, :, 1] > 7, q[:, :, 1] - 16, q[:, :, 1]) * 16 + q[:, :, 0]).reshape(rows, n_in)

    def rows(self, name, rows, n_in, int8=False):
        """A matrix's multipliers and integers, from its chunks."""
        rb = n_in if int8 else n_in // 2
        M, W = [], []
        for ma, ra, n in chunks(self.lay[name], rows, rb):
            M.append(self.b(ma, n).astype(I64))
            W.append(self.int8(ra, n, n_in) if int8 else self.int4(ra, n, n_in))
        return np.concatenate(M), np.concatenate(W)

    def row(self, name, rows, n_in, r, int8=False):
        """One row r of a matrix (its multiplier and integers), as the embedding reads it."""
        rb = n_in if int8 else n_in // 2
        ma, ra, n = chunks(self.lay[name], rows, rb)[r // CHUNK]
        q = self.int8(ra + (r % CHUNK) * rb, 1, n_in) if int8 else self.int4(ra + (r % CHUNK) * rb, 1, n_in)
        return int(self.g[ma + r % CHUNK]), q[0]

    def matrix(self, name, rows, n_in, u, shifts):
        """Rows streamed from the image; shifts cycle over the rows (w13: g, w, g, w, ...)
        or go by blocks of equal size (qkv: k, v, q)."""
        M, W = self.rows(name, rows, n_in)
        return rshift((u @ W.T) * M, np.asarray(shifts, I64))

    def step(self, rows, pos):
        """rows: the word (row) of each user at this position. Returns the next words' scores (users, VOCAB)."""
        lay, U = self.lay, self.users
        g = lambda a, n: self.b(a, n).astype(I64)
        fh = g(lay["hdr",], 16)
        n3s1, n3s2, shc, shr, shec, sher = fh[:6]
        Ge = self.s16(lay["Ge",], D)
        x = np.empty((U, D), I64)
        for u, r in enumerate(rows):
            if r < COMMON:
                M, q = self.row(("cls_c",), COMMON, D, r, int8=True)
                x[u] = embed(q, np.asarray(M), Ge, shec)
            else:
                M, q = self.row(("cls_r",), VOCAB - COMMON, D, r - COMMON)
                x[u] = embed(q, np.asarray(M), Ge, sher)
        self.mark(pos, 1, x)
        posv = np.full(U, pos)
        for l in range(L):
            hd = g(lay["hdr", l], 32)
            hd[15:17] -= 16
            shk, shv, shq, shwo, shg, shw, shw2, a1, a2, b1, b2, sk, sq, skap, so, EK, EV = hd[:17]
            # attention
            cb = 16 * (l + 1)
            u = norm(x, self.u16(lay["G1", l], D), a1, a2)
            self.mark(pos, cb + 0, u)
            y = self.matrix(("qkv", l), 3 * D, D, u, np.repeat([shk, shv, shq], D))
            yk, yq = clip(y[:, :D], -QK_LIM, QK_LIM), clip(y[:, 2 * D:], -QK_LIM, QK_LIM)
            yv = clip(y[:, D:2 * D], -(1 << 15), (1 << 15) - 1)
            kh = clip(hadamard(rotate(yk, posv)), -H_LIM, H_LIM)
            qh = clip(hadamard(rotate(yq, posv)), -H_LIM, H_LIM)
            k4, km, ke = kv_quant(rshift(kh * self.u16(lay["Ck", l], D), sk))
            v4, vm, ve = kv_quant(yv)
            q8 = clip(rshift(qh * self.u16(lay["Cq", l], D), sq), -127, 127)
            self.mark(pos, cb + 1, q8)
            self.mark(pos, cb + 7, k4)
            self.mark(pos, cb + 8, v4)
            self.mark(pos, cb + 9, np.concatenate([(km - 16) << 4 | (ke + KV_E0), (vm - 16) << 4 | (ve + KV_E0)], 1))
            kap, Go = self.u16(lay["kap", l], H), self.u16(lay["Go", l], H)
            att = np.empty((U, D), I64)
            for uu in range(U):
                c = kv_addr(lay, uu, l)
                # this position joins the cache
                kr = c["k"] + pos * KV_KROW
                self.g[kr:][:H] = ((km[uu] - 16) << 4 | (ke[uu] + KV_E0)).astype(np.uint8)
                self.g[kr + H:][:H] = ((vm[uu] - 16) << 4 | (ve[uu] + KV_E0)).astype(np.uint8)
                self.g[kr + KV_SC:][:KV_ROW] = np.frombuffer(nibbles(k4[uu:uu + 1]), np.uint8)
                self.g[c["v"] + pos * KV_ROW:][:KV_ROW] = np.frombuffer(nibbles(v4[uu:uu + 1]), np.uint8)
                n = pos + 1
                rowsk = g(c["k"], n * KV_KROW).reshape(n, KV_KROW)
                ks, vs = rowsk[:, :H], rowsk[:, H:KV_SC]
                kmm, kee = (ks >> 4) + 16, (ks & 15) - KV_E0
                vmm, vee = (vs >> 4) + 16, (vs & 15) - KV_E0
                K = np.stack([self.int4(c["k"] + t * KV_KROW + KV_SC, 1, D)[0] for t in range(n)]).reshape(n, H, DH)
                V = self.int4(c["v"], n, D).reshape(n, H, DH)
                q = q8[uu].reshape(H, DH)
                raw = np.einsum("hc,thc->ht", q, K)                         # (H, n)
                sc = scores(raw, kmm.T, kee.T, EK)
                a_ = shares(sc, kap[:, None], skap)
                tot = a_.sum(-1)
                acc = np.einsum("ht,thc->hc", weights(a_, vmm.T, vee.T, EV), V)
                att[uu] = att_out(acc, tot[:, None], Go[:, None], so).reshape(-1)
            self.mark(pos, cb + 2, att)
            x = clip(x + clip(self.matrix(("wo", l), D, D, att, shwo), -XLIM, XLIM), -XLIM, XLIM)
            self.mark(pos, cb + 3, x)
            # feed forward
            u = norm(x, self.u16(lay["G2", l], D), b1, b2)
            self.mark(pos, cb + 4, u)
            y = self.matrix(("w13", l), 2 * F, D, u, np.tile([shg, shw], F))
            h = silu_mul(y[:, 0::2], y[:, 1::2])
            self.mark(pos, cb + 5, h)
            x = clip(x + clip(self.matrix(("w2", l), D, F, h, shw2), -XLIM, XLIM), -XLIM, XLIM)
            self.mark(pos, cb + 6, x)
            self.trace.append(x.copy())
        u = norm(x, self.u16(lay["G3",], D), n3s1, n3s2)
        self.mark(pos, 112, u)
        Mc, Wc = self.rows(("cls_c",), COMMON, D, int8=True)
        Mr, Wr = self.rows(("cls_r",), VOCAB - COMMON, D)
        zc = rshift((u @ Wc.T) * Mc, shc)
        zr = rshift((u @ Wr.T) * Mr, shr)
        z = np.concatenate([zc, zr], 1)
        self.mark(pos, 113, np.stack([z.max(1), z.argmax(1)], 1))
        return z

    def write(self, steps):
        """Greedy decoding from the prompts in the image, `steps` positions."""
        lay = self.lay
        plen = self.u16(lay["plen",], self.users)
        prompt = self.u16(lay["prompt",], self.users * CTX).reshape(self.users, CTX)
        rows = [list(prompt[u, :1]) for u in range(self.users)]
        for pos in range(steps):
            z = self.step([r[-1] for r in rows], pos)
            for u in range(self.users):
                rows[u].append(int(prompt[u, pos + 1]) if pos + 1 < plen[u] else int(z[u].argmax()))
        return rows


# ---------------------------------------------------------------- saving, loading

def save(p, path=PARAMS):
    flat = {}
    for k, v in p.items():
        name = "|".join(map(str, k))
        items = enumerate(v) if isinstance(v, list) else [(None, v)]
        for i, d in items:
            for kk, vv in d.items():
                flat[f"{name}|{'' if i is None else i}|{kk}"] = np.asarray(vv)
    np.savez(path, **flat)


def load(path=PARAMS):
    z, p = np.load(path), {}
    for full in z.files:
        name, i, kk = full.rsplit("|", 2)
        parts = name.split("|")
        key = tuple(int(s) if s.isdigit() else s for s in parts)
        v = z[full]
        v = v.item() if v.ndim == 0 else v
        if i == "":
            p.setdefault(key, {})[kk] = v
        else:
            lst = p.setdefault(key, [])
            while len(lst) <= int(i):
                lst.append({})
            lst[int(i)][kk] = v
    return p


def prompt_rows(m, text):
    """A prompt as rows of the chip's word table. The tokenizer has a few
    words twice (a bare comma, for one); it picks the first, which training
    never used: take the copy the chip has."""
    place = np.full(m.vocab, -1)
    place[m.keep[:VOCAB]] = np.arange(VOCAB)
    same = {}
    for i in m.keep[:VOCAB]:
        same.setdefault(m.words[i], i)
    out = []
    for t in m.encode(text):
        if place[t] < 0 and m.words[t] in same:
            t = same[m.words[t]]
        if place[t] < 0:
            raise ValueError(f"the chip does not have the word {m.words[t]!r}")
        out.append(int(place[t]))
    return out


def stories(m, n, length, seed):
    """Stories by the original model, as rows of the chip's word table."""
    t = llm.write_stories(m, n, length, seed)
    place = np.full(m.vocab, -1)
    place[m.keep] = np.arange(len(m.keep))
    r = place[t]
    return np.where((r >= 0) & (r < VOCAB), r, -1)


def judge(m, z, text):
    """z: the chip's scores for each position of text (rows); against the float model."""
    rows = text.reshape(-1)
    x = llm.forward(m, m.emb[m.keep[rows]], np.tile(np.arange(text.shape[1]), len(text)), llm.float_product(m),
                    llm.float_attention(m, text.shape))
    zt = x @ m.emb[m.keep[:VOCAB]].T
    lt, lq = np.log(llm.softmax(zt) + 1e-12), np.log(llm.softmax(z / 64.) + 1e-12)
    nxt = text[:, 1:].reshape(-1)
    at = np.arange(text.size).reshape(text.shape)[:, :-1].reshape(-1)
    return dict(same=100 * (lt.argmax(1) == lq.argmax(1)).mean(), kl=(np.exp(lt) * (lt - lq)).sum(1).mean(),
                ppl=np.exp(-lq[at, nxt].mean()), ppl0=np.exp(-lt[at, nxt].mean()))


def fit_and_save(m):
    """Fit the integers on 48 stories of the original model; m.keep must be in place."""
    text = stories(m, 48, CTX, seed=1)
    text = np.where(text < 0, 0, text)
    f = Fit(m)
    print("fitting the engine's integers (a minute) ...", flush=True)
    t = time.time()
    f.run(text)
    save(f.p)
    print(f"  fitted in {time.time() - t:.0f} s: {PARAMS}", flush=True)


def setup():
    """The model (downloaded once), its words in likelihood order, and the
    engine's integers (fitted once). Returns (model, parameters)."""
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(llm.MODEL):
        llm.fetch()
    m = llm.Model(open(llm.MODEL, "rb").read())
    if not os.path.exists(llm.PLAN):
        llm.make_plan(m)
    llm.load_plan(m)
    if not os.path.exists(PARAMS):
        fit_and_save(m)
    return m, load()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--fit", action="store_true")
    a.add_argument("--eval", action="store_true")
    a.add_argument("--svh", action="store_true", help="write src/llm/llm_layout.svh")
    a = a.parse_args()
    if a.svh:
        svh(os.path.join(os.path.dirname(HERE), "src", "llm", "llm_layout.svh"))
        return
    m = llm.Model(open(llm.MODEL, "rb").read())
    llm.load_plan(m)                                     # m.keep: the words, likeliest first
    if a.fit:
        fit_and_save(m)
    if a.eval:
        p = load()
        text = stories(m, 16, CTX, seed=2)
        text = np.where(text < 0, 0, text)
        z = Fit(m, p).run(text)
        j = judge(m, z, text)
        print(f"{text.size} words: same likeliest word {j['same']:.1f}%, KL divergence {j['kl']:.4f}, "
              f"perplexity {j['ppl']:.3f} (original {j['ppl0']:.3f})")


if __name__ == "__main__":
    main()
