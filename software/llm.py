#!/usr/bin/env python3
"""A language model on the simulated chip.

    python3 llm.py --setup                once: download stories15M and fit it to the chip
    python3 llm.py [--users 1..4] [--tokens N] [--prompt TEXT]... [--temp T] [--seed N]
    python3 llm.py --ref ...              the integer reference alone, without the RTL
    python3 llm.py --eval                 how close the chip's integers are to the original

stories15M is a small Llama trained on children's stories (from Andrej
Karpathy's llama2.c): 288 wide, 6 layers, 6 heads, 15.2 million weights. Here
it writes text with every matrix product, attention included, computed by the
RTL: SMV commands for the streaming engine, started by llm_kernel.asm on the
streaming board's configuration (test/tb_llm.sv).

On the chip: the q, k, v, output and feed-forward matrices, the word scores,
    and both halves of attention. The key/value cache lives in global memory,
    where the engine reads it the way it reads weights.
On this host: whatever works element by element. Word embeddings, RMSNorm,
    the rotary rotation, softmax, SiLU, the residual sums, scaling to and from
    8 bits, and picking the next word. The host also moves the data, straight
    into the simulated memories, so that costs no simulated time.

The model continues from the chip's answers. After every launch, all of data
memory is compared with a bit-exact NumPy model of the engine.

Numbers on the chip: int4 weights with one scale per output, 8-bit inputs and
outputs, one shift per command. The COMMON likeliest words keep int8 rows in
the word table, because their scores decide the text. Most of the 32,000 words
seem never to have come up in training: their rows are nearly the same, and
together they get 0.001% of the probability, so they are left out. The rest
and the caches of four users fill the 8 MB.

"Word" here is a token: a word, a piece of one, or a punctuation mark.
"""
import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import time

import numpy as np

import stream_ref as sr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "build", "llm")                    # gitignored
SIM = os.path.join(OUT, "vl", "sim_vl")
URL = "https://registry.npmjs.org/llama2.c-emscripten/-/llama2.c-emscripten-0.1.0.tgz"
SHA256 = "597a6652b5e5c83334e54f8a65c7da4b1ddc547dc7eca3029218af86ac5a6df2"
CTX = 256                                # positions the model was trained for
GMEM, DMEM = 1 << 23, 1 << 13
CLOCK = 54e6                             # the board's
CHUNK = 32                               # positions per command of the key cache
COMMON = 3584                            # words scored with int8 weights
SCORES = "common", "rare"                # the two halves of the word table
PROMPTS = ["Once upon a time", "The little dragon", "Lily found a red key", "One day, a robot"]
f32 = np.float32


# ---------------------------------------------------------------- the model

class Model:
    """A llama2.c checkpoint with its tokenizer behind it."""

    def __init__(self, blob):
        self.dim, self.hidden, self.layers, self.heads, kv, self.vocab, length = struct.unpack("<7i", blob[:28])
        assert kv == self.heads and length == CTX
        at = 28

        def take(*shape):
            nonlocal at
            n = int(np.prod(shape))
            at += 4 * n
            return np.frombuffer(blob, "<f4", n, at - 4 * n).reshape(shape)
        L, d, h = self.layers, self.dim, self.hidden
        self.emb, self.anorm = take(self.vocab, d), take(L, d)
        self.wq, self.wk, self.wv, self.wo = (take(L, d, d) for _ in range(4))
        self.fnorm = take(L, d)
        self.w1, self.w2, self.w3 = take(L, h, d), take(L, d, h), take(L, h, d)
        self.norm = take(d)
        at += 4 * CTX * (d // self.heads)                   # rotation tables, recomputed here
        self.words, self.score = [], []
        at += 4
        for _ in range(self.vocab):
            score, n = struct.unpack("<fi", blob[at:at + 8])
            self.words.append(blob[at + 8:at + 8 + n])
            self.score.append(score)
            at += 8 + n
        assert at == len(blob), "not the file this program expects"
        self.id = {w: i for i, w in reversed(list(enumerate(self.words)))}
        # Words that training never touched ended up in nearly the same place.
        # Keep those far from it, the control words and the plain characters.
        unused = np.median(self.emb, axis=0)
        far = np.linalg.norm(self.emb - unused, axis=1) / np.linalg.norm(unused)
        i = np.arange(self.vocab)
        self.keep = np.where((far > .5) | (i < 3) | ((i < 259) & (far > .3)))[0]

    def matrices(self, g, l):
        """The matrices of group g in layer l; a group shares its input."""
        return {"qkv": lambda: [self.wq[l], self.wk[l], self.wv[l]], "wo": lambda: [self.wo[l]],
                "w13": lambda: [self.w1[l], self.w3[l]], "w2": lambda: [self.w2[l]],
                "common": lambda: [self.emb[self.keep[:COMMON]]],
                "rare": lambda: [self.emb[self.keep[COMMON:]]]}[g]()

    def encode(self, text):
        out = [1, self.id[b" "]] if text else [1]
        for ch in text:
            c = ch.encode()
            out += [self.id[c]] if c in self.id else [b + 3 for b in c]
        while True:                                         # merge the best pair until none is a word
            pairs = [(self.score[m], -i, m) for i in range(len(out) - 1)
                     if (m := self.id.get(self.words[out[i]] + self.words[out[i + 1]])) is not None]
            if not pairs:
                return out
            _, i, m = max(pairs)
            out[-i:-i + 2] = [m]

    def text(self, tokens):
        out = b""
        for t in tokens:
            w = self.words[t]
            if t > 2:
                out += bytes([int(w[3:5], 16)]) if len(w) == 6 and w[:3] == b"<0x" else w
        return out.decode("utf8", "replace").strip()


def rms(x):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + f32(1e-5))


def softmax(z):
    a = np.exp(z - z.max(-1, keepdims=True))
    return a / a.sum(-1, keepdims=True)


def forward(m, x, pos, product, attention):
    """Rows of activations, each at its position, through all layers. This is
    the element-by-element part; product and attention do the matrix work."""
    d = m.dim // m.heads
    turn = np.asarray(pos)[:, None] / 10000 ** (np.arange(0, d, 2) / d)
    c, s = (np.tile(f(turn), m.heads).astype(f32) for f in (np.cos, np.sin))

    def rotate(a):
        out, e, o = np.empty_like(a), a[:, 0::2], a[:, 1::2]
        out[:, 0::2], out[:, 1::2] = e * c - o * s, e * s + o * c
        return out
    for l in range(m.layers):
        q, k, v = product("qkv", l, rms(x) * m.anorm[l])
        x = x + product("wo", l, attention(l, rotate(q), rotate(k), v))[0]
        g, u = product("w13", l, rms(x) * m.fnorm[l])
        x = x + product("w2", l, g / (1 + np.exp(-g)) * u)[0]
    return rms(x) * m.norm


# ---------------------------------------------------------------- the original, in floats

def float_product(m):
    return lambda g, l, x: [x @ w.T for w in m.matrices(g, l)]


def split(a, shape, heads):
    """(rows, dim) -> (batch, heads, time, head dim)"""
    return a.reshape(shape + (heads, -1)).swapaxes(1, 2)


def float_attention(m, shape):
    past = np.tril(np.ones((shape[1], shape[1]), bool))

    def run(l, q, k, v):
        q, k, v = (split(a, shape, m.heads) for a in (q, k, v))
        z = q @ k.swapaxes(2, 3) / f32(q.shape[-1] ** .5)
        return (softmax(np.where(past, z, f32(-1e30))) @ v).swapaxes(1, 2).reshape(-1, m.dim)
    return run


def write_stories(m, n, length, seed):
    """n stories by the original model: what the fit and --eval look at."""
    rng = np.random.default_rng(seed)
    text = np.ones((n, length), np.int64)
    K, V = np.zeros((2, m.layers, n, m.heads, length, m.dim // m.heads), f32)
    product, words = float_product(m), m.emb[m.keep].T
    for p in range(length - 1):
        def attention(l, q, k, v):
            q, k, v = (a.reshape(n, m.heads, -1) for a in (q, k, v))
            K[l, :, :, p], V[l, :, :, p] = k, v
            z = (K[l, :, :, :p + 1] @ q[..., None])[..., 0] / f32(q.shape[-1] ** .5)
            return (softmax(z)[:, :, None] @ V[l, :, :, :p + 1]).reshape(n, m.dim)
        z = forward(m, m.emb[text[:, p]], np.full(n, p), product, attention) @ words
        text[:, p + 1] = m.keep[(z + rng.gumbel(size=z.shape)).argmax(1)]
    return text


# ---------------------------------------------------------------- fitting it to the engine

def round_int4(W, H, s):
    """W ~ s * integers in -8..7. The error of rounding one column is made up
    for by the columns not rounded yet, weighted by how the inputs move
    together (H, their covariance). This is GPTQ."""
    n = len(H)
    order = np.argsort(-np.diag(H))
    H = H + np.eye(n) * .01 * np.trace(H) / n
    U = np.linalg.cholesky(np.linalg.inv(H[np.ix_(order, order)])).T.astype(f32)
    W, Q = W[:, order].astype(f32), np.empty(W.shape, np.int8)
    for i in range(n):
        q = np.clip(np.rint(W[:, i] / s), -8, 7)
        Q[:, order[i]] = q
        W[:, i + 1:] -= np.outer((W[:, i] - q * s) / U[i, i], U[i, i + 1:])
    return Q


def fit(Ws, x, int8, fixed, weight=None):
    """Integers for matrices that share the input x (rows of samples).
    fixed: one input scale for all vectors, else each has its own.
    weight: these are word scores, clipped to 0..255, and an error matters as
    much as the word is likely: weight(x)."""
    W = np.concatenate(Ws)
    ends = np.cumsum([0] + [len(w) for w in Ws])
    few = x[::max(1, len(x) // 700)]
    true, scores = few @ W.T, weight is not None
    weight = weight(few) if scores else 1.
    peak = np.abs(x).max(0) + 1e-9
    best = None
    for tame in (False, True):                              # shrink oversized inputs, grow their weights
        c = np.minimum(1, 3 * np.median(peak) / peak).astype(f32) if tame else np.ones(len(peak), f32)
        Wc, xc = W / c, x * c
        top = np.abs(Wc).max(1) + 1e-12
        if int8:
            s = top / 127
            q = np.rint(Wc / s[:, None]).astype(np.int8)
        else:                                               # per output, the scale that loses least
            H = (xc.T @ xc).astype(np.float64) / len(x)
            tries = []
            for f in (1., .88, .77, .66, .55):
                r = round_int4(Wc, H, top / 7.5 * f)
                D = r * (top / 7.5 * f)[:, None] - Wc
                tries.append((((D @ H.astype(f32)) * D).sum(1), top / 7.5 * f, r))
            pick = np.argmin([t[0] for t in tries], axis=0)
            at = np.arange(len(W))
            s, q = np.stack([t[1] for t in tries])[pick, at], np.stack([t[2] for t in tries])[pick, at]
        peaks = np.abs(xc).max(1) / 127
        for sx in ([np.quantile(peaks, .9) * f for f in (1.3, 1., .7, .5)] if fixed else [None]):
            step = np.abs(few * c).max(1, keepdims=True) / 127 if sx is None else sx
            acc = np.clip(np.rint(few * c / step), -127, 127) @ q.T.astype(f32)
            loss, shifts = 0, []
            for a, b in zip(ends, ends[1:]):
                hi = 255 if scores else 127
                most = int(np.ceil(np.log2(np.abs(acc[:, a:b]).max() / hi)))
                tries = []
                for sh in range(max(0, most - 4), max(0, most) + 1):
                    y = np.clip(np.floor(acc[:, a:b] / 2 ** sh), 0 if scores else -128, hi)
                    tries.append(((weight * ((y + .5) * 2. ** sh * s[a:b] * step - true[:, a:b]) ** 2).sum(), sh))
                loss, shifts = loss + min(tries)[0], shifts + [min(tries)[1]]
            if best is None or loss < best[0]:
                best = loss, dict(q=q, s=s.astype(f32), c=c, sx=f32(sx or 0), shift=np.array(shifts), ends=ends, int8=np.array(int8))
                if scores:                                  # what a score of 0 or less stands for: their average, as odds
                    best[1]["cut"] = np.log(np.exp(true[acc < 2 ** shifts[0]]).mean())
    return best[1]


def to_chip(p, x):
    """Inputs as the engine's s8, and the size of one step."""
    x = x * p["c"]
    step = p["sx"] or np.maximum(np.abs(x).max(-1, keepdims=True) / f32(127), f32(1e-12))
    return np.clip(np.rint(x / step), -127, 127).astype(np.int8), step


def from_chip(p, i, y, step):
    """Matrix i's 8-bit outputs back to real numbers."""
    z = ((y + f32(.5)) * f32(2. ** p["shift"][i]) * p["s"][p["ends"][i]:p["ends"][i + 1]] * step).astype(f32)
    return np.where(y == 0, p["cut"], z) if "cut" in p else z


class Fitted:
    """The model in the engine's integers, many rows at a time in NumPy. Fits
    whatever it has no integers for yet, on the inputs the layers before it
    really produce."""

    def __init__(self, m, plan=None):
        self.m, self.plan = m, {} if plan is None else plan

    def integers(self, g, l, x):
        if (g, l) not in self.plan:
            part = {"common": slice(0, COMMON), "rare": slice(COMMON, None)}.get(g)
            likely = part and (lambda x: softmax(x @ self.m.emb[self.m.keep].T)[:, part])
            self.plan[g, l] = fit(self.m.matrices(g, l), x, g == "common", g == "qkv", likely)
        return self.plan[g, l]

    def product(self, g, l, x):
        p = self.integers(g, l, x)
        xi, step = to_chip(p, x)
        acc, out = xi.astype(f32) @ p["q"].T.astype(f32), []
        for i, (a, b) in enumerate(zip(p["ends"], p["ends"][1:])):
            lo, hi = (0, 255) if g in SCORES else (-128, 127)
            out.append(from_chip(p, i, np.clip(np.floor(acc[:, a:b] / f32(2. ** p["shift"][i])), lo, hi), step))
        return out

    def attention(self, shape):
        m, past = self.m, np.tril(np.ones((shape[1], shape[1]), bool))

        def run(l, q, k, v):
            v = np.rint(v / v_step(self.plan, l) - f32(.5))
            q, k, v = (split(a, shape, m.heads) for a in (q, k, v))
            col = lambda a: np.asarray(a, f32)[None, :, None, None]
            new = ("att", l) not in self.plan
            if new:
                top = lambda a: (np.abs(a).max((0, 2, 3)) / 127).astype(f32)
                self.plan["att", l] = dict(q=top(q), k=top(k))
            p = self.plan["att", l]
            acc = np.clip(np.rint(q / col(p["q"])), -127, 127) @ np.clip(np.rint(k / col(p["k"])), -127, 127).swapaxes(2, 3)
            if new:                                         # room for the highest score, and a little more
                p["shift"] = np.maximum(0, np.ceil(np.log2(np.where(past, acc, 1).max((0, 2, 3)) * 1.1 / 127))).astype(int)
            y = np.clip(np.floor(acc / col(2. ** p["shift"])), -128, 127)
            a, total = to_shares(np.where(past, y * col(score_step(m, p)), f32(-1e30)))
            acc = a @ v
            if new:                                         # a weighted mean rarely comes near 127
                p["gain"] = np.floor(np.log2(127 / 1.05 / np.abs(acc / total).max((0, 2, 3)))).astype(int)
            sh = sum_shift(total, col(p["gain"]))
            mean = mean_of(np.clip(np.floor(acc / 2. ** sh), -128, 127), sh, total)
            return (mean.swapaxes(1, 2).reshape(-1, m.dim) * v_step(self.plan, l)).astype(f32)
        return run

    def through(self, text):
        return forward(self.m, self.m.emb[text.reshape(-1)], np.tile(np.arange(text.shape[1]), len(text)),
                       self.product, self.attention(text.shape))


# attention in 8 bits, the parts that Fitted and Host have in common. All in
# float32, so that both round alike and --eval judges exactly what the chip does.
def v_step(plan, l):                     # the values go to the cache as they came: one step of theirs
    p = plan["qkv", l]
    return p["s"][p["ends"][2]:] * f32(2. ** p["shift"][2]) * p["sx"]


def score_step(m, p):                    # one step of the scores, per head
    return (p["q"] * p["k"] * 2. ** p["shift"] / (m.dim // m.heads) ** .5).astype(f32)


def to_shares(z):                        # softmax as u8, the largest share being 255
    a = np.rint(f32(255) * np.exp(z - z.max(-1, keepdims=True)))
    return a, a.sum(-1, keepdims=True)


def sum_shift(total, gain):
    return np.maximum(0, np.ceil(np.log2(total)) - gain).astype(f32)


def mean_of(y, sh, total):               # both halves: rounding of this sum, and of the values in it
    return (y + f32(.5)) * f32(2) ** sh / total + f32(.5)


# ---------------------------------------------------------------- the chip

def pack(q, int8):
    """stream_ref.pack_weights, in NumPy."""
    per = 16 if int8 else 32
    tiles = -(-q.shape[1] // per)
    z = np.zeros((len(q), tiles * per), np.int8)
    z[:, :q.shape[1]] = q
    z = z.reshape(len(q), tiles, per).swapaxes(0, 1).copy().view(np.uint8)
    return (z if int8 else z[..., 0::2] & 15 | z[..., 1::2] << 4).tobytes()


class Rtl:
    """test/tb_llm.sv, running: a chip that stays on."""

    def __init__(self):
        hexfile = os.path.join(OUT, "kernel.hex")
        subprocess.run(["cargo", "run", "--quiet", "--", "llm_kernel.asm", hexfile], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
        self.kernel = [int(w, 16) for w in open(hexfile).read().split()]
        self.sim = subprocess.Popen([SIM, "+verilator+rand+reset+2"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def tell(self, op, fmt, *args, data=b""):
        self.sim.stdin.write(op + struct.pack("<" + fmt, *args) + data)

    def reply(self):
        self.sim.stdin.flush()
        line = self.sim.stdout.readline().decode()
        if not line:
            raise RuntimeError("the simulator stopped")
        return line

    def launch(self, blocks):
        self.tell(b"L", "BH", blocks, len(self.kernel), data=struct.pack(f"<{len(self.kernel)}H", *self.kernel))
        cycles, violations, strays = map(int, self.reply().split())
        if violations or strays:
            raise RuntimeError(f"{violations} SDRAM protocol violations, {strays} blocks that ran without a launch")
        return cycles

    def data_memory(self, core):
        self.tell(b"R", "BHH", core, 0, DMEM)
        return np.frombuffer(bytes.fromhex(self.reply()), np.uint8)


class Chip:
    """The chip's memories, and what SMV does to them: stream_ref.run in NumPy.
    With an Rtl the same goes on there, and every launch is compared."""

    def __init__(self, rtl=None):
        self.g, self.d = np.zeros(GMEM, np.uint8), np.zeros((2, DMEM), np.uint8)
        self.rtl, self.still, self.seen = rtl, 0, {}
        self.cycles, self.launches, self.compared, self.products = {}, 0, 0, 0
        if rtl:
            rtl.tell(b"D", "HH", 0, DMEM, data=bytes(DMEM))

    def store(self, a, data):
        assert a + len(data) <= GMEM
        self.g[a:a + len(data)] = np.frombuffer(data, np.uint8)
        if self.rtl:
            self.rtl.tell(b"G", "II", a, len(data), data=data)

    def weights(self, a, n_in, n_out, int8):
        """A command's matrix, unpacked. Below self.still, where nothing changes, once."""
        if (a, n_in, n_out) in self.seen:
            return self.seen[a, n_in, n_out]
        z = self.g[a:a + 16 * n_out * -(-n_in // (16 if int8 else 32))].reshape(-1, n_out, 16)
        if int8:
            z = z.view(np.int8)
        else:
            z = (np.stack([z & 15, z >> 4], -1).reshape(-1, n_out, 32) ^ 8).astype(np.int8) - 8
        z = z.swapaxes(0, 1).reshape(n_out, -1)[:, :n_in].astype(np.float64)     # exact in a float64
        if a < self.still:
            self.seen[a, n_in, n_out] = z
        return z

    def smv(self, core, at):
        d = self.d[core]
        while True:
            flags, n_in, n_out, x, y, stride, shift = struct.unpack("<B5HB", d[at + 3:at + 15].tobytes())
            users, int8 = (flags & 3) + 1, flags >> 2 & 1
            assert stride == 0 and n_out % 4 == 0
            xs = d[x:x + (n_in + 3 & ~3) * users].reshape(-1, users, 4).swapaxes(0, 1).reshape(users, -1)[:, :n_in]
            xs = xs.view(np.int8) if flags & 8 else xs
            acc = xs @ self.weights(int.from_bytes(d[at:at + 3].tobytes(), "little"), n_in, n_out, int8).T
            out = np.clip(acc.astype(np.int64) >> shift, *((-128, 127) if flags & 16 else (0, 255))).astype(np.uint8)
            d[y:y + n_out * users] = out.reshape(users, -1, 4).swapaxes(0, 1).reshape(-1)
            self.products += n_in * n_out * users
            if not flags >> 7:
                return
            at += 16

    def launch(self, chains, x, out, part):
        """Block b runs chains[b]: commands whose x and y count from the start
        of the inputs and of the outputs. Returns the out output bytes of each."""
        n = sum(map(len, chains))
        x0 = 16 + 16 * n
        y0 = x0 + len(x) + 3 & ~3
        assert y0 + out <= DMEM, "too much for data memory"
        mem, at = bytearray(y0), 16
        for b, chain in enumerate(chains):
            mem[2 + 2 * b:4 + 2 * b] = at.to_bytes(2, "little")
            for i, c in enumerate(chain):
                mem[at:at + 16] = sr.descriptor(**{**c, "x": x0 + c["x"], "y": y0 + c["y"]}, chain=i + 1 < len(chain))
                at += 16
        mem[x0:x0 + len(x)] = x
        self.d[:, :y0] = np.frombuffer(mem, np.uint8)
        for b in range(len(chains)):
            self.smv(b, 16 + 16 * sum(map(len, chains[:b])))
        if self.rtl:
            self.rtl.tell(b"D", "HH", 0, y0, data=bytes(mem))
            self.cycles[part] = self.cycles.get(part, 0) + self.rtl.launch(len(chains))
            for core in range(2):
                got = self.rtl.data_memory(core)
                wrong = np.nonzero(got != self.d[core])[0]
                if len(wrong):
                    raise RuntimeError(f"{part}: {len(wrong)} bytes of core {core} differ from the reference, first at {wrong[0]}")
                self.d[core] = got                          # from here on, the RTL's
                self.compared += DMEM
        self.launches += 1
        return [self.d[b, y0:y0 + out].copy() for b in range(len(chains))]


class Host:
    """One model, 1 to 4 users in step: the weights are read once for all."""

    def __init__(self, m, plan, chip, users):
        self.m, self.plan, self.chip, self.users, self.commands = m, plan, chip, users, {}
        at = 0
        for (g, l), p in plan.items():
            if g != "att":
                for i, (a, b) in enumerate(zip(p["ends"], p["ends"][1:])):
                    for o in range(a, b, sr.MAX_OUT):
                        q = p["q"][o:min(b, o + sr.MAX_OUT)]
                        chip.store(at, pack(q, p["int8"]))
                        self.commands.setdefault((g, l), []).append((i, dict(
                            weights=at, n_in=q.shape[1], n_out=len(q), users=users, int8=bool(p["int8"]), x_s8=True,
                            y_s8=g not in SCORES, shift=int(p["shift"][i]))))
                        at += 16 * len(q) * -(-q.shape[1] // (16 if p["int8"] else 32))
        self.d = m.dim // m.heads                           # of one head
        self.cache = chip.still = at
        self.used = at + users * m.layers * 2 * m.dim * CTX
        assert self.used <= GMEM, "the weights and the cache do not fit"

    def product(self, g, l, x):
        p, users = self.plan[g, l], self.users
        xi, step = to_chip(p, x)
        data = xi.reshape(users, -1, 4).swapaxes(0, 1).tobytes()
        room = DMEM - 16 - 16 * 32 - len(data)
        blocks, left = [[]], room                           # as many commands per block as data memory holds
        for i, c in self.commands[g, l]:
            if c["n_out"] * users > left:
                blocks, left = blocks + [[]], room
            blocks[-1].append((i, dict(c, x=0, y=room - left)))
            left -= c["n_out"] * users
        out = [[] for _ in p["shift"]]
        for b in range(0, len(blocks), 2):                  # two blocks a launch, one per core
            pair = blocks[b:b + 2]
            size = max(c["y"] + c["n_out"] * users for block in pair for _, c in block)
            for block, y in zip(pair, self.chip.launch([[c for _, c in block] for block in pair], data, size, g)):
                for i, c in block:
                    out[i].append(y[c["y"]:][:c["n_out"] * users].reshape(-1, users, 4).swapaxes(0, 1).reshape(users, -1))
        return [from_chip(p, i, np.concatenate(o, 1).view(np.uint8 if g in SCORES else np.int8), step)
                for i, o in enumerate(out)]

    def slot(self, user, l, h):
        """Where a head's keys and values are. Keys: CHUNK positions at a time,
        each a matrix of its own. Values: a matrix that grows by a column."""
        k = self.cache + ((user * self.m.layers + l) * 2 * self.m.heads + h) * self.d * CTX
        return k, k + self.m.heads * self.d * CTX

    def attention(self, l, q, k, v):
        m, d, p, users = self.m, self.d, self.plan["att", l], self.users
        n, heads = self.pos + 1, range(m.heads)
        q8, k8 = (np.clip(np.rint(a.reshape(users, m.heads, d) / p[w][:, None]), -127, 127).astype(np.int8)
                  for a, w in ((q, "q"), (k, "k")))
        v8 = np.rint(v / v_step(self.plan, l) - f32(.5)).astype(np.int8).reshape(users, m.heads, d)
        for u in range(users):                              # this position joins the cache
            for h in heads:
                K, V = self.slot(u, l, h)
                for t in range(d // 16):
                    self.chip.store(K + 16 * (self.pos // CHUNK * CHUNK * d // 16 + t * CHUNK + self.pos % CHUNK),
                                    k8[u, h, 16 * t:16 * t + 16].tobytes())
                for i in range(d):
                    self.chip.store(V + 16 * (self.pos // 16 * d + i) + self.pos % 16, v8[u, h, i].tobytes())

        # scores: the keys are the weights, one output per position
        chunks = -(-n // CHUNK)
        chains = [[dict(weights=self.slot(u, l, h)[0] + c * CHUNK * d, n_in=d, n_out=CHUNK, int8=True, x_s8=True, y_s8=True,
                        x=(u * m.heads + h) * d, y=((u % 2 * m.heads + h) * chunks + c) * CHUNK, shift=int(p["shift"][h]))
                   for u in range(first, min(first + 2, users)) for h in heads for c in range(chunks)] for first in range(0, users, 2)]
        out = self.chip.launch(chains, q8.tobytes(), 2 * m.heads * chunks * CHUNK, "scores")
        y = np.concatenate(out).view(np.int8).reshape(-1, m.heads, chunks * CHUNK)[:users, :, :n]

        # the sums: the values are the weights, one input per position
        a, total = to_shares(y * score_step(m, p)[:, None])
        shift = sum_shift(total, p["gain"][:, None])
        wide = n + 3 & ~3
        x = np.zeros((users, m.heads, wide), np.uint8)
        x[:, :, :n] = a
        chain = [dict(weights=self.slot(u, l, h)[1], n_in=n, n_out=d, int8=True, y_s8=True, x=(u * m.heads + h) * wide,
                      y=(u * m.heads + h) * d, shift=int(shift[u, h, 0])) for u in range(users) for h in heads]
        out = self.chip.launch([chain], x.tobytes(), users * m.dim, "sums")[0].view(np.int8).reshape(users, m.heads, d)
        return (mean_of(out, shift, total).reshape(users, m.dim) * v_step(self.plan, l)).astype(f32)

    def write(self, prompts, length, temp, seed, progress=None):
        """Continue the prompts, up to length words each. A user whose story
        ends early is done; the others go on."""
        m, rng = self.m, np.random.default_rng(seed)
        texts = [m.encode(p) for p in prompts]
        done = [None] * self.users
        for self.pos in range(min(length, CTX) - 1):
            x = forward(m, m.emb[[t[self.pos] for t in texts]], np.full(self.users, self.pos), self.product, self.attention)
            due = [len(t) == self.pos + 1 for t in texts]
            if any(due):
                z = np.concatenate([self.product(g, 0, x)[0] for g in SCORES], 1)
                if temp:
                    z = z / temp + rng.gumbel(size=z.shape)
                for u in np.nonzero(due)[0]:
                    texts[u].append(int(m.keep[z[u].argmax()]))
                    if texts[u][-1] < 3 and done[u] is None:
                        done[u] = len(texts[u]) - 1
            if progress:
                progress(texts)
            if None not in done:
                break
        return [t[:n] for t, n in zip(texts, done)]


# ---------------------------------------------------------------- once: download, fit, build

MODEL, PLAN = os.path.join(OUT, "stories15M.data"), os.path.join(OUT, "plan.npz")


def fetch():
    """The checkpoint and its tokenizer are the first file of an npm package."""
    print("downloading stories15M (56 MB) ...", flush=True)
    with subprocess.Popen(["curl", "-fsSL", URL], stdout=subprocess.PIPE) as web:
        with tarfile.open(fileobj=web.stdout, mode="r|gz") as tar:
            blob = next(tar.extractfile(f).read() for f in tar if f.name == "package/dist/llama2.data")
        web.kill()                                          # a second copy follows
    if hashlib.sha256(blob).hexdigest() != SHA256:
        sys.exit("the download is not the file this program was written for")
    with open(MODEL, "wb") as f:
        f.write(blob)


def make_plan(m):
    print("fitting it to the chip's integers (a minute or two) ...", flush=True)
    text = write_stories(m, 48, CTX, seed=1)
    x = forward(m, m.emb[text.reshape(-1)], np.tile(np.arange(CTX), len(text)), float_product(m), float_attention(m, text.shape))
    likely = sum(softmax(x[i:i + 1024] @ m.emb[m.keep].T).sum(0) for i in range(0, len(x), 1024))
    m.keep = m.keep[np.argsort(-likely)]                    # the COMMON ones first
    fitted = Fitted(m)
    x = fitted.through(text)
    for g in SCORES:
        fitted.integers(g, 0, x)
    np.savez(PLAN, keep=m.keep, **{f"{g} {l} {k}": v for (g, l), p in fitted.plan.items() for k, v in p.items()})


def load_plan(m):
    z, plan = np.load(PLAN), {}
    m.keep = z["keep"]
    for name in z.files[1:]:
        g, l, k = name.split()
        plan.setdefault((g, int(l)), {})[k] = z[name]
    return plan


def build():
    """The simulator, if a source is newer than it."""
    src = [os.path.join("src", f) for f in sorted(os.listdir(os.path.join(ROOT, "src"))) if f.endswith(".sv")]
    src = ["test/tb_llm.sv", "test/sdram_model.sv"] + src
    if os.path.exists(SIM) and os.path.getmtime(SIM) > max(os.path.getmtime(os.path.join(ROOT, f)) for f in src):
        return
    if not shutil.which("verilator"):
        sys.exit("the simulator needs Verilator 5 (macOS: brew install verilator)")
    print("building the simulator (half a minute) ...", flush=True)
    done = subprocess.run(["verilator", "--binary", "--timing", "-j", "4", "-O3", "-CFLAGS", "-O2", "--top-module", "tb",
                           "--x-assign", "unique", "--x-initial", "unique", "--Mdir", os.path.dirname(SIM), "-o", "sim_vl",
                           "-Wno-fatal", "-Wno-lint", "-Wno-style", "-Wno-MULTIDRIVEN", "-Wno-CASEINCOMPLETE",
                           "-Wno-BLKANDNBLK"] + src, cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        sys.exit(done.stderr[-3000:])


def evaluate(m, plan):
    """The chip's integers against the original, on stories neither was fitted on."""
    text = write_stories(m, 8, 192, seed=2)
    x = forward(m, m.emb[text.reshape(-1)], np.tile(np.arange(text.shape[1]), len(text)), float_product(m), float_attention(m, text.shape))
    fitted = Fitted(m, plan)
    y = fitted.through(text)
    logs = [np.log(softmax(z) + 1e-12) for z in (x @ m.emb[m.keep].T, np.concatenate([fitted.product(g, 0, y)[0] for g in SCORES], 1))]
    place = np.full(m.vocab, 0)
    place[m.keep] = np.arange(len(m.keep))
    row = np.arange(text.size).reshape(text.shape)[:, :-1].reshape(-1)
    said = [np.exp(-z[row, place[text[:, 1:]].reshape(-1)].mean()) for z in logs]
    print(f"{text.size} words: same likeliest word {100 * (logs[0].argmax(1) == logs[1].argmax(1)).mean():.1f}%, "
          f"KL divergence {(np.exp(logs[0]) * (logs[0] - logs[1])).sum(1).mean():.4f}, perplexity {said[1]:.3f} (original {said[0]:.3f})")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--setup", action="store_true", help="download, fit and build, then stop")
    a.add_argument("--refit", action="store_true", help="fit again, after a change to the fitting")
    a.add_argument("--eval", action="store_true", help="compare the chip's integers with the original")
    a.add_argument("--ref", action="store_true", help="the integer reference alone, without the RTL")
    a.add_argument("--users", type=int, choices=range(1, 5))
    a.add_argument("--tokens", type=int, default=40, help="tokens per user, prompt included (at most %d)" % CTX)
    a.add_argument("--prompt", action="append", help="one per user")
    a.add_argument("--temp", type=float, default=0., help="0 (the default): always the likeliest word")
    a.add_argument("--seed", type=int, default=1)
    a = a.parse_args()

    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(MODEL):
        fetch()
    m = Model(open(MODEL, "rb").read())
    if a.refit or not os.path.exists(PLAN):
        make_plan(m)
    plan = load_plan(m)
    if a.eval:
        evaluate(m, plan)
    if not (a.ref or a.eval):
        build()
    if a.setup or a.eval:
        return

    users = a.users or len(a.prompt or PROMPTS)
    prompts = [(a.prompt or PROMPTS)[u % len(a.prompt or PROMPTS)] for u in range(users)]
    chip = Chip(None if a.ref else Rtl())
    host = Host(m, plan, chip, users)
    print(f"{host.cache / 1e6:.2f} MB of weights and {(host.used - host.cache) / 1e6:.2f} MB of cache for {users} "
          f"user{'s' * (users > 1)} in the chip's 8.39 MB")
    began, shown = time.time(), ""

    def progress(texts):
        nonlocal shown
        n = host.pos + 1
        if users == 1:                                      # word by word, as the chip finds them
            now = m.text(texts[0])
            print(now[len(shown):], end="", flush=True)
            shown = now
        elif not a.ref and (n in (1, 5) or n % 20 == 0):
            print(f"  position {n}: {(time.time() - began) / n:.1f} s each", flush=True)
    texts = host.write(prompts, a.tokens, a.temp, a.seed, progress)
    if users > 1:
        for u, t in enumerate(texts):
            print(f"\nuser {u}: {m.text(t)}")
    print("\n")
    if a.ref:
        return
    steps = host.pos + 1
    total = sum(chip.cycles.values())
    print(f"RESULT: PASS {chip.launches} launches; after each, both data memories equal the reference ({chip.compared / 1e6:.0f} MB compared)")
    print(f"{total / steps:,.0f} cycles per position ({', '.join(f'{k} {v / steps:,.0f}' for k, v in chip.cycles.items())})")
    print(f"at {CLOCK / 1e6:.0f} MHz: {CLOCK * steps / total:.1f} positions/s, {users * CLOCK * steps / total:.0f} tokens/s for {users} "
          f"user{'s' * (users > 1)}, without the host's share; {100 * chip.products / 32 / total:.0f}% of the engine's 32 multipliers busy")


if __name__ == "__main__":
    main()
