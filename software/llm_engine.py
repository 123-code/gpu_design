#!/usr/bin/env python3
"""stories15M on the decode engine: 8 users, nothing on a host.

    python3 llm_engine.py [--steps N] [--prompt TEXT]...
    make sim-llm-engine ENGINE="--steps 40"

The first run downloads stories15M (56 MB) and fits it, as make sim-llm does.

Builds the SDRAM image (software/llm_int.py), runs test/tb_llm_engine.sv in
Verilator (the engine, its SDRAM controller and an SDRAM model at 108 MHz
timing), and runs the step model (llm_int.Engine) on the same prompts. Every
word the engine chooses, and every memory at every checkpoint, must equal the
model's. Prints the stories and the cycles each position took.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import llm                                   # noqa: E402
import llm_int as li                         # noqa: E402

OUT = llm.OUT
SIM = os.path.join(OUT, "vl_engine", "sim")
HEX = os.path.join(OUT, "engine.hex")
RESULT = os.path.join(OUT, "engine_out.txt")
PROMPTS = ["Once upon a time", "The little dragon", "Lily found a red key", "One day, a robot",
           "Tom and his dog", "There was a big tree", "Sara wanted a cake", "A small bird"]
NAMES = {0: "norm 1", 1: "queries", 2: "attention", 3: "wo + residual", 4: "norm 2", 5: "SiLU (w2's inputs)",
         6: "w2 + residual", 7: "keys", 8: "values", 9: "cache scales"}


def name_of(cid):
    if cid == 1:
        return "embedding"
    if cid == 112:
        return "norm 3"
    if cid == 113:
        return "best score and word"
    return f"layer {cid // 16 - 1} {NAMES[cid % 16]}"


def build():
    src = ["test/tb_llm_engine.sv", "test/sdram_model.sv", "src/llm/llm_engine.sv", "src/llm/llm_sdram.sv"]
    deps = src + ["src/llm/llm_layout.svh"]
    if os.path.exists(SIM) and os.path.getmtime(SIM) > max(os.path.getmtime(os.path.join(ROOT, f)) for f in deps):
        return
    if not shutil.which("verilator"):
        sys.exit("needs Verilator 5")
    print("building the simulator ...", flush=True)
    t = time.time()
    r = subprocess.run(["verilator", "--binary", "--timing", "-j", "4", "-O3", "--top-module", "tb", "-Isrc/llm",
                        "--Mdir", os.path.dirname(SIM), "-o", "sim", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                        "-Wno-MULTIDRIVEN", "-Wno-CASEINCOMPLETE", "-Wno-BLKANDNBLK"] + src,
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-3000:] + r.stderr[-3000:])
    print(f"  built in {time.time() - t:.0f} s", flush=True)


def write_hex(g):
    words = g[:li.layout()["end"]].view("<u4")
    with open(HEX, "w") as f:
        f.write("\n".join(f"{w:08x}" for w in words))
        f.write("\n")


def read_result(path):
    toks, ckpts, cycles, viol = {}, {}, {}, None
    for line in open(path):
        w = line.split()
        if not w:
            continue
        if w[0] == "T":
            toks[int(w[1]), int(w[2])] = int(w[3])
        elif w[0] == "C":
            ckpts[int(w[1]), int(w[2])] = np.array(list(map(int, w[3:])), np.int64)
        elif w[0] == "Y":
            cycles[int(w[1])] = int(w[2])
        elif w[0] == "V":
            viol = int(w[1])
    return toks, ckpts, cycles, viol


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--steps", type=int, default=3, help="positions (at most 255)")
    a.add_argument("--prompt", action="append", help="one per user (8 in all; repeated if fewer)")
    a.add_argument("--clock", type=float, default=108e6)
    a = a.parse_args()
    m, p = li.setup()
    texts = a.prompt or PROMPTS
    prompts = [li.prompt_rows(m, texts[u % len(texts)]) for u in range(li.USERS)]
    g = li.image(p, prompts)
    os.makedirs(OUT, exist_ok=True)
    write_hex(g)
    build()
    print(f"the engine: {a.steps} positions x 8 users ...", flush=True)
    t = time.time()
    r = subprocess.run([SIM, f"+image={HEX}", f"+out={RESULT}", f"+steps={a.steps}"], cwd=ROOT, capture_output=True, text=True)
    print(f"  simulated in {time.time() - t:.0f} s", flush=True)
    if r.returncode or "done:" not in r.stdout:
        sys.exit(r.stdout[-3000:] + r.stderr[-2000:])
    toks, ckpts, cycles, viol = read_result(RESULT)
    # the model, on the same image
    e = li.Engine(li.image(p, prompts), li.USERS)
    rows = e.write(a.steps)
    bad = None
    for pos, cid, v in e.ckpt:
        got = ckpts.get((pos, cid))
        if got is None:
            bad = bad or f"position {pos}, {name_of(cid)}: the engine has no such checkpoint"
            continue
        want = v.reshape(-1)
        if len(got) != len(want) or (got != want).any():
            k = int(np.nonzero(got[:len(want)] != want[:len(got)])[0][0]) if len(got) == len(want) else -1
            per = len(want) // li.USERS
            bad = f"position {pos}, {name_of(cid)}: user {k // per}, value {k % per}: engine {got[k]}, model {want[k]}" \
                if k >= 0 else f"position {pos}, {name_of(cid)}: {len(got)} values, the model has {len(want)}"
            break
    words_ok = all(toks.get((pos, u)) == rows[u][pos + 1] for pos in range(a.steps) for u in range(li.USERS))
    for u in range(li.USERS):
        print(f"user {u}: {m.text([int(m.keep[w]) for w in rows[u][:a.steps + 1]])}")
    n = len(e.ckpt)
    if bad or not words_ok or viol:
        print(f"RESULT: FAIL - {bad or ''}{'' if words_ok else ' the chosen words differ'}"
              f"{f' {viol} SDRAM protocol violations' if viol else ''}")
        sys.exit(1)
    total = sum(cycles.values())
    print(f"RESULT: PASS - {a.steps} positions x 8 users: every word and all {n} checkpoints equal the model, protocol clean")
    for pos in sorted(cycles):
        print(f"  position {pos}: {cycles[pos]:,} cycles")
    print(f"at {a.clock / 1e6:.0f} MHz: {a.clock * a.steps * li.USERS / total:,.0f} tokens/s over these {a.steps} positions")


if __name__ == "__main__":
    main()
