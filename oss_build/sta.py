#!/usr/bin/env python3
"""Static timing of a routed board build, counting the paths nextpnr misses.

    python3 oss_build/sta.py NAME_pnr.json NAME.sdf [--mhz F] [--paths N] [--dsp NS]
    (nextpnr ... --write NAME_pnr.json --sdf NAME.sdf writes both)

nextpnr-himbaechel 0.11's own timing report for Gowin parts leaves paths out.
Its SDF file gives delays for every wire and for most cells, but its timer
does not follow them all: on a chain of LUTs and wide multiplexers between
two flops it reports "no interior timing paths found", and on these boards it
only sees paths that never pass a 1-3 input LUT, a block RAM output or a
multiplier. Its "Max frequency" is therefore much too high.

This takes the routed netlist and the SDF, and walks every path:
  - wires and cells: the delays nextpnr wrote into the SDF (its own model)
  - LUT1-LUT3 and the LUT4s it inserted in front of flops, which the SDF gives
    no delay: apycula's chip database, input by input, as for a LUT4
  - multipliers: neither has a number for them. DSP_NS (below, --dsp) is an
    ASSUMPTION for one without registers; vary it to see what depends on it
Corner: slow by default (the SDF's and the database's largest values), or
--corner typ / fast. Clock
skew is not modelled. Paths that start or end at a pin are listed but not
judged: what is outside the chip is unknown.
"""
import argparse
import json
import os
import re
import sys
import threading

DSP_NS = 4.0                             # A, B -> DOUT, no registers. Assumed.
DSP_REG = 0.5                            # setup at a registered input, clock to a registered output. Assumed.
CLOCK_PINS = {"CLK", "CLKA", "CLKB"}


CORNER = 2                               # 0 fast, 1 typical, 2 slow: the SDF's (min:typ:max)


def database():
    """As nextpnr reads it: min, max, and typical half way between."""
    from apycula import chipdb
    path = os.path.join(os.path.dirname(chipdb.__file__), "GW2A-18C.msgpack.xz")
    t = chipdb.load_chipdb(path).timing["C8/I7"]
    pick = lambda v: (min(v), (min(v) + max(v)) / 2, max(v))[CORNER]
    return {(g, k): pick(v) for g in ("lut", "alu", "sram", "dff", "bram") for k, v in t[g].items() if isinstance(v, (list, tuple))}


def unescape(s):
    return s.replace("\\", "")


def read_sdf(path):
    """{sink pin: wire delay}, {instance: {(from pin, to pin): delay}}, {instance: {pin: setup}}"""
    wire, arcs, setups, inst = {}, {}, {}, None
    num = lambda s: int(s.strip("()").split(":")[CORNER]) / 1000
    for line in open(path):
        s = line.strip()
        if s.startswith("(INTERCONNECT"):
            w = s.split()
            wire[unescape(w[2])] = num(w[3])
        elif s.startswith("(INSTANCE"):
            inst = unescape(s[len("(INSTANCE"):].rstrip(")").strip())
        elif s.startswith("(IOPATH"):
            w = s.split()
            a, b = unescape(w[1]), unescape(w[2])
            d = max(num(w[3]), num(w[4]))
            key = (a, b)
            arcs.setdefault(inst, {})[key] = max(d, arcs.get(inst, {}).get(key, 0.))
        elif s.startswith("(SETUPHOLD"):
            m = re.match(r"\(SETUPHOLD \((?:pos|neg)edge (\S+)\) \((?:pos|neg)edge (\S+)\) (\S+)", s)
            if m:
                pin = unescape(m[1])
                setups.setdefault(inst, {})[pin] = max(num(m[3]), setups.get(inst, {}).get(pin, 0.))
    return wire, arcs, setups


def pin_name(port, i):
    return port if i is None else f"{port}[{i}]"


class Design:
    def __init__(self, netlist, sdf, dsp):
        mods = json.load(open(netlist))["modules"]
        top = mods.get("top") or next(iter(mods.values()))
        self.cells = top["cells"]
        self.names = {b: n for n, x in top["netnames"].items() for b in x["bits"]}
        self.t, self.dsp = database(), dsp
        self.wire, self.arcs, self.setups = read_sdf(sdf)
        self.driver = {}
        for name, c in self.cells.items():
            for p, bits in c["connections"].items():
                if c["port_directions"][p] == "output":
                    for i, b in enumerate(bits):
                        self.driver[b] = name, p, (i if len(bits) > 1 else None)
        self.seen = {}

    def inputs(self, name):
        """Input pins of a cell: (pin name as in the SDF, net)."""
        c = self.cells[name]
        return [(pin_name(p, i if len(bits) > 1 else None), b) for p, bits in c["connections"].items()
                if c["port_directions"][p] != "output" for i, b in enumerate(bits)]

    def clock(self, name, pin):
        bits = self.cells[name]["connections"].get(pin)
        return self.names.get(bits[0], "?") if bits else "?"

    def at_input(self, name, pin, net):
        """{launching clock: (time, how)} when a signal reaches an input pin."""
        d = self.driver.get(net)
        if d is None or self.cells[d[0]]["type"] in ("GOWIN_VCC", "GOWIN_GND", "VCC", "GND"):
            return {}
        full = f"{name}/{pin}"
        w = self.wire.get(full, 0.)
        return {c: (t + w, (full, w, d)) for c, (t, _) in self.at_output(*d).items()}

    def at_output(self, name, port, i):
        key = name, port, i
        if key not in self.seen:
            self.seen[key] = {}                                 # a loop, if met again before it is known
            self.seen[key] = self.output(name, pin_name(port, i))
        return self.seen[key]

    def combine(self, name, arcs):
        out = {}
        for pin, net, delay in arcs:
            for c, (t, how) in self.at_input(name, pin, net).items():
                if c not in out or t + delay > out[c][0]:
                    out[c] = t + delay, (delay, how)
        return out

    def output(self, name, out):
        c, t = self.cells[name], self.t
        kind, par = c["type"], c["parameters"]
        arcs = self.arcs.get(name)
        if arcs:                                                # nextpnr's own model of this cell
            launch, through = {}, []
            for pin, net in self.inputs(name):
                d = arcs.get((pin, out))
                if d is None:
                    continue
                if pin in CLOCK_PINS:
                    launch[self.clock(name, pin)] = (d, None)
                else:
                    through.append((pin, net, d))
            res = self.combine(name, through)
            for clk, v in launch.items():
                if clk not in res or v[0] > res[clk][0]:
                    res[clk] = v
            return res
        if kind.startswith("DFF"):                              # (the SDF has these; kept as a fallback)
            return {self.clock(name, "CLK"): (t["dff", "clk_qpos"], None)}
        if kind.startswith("LUT"):
            d = {"I0": "a_f", "I1": "b_f", "I2": "c_f", "I3": "d_f"}
            return self.combine(name, [(p, n, t["lut", d[p]]) for p, n in self.inputs(name) if p in d])
        if kind.startswith(("MULT", "PADD", "ALU54")):
            on = lambda r: any(str(v)[-1:] == "1" for k, v in par.items() if k.startswith(r))
            if on("OUT_REG") or on("PIPE"):
                return {self.clock(name, "CLK"): (DSP_REG if on("OUT_REG") else self.dsp / 2, None)}
            if on("AREG") or on("A0REG"):
                return {self.clock(name, "CLK"): (self.dsp, None)}
            return self.combine(name, [(p, n, self.dsp) for p, n in self.inputs(name) if re.fullmatch(r"[ABCD]\d+", p)])
        if kind in ("IBUF", "IOBUF", "TLVDS_IBUF"):
            return {"(pin)": (0., None)}
        if kind in ("SDP", "SP", "DP", "SDPB", "SPB", "DPB", "SDPX9B", "DPX9B", "pROM", "pROMX9"):
            mode = str(par.get("READ_MODE", "0"))
            return {self.clock(name, "CLKB" if "CLKB" in c["connections"] else "CLK"):
                    (t["bram", "clk_do" if mode[-1:] == "1" else "clk_do_bypass"], None)}
        return {}

    def ends(self):
        """Every place a path ends: (capturing clock, cell, pin, net, setup)."""
        for name, c in self.cells.items():
            kind = c["type"]
            setups = self.setups.get(name, {})
            clk = next((p for p in ("CLK", "CLKB", "CLKA") if p in c["connections"]), None)
            for pin, net in self.inputs(name):
                if pin in CLOCK_PINS:
                    continue
                base = pin.split("[")[0]
                if pin in setups or base in setups:
                    port = "CLKA" if kind.startswith(("SDP", "DP")) and re.match(r"(ADA|DIA|WREA|CEA|RESETA|BLKSELA)", pin) and "CLKA" in c["connections"] else clk
                    yield self.clock(name, port), name, pin, net, setups.get(pin, setups.get(base))
                elif kind.startswith(("SDP", "DP", "SP", "pROM")):
                    port = "CLKA" if re.match(r"(ADA|DIA|WREA|CEA|RESETA|BLKSELA)", pin) and "CLKA" in c["connections"] else clk
                    s = self.t["bram", "clka_reseta_set"] if pin.startswith("RESET") else self.t["bram", "clka_ada_set"]
                    yield self.clock(name, port), name, pin, net, s
                elif kind.startswith("MULT") and re.fullmatch(r"[ABCD]\d+", pin):
                    # a registered input ends here; an unregistered one of a multiplier with an
                    # output register goes through the multiplier into it
                    on = lambda r: str(c["parameters"].get(r, "0"))[-1:] == "1"
                    if on(pin[0] + "REG") or on(pin[0] + "0REG"):
                        yield self.clock(name, clk), name, pin, net, DSP_REG
                    elif on("OUT_REG"):
                        yield self.clock(name, clk), name, pin, net, self.dsp + DSP_REG
                elif kind in ("OBUF", "IOBUF") and pin in ("I", "OEN"):
                    yield "(pin)", name, pin, net, 0.

    def trace(self, how, start):
        """The path as lines, from its launch to its end."""
        lines = []
        while how:
            pin, w, (cell, port, i) = how
            t, step = self.at_output(cell, port, i)[start]
            lines.append(f"    {t + w:6.2f}  {self.cells[cell]['type']:<10} {(step[0] if step else t):5.2f} + wire {w:5.2f} -> {pin[-70:]}")
            how = step[1] if step else None
        return lines[::-1]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("netlist")
    a.add_argument("sdf")
    a.add_argument("--mhz", type=float, help="exit with an error if a path inside one clock is slower than this")
    a.add_argument("--paths", type=int, default=1, help="print this many of the slowest paths of each clock pair")
    a.add_argument("--dsp", type=float, default=DSP_NS, help="ns through a multiplier without registers (assumed: %(default)s)")
    a.add_argument("--corner", choices=("fast", "typ", "slow"), default="slow")
    a.add_argument("--groups", type=int, default=0,
                   help="also list the slowest N groups of endpoints inside one clock, by register name")
    a = a.parse_args()
    global CORNER
    CORNER = ("fast", "typ", "slow").index(a.corner)
    d = Design(a.netlist, a.sdf, a.dsp)
    worst, slow = {}, False
    for clk, cell, pin, net, setup in d.ends():
        for start, (t, how) in d.at_input(cell, pin, net).items():
            best = worst.setdefault((start, clk), {})
            if cell not in best or t + setup > best[cell][0]:   # one path per endpoint cell
                best[cell] = t + setup, how
    if a.groups:
        # a register's bits are cells named <name>_DFF..._Q_<i>: one line per register, its slowest bit
        groups = {}
        for (start, clk), found in worst.items():
            if start != clk:
                continue
            for cell, (t, _) in found.items():
                g = re.sub(r"_DFF\w*$", "", re.sub(r"_DFF[A-Z]*_Q(_\d+)?.*$", "", cell))
                if t > groups.get(g, (0.,))[0]:
                    groups[g] = (t, cell)
        for g, (t, cell) in sorted(groups.items(), key=lambda x: -x[1][0])[:a.groups]:
            print(f"  {t:6.2f} ns  {g}")
    for (start, clk), found in sorted(worst.items(), key=lambda x: -max(v[0] for v in x[1].values())):
        top = sorted(found.values(), key=lambda v: -v[0])[:a.paths]
        ns = top[0][0]
        inside = start == clk
        slow |= bool(inside and a.mhz and ns > 1000 / a.mhz)
        print(f"{start} -> {clk}: {ns:.2f} ns" + (f" = {1000 / ns:.1f} MHz" if inside else ""))
        for total, how in top:
            print("\n".join(d.trace(how, start)) + f"\n    {total:6.2f}  with setup")
    return 1 if slow else 0


if __name__ == "__main__":
    sys.setrecursionlimit(1 << 20)
    threading.stack_size(1 << 29)
    code = []
    t = threading.Thread(target=lambda: code.append(main()))
    t.start()
    t.join()
    sys.exit(code[0] if code else 1)
