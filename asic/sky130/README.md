# SkyWater 130 place and route

An open-source ASIC flow for one tiny-gpu module on the SkyWater 130 nm
process (sky130A, high-density standard cells): Yosys for synthesis, OpenROAD
for floorplan, placement, clock tree, routing and sign-off-style reports. All
tools come from conda packages, installed by one script; no Docker, Nix or
system packages.

```
bash asic/sky130/setup.sh                       # once: tools into asic/sky130/tools (about 2 GB)
bash asic/sky130/run.sh core 10 45 -set BLOCK_DIM 8
#                       top  |  |   chparam settings for the top module
#                            |  utilization of the core area, %
#                            clock period, ns
```

Results land in `asic/sky130/runs/<top>/`: the netlist, a checkpoint after
each stage (`2_floorplan.odb` .. `6_route.odb`), `final.def`, timing, power and
design-rule reports, `<top>.png`, and `<top>.glb`, a 3D model of the layout. If detailed routing is cut off, re-run
from the clock-tree checkpoint with `FROM_CTS=1 bash asic/sky130/run.sh ...`.

Needs Linux x86-64 (the OpenROAD package is linux-64 only), so a cloud session
rather than a Mac. One core peaks at 6.9 GB of RAM in detailed routing and
takes about an hour on 4 threads; a small module takes a minute
(`run.sh copy_engine`: 533 cells, 0 route violations, 68 s). `make sky130-setup`
and `make sky130 SKY_TOP=... SKY_ARGS=...` do the same from the top.

## The flow

| Stage | Script | What it does |
|---|---|---|
| synthesis | `synth.sh` | yosys `synth -flatten`, flip-flops and logic mapped to the typical-corner library minus the cells OpenLane keeps out of synthesis (`prep_lib.py`), tie cells, buffers. Memories become flip-flops. |
| timing check | `sta.tcl` | the netlist before placement: finds nets with thousands of loads |
| floorplan | `pnr.tcl` | square core at the given utilization, the PDK's routing tracks, pins on met2 / met3, tap cells every 13 µm |
| power grid | `pnr.tcl` | met1 rails, met4 and met5 straps (OpenROAD-flow-scripts' sky130hd grid) |
| placement | `pnr.tcl` | routability- and timing-driven global placement, design repair, tie-cell fan-out, detailed placement |
| clock tree | `pnr.tcl` | clkbuf_16 root, clkbuf_2..8 tree, then setup and hold repair |
| routing | `route.tcl` | global route on met1..met5, antenna repair, decap / fill cells, detailed route |
| reports | `route.tcl` | area, worst slack, power, max slew / cap / fan-out violators; parasitics from global-route estimates |
| picture | `image.tcl` | the routed die as a PNG, from the OpenROAD GUI running headless |
| 3D model | `def2glb.py` | the routed DEF as a binary glTF (`.glb`): cells as blocks, every metal layer at its sky130 height, power grid, pins |

## One compute core (December 2026)

`core.sv` as `gpu.sv` instantiates it: 2 warps x 4 lanes, the tensor core with
all five MMA kinds, the copy engine, the L1, 1 KB of shared memory. Commit
378d189, 10 ns clock target, 45% utilization. Details in `results/core/`.

| | |
|---|---|
| Cells after synthesis | 71,328, 0.91 mm² |
| Flip-flops | 17,083 (40% of the cell area) |
| Die | 1.44 x 1.44 mm, 49% utilization after placement and repair |
| Detailed route | 0 violations (102,232 after the first pass) |
| Timing | -4.44 ns setup slack at 10 ns: about 69 MHz. Hold met (+0.18 ns). |
| Power | 136 mW at 100 MHz, typical corner, default switching activity: flip-flops 52%, clock tree 27%, logic 21% |
| Run time | placement 3 min, clock tree and repair 30 s, global route 30 s, detailed route 60 min |

Where the flip-flops are:

| Block | Flip-flops |
|---|---|
| shared memory, 256 x 32 bits | 8,192 |
| tensor core, with 2,048 bits of TMEM | 2,838 |
| L1 cache, data + tags | 2,373 |
| register files, 8 threads | 1,384 |
| load / store arbiters | 706 |
| fully-connected MAC unit | 308 |
| scheduler, decoder, pipeline registers, the rest | 1,282 |

About 80% of them are memories built out of flip-flops. The worst path before
placement was one gate driving 2,770 loads, on the path from the peer's
shared-memory read request (so most likely the shared memory's read select);
after buffering, the critical path is a chain of OR / XOR gates behind a
4-input mux.

![the routed core](results/core/layout.jpg)

`results/core/core.glb` (31 MB) is the same core in 3D, for any glTF viewer
(Blender, a browser glTF viewer, Windows' 3D Viewer). It is an exploded view:
each layer sits at its height in the sky130 stack, lifted 20 times so the
layers stand apart on a die 1.44 mm wide, and is drawn twice its real
thickness. In it: the die and the cell rows; every logic cell, flip-flop and
clock buffer as a block; all of met3, met4 and met5; the met1 / met2 wires of
10 µm and more (the short ones are 90% of their count; with them the file
would be about four times bigger); the power grid and the pins. No vias, nothing inside the cells. Colors:
logic teal, flip-flops blue, clock buffers orange, met1 blue, met2 pink, met3
cyan, met4 green, met5 orange, power gold. `def2glb.py --min-m12 / --z /
--thick` change the cut and the stretch.

![the core in 3D, from one corner](results/core/model.jpg)

## What this is not

- **No SRAM macros.** Shared memory, the L1, TMEM and the register files are
  flip-flops and multiplexers. A real chip would use SRAM: sky130's OpenRAM
  library has a 1 KB 32 x 256 macro that matches the shared memory exactly.
- **One corner, estimated wires.** Typical corner (25 °C, 1.8 V) only, and no
  RC extraction: timing and power use global-route estimates. Power uses
  OpenSTA's default activity, not a simulation trace.
- **No sign-off.** No GDS, no DRC or LVS in Magic / KLayout / Netgen. The
  router reports 0 violations of its own rules; antenna repair left 13
  antenna violations (from 705) before detailed routing, not re-checked after.
- **Pins placed before the cells**, so they bunch up on two edges; about 740
  nets exceed the fan-out limit of 10 set in the constraints.
- **130 nm.** None of these numbers carry over to a modern node.

## Next

1. SRAM macros for the shared memory (and the L1 / TMEM), which removes about
   half the flip-flops and the 2,770-load net.
2. Place the pins after global placement, buffer the ports, and give timing
   repair more effort; then see what clock the core really reaches.
3. More corners, RC extraction, GDS and DRC / LVS, if this is ever meant to
   go further than a size and speed estimate.

## Things that cost time

- The litex-hub OpenROAD was built against Anaconda's `defaults` channel; from
  conda-forge it needs `boost-cpp=1.73` (instead of `libboost`) and `fmt=8`.
- Without `read_liberty -lib` first, yosys's `check` reports every flip-flop
  output as undriven: it does not know the cells' port directions.
- This OpenROAD cannot read `wire signed` in a netlist; `synth.sh` strips it.
- `fc_mac.sv` loads its bias table by a relative path, so yosys runs from the
  repo root.
- `micro.mamba.pm` is not reachable from every network; `setup.sh` takes
  micromamba from its conda-forge package instead.
