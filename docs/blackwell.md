# Blackwell features, in miniature

A B200 is two reticle-sized dies, ~148 SMs, and 192 GB of HBM3e. None of that
scale fits on a Tang Nano 20K. What does fit is the *shape* of each mechanism:
how work is handed out, where operands live, how a tensor core is fed, how
memory traffic overlaps compute. This page lists the Blackwell-style features
the design implements, one section per feature, with the instructions that
drive each one and the testbench that proves it.

| Feature | Blackwell / CUDA counterpart | Test |
|---|---|---|
| [Grid scheduling](#grid-scheduling) | CTA scheduler, `gridDim` | `make sim-grid` |
| [Shared memory + barrier](#shared-memory--barrier) | `__shared__`, `__syncthreads()` | `make sim-smem` |
| [Tensor core + TMEM](#tensor-core--tmem) | 5th-gen tensor core, `tcgen05.mma` / `.ld`, Tensor Memory | `make sim-mma` |
| [FP8 / FP4 / MX block scaling](#fp8--fp4--mx-block-scaling) | `kind::f8f6f4`, `kind::mxf4` (2nd-gen Transformer Engine) | `make sim-mma-all` |
| [TMA bulk copy](#tma-bulk-copy) | Tensor Memory Accelerator, `cp.async.bulk` | `make sim-tma` |
| [Global memory: SDRAM + L1](#global-memory-sdram--l1) | HBM3e + memory controllers, per-SM L1 | `make sim-sdram`, `make sim-global`, `make sim-l1`, `make sim-wide` |
| [Clusters: DSMEM, CBAR, MMA2](#clusters-dsmem-cbar-mma2) | thread-block clusters, distributed shared memory, `cta_group::2` | `make sim-cluster` |
| [Overlapped and pipelined issue](#overlapped-issue) | the SM's instruction pipeline | `make sim-cpi` |
| [On-chip host CPU](#on-chip-host-cpu) | Grace + NVLink-C2C (GB200's CPU sharing memory with the GPU) | `make sim-host` |
| [Board-to-board link](#board-to-board-link) | NVLink / NVL72 (GPUs storing into each other's memory) | `make sim-link` |
| [Linear on the tensor core](#linear-on-the-tensor-core) | cuBLAS/CUTLASS lowering a GEMM onto tensor cores | `make fuzz-tc`, `make sim-mlc MLC_FLAGS=--tc` |
| [Weight streaming](#weight-streaming) | none | `make sim-stream`, `make sim-users`, `make fuzz-stream` |

Everything here is checked in simulation (`make regress`). A board subset
places and routes for the GW2AR-18 (see [Board fit](#board-fit)); none of it
has run on hardware yet.

---

## Grid scheduling

**Before:** the dispatcher was one-shot. Block 0 went to core 0, block 1 to
core 1, and that was the launch. The number of blocks was the number of cores.

**Now:** a launch is a grid of `gridDim` blocks, and the dispatcher
(`src/dispatcher.sv`) is a block queue. Whenever a core finishes a block, the
dispatcher pulses that core's reset for one cycle (fresh registers, PCs, LSU
base pointers, warp and divergence state; memory is untouched) and starts it
on the next block. A core that drew a short block simply takes more of them.
This is what an SM's CTA scheduler does, at a scale of two SMs.

- **gridDim comes from the frame header.** The program is at most 256 words,
  so the header's `instr_size` field only needs bits 8:0. Bits 15:9 carry
  gridDim (1..127). `0` means the legacy launch, two blocks, one per core, so
  every existing host script and kernel is unchanged.
  `send_kernel.py --grid N` sets it.
- **`GDIM Rd`** reads gridDim into a register (J++: `gdim`), next to the
  existing `TID`, `BID`, `BDIM`.
- **Output stays in block order.** The UART belongs to the core running the
  lowest unfinished block. A core running a later block stalls on its first
  emit until every earlier block has finished. Blocks can *finish* out of
  order (a block that emits nothing can retire early); a small window
  (`WINDOW = 8` blocks past the oldest unfinished one) records them until the
  blocks before them are done. Issue is in order, so the oldest unfinished
  block is always running and this cannot deadlock.
- **The next header changes nothing until its launch.** The dispatcher takes
  gridDim during the reset before a run. It used to follow the header itself,
  so a launch with more blocks than the one before it started some of them
  while its program was still arriving. The [language
  model](#a-language-model-on-the-simulated-chip) found that.

`make sim-grid` launches 9 blocks of `software/grid_kernel.asm`. Low blocks
are deliberately the slow ones, so one core sits on block 0 while the other
works through later blocks, some of which finish first. The test checks every
block's result, that the reply is in blockIdx order, that each block was
issued exactly once, and that both cores got work (3 and 6 blocks). Then it
launches 1 block, sends a load frame and launches 9 blocks again, and no core
may start anything in between.

---

## Shared memory + barrier

Each core now has a 1 KB scratchpad (`src/shared_memory.sv`) next to its
data memory: 256 words of 32 bits. It is 32 bits wide because the tensor
core (next section) pulls whole operand rows out of it; threads see it as
16-bit halfwords, the register width.

| Instruction | Encoding | Meaning |
|---|---|---|
| `LDS Rd, [Rs]` | `LDR` with imm bit 5 | Rd = shared halfword at byte address Rs |
| `STS Rt, [Rs]` | `STR` with rd field = 1 | shared halfword at byte address Rs = Rt |
| `BAR` | `0xF002` (`RET` with bit 1) | wait until every live warp of the block is here |

No opcode was spent: all 16 are taken, so each new instruction lives in a
field its host instruction leaves unused (`LDR` never used its low 6 bits,
`STR` never used rd, `RET` only used bit 0 for `SYNC`).

Both address spaces go through the same per-core read and write arbiters,
which now carry an address-space bit per request. Main memory still returns a
zero-extended byte; shared memory returns the halfword, and stores use byte
enables so a halfword write leaves the other half of the word alone.

`BAR` parks the warp in a new `WARP_BARRIER` state. When no warp is ready
or waiting on memory and at least one is parked, the scheduler releases them
all. A warp that has already exited does not hold the barrier up.

`make sim-smem` runs a kernel where each of the 8 threads writes a 16-bit
value to shared memory, barriers, and reads its neighbour's slot, which for
threads 3 and 7 belongs to the other warp. All 16 lanes (2 cores x 8) must
read the right value. The same kernel without the `BAR` is the negative
control and must get lanes wrong. It does (2 of 16): the scheduler favours
warp 0, which reads warp 1's slots before warp 1 has written them.

---

## Tensor core + TMEM

The old MAC units (`vector_mac`, `fc_mac`) are a dot-product engine driven
by thread 0, with the accumulator in a register. A Blackwell tensor core
works differently, and `src/tensor_core.sv` copies the three parts that
matter:

1. **Operands come from shared memory, by address.** `MMA Ra, Rb, ...`
   passes the *shared-memory addresses* of A and B in two registers, the
   way a `tcgen05.mma` passes smem descriptors. The unit fetches the tiles
   itself, borrowing the shared-memory read port from the thread LSUs (the
   read arbiter holds off new requests, the unit takes the port once no LSU
   shared read is in flight).
2. **The accumulator lives in Tensor Memory, not in registers.** TMEM is a
   per-core 16 x 128-bit array: 16 columns of 4 rows x int32, i.e. four 4x4
   D tiles. `TLD` copies a column out to the threads, lane i getting row i,
   the way `tcgen05.ld` gives each thread its own TMEM lane.
3. **MMA is asynchronous.** The issuing warp keeps running. Only another
   tensor-core instruction waits for the unit: if it is busy, the warp parks
   (other warps run) and re-executes the instruction when the unit is idle.

One MMA is `D (+)= A x B` on a 4x4 tile with K = 4: A is 4 x K row-major
(row i = one 32-bit word), B is K x 4 stored K-major (column j = one word),
the layout `tcgen05` uses for smem operands.

| Instruction | Encoding | Meaning |
|---|---|---|
| `MMA Ra, Rb, #t, #acc` | `MACL`, rd field 1 | TMEM tile t (0..3) = (acc ? D : 0) + A[Ra] x B[Rb] |
| `TCFG Rs` | `MACL`, rd field 2 | kind = Rs[2:0], `TLDQ` shift = Rs[7:3] |
| `TLD Rd, #c, #h` | `MAC`, rs field 1 | Rd = low (h=0) / high (h=1) half of this lane's row of TMEM column c |
| `TLDQ Rd, #c` | `MAC`, rs field 2 | Rd = clamp(row >>> shift, 0, 255): requantize + ReLU on the way out |

Timing: 8 pipelined shared-memory reads stage A and B, then 5 cycles per
output column (four 4-wide dot products and one 128-bit TMEM write). About
30 cycles for 64 MACs, on 4 multipliers.

`make sim-mma` uses `software/gen_mma_test.py` to build a kernel and random
operands, and `software/tc_ref.py` (the bit-exact model) to compute the
expected bytes. The kernel copies the operands into shared memory, runs
three MMAs (overwrite, accumulate onto the same tile while the unit is still
busy with the first, overwrite a second tile), and reads both tiles back
with `TLD` and tile 0 with `TLDQ`. All 144 result bytes must match on both
cores. The test was checked against two planted bugs (a wrong expected byte,
`accumulate` forced off); both fail it.

---

## FP8 / FP4 / MX block scaling

Blackwell's headline addition is low-precision tensor math: FP8, FP6, FP4,
and *microscaling* (MX) formats where a block of values shares one
power-of-two scale. `TCFG` selects the kind for subsequent MMAs:

| kind | Format | K per MMA | Operand word holds |
|---|---|---|---|
| 0 `s8` | int8 x int8 -> int32 | 4 | 4 bytes |
| 1 `e4m3` | FP8, 1-4-3, bias 7 | 4 | 4 bytes |
| 2 `e2m1` | FP4, 1-2-1, bias 1 | 8 | 8 nibbles, low first |
| 3 `mxf4` | e2m1 + E8M0 block scales | 8 | 8 nibbles; 4 scale bytes follow the tile |

FP4 gets twice the K for the same operand bytes, as on Blackwell: its
multiplier is a handful of LUTs. For `mxf4`, row i of A and column j of B
each carry an E8M0 scale (2^(s-127)); the four scale bytes sit right after
the 16-byte tile, and the unit fetches them as a fifth word. The block is one
MMA's K = 8 (OCP MX uses 32; NVFP4 uses 16 with an E4M3 scale).

**How the math works, and its one rounding.** Every e4m3 code is
`M * 2^(E-9)` with a 4-bit M, and every e2m1 code is `M * 2^(E-1)` with a
2-bit M. So the product of two codes is an exact integer number of 2^-18
(e4m3) or 2^-2 (e2m1) units, and a K-long dot product can be summed exactly
in a wide integer: no alignment loss, no order dependence. Only then is it
moved into D, which for the float kinds is fixed point with 8 fractional bits
(Q.8). For e2m1 that is an exact left shift. For e4m3, and for MX scales
below 2^-6, it is an arithmetic right shift, i.e. floor. The MX shift is
clamped to [-24, 24]. D wraps mod 2^32. That single, documented rounding is
why `software/tc_ref.py` can match the hardware bit for bit. There are no
NaN or infinity codes (e2m1 has none; e4m3's NaN code reads as 480).

This is a deliberate simplification of real tensor cores, which accumulate in
FP32. Fixed-point accumulation is exact within a dot product, cheap in LUTs,
and deterministic. Its limit is range: D is a 32-bit Q.8.

`make sim-mma-all` runs the tensor-core test for every kind: random operand
codes (every e4m3 exponent, every e2m1 code, MX scales spread so the shift
clamp is hit from both sides), checked against the model byte for byte on
both cores. Seeds 1-3 pass for all four kinds.

---

## TMA bulk copy

Feeding a tensor core one `LDR`/`STS` at a time wastes the threads: the
copy loop in the tensor-core test spends more instructions moving operands
than doing math. Hopper and Blackwell hand that job to the Tensor Memory
Accelerator, an engine that moves whole tiles into shared memory on its own
while the threads keep issuing.

`src/copy_engine.sv` is that engine at this scale:

| Instruction | Encoding | Meaning |
|---|---|---|
| `TMA Rs, Rd, #n` | `ADDB` with instruction[10] | copy n words (1..8, 4..32 bytes) from data memory [Rs] to shared memory [Rd], in the background |
| `TMAWAIT` | `0xF004` (`RET` with bit 2) | park until every copy this core issued has landed |

The engine streams one byte per cycle. It borrows the core's data-memory
read port (the LSU read arbiter holds off new requests and the engine takes
the port once no LSU read is in flight) and the shared-memory write port
(the LSU write arbiter grants nothing while the engine is active). One copy
is in flight at a time; a `TMA` issued while one runs, or a `TMAWAIT`, parks
the warp the same way a tensor-core instruction on a busy unit does.

`make sim-tma` reruns the tensor-core test for every kind, with the copy loop
replaced by `TMA`. The kernel is double-buffered: the next pair of tiles
streams in while the first MMA runs. The test requires both the exact result
and a non-zero overlap between copy-engine and tensor-core busy cycles.

| s8 kernel (both cores, from launch to done) | cycles |
|---|---|
| operands staged by a thread copy loop (`make sim-mma`) | 3374 |
| operands staged by TMA (`make sim-tma`) | 1408 |

The tensor core was busy 93 cycles; 25 of them overlapped with a copy.
(Measured when TMA went in. After the issue-loop change below, the same
kernels take 2621 and 1095 cycles, and 27 cycles overlap.)

---

## Global memory: SDRAM + L1

Until now, "memory" meant each core's private 8 KB BRAM, with the DMA
broadcasting the same payload into both copies. Nothing was shared, and
nothing was big. A GPU's defining memory is the opposite: one large, slow,
off-core memory that every SM reads and writes through its own cache.

The Tang Nano 20K's GW2AR-18 has 64 Mbit (2M x 32) of SDR SDRAM inside the
package, and the design never used it. Now it is global memory:

```
 core 0 ─ L1 ─┐                 ┌─ copy engine 0 (TMAG)
              ├─ core 0 port ───┤
              │                 └─ L1 0 (LDG/STG)
 core 1 port ─┼─ mem_arb (round robin) ── sdram_ctrl ── SDRAM (2M x 32)
 host DMA ────┘                               │
                 streaming engine (SMV) ──────┘
```

- **`src/sdram_ctrl.sv`**: closed-page controller. Power-up sequence
  (200 us wait, PRECHARGE ALL, two AUTO REFRESH, LOAD MODE: burst 4, CL 2),
  refresh every 750 cycles, and two operations, both with auto-precharge: a
  4-word line read and a byte-masked word write. The SDRAM is clocked from
  the inverted system clock, so commands are sampled mid-cycle. A second port
  streams weights ([Weight streaming](#weight-streaming)).
- **`src/mem_arb.sv`**: round-robin arbiter, one memory operation at a time.
  Used twice: in each core (L1 vs. copy engine) and at the top (core 0,
  core 1, host DMA, host CPU, board link).
- **`src/l1_cache.sv`**: per-core 256-byte L1, 16 direct-mapped 16-byte
  lines (one SDRAM burst). Loads that hit return in 2 cycles; a miss fills
  the line with one burst. Stores are write-through, no-write-allocate, and
  *posted*: a one-entry write buffer releases the thread immediately, and a
  later load waits for it to drain, so a core always sees its own stores.
  Like a GPU L1 it is not coherent with the other core's; the per-block
  core reset invalidates it, so each block starts cold.
- **`TMAG`** is `TMA` from global memory, the source a real TMA reads. It
  fetches 16-byte lines straight into shared memory, bypassing the L1.
- **The host can load global memory.** Header `data_size` bit 15 sends the
  payload to SDRAM instead of the data memories
  (`send_kernel.py --global`). A frame whose `instr_size` is 511 only loads:
  three address bytes follow the size, nothing starts, and the next frame may
  follow at once. That is how a model bigger than one frame gets in, anywhere
  in the 8 MB (`send_kernel.py --load ADDR FILE`).
- **All 8 MB are reachable.** Registers are 16 bits, so `LDG`, `STG` and
  `TMAG` name a byte within a 64 KB page, and `GPAGE` picks the page. Each
  lane has its own (`TMAG` uses lane 0's). It is 0 when a block starts, so a
  kernel that never sets it sees what it always did.

| Instruction | Encoding | Meaning |
|---|---|---|
| `LDG Rd, [Rs]` | `LDR` with imm bit 4 | Rd = global halfword at byte address Rs (through the L1) |
| `STG Rt, [Rs]` | `STR` with rd field = 2 | global halfword at byte address Rs = Rt (posted, write-through) |
| `TMAG Rs, Rd, #n` | `ADDB`, rd field `011` | TMA from global memory [Rs] (16-byte aligned) to shared [Rd] |
| `GPAGE Rs` | `ADDB`, rd field `001` | this lane's `LDG` / `STG` / `TMAG` use 64 KB page Rs[6:0] of global memory |

**Testing.** `test/sdram_model.sv` is a behavioural model of the SDRAM that
also *checks the protocol*: commands before LOAD MODE, READ/WRITE to a
closed bank, ACTIVE to an open bank, tRCD/tRP/tRC, and missed refresh
deadlines all count as violations. It earned its place immediately: the
first controller draft set A8 instead of A10 for auto-precharge, and the
data still came back right; only the model's "ACTIVE to an open bank"
check (588 of them) exposed it.

- `make sim-sdram`: the controller alone. 300 random byte-masked writes,
  every touched line read back, more than 30 refreshes interleaved, zero
  violations.
- `make sim-global`: the whole path. The host puts operands in SDRAM; a
  grid of 4 blocks does LDG twice per line (one miss, then L1 hits), STG,
  then TMAG's the tiles in and runs two MMAs, and every lane STGs its row
  of D. All four blocks write into the one shared SDRAM, and 1 KB of it is
  checked byte for byte against `software/gen_global_test.py`. Both L1s
  must report hits, and the model must report zero violations. A planted
  bug in the L1 hit path fails the test.
- `make sim-l1`: the cache alone. 6,000 random loads and 5,000 stores whose
  addresses collide in every set across pages.
- `make sim-wide`: the whole chip over the whole 8 MB. Load-only frames, 16
  lanes on 16 different pages, a `TMAG` across a page boundary. When `done`
  rises, all 8 MB and both data memories are compared, so a stray write
  anywhere fails.

**A block is not done until its work has landed.** A posted store can
still sit in the L1 write buffer after the block's last warp retires, and an
MMA or TMA can still be running. A core now reports done only when its L1 is
idle, its copy engine is idle and its tensor core is idle. Without that, the
dispatcher's reset for the next block could wipe the pending store.
`make sim-drain` (8 short blocks, each ending on an `STG`, with refresh
nearly back to back so stores queue) loses 3 of 32 stores without the fix
and none with it.

On the board, the SDRAM port names follow the Tang Nano 20K's
embedded-SDRAM examples. The SDRAM path has not been run on hardware.

---

## Clusters: DSMEM, CBAR, MMA2

Hopper added thread-block clusters: groups of blocks guaranteed to run at
the same time on neighbouring SMs, able to read and write each other's
shared memory (distributed shared memory) and to barrier together.
Blackwell's tensor core builds on that with `cta_group::2`: two SMs execute
one MMA, each holding half of the B operand. This design has exactly two
cores, so a cluster here is a pair.

- **Cluster launch.** Header `data_size` bit 14 (`send_kernel.py
  --cluster`). The dispatcher then issues blocks in pairs: 2k to core 0
  and 2k+1 to core 1, together, only when both cores are free. A block's
  rank in its pair is `CRANK Rd` (= blockIdx & 1). gridDim should be even.
- **Distributed shared memory.** `LDS`/`STS` with address bit 10 set go
  to the *other* core's shared memory, over a link between the cores. A
  peer's load borrows our shared read port the way the tensor core does; a
  peer's store goes through our write arbiter ahead of our own lanes. A
  DSMEM load waits on the peer's port and leaves ours free. Those two rules
  are what keep two cores that load and store into each other at the same
  time from deadlocking.
- **`CBAR`** (`0xF008`) is a `BAR` that, in a cluster launch, also waits
  for the peer block: each core raises "arrived" once every live warp is
  parked, and both cores release on the same edge once both have arrived.
  Outside a cluster launch it is a plain `BAR`.
- **`MMA2 Ra, Rb, #t, #acc`** (`MACL`, rd field 3) is the 2-SM MMA. B is
  8 columns wide: columns 0..3 live in rank 0's shared memory, 4..7 in
  rank 1's, at the same address. Each core supplies its own A (4 rows) and
  gets a 4 x 8 result in TMEM tiles t and t+1. The tensor core fetches the
  peer's half of B (and its MX scales) over the DSMEM link. So the pair
  computes an 8 x 8 output while each core stages only half of B, which is
  the point of pairing.

`make sim-cluster` (s8 and mxf4) runs one cluster. Rank 1 deliberately
starts late. Each block stores into the peer's shared memory, `CBAR`s,
reads back its own shared memory (the peer's values) and the peer's (by a
DSMEM load), then stages its A and its half of B with `TMA`, `CBAR`s, and
issues `MMA2`. Both cores' results are checked byte for byte. Two planted
bugs fail the test: making `CBAR` not wait for the peer, and having `MMA2`
read the local half of B twice. The first only failed once rank 1 was made
late: with both blocks in lockstep the race never shows.

---

## Overlapped issue

Every instruction used to walk the whole scheduler FSM, one state per
cycle, with nothing overlapped:

```
before:  SELECT_WARP  FETCH  DECODE  REQUEST  EXECUTE  UPDATE      6 cycles
after:                       DECODE  EXECUTE  UPDATE               3 cycles
                                              (+ next FETCH, next warp pick)
```

Two changes, both in `src/scheduler.sv` / `src/registers.sv`:

1. **Fetch overlaps writeback.** In UPDATE, the scheduler already knows
   whether this instruction retires or parks its warp, so it picks the next
   warp then (same policy as before: lowest-index ready warp) and drives the
   instruction memory with that warp's PC. The cycle after UPDATE is the
   next instruction's DECODE. `SELECT_WARP` and `FETCH` only run when no
   warp is ready (waiting on memory, at a barrier, or done).
2. **Operands are read in DECODE.** The register file latches rs/rt
   straight from the instruction word's fields instead of waiting a cycle
   for the registered decoder. Compute instructions then go DECODE ->
   EXECUTE. Loads/stores, tensor-core and copy-engine instructions still
   take REQUEST (the LSU starts there, and the busy-unit check lives there).
   The previous instruction's writeback lands on the edge before DECODE, so
   back-to-back dependent instructions need no forwarding.

| | before | after |
|---|---|---|
| compute loop, 1 warp (`make sim-cpi`) | 6.01 cycles/instr | 3.02 |
| compute loop, 2 warps | 6.00 | 3.01 |
| tensor-core kernel, thread copy loop (`sim-mma`, s8) | 3374 cycles | 2621 |
| tensor-core kernel, TMA staging (`sim-tma`, s8) | 1408 cycles | 1095 |
| compiled CNN, fuzz seed 1 (9 lanes, load-bound) | 202935 cycles | 191307 |

The gain shrinks as memory takes over: the compiled models spend most of
their time in loads that the read arbiter serializes lane by lane (3 cycles
per lane), which this change does not touch.

`make sim-cpi` fails above 3.2 cycles per instruction, so a change that
quietly lengthens the issue loop is caught (the previous design fails it at
6.0).

### Pipelined issue (RUN)

The next step overlaps instructions of the same warp. A new scheduler state,
RUN, executes one instruction (X) while the next one (D, prefetched at X's
PC + 1) is decoded and has its operands read, and the one before X writes
back (W):

```
cycle      t      t+1     t+2     t+3
ADD R1    D       X       W
ADD R4            D       -       X       W     (needs R1: one bubble)
CMP                               D       X  ...
```

What made that possible:

- **Per-stage control.** The decoder latches on a strobe (DECODE, or RUN
  when the next instruction issues) instead of `core_state == DECODE`, and
  the core keeps a registered **W-stage bundle**: destination, write enable,
  writeback mux, the per-lane ALU result (LUI's included), flag write. The
  register file and the N/Z/P flags write from that bundle, so the next
  instruction's decode can overwrite the decoder's outputs safely. The ALU
  takes its opcode from the decoder, not the live ROM output (in RUN that is
  already the next instruction).
- **Hazards.** An instruction that reads the register X is writing waits one
  cycle (a bubble); one cycle later it reads the value off the W-stage
  bypass in the register file. A branch reads flags a CMP right before it
  has not written yet: the PC module forwards the W-stage flags.
- **What leaves RUN.** A taken or divergent branch, an instruction that is
  not ALU / MOV-family / CMP / BRn, or a lower-index warp becoming ready
  (the scheduling policy is unchanged) finishes X through UPDATE, which
  fetches whatever runs next. Memory, tensor-core, copy-engine, RET, SYNC
  and barriers keep the DECODE -> REQUEST/WAIT -> EXECUTE -> UPDATE path.

| compute loop (`make sim-cpi`: ADD, dependent ADD, CMP, taken BRn) | cycles / instruction |
|---|---|
| original FSM | 6.01 |
| overlapped fetch | 3.02 |
| pipelined issue (RUN), 1 warp | 1.77 |
| pipelined issue (RUN), 2 warps | 1.75 |

The loop's 1.77 is 7 cycles for 4 instructions: one bubble for the
dependent ADD and two for the taken branch (UPDATE, then DECODE at the
target). `make sim-cpi` now fails above 2.0.

**What this still is not.** A real SM issues from a different warp almost
every cycle and tracks outstanding writes with a scoreboard, so a branch or
a dependency costs nothing as long as another warp is ready. Here one warp
runs until it stalls, branches are not predicted, and anything slower than
an ALU op leaves the pipeline. That is a narrower machine, and loads, MACs
and tensor-core instructions do not get faster: the compiled models, which
are load-bound, barely move.

---

## On-chip host CPU

A GB200 is not just GPUs: a Grace CPU sits beside them and shares one memory
space with them over NVLink-C2C, so the CPU hands the GPU work and reads its
results without a PCIe hop. Until now this design's host was always the PC
on the other end of a UART.

`src/host_cpu.sv` is a small RV32I core (multi-cycle, no cache, 4 KB of
local RAM for firmware and stack) that can sit on the same die
(`top` parameter `HOST_CPU=1`). It reaches the GPU's global memory through
the same SDRAM arbiter the GPU cores use, as a fourth client. That is the
C2C part: CPU and GPU see one memory, with no copy in between.

| CPU address | What |
|---|---|
| `0x0000_0000` | 4 KB local RAM (firmware, data, stack) |
| `0x1000_0000 + 4i` | GPU instruction word i (write) |
| `0x2000_0000 + a` | global memory byte a (the SDRAM) |
| `0x3000_0000` | write: launch a grid (bits 7:0 gridDim, bit 8 cluster); read: bit 0 = no run in flight |
| `0x3000_0004` | write: send a byte on the UART (blocks until sent) |

The firmware is C (`software/fw/host.c`), built with the system clang for
rv32i (`software/fw/build.py`, linker script `software/fw/link.ld`). The
GPU kernel's machine code is compiled into the firmware as an array.

`make sim-host`: nothing is sent *into* the board. The CPU copies the kernel
into the GPU's instruction memory, writes 8 inputs to SDRAM, launches a
2-block grid, polls until it finishes, reads the 8 results back from SDRAM,
checks them itself, and sends them out over the UART followed by `P` or `F`.
The bench checks the UART bytes and the SDRAM contents independently. With a
planted bug in the GPU kernel, the firmware answers `F` and the bench
reports 9 problems.

Limits: kernels the CPU launches should keep their data in global memory.
The cores' data memories (BRAM) are written by the DMA while it waits for a
UART frame, so GPU stores to them are dropped during a CPU-launched run.

---

## Board-to-board link

An NVL72 rack's 72 GPUs can each store directly into any other's memory over
NVLink. `src/board_link.sv` does that for two boards joined by two wires
(`link_tx` to the other board's `link_rx`):

- A global store (`STG`) to **0x8000-0xFFFF of page 0** is remote. Each
  core's global port goes through a `link_router`, which sends such a store
  to the link instead of the SDRAM and acknowledges it once queued, so it
  stays posted. Remote loads are not supported (they read 0); the pattern
  is "push to the peer, then synchronize", as with NVLink stores and a
  barrier. With the link on, those 32 KB of a board's own SDRAM are therefore
  out of its cores' reach (the host and the streaming engine still see them);
  every other page is local.
- The link queues up to 8 stores and sends each as a 5-byte packet
  (`0xA5`, address, data), UART-framed at `LINK_DIV` system clocks per bit.
  That is 13.5 Mbit/s at 54 MHz, about eight orders of magnitude short of
  NVLink 5's 1.8 TB/s per GPU. The receiver turns each packet into a masked
  halfword write to its own SDRAM, at the same address with bit 15 clear, as
  a fifth SDRAM-arbiter client.
- A run is not `done` until the link has sent everything, so a host that
  sees the run finish knows every remote store has left the board.

`make sim-link` simulates two complete boards (each a `top` with its own
SDRAM model) and runs an all-reduce of two 8-element vectors in two phases.
In phase 1 each board stores its vector into the other's memory. In phase 2
each board adds its own vector and the received one. Both boards must end
with v_A + v_B, and each direction must have carried exactly 8 packets.
With remote routing disabled, no packets move and the test fails.

---

## Linear on the tensor core

`graph_compiler --tc` lowers every `Linear` onto the tensor core instead of
the FMAC loop: the step from "the hardware has a tensor core" to "the
compiler uses it".

- **A new MMA kind, `u8` (kind 4): int8 A x uint8 B.** Quantized inference
  multiplies signed weights by post-ReLU activations (0..255), which do not
  fit `s8`. A = 4 neurons x 4 inputs of weights, B column u = 4 activations
  of user u, so D column u is 4 neurons' accumulators for that user. One
  weight tile serves up to four users; with one, columns 1..3 stay zero.
- **The planner lays the weights out in tile order**: 16-byte 4x4 tiles,
  zero-padded at the edges, so each A tile is a single `TMA`.
- **`TLDQ` is FOUT.** `clamp(D >>> (8 + shift), 0, 255)` is exactly the
  requantize + ReLU the FMAC path's `FOUT` does, so the compiler's bit-exact
  reference (`eval`) is unchanged and the output must match bit for bit.
  Each lane stores its own neuron.
- **One hardware rule made the loop safe**: a `TMA` waits while the tensor
  core is still reading its operands out of shared memory (`copy_engine`
  `hold`). So "MMA this tile; TMA the next one" needs no double buffering:
  the next tile streams in while the MMA computes, after it has its data.

Per neuron group: `TMA` the weight tile, `TMA` 4 activations, `TMAWAIT`,
`MMA` (accumulate after the first block), and at the end of the group one
`TLDQ` and a store.

| 2-layer MLP 169 -> 32 -> 10, 1 warp x 9 lanes (`make sim-mlc`) | kernel cycles, UART reply included |
|---|---|
| FMAC loops (default) | 794,904 |
| `--tc` | 23,269 |

34x on this model, bit-identical scores. `make fuzz-tc` fuzzes random graphs
with `--tc` against the same three-way check as `make fuzz`, with 1 to 4
users. Of seeds 1-300, 224 match bit for bit and the compiler rejects 76: the
tensor-core code is larger, and they no longer fit 256 instruction words.
(Since Dec 2026 such kernels are split into segments that run one after
another, keeping the activations in memory; see `TO-DO.MD` and
`make fuzz-deep`.)

The fuzzer found one real problem on the way: the last input block of a
Linear reads 4 activations even when fewer are real. Those bytes meet zero
weights, so on hardware their value never matters, but in simulation X * 0
is X and it poisoned the result. The planner now rounds such inputs up to 4
bytes and the prologue zeroes the padding.

Needs a 1-warp launch, as the FMAC path already does.

---

## Weight streaming

Not a Blackwell feature. A B200 brings weights from HBM through its L2 and
shared memory to the tensor core, and `TMAG` + `MMA` copy that route at this
scale. Here it is the bottleneck: such a loop keeps the SDRAM bus busy 22.6%
of the time, and moves every weight four times (SDRAM to copy engine to shared
memory to operand register to multiplier) to use it once.

`src/stream_engine.sv` moves each weight once. SDRAM rows stream straight into
the multipliers, and up to four users' activations use each word in the cycle
it arrives:

```
 SDRAM ── 32 bits a cycle ── 8 int4 weights x 4 users = 32 multipliers ── accumulators
```

Neither half is a new idea. Every inference server batches users over one
weight read, and dataflow chips stream weights past fixed multipliers.

| Instruction | Encoding | Meaning |
|---|---|---|
| `SMV Rs` | `MACL`, rd field `100` | start the command whose 16-byte descriptor is at data-memory address Rs (lane 0's); do not wait |
| `SWAIT` | `0xF010` (`RET` with bit 4) | wait until this core's command, and any chained to it, is done |

One command is a whole layer, `y = clamp((W x) >>> shift)` for 1 to 4 users,
up to 2048 inputs and 512 outputs, with int4 or int8 weights. Weights come
from global memory; activations stay in the core's 8 KB data memory. A flag
chains to the next descriptor, so a stack of layers is one `SMV`. The
descriptor and the weight order are described at the top of the file, and
`software/stream_ref.py` builds both.

- **The SDRAM controller streams.** A line read uses the data bus 4 cycles in
  about 14. The stream issues a READ every 4 cycles and opens the next row, in
  another bank, under the last bursts of this one, so a row change costs
  nothing. Every 16 bursts it steps aside if the L1s, the copy engines, the
  host or the link are waiting, and a refresh always goes first.
- **int8 needs no extra multipliers.** A byte is two nibbles times the same
  activation; the high one's sum is shifted left by 4.
- **One engine serves both cores**, because one stream already fills the bus.
- **Users are interleaved** four values at a time, the order in which one
  `TMA` stages a tensor-core operand, so `--tc` and `--stream` share a layout.

**From a model.** `graph_compiler --stream` puts the Linear weights in global
memory (int4 for a layer whose weights all fit -8..7, else int8) and runs all
of them with one chained `SMV`. Both `--stream` and `--tc` take several users:
give the input tensor 2 to 4 inputs, back to back, and the reply is one frame
per user.

| Trained MLP 169 -> 32 -> 10, int8, cycles to the answer | 1 user | 4 users | per user, at 4 |
|---|---|---|---|
| FMAC loops (default) | 792,083 | one at a time | 792,083 |
| `--tc` | 20,448 | 25,648 | 6,412 |
| `--stream` | 1,640 | 1,772 | 443 |

These are for one core, from launch to the first reply byte; sending the reply
over the UART then takes longer than the inference. The other core can run
four more users on its own tensor core at the same time, but both cores share
the streaming engine, so with the whole chip busy `--stream` is about 7 times
faster per user than `--tc`, not 14.

**Both cores (Dec 2026).** A launch runs one block per core, and the DMA gives
both data memories the same image, so until now core 1 computed core 0's
answer a second time. The compiler now splits the users where a second core
pays: core 1 copies its users' inputs (a second region of the image, past the
UART address) over core 0's, runs the same program on them, and its frames
follow core 0's on the wire. Where it does not pay (one user; `--stream`,
whose engine the cores share; a tensor-core model of Linears alone with up to
4 users, which one pass already serves), core 1 stops at once.

| Same MLP, real test digits, cycles to the first answer | before | now |
|---|---|---|
| `--tc`, 4 users (core 1 idle) | 25,648 | 25,655 |
| `--tc`, 8 users, 4 per core | (at most 4) | 25,687 |
| FMAC loops, 2 users, 1 per core | (one user only) | 792,218 |
| random Conv2d models, 2 users (`fuzz_mlc --tc --users 8` graphs) | 33k-118k | 2.3-2.5x less |
| ... 3 users (2 + 1) | 47k-215k | 1.5x less |

Eight users then cost what four did, and two FMAC users what one did. With
one user per core a conv model also skips the per-user loop, hence more than
2x. A core that stops costs 7 cycles.

A bigger layer comes closer to the limit: 512 inputs x 256 outputs, int4, 4
users runs 31.1 multiplies per cycle out of 32, with the bus 98% busy and one
bit read from the SDRAM per multiply.

What it does not do:

- **Only Linear layers stream.** Conv and pool layers run on the lanes, one
  user after another, so the CNN gains nothing from more users (beyond the
  second core taking half of them, with `--tc` or FMAC).
- **`SMV` does not look in the L1**, and neither does `TMAG`. Weights a kernel
  has just written with `STG` must have drained; an `LDG` after the last `STG`
  makes sure of it.
- **No energy figure.** Bits moved per multiply is what the simulation can
  count. Joules need a board.

**Testing.**

- `make sim-stream`: the engine, the controller and the arbiter with five
  other clients competing for the SDRAM. Random commands (1 to 4 users, int4
  and int8, signed and unsigned, chains) against a bit-exact model. It also
  fails if the stream drops under 97% of the bus or a client waits more than
  200 cycles (129 is the worst seen).
- `make sim-wide` (second half): kernels on both cores start eight commands
  and keep loading, storing and copying around them. Everything in all three
  memories must be right when `done` rises.
- `make sim-users`: four MNIST test digits at once through the trained MLP,
  with `--tc`, with `--stream`, and with `--stream` on the configuration that
  fits the board. All three answer 7, 2, 1, 0, which is what the digits are.
- `make fuzz-stream`: random models, the same three-way check as `make fuzz`,
  with 1 to 4 users and weights at the int4 limits. Of seeds 1-400, 391 match
  bit for bit and the compiler rejected 9 (over 256 instruction words; those
  now run as segments).
  `fuzz_mlc.py --verilator` does a hundred in half a minute.

---

## A language model on the simulated chip

`make sim-llm` lets stories15M write on the RTL. It is a small Llama trained
on children's stories, from Andrej Karpathy's llama2.c: 15.2 million weights,
6 layers, 6 heads. The first run downloads it (56 MB) and fits it to the chip.
With one user the words appear as the chip finds them, one every second or two:

> Once upon a time, there was a little girl named Lily. She loved to play
> outside in the sunshine. One day, she saw a big, yellow sunflower in the
> garden. It was so pretty! She wanted to touch it, but her mommy said it was
> too high up.

| Runs on the chip (`SMV`) | Runs on the host (`software/llm.py`) |
|---|---|
| all feed-forward and attention matrices, the word scores | word embeddings, RMSNorm, SiLU, residual sums, scaling to and from 8 bits |
| attention itself: every score and every weighted sum | the rotary rotation, softmax, picking the next word |

The chip's part is about 98% of the multiplications. Attention needed no new
hardware: the key/value cache lives in global memory, and the engine reads it
as if it were weights. For the scores the keys are the matrix, for the sums
the values are.

The configuration is the streaming board's, with all 8 MB of SDRAM. The model
continues from the chip's answers, and after every launch all of both data
memories is compared with a bit-exact reference.

| Stories of up to 200 words, launch to done | 1 user | 4 users |
|---|---|---|
| cycles for one more word, for every user | 1,316,551 | 1,646,385 |
| of which attention over the cache | 8% | 26% |
| words per second at 54 MHz, all users together | 41 | 131 |

The weights are shared between users, the caches are not. Four users take 1.25
times the cycles of one, so together they get 3.2 times the words. Attention's
part grows with the length of the text.

**Fitting 8 MB.** Weights are int4, rounded so that later weights make up for
the error of earlier ones (GPTQ). Of the 32,000 words in the table, 23,100
have nearly the same row, as if training never touched them. Together they get
0.001% of the probability, so they are left out. The 3,584 likeliest words
keep int8 rows, which helps more than spending that memory on the layers.
Weights then take 4.78 MB, and the caches of four users 3.54 MB, for the
model's full 256 positions. On 1,536 words of new text the chip's integers
pick the original's likeliest word 85.6% of the time, and perplexity goes from
3.06 to 3.34 (`llm.py --eval`). A story starts like the original's and then
takes its own turn, no less coherent.

"Word" here is a token: a word, a piece of one, or a punctuation mark.

What this does not show:

- **The host's share is not in the cycles**, and its data goes straight into
  the simulated memories. A board could not work this way: 53 KB per word is
  4.6 s on the 115,200 baud link, for 0.02 s of computing. The
  [decode engine](#a-decode-engine-with-no-host) below does all of it on chip.
- **Nothing ran on hardware.** The tokens/s are simulated cycles at the
  board's clock.
- **Size.** 15 million weights is what fits in this SDRAM. The model tells
  stories and nothing else.

`make regress` leaves this out, because of the download.

---

## A decode engine with no host

`src/llm/llm_engine.sv` runs stories15M for 8 users in step by itself: no
host, no cores. Per position it takes the 8 users' input words through the
embedding, 6 layers (norm; q, k, v with the rotary rotation and a Hadamard
rotation; a 4-bit key/value cache; an integer softmax; wo and the residual;
norm; w1/w3, SiLU, w2 and the residual), the last norm and 7,000 word scores,
and puts out each user's next word: its prompt's, or the likeliest.
`llm_top.sv` puts it on the Tang Nano 20K with its own SDRAM controller
(`llm_sdram.sv`) and a UART that loads the image and starts a run.

The arithmetic is `software/llm_int.py`, an all-integer stories15M: int4
weights with an 8-bit multiplier per row (int8 rows for the 3,584 commonest
words), 8-bit inputs, 4-bit keys and values with a scale per position and
head, and tables for exp2, 1/sqrt and SiLU. On 4,096 words of new stories it
picks the original's likeliest word 84.0% of the time, KL divergence 0.16,
perplexity 3.24 against the original's 2.81. Its `Engine` class runs from
the same SDRAM image as the RTL, and `make sim-llm-engine` compares the two
bit for bit: every word, and the engine's memories at 63 checkpoints a
position.

| Measured in simulation (Verilator), 8 users | |
|---|---|
| a whole story, 255 positions | every word and all 16,065 checkpoints equal to the model |
| cycles | 425.9 M, 1.67 M a position (1.20 M at the first, 2.15 M at the last), with the board's CAP 1 and the read word late on the pins |
| share of the SDRAM's one word a cycle | 96% |
| words per second, all users together | 517 at 108 MHz (the board's clock), 388 at 81 MHz, 259 at 54 MHz |

**Where the time goes: the SDRAM, by design.** Every weight word that comes in
feeds 8 users x 8 lanes of multipliers in the cycle it arrives, so the weights
(4.55 MB) are read once a position for all users; each user's cache is read
once. The rest (norms, rotations, softmax, the head jobs) works on a row's
results while the next row streams in, or in short passes between streams:
about 4% of the cycles in all.

**The ceiling on this board.** A position must move about 1.14 M 32-bit
words of weights, and 450 more for every user and every position in the
caches, over the SDRAM's 32 pins. At 108 MHz that allows 539 words (tokens) a
second for 8 users over a 256-position story; the engine gets 517. Past that:

- a faster SDRAM clock: the board runs the engine and its SDRAM at 108 MHz,
  and whether the GW2AR-18's own SDRAM goes faster (or reads at 108 MHz in
  the half cycle it gets, below) is not checked here;
- more users per weight read: the caches of 8 users x 256 positions fill the
  3.7 MB the weights leave, so more users means shorter stories;
- fewer bits per weight or cache value: a new fit, and a quality cost;
- the word scores are 1.52 MB of the 4.55 MB a position reads.

**Fitting the GW2AR-18.** The first version needed 193% of its LUTs. What
brought it down, roughly in order of size:

- `(* no_rw_check *)` on every block RAM. Without it yosys builds
  read-during-write bypass logic for each one: 2,650 flip-flops here. No
  memory in the engine reads a word in the cycle it writes it.
- All 8 users' multiplies in DSP blocks (64 MULT9X9), and the norm, the
  embedding, the softmax, the rotation, SiLU and the output pass sharing four
  18x18s by phase. nextpnr counts an 18x18 as two 9x9 sites and a 36x36 as
  eight, and stalls well before all 96 are used (84 placed in a test, 93 did
  not).
- Every multiplier's own input and output registers (AREG, BREG, OUT_REG)
  hold its operands and its product: the datapath's 64 took 1,400 flip-flops
  out of the fabric, and the shared ones' users read the product from the
  multiplier's output register, so no path goes through a multiply.
- int8 rows stored as pairs of words, the low nibbles and then the high, so
  every lane takes byte j of its inputs, as for int4.
- Byte- and lane-enable writes into the input, residual, query and cache
  buffers, instead of gathering whole words in registers.
- The values' weighted sum lives in the scores' block RAM during the values
  pass; a norm's gains share the key and query gains' blocks.
- Counters, shift-and-add and bit tests in place of divisions by constants,
  constant multiplies in DSPs, comparator clips and 48-bit shifters.
- 2 softmax lanes, a 1-lane divider and output pass, a 2-lane norm, at about
  2% more cycles.

The SDRAM controller had a race the random tests never hit: a request that
came in the cycle a refresh started was dropped, and the engine waited
forever (at position 22 of a 40-position run). Requests that come outside
the idle state now wait for it; `make sim-llm-sdram` aims 16 requests at that
cycle, and the old controller fails them. Two more, found by reading it: DQM
was never lowered for a read, so on a board the SDRAM would have masked
every word it was asked for (the testbenches' SDRAM model now does what the
chip does with DQM, and the old controller fails it); and a refresh that fell
due in the cycle one was paid was dropped, which its test never hit.

The norm's reciprocal square root table needed up to 20 bits for its first
17 entries, and its ROM has 17: the RTL kept the low bits where the model had
the whole value, for a sum of squares of 16 or less. No run reached them. The
table now stops at 2^17 - 1 in the model as well.

**On the board.** `oss_build/build_llm.sh` synthesizes, places and routes
`llm_top` and times every path with `oss_build/sta.py`; `PACK=1` also writes
the bitstream (gowin_pack takes it). Nothing here has run on hardware.

| yosys 0.71, nextpnr-himbaechel 0.11, placed and routed | decode engine | available |
|---|---|---|
| LUT4 | 13,046 (62%) | 20,736 |
| ALU | 4,504 (28%) | 15,552 |
| DFF | 9,406 (60%) | 15,552 |
| BSRAM | 46 (100%) | 46 |
| RAM16SDP4 | 54 (8%) | 648 |
| MULT18X18 / MULT9X9 | 6 / 67 | 48 / 96 |
| every path, slow / typical corner | 112.4 / 119.2 MHz | |
| the same with nextpnr seeds 5 and 13 | 121.5 / 131.7, 112.2 / 116.9 MHz | |
| with the multiply taken as 6 ns, not 4 | the same, on all three | |
| sys_clk Fmax as nextpnr reports it | 150.5 MHz | |
| the clock llm_top's PLL makes | 108 MHz | |

At 108 MHz the engine makes 517 tokens a second for its 8 users: the
simulation's cycles at the board's clock, where the SDRAM's bandwidth (539)
is the only limit. Every path closes at the slow corner on all three
placements tried: with 0.36 ns to spare on `build_llm.sh`'s own, and 0.35 on
the closest of the other two. No path goes through a multiply: every multiplier has its own
input and output registers on, so a slower multiply would not change these.
What is still assumed is those registers' setup and clock-to-output (0.5 ns),
and that the multiply fits between them; neither tool has Gowin's timing for
it.

The SDRAM's pins are not timed by either tool, and they matter more at 108
MHz. With the SDRAM on the inverted clock, a read word has half a cycle,
4.6 ns, from the SDRAM's clock edge to the controller's (9 ns at 54; see
[Board fit](#board-fit)); a CAS-latency-3 SDRAM's access time is longer than
that alone. So the board samples it a cycle later (`llm_sdram`'s CAP 1, a
cycle more a run). The testbenches' SDRAM model can put the word on the bus
late, from D_AC after its clock edge to D_OH after the next: with a typical
5.4 ns access and 2.7 ns hold (this chip's are not at hand), CAP 1 reads
every word right for a round trip through the pins of 2.0 to 8.0 ns (tried
in steps; 1.5 and 8.5 fail), and CAP 0 for none. `make sim-llm-sdram` runs
4 ns, and the engine's simulation runs the board's case. If the board's
round trip falls outside that, the SDRAM clock's phase (the PLL's CLKOUTP)
is the next knob.

From 84.5 MHz to 112.4 on the main build, the cuts that mattered most:

- Every multiplier's own registers on: the four shared 18x18s (two had been
  inferred, with no registers), the PP's two, the embedding's and softmax's
  9x9s, and user 0's B input. Each product's users read the output register
  in the cycle they had read their own copy, which took 356 flip-flops out
  of the fabric too.
- The reset last. The reset register drove 497 pins and, through one
  inverter, the enables of 1,157 flip-flops (5.5 ns of wire in one
  placement): every register loaded in the `else` of an `if (reset)` had
  !reset in its enable. In each block the logic now comes first and the reset
  last, so only what it names (state, valid flags, counters) is reset.
- The SDRAM controller: a 5-bit wait counter whose clear is a register and
  whose waits end on registered flags (checked against the compares in
  simulation), the state one-hot, and the command's address and bank loaded
  every cycle from the state alone.
- Case tables behind plain registers. yosys makes a case statement on a
  register into a ROM and moves the register to its output, so the logic in
  front of the register lands in front of the table: softmax's share, HJ's
  reciprocal and the cache's base address now have a plain register (or a
  load at the transition that needs them) in front.
- The SDRAM's words registered at the engine's edge; each stream's matrix
  parameters and the datapath's kind loaded with its request; the shared
  multipliers' turn one-hot and two cycles late; the rotation's rounding
  folded into its stored products; the query's and SiLU's rounding a
  register after the product; the PP's clips saturating on flags worked
  out before the rounding; the cache writer's next address ready long
  before its turn.

From 53.6 MHz to 84.5, earlier, the cuts that mattered most:

- The shared multipliers take their operands into registers. Their slowest
  user (a block RAM's output through a 7-way mux) had set the arrival for all.
- The datapath's weights, inputs and products live in the 64 multipliers' own
  A, B and output registers. That also took 1,400 flip-flops out of the
  fabric: at 14,091 LUT4 and 9,296 flip-flops none of three seeds placed, at
  7,896 all three did.
- The sequencer's state is one-hot (yosys had kept it binary), and each
  state's stream request (mode, address, length) is worked out into registers
  a cycle after the state is entered; the stream's mode is one-hot as well.
- The SDRAM controller's `wr_next` is a register, predicted a cycle ahead,
  so the next read address the engine and the loader take from it is a LUT
  deep.
- Header words are written a cycle after they arrive, and the score, divider,
  norm, output-pass and Hadamard stages got a register each where a shift, a
  carry chain and a mux had shared one cycle.

---

## Board fit

`oss_build/build_board.sh` synthesizes, places and routes one configuration
for the GW2AR-18 and prints nextpnr's utilisation, nextpnr's Fmax and the
Fmax of every path (`oss_build/sta.py`, below). It has two ready:

- **Default board**: 2 cores x 1 warp x 4 lanes; the tensor core with the int8
  kinds only (`TC_KINDS` s8 + u8, the ones `graph_compiler --tc` uses), TMA,
  shared memory, clusters. No global memory, link or host CPU.
- **Streaming board** (`build_board.sh stream`): 2 cores x 1 warp x 2 lanes;
  global memory, the L1s and the [streaming engine](#weight-streaming), for
  `graph_compiler --stream`. No tensor core, TMA, link or host CPU. The engine
  does the arithmetic, so it has only 2 lanes; with 4 it does not place.

Any other configuration is a list of `chparam` settings for `top`, e.g.
`bash oss_build/build_board.sh big -set THREADS_PER_BLOCK 9 -set BLOCK_DIM 9`.
The decode engine has a build of its own, `oss_build/build_llm.sh`, with its
numbers [in its section](#a-decode-engine-with-no-host).

| yosys 0.71, nextpnr-himbaechel 0.11, placed and routed | default | streaming | available |
|---|---|---|---|
| LUT4 | 15,483 (74%) | 14,151 (68%) | 20,736 |
| ALU | 2,420 (15%) | 2,204 (14%) | 15,552 |
| DFF | 6,125 (39%) | 7,356 (47%) | 15,552 |
| BSRAM | 13 (28%) | 16 (34%) | 46 |
| RAM16SDP4 | 112 (17%) | 336 (51%) | 648 |
| MULT18X18 / MULT9X9 | 8 / 28 | 4 / 52 | 48 / 96 |
| sys_clk Fmax as nextpnr reports it | 113.15 MHz | 101.93 MHz | 54 MHz needed |
| every path, slow / typical corner (`oss_build/sta.py`) | 53.0 / 56.0 MHz | 52.9 / 57.0 MHz | |
| the same if a multiplier takes 4 ns (an assumption) | 48.9 / 51.2 MHz | 52.9 / 57.0 MHz | |

**Neither has room to spare at 54 MHz.** nextpnr's figure leaves most paths
out: its timer does not follow paths through 1-3 input LUTs, out of block RAM
or through a multiplier, though its own SDF file has their delays (on a chain
of LUTs and wide multiplexers between two flops it reports "no interior timing
paths found"). `oss_build/sta.py` walks the routed netlist with those same
delays, takes what the SDF leaves out from apycula's chip database, and counts
every path. Both boards are then at the edge of 54 MHz: about 2% short at the
slow corner, 4-5% over at the typical one. Neither tool has Gowin's timing for
the multipliers; the table shows what one guess does. The streaming board's
slowest path does not depend on it: it is the cores' fetch loop (instruction
RAM out, 2.26 ns, decode, schedule, next address, back into the RAM).

Not checked by either: the paths to the SDRAM's own pins. Reads are the tight
ones: the clock's way out, the SDRAM's access time and the data's way back
share half a cycle, 9 ns.

Everything on (2 x 9 lanes, all MMA kinds, L1s, SDRAM, link, streaming) needs
37,973 LUT4, 1.8x the chip. Each module on its own (yosys 0.71, no wide-LUT muxes):

| Module | LUT4 | ALU | FF | Notes |
|---|---|---|---|---|
| `tensor_core` (all 5 kinds, MMA2) | 1,739 | 606 | 543 | per core; + 8 MULT9X9, 56 RAM16SDP4. The two int8 kinds alone: 385 LUT4 |
| `l1_cache` | 430 | 37 | 177 | per core; + 136 RAM16SDP4 |
| `copy_engine` | 144 | 66 | 117 | per core |
| `stream_engine` | 1,563 | 576 | 1,439 | one for both cores; + 32 MULT9X9, 64 RAM16SDP4, 3 BSRAM |
| `sdram_ctrl` | 273 | 106 | 208 | |
| `board_link` | 179 | 137 | 249 | + 8 RAM16SDP4, and a `link_router` (68 LUT) per core |
| `host_cpu` | 1,213 | 292 | 385 | + 4 KB RAM in 2 BSRAM, register file in 32 RAM16SDP4 |

**Ports.** A feature that is off takes its ports with it (`NO_SDRAM_PORTS`,
`NO_LINK_PORTS`, set by the script), so the default build needs nothing
beyond `gpu.cst`. With global memory on, the embedded SDRAM's `O_sdram_*` /
`IO_sdram_dq` need no constraints: apicula's chip database maps those exact
names to the die's SDRAM, and nextpnr places them itself (checked: a build
with global memory and the link on packs its IO with no constraint errors).
With the link on, `src/gpu_link.cst` puts `link_tx` / `link_rx` on header
pins 29 / 30 (pull-up on `link_rx`); check your board's pinout before wiring.

**Tools.** The script needs no sv2v. The numbers above are its one-pass flow
with both tools from PyPI:

```bash
pip install yowasp-yosys==0.71.* yowasp-nextpnr-himbaechel-gowin apycula
YOSYS=yowasp-yosys NEXTPNR=yowasp-nextpnr-himbaechel-gowin PACK=1 bash oss_build/build_board.sh
```

yosys 0.72 dies on this design (an assertion in `fsm_extract`). Versions too
old to infer Gowin DSPs, like the 0.33 in Ubuntu 24.04, can only do ABC, in the
split flow (`Y71=<yowasp-yosys>`: yosys 0.71 up to LUT mapping, the system yosys
from there). It works too, with a few more LUTs. Memories are mapped with a
library adapted to nextpnr (`oss_build/gowin/`).

None of this has been on a board yet: these are place-and-route results, not
hardware runs.
