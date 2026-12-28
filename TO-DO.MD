# Where the ML compiler work stands

Branch `graph-ir` (built on `ml-compiler`). Last validated on hardware Sep 2026,
Tang Nano 20K.

## What works now

A PyTorch model compiles to a data image + kernel and runs on the chip:

    export_torch.py    nn.Module --torch.fx--> quantized SSA graph (models/*.json)
    export_model.py    synthetic models, no torch needed
    graph_compiler.rs  SSA graph -> legalize -> fuse -> plan -> asm + bit-exact reference
    main.rs            asm -> hex
    send_kernel.py     program + data -> FPGA over UART

    make mlc MODEL=mnist_cnn IMAGE=3           # compile
    make sim-mlp2                              # end-to-end sim vs the reference
    make run-mlp2 MODEL=mnist_mlp IMAGE=0..9   # on the board
    make fuzz FUZZ_N=200                       # differential fuzz (see Verification)

Ops lowered today: `Linear`, `Relu`, `Argmax`, `Conv2d(1->C, KxK, stride 1)+Relu`,
`MaxPool2d(kxk, stride k)`, `Flatten`. `Linear->Relu` and `Linear->Argmax` fuse
into one FMAC loop + FOUT. Legalize rejects the rest *by name* rather than
miscompiling: `cin>1`, stride/padding, conv without Relu, Linear without
Flatten, out-of-memory.

Trained models, chip-exact int8 accuracy measured before anything is flashed:

| model      | float  | chip-exact int8 | kernel     | data        |
|------------|--------|-----------------|------------|-------------|
| mnist_mlp  | 93.41% | 93.43%          |            |             |
| mnist_cnn  | 95.15% | 94.91%          | 179/256 w  | 5882/8192 B |

Both are bit-exact on the board against the reference, on both cores.

Two FCU ops carry this, both reusing existing encoding slots via an
`instruction[3]` modifier (no opcode spent):

    FACC Rd,#n   byte n of the raw signed 32-bit accumulator
    FOUT Rd,#t   clamp(acc >>> (8+t), 0, 255), then clear acc
                 -- requantize + saturate + ReLU in one instruction

Nothing about a model is in the bitstream: `main_memory.sv` bakes no weights,
and every weight arrives over UART as data.

## Verification

`make fuzz` generates random graphs and checks three implementations agree
bit-for-bit: the Python graph reference, `graph_compiler`'s Rust reference, and
the RTL (`test/tb_mlc.sv`, the board's 1-warp/9-lane config). It is
mutation-tested — planted FOUT-shift, reference-shift, conv-step and pool-step
bugs are all caught. Run it after touching codegen, lowering, or fc_mac.

## Needs the board attached

`make run-*`, `build-oss*`, `flash*`. The 1-warp bitstream is
`oss_build/tiny_gpu_ml.fs`:

    OSS_CAD_SUITE=~/oss-cad-suite FREQ=54 bash oss_build/build_cfg.sh 1 9 9 tiny_gpu_ml

1 warp is mandatory for anything touching fc_mac — the accumulator is thread-0
driven, so 2 warps double-drive every FMAC. Everything else (compiler, sims,
fuzzer) runs anywhere with iverilog + cargo; torch is only needed to re-run
`export_torch.py`, and `models/` is committed so you don't have to.

## Next, in the order I'd do them

1. **Per-lane accumulators in fc_mac.** The big one. All 9 lanes currently
   recompute the SAME neuron and every LDR becomes 9 serialized arbiter reads —
   roughly 9x slower than necessary. Per-lane accumulators let lanes compute
   DIFFERENT neurons. The per-lane write path already works (`make sim-mlp`).

2. **Command stream / layer overlays.** Done for the code (Dec 2026): a model
   whose kernel does not fit the 256-word instruction memory is split at layer
   boundaries into segments (`NAME.hex`, then `NAME.seg1.hex`, ...) that the
   host runs one after another (`send_kernel.py --seg`, `make run-mlp2`). Each
   segment but the last ends by emitting its number from every block; the next
   goes out as a run frame with no payload, so the data memories keep the
   activations. `make fuzz-deep` checks 4-8 layer models, and
   `graph_compiler --rom-words N` forces splits for testing. Each boundary costs
   ~360 GPU cycles plus the UART time of the next segment. Still open: only the
   code is swapped, so FMAC / `--tc` weights must all fit the 8 KB data memory
   at once; loading each segment's weights before it runs, or letting the
   on-chip RISC-V host step through the segments from global memory, would lift
   that. A single layer (or the per-user conv loop) must still fit 256 words.

3. **`cin>1` convolution.** Legalize rejects it today, which caps CNNs at one
   input channel — the reason `mnist_cnn` is conv(1->2) and not something real.

4. **Biases.** Still bias-free (`y = W2*relu(W1x)`); `export_torch.py` rejects
   models with bias. fc_mac's `bias.hex` ROM is the last model-shaped thing left
   in hardware. Wants a bias tensor in memory + an op to add it before FOUT.

5. **Streaming MAC.** One tap costs ~8 instructions. An instruction that walks
   the operand stream in hardware for n taps would get to ~2 cycles/tap — the
   single largest perf lever in the design, but it needs 1 and 2 first to be
   worth it. Done for Linear layers, without 1 and 2: `--stream` (Dec 2026).
   Conv still costs ~8 instructions a tap.

## Gotchas that cost time

- `expect` is a reserved SystemVerilog keyword; don't name a testbench reg that.
- Host runs need `--pad 1`: the DMA silently drops the final payload byte.
- `MOV` immediates are 6-bit (0..63); larger constants need `LDI` (3 words).
- `SHR`/`SHL` take the shift amount in a REGISTER, not an immediate.
- Stores commit late; don't re-read an address you wrote a few cycles ago.
- Address 63 is the memory-mapped UART. `plan()` steps GPU-written buffers over
  it — a fuzzer finding, not a theoretical one.

# Blackwell features (Nov 2026)

Everything in docs/blackwell.md is simulated and self-checking (`make regress`,
25 targets), and none of it has been on the board. In the order I'd do next:

Done since (each its own commit): the design reads straight into yosys;
feature switches + `oss_build/build_board.sh` with a board subset that places
and routes; optional SDRAM/link ports (`src/gpu_link.cst`); the host CPU on
block RAM; `graph_compiler --tc`; pipelined issue (RUN); weight streaming
(`SMV`, `graph_compiler --stream`), all 8 MB of global memory, 1 to 4 users
per run, and a second board subset around them (Dec 2026); kernels split
into segments when they outgrow the instruction memory, users spread over both
cores (Dec 2026, see docs/blackwell.md "Both cores"), and a language model on
the simulated chip (`make sim-llm`). Next:

1. **Flash the board subset and run it.** `PACK=1 bash oss_build/build_board.sh`
   (see docs/blackwell.md "Board fit" for its numbers and timing), then
   `make run-mlp2`-style runs with `MLC_FLAGS=--tc`. Nothing new has touched
   hardware yet. The streaming board is the other candidate, and the only one
   that tests the SDRAM: `PACK=1 bash oss_build/build_board.sh stream`, then
   `make run-users`.
2. **Timing.** Inside the chip both boards are at the edge of 54 MHz once every
   path is counted (`oss_build/sta.py`; nextpnr's own Fmax leaves most out):
   about 2% short at the slow corner, 4-5% over at the typical one. The
   streaming board's slowest path is the cores' fetch loop. And nobody checks
   the SDRAM's pins: reads have only half a cycle
   for the clock's way out (`~sys_clk`, through the fabric), the SDRAM's access
   time and the data's way back. If the board reads wrong words where the
   simulation is right, start here: drive `O_sdram_clk` from the system PLL's
   unused `CLKOUTP`, whose phase can be set (`PSDA_SEL`).
3. **The decode engine on a board.** `src/llm/llm_engine.sv` runs stories15M
   for 8 users with no host, bit for bit against `software/llm_int.py`
   (`make sim-llm-engine`), and `PACK=1 bash oss_build/build_llm.sh` makes its
   bitstream, at 108 MHz, where the SDRAM is the only limit (517 tokens/s).
   Every path closes at 112.4 MHz at the slow corner (121.5 and 112.2 with
   nextpnr seeds 5 and 13), and no path goes through a multiply
   (docs/blackwell.md "A decode engine with no host"). Not done: a host script
   for `llm_top`'s UART protocol (load the image with 'W', start with 'S',
   print the 'T' words; `software/llm_engine.py` already builds the image,
   which takes about 7 minutes at 115200 baud), and a run. The SDRAM's pins
   (item 2) matter more at 108 MHz than at 54: the read word is sampled a cycle
   later than an ideal bus would allow (`llm_sdram`'s CAP 1), which in
   simulation reads right for a round trip through the pins of 2.0 to 8.0 ns
   with a typical SDRAM's 5.4 ns access and 2.7 ns hold. If the board reads
   wrong words where the simulation is right, the PLL phase of item 2 is next.
   Every build changes the placement: time each one with `oss_build/sta.py`.
4. **Bigger tensor-core kernels.** --tc code is larger than FMAC code, which
   put deep models past the 256-word ROM (fuzz rejected ~1 in 4); since Dec 2026
   they run as segments (above). Folding the peeled first MMA into the loop
   would still save words and segment launches. `--stream` code stays small:
   all its Linear layers together are 5 words.
5. **FP8/FP4 through the compiler.** The quantizer could emit e4m3/e2m1 codes
   for --tc; the hardware and reference model already support them.
6. **Warp interleaving in RUN.** Issue from another ready warp instead of
   bubbling on a dependency or a taken branch, with a scoreboard.
7. **One user over both cores.** The cores now split the users, which does
   nothing for a single one. Splitting each layer's outputs instead needs the
   halves exchanged before the next layer: a cluster launch, each core storing
   its half into the peer's shared memory (DSMEM) and a CBAR, then copying it
   into its data memory. Worth it for big layers; the exchange costs a few
   hundred cycles per layer.
8. **ASIC numbers.** `asic/sky130/` places and routes one module on
   SkyWater 130 with open tools (`make sky130`). One core: 1.44 x 1.44 mm,
   ~69 MHz, 136 mW at 100 MHz, 0 route violations, but its memories are
   flip-flops. Next there: SRAM macros for the shared memory, pins placed after
   the cells, more timing repair (see that README).

Gotchas from this round:

- `make sim` (test/tb.sv) was already failing before any of this: it never
  loads a program into the instruction RAM. It is not in `make regress`.
- iverilog 12 can't take unpacked-array ports with a [0:0] dimension
  (1-warp configs) or `break`; both are fixed, don't reintroduce them.
- A block's `done` now waits for its L1 write buffer, copy engine and tensor
  core to go idle (`make sim-drain` shows stores lost without it).
- Kernels launched by the host CPU should keep data in global memory: the DMA
  owns the data-memory write port while it waits for a UART frame.
- `x % N` with N not a power of two can become real dividers. In the split flow
  (`Y71=`) the five in `mem_arb` (N = 5) took more LUTs than the chip has; the
  one-pass flow happened to optimize them away. Compare and subtract instead.
- yosys 0.72 dies in `fsm_extract` on this design (an internal assertion).
  0.71 is fine.
- An `if (reset) ... else` around a block puts !reset in the enable of every
  register the `else` loads: on the decode engine one inverter fed 1,157
  enables. Run the logic first and put the reset last, naming only what must
  be reset.
- yosys makes a case statement on a register into a ROM and moves the register
  to the ROM's output, so whatever fed the register now feeds the table. Put a
  plain register (a copy) in front of the table.
- yosys keeps a big FSM binary when it guesses one-hot would not help; a
  `(* fsm_encoding = "one-hot" *)` on the state register overrides it.
  `(* keep *)` on a reg does not stop two identical flops being merged.
- A `$error` prints and the simulation goes on: a testbench passes unless it
  counts them (`llm_sdram` counts its own checks; its testbenches fail on any).
- nextpnr's Fmax leaves out paths through 1-3 input LUTs, block RAM outputs
  and multipliers: on the decode engine it said 121.8 MHz where every path
  closed at 70.9. Time with `oss_build/sta.py`.
- Placement is a cliff, not a slope. The engine at 13,878 LUT4 / 8,804 DFF
  placed with all three seeds tried; at 14,091 / 9,296 none did (a DFFE it
  could not legalize). Moving 1,400 flops into the multipliers' own registers
  (MULT9X9 AREG, BREG, OUT_REG; yosys, nextpnr and gowin_pack all take them)
  brought it back.
- yosys keeps a big FSM binary unless the register says
  `(* fsm_encoding = "one-hot" *)`, and a state register loaded from another
  register is no FSM at all: its decodes are LUTs again (the engine's stream
  mode, now kept one-hot by hand).
- `(* no_rw_check *)` on a block RAM that never reads a word in the cycle it
  writes it, or yosys adds bypass logic: 2,650 flops in the engine.
- nextpnr counts a MULT18X18 as two MULT9X9 sites and a MULT36X36 as eight;
  placements stall well before all 96 are used.
- The engine's SDRAM controller dropped a request that came in the cycle a
  refresh started. `make sim-llm-sdram` now aims 16 at that cycle.
