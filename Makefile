# tiny-gpu on the Tang Nano 20K
# Common tasks. The FPGA build/flash steps shell out to the helper scripts,
# which set up the macOS library paths the Gowin CLI tools need.

IVERILOG  ?= iverilog
VVP       ?= vvp
VERILATOR ?= verilator

.PHONY: regress regress-full sim-llm-engine sim-llm-sdram sim-llm-top fuzz-tc fuzz-stream sim-mlc sim-users sim-subset sim-grid sim-smem sim-mma sim-mma-all sim-tma sim-sdram sim-global sim-cluster sim-cpi sim-drain sim-host sim-link sim-stream sim-l1 sim-wide sim-llm mlc sim-mlp2 run-mlp2 run-users drill drill-peek sim sim-vl sim-loadrun sim-divergence sim-divmerge sim-warps sim-mac32 sim-mlp build build-oss build-oss-max flash flash-oss flash-oss-max flash-persist bench asm demo record clean run-jpp sim-nn sim-mnist-jpp sim-jpp-features sim-mnist-jpp-full run-mnist-jpp sim-raycast run-raycast sim-hdmi build-oss-hdmi flash-oss-hdmi

# Regression: every self-checking testbench that runs in a few seconds.
# regress-full adds the minute-scale end-to-end sims and a short fuzz.
REGRESS = sim-loadrun sim-divergence sim-divmerge sim-warps sim-mac32 sim-mlp \
          sim-nn sim-mnist-jpp sim-jpp-features sim-grid sim-smem sim-mma-all sim-tma sim-sdram sim-global sim-cluster sim-cpi sim-drain sim-host sim-link \
          sim-stream sim-l1 sim-wide sim-users sim-subset sim-llm-sdram sim-llm-top
REGRESS_FULL = $(REGRESS) sim-mlp2 sim-mnist-jpp-full sim-raycast sim-hdmi
regress:        ## Run the fast self-checking testbenches; stops at the first FAIL
	@python3 test/regress.py $(REGRESS)

regress-full:   ## regress + the slow end-to-end sims + a 50-model fuzz
	@python3 test/regress.py $(REGRESS_FULL)
	cd software && python3 fuzz_mlc.py --n 20 --seed 1
	cd software && python3 fuzz_mlc.py --n 10 --seed 1 --tc
	cd software && python3 fuzz_mlc.py --n 10 --seed 1 --stream
	cd software && python3 fuzz_mlc.py --n 10 --seed 1 --tc --deep

# ---- ASIC: one module through the open-source SkyWater 130 flow (asic/sky130/README.md) ----
SKY_TOP ?= core
SKY_PERIOD ?= 10
SKY_UTIL ?= 45
SKY_ARGS ?= $(if $(filter core,$(SKY_TOP)),-set BLOCK_DIM 8)
sky130-setup:   ## Install yosys, OpenROAD and the sky130 PDK into asic/sky130/tools (Linux, about 2 GB)
	bash asic/sky130/setup.sh
sky130:         ## Synthesize, place and route one module on sky130. Usage: make sky130 SKY_TOP=core SKY_PERIOD=10 SKY_UTIL=45
	bash asic/sky130/run.sh $(SKY_TOP) $(SKY_PERIOD) $(SKY_UTIL) $(SKY_ARGS)

# Run any testbench under Verilator (the tool the job posting names) instead of
# iverilog. Verilator is a stricter linter and much faster; --timing lets it
# handle the #-delay testbenches. Usage: make sim-vl TB=test/tb_mac32.sv
TB ?= test/tb_mac32.sv
VL_WARN = -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE -Wno-BLKANDNBLK -Wno-PINMISSING
sim-vl:         ## Run a testbench under Verilator. Usage: make sim-vl TB=test/tb_mac32.sv
	$(VERILATOR) --binary --timing $(VL_WARN) -j 0 --top-module tb --Mdir obj_vl $(TB) src/*.sv -o sim_vl
	./obj_vl/sim_vl

# Verilog interview drills: type the module in drills/NN_name.sv, the
# testbench grades you. See drills/README.md.
D ?= 01_counter
drill:          ## Run a drill against its checker. Usage: make drill D=01_counter
	$(IVERILOG) -g2012 -s tb -o drills/sim_$(D) drills/$(D).sv drills/tb/tb_$(D).sv
	$(VVP) drills/sim_$(D)

drill-peek:     ## Run the reference solution for a drill (verify the checker, or peek)
	$(IVERILOG) -g2012 -s tb -o drills/sim_$(D) drills/solutions/$(D).sv drills/tb/tb_$(D).sv
	$(VVP) drills/sim_$(D)

# J++: compile a .jpp source -> asm -> hex, then stream it to the FPGA and read
# the reply. Usage: make run-jpp JPP=software/program.jpp READ=8
JPP  ?= software/program.jpp
READ ?= 8
run-jpp:        ## Compile + run a J++ program on the FPGA. Usage: make run-jpp JPP=software/foo.jpp
	cd software && cargo run --quiet --bin jpp -- $(notdir $(JPP)) program.asm
	cd software && cargo run --quiet -- program.asm program.hex
	cd software && python3 send_kernel.py program.hex --read $(READ)

sim:            ## Build + run the simulation (self-checks that 5*3 = 15)
	$(IVERILOG) -g2012 -s tb -o gpu_sim test/tb.sv src/*.sv
	$(VVP) gpu_sim

sim-loadrun:    ## General load->run->readback: stream a kernel+data over UART, run, check reply
	cd software && cargo run --quiet -- sum_kernel.asm sum_kernel.hex
	$(IVERILOG) -g2012 -s tb -o sim_loadrun test/tb_loadrun.sv src/*.sv
	$(VVP) sim_loadrun

sim-divergence: ## Validate per-lane SIMT branch divergence (lanes take different paths)
	cd software && cargo run --quiet -- divergence_kernel.asm divergence_kernel.hex
	$(IVERILOG) -g2012 -s tb -o sim_divergence test/tb_divergence.sv src/*.sv
	$(VVP) sim_divergence

sim-divmerge:   ## Validate divergence + reconvergence (common code runs on all lanes after merge)
	cd software && cargo run --quiet -- divmerge_kernel.asm divmerge_kernel.hex
	$(IVERILOG) -g2012 -s tb -o sim_divmerge test/tb_divmerge.sv src/*.sv
	$(VVP) sim_divmerge

sim-mnist-jpp-full: ## The whole MNIST CNN in J++ (mnist.jpp), board config 1 warp x 9 threads: maps + prediction vs reference
	cd software && cargo run --quiet --bin jpp -- mnist.jpp mnist_jpp.asm
	cd software && cargo run --quiet -- mnist_jpp.asm mnist_jpp.hex
	mkdir -p software/build
	cd software && python3 run_mnist_jpp.py --sim 0
	$(IVERILOG) -g2012 -s tb -o sim_mnist_jpp_full test/tb_mnist_jpp_full.sv src/*.sv
	$(VVP) sim_mnist_jpp_full

run-mnist-jpp:  ## Classify 50 test images on the FPGA with the J++ MNIST model (needs oss_build/tiny_gpu_ml.fs loaded)
	cd software && cargo run --quiet --bin jpp -- mnist.jpp mnist_jpp.asm
	cd software && cargo run --quiet -- mnist_jpp.asm mnist_jpp.hex
	cd software && python3 run_mnist_jpp.py 50

sim-raycast:    ## Raycaster in J++ (raycast.jpp), board config 1 warp x 9 threads: two frames, every column vs reference
	cd software && cargo run --quiet --bin jpp -- raycast.jpp raycast.asm
	cd software && cargo run --quiet -- raycast.asm raycast.hex
	cd software && python3 raycast.py --sim
	$(IVERILOG) -g2012 -s tb -o sim_raycast test/tb_raycast.sv src/*.sv
	$(VVP) sim_raycast

sim-hdmi:       ## HDMI out (src/hdmi.sv): TMDS round trip, capture, scanout colours, 640x480 timing
	$(IVERILOG) -g2012 -s tb -o sim_hdmi test/tb_hdmi.sv src/hdmi.sv
	$(VVP) sim_hdmi

build-oss-hdmi: ## Raycaster bitstream with HDMI: 2 cores x 1 warp x 9 lanes + 640x480 DVI out. Set OSS_CAD_SUITE first
	FREQ=54 bash oss_build/build_cfg.sh 1 9 9 tiny_gpu_hdmi

flash-oss-hdmi: ## Flash the HDMI raycaster bitstream into SRAM
	openFPGALoader -b tangnano20k oss_build/tiny_gpu_hdmi.fs

run-raycast:    ## Play the raycaster on the FPGA: w/s move, a/d turn, q quits (needs oss_build/tiny_gpu_hdmi.fs loaded)
	cd software && cargo run --quiet --bin jpp -- raycast.jpp raycast.asm
	cd software && cargo run --quiet -- raycast.asm raycast.hex
	cd software && python3 raycast.py

sim-jpp-features: ## J++ if / max / big constants on hardware, with threads taking different branches
	cd software && cargo test --quiet --test jpp_features
	cd software && cargo run --quiet --bin jpp -- jpp_features.jpp jpp_features.asm
	cd software && cargo run --quiet -- jpp_features.asm jpp_features.hex
	$(IVERILOG) -g2012 -s tb -o sim_jpp_features test/tb_jpp_features.sv src/*.sv
	$(VVP) sim_jpp_features

sim-warps:      ## Prove 2 warps run distinct global thread IDs (BLOCK_DIM=8 -> 8 lanes 0..7)
	cd software && cargo run --quiet -- tid_demo.asm tid_demo.hex
	$(IVERILOG) -g2012 -s tb -o sim_warps test/tb_warps.sv src/*.sv
	$(VVP) sim_warps

sim-mac32:      ## Prove the full 32-bit MAC result reads back via MAC Rd,#n (4 bytes -> 4800)
	cd software && cargo run --quiet -- mac_read32.asm mac_read32.hex
	$(IVERILOG) -g2012 -s tb -o sim_mac32 test/tb_mac32.sv src/*.sv
	$(VVP) sim_mac32

sim-mlp:        ## Parallel FC layer: 9 lanes each compute+write their own neuron (per-lane write path)
	cd software && cargo run --quiet -- mlp_parallel.asm mlp_parallel.hex
	$(IVERILOG) -g2012 -s tb -o sim_mlp test/tb_mlp.sv src/*.sv
	$(VVP) sim_mlp

sim-mnist-jpp:  ## AI demo: the MNIST classifier written in J++ (mnist_fc.jpp) predicts digit 7
	cd software && cargo run --quiet --bin jpp -- mnist_fc.jpp mnist_fc_jpp.asm
	cd software && cargo run --quiet -- mnist_fc_jpp.asm mnist_fc_jpp.hex
	$(IVERILOG) -g2012 -s tb -o sim_mnist_jpp test/tb_mnist_jpp.sv src/*.sv
	$(VVP) sim_mnist_jpp

# ---- ML compiler: model JSON -> data image + kernel, nothing baked in the bitstream ----
MODEL ?= mlp_169_32_10
MLC_FLAGS ?=      # --tc: Linear layers on the tensor core; --stream: their weights streamed from global memory
IMAGE ?= 0
TORCH_PY ?= $(HOME)/cnn_chip/venv/bin/python
# per-model frontend; default is the torch-free random-weight exporter
EXPORT_mnist_mlp = $(TORCH_PY) export_torch.py --image $(IMAGE)
EXPORT_mnist_cnn = $(EXPORT_mnist_mlp)
mlc:            ## Compile a model: export -> graph_compiler -> asm -> hex. Usage: make mlc MODEL=mnist_mlp IMAGE=3
	cd software && $(or $(EXPORT_$(MODEL)),python3 export_model.py) models/$(MODEL).json
	cd software && cargo run --quiet --bin graph_compiler -- models/$(MODEL).json $(MLC_FLAGS)
	cd software && cargo run --quiet -- build/$(MODEL).asm build/$(MODEL).hex
	cd software && for f in build/$(MODEL).seg*.asm; do [ ! -e "$$f" ] || cargo run --quiet -- $$f $${f%.asm}.hex; done

sim-mlp2:       ## AI demo: 2-layer int8 MLP, compiled end to end, checked byte-for-byte vs the reference
	$(MAKE) mlc
	$(IVERILOG) -g2012 -s tb -o sim_mlp2 test/tb_mlp2.sv src/*.sv
	$(VVP) sim_mlp2

FUZZ_N ?= 200
fuzz:           ## Differential fuzz: FUZZ_N random models, graph reference == compiler reference == RTL (seed with FUZZ_SEED)
	cd software && python3 fuzz_mlc.py --n $(FUZZ_N) --seed $(or $(FUZZ_SEED),1)

sim-mlc:        ## Any compiled model on the generic harness (1 warp x 9 lanes). Usage: make sim-mlc MODEL=mlp_169_32_10 MLC_FLAGS=--tc (or --stream)
	$(MAKE) mlc
	$(IVERILOG) -g2012 -s tb -o sim_mlc test/tb_mlc.sv test/sdram_model.sv src/*.sv
	b=software/build/$(MODEL); lines() { echo $$(($$(wc -l < $$1))); }; w=; \
	  if [ -s $$b.weights.hex ]; then w="+PRELOAD +WEIGHTS=$$b.weights.hex +WEIGHT_BYTES=$$(lines $$b.weights.hex)"; fi; \
	  s=1; segs=; while [ -e $$b.seg$$s.hex ]; do segs="$$segs +PROG$$s=$$b.seg$$s.hex +PROG$${s}_WORDS=$$(lines $$b.seg$$s.hex)"; s=$$((s+1)); done; \
	  $(VVP) -n sim_mlc +PROG=$$b.hex +DATA=$$b.data.hex +EXPECT=$$b.expect.hex $$w +SEGS=$$s $$segs \
	  +PROG_WORDS=$$(lines $$b.hex) +DATA_BYTES=$$(lines $$b.data.hex) +N_REPLY=$$(lines $$b.expect.hex) | grep RESULT

DIGITS ?= 0 1 2 3
sim-users:      ## Four digits at once through the trained MLP: on the tensor core, weights streamed from SDRAM, and that on the streaming board's configuration
	cd software && python3 with_digits.py models/mnist_mlp.json build/digits.json $(DIGITS)
	cd software && python3 fuzz_mlc.py --model build/digits.json --tc
	cd software && python3 fuzz_mlc.py --model build/digits.json --stream
	cd software && python3 fuzz_mlc.py --model build/digits.json --stream --board

fuzz-tc:        ## The same fuzz, compiled with --tc (every Linear on the tensor core), 1 to 4 users
	cd software && python3 fuzz_mlc.py --n $(FUZZ_N) --seed $(or $(FUZZ_SEED),1) --tc

fuzz-deep:      ## The same fuzz with 4 to 8 layers: kernels too big for the instruction memory, split into segments that run in turn
	cd software && python3 fuzz_mlc.py --n $(FUZZ_N) --seed $(or $(FUZZ_SEED),1) --deep $(FUZZ_FLAGS)

fuzz-stream:    ## The same fuzz, compiled with --stream (Linear weights streamed from global memory), 1 to 4 users
	cd software && python3 fuzz_mlc.py --n $(FUZZ_N) --seed $(or $(FUZZ_SEED),1) --stream

run-mlp2:       ## Run the compiled 2-layer MLP on the FPGA and read back scores + prediction
	$(MAKE) mlc
	cd software && b=build/$(MODEL); w=; if [ -s $$b.weights.hex ]; then w="--load 0x10000 $$b.weights.hex"; fi; \
	  s=1; while [ -e $$b.seg$$s.hex ]; do w="$$w --seg $$b.seg$$s.hex"; s=$$((s+1)); done; \
	  python3 send_kernel.py $$b.hex $$w --data-hex $$b.data.hex --pad 1 --read $$(wc -l < $$b.expect.hex)

run-users:      ## Four digits at once on the FPGA, streaming board (oss_build/build_board.sh stream): 4 x [len][scores][digit] (core 1 stays idle: the cores share one engine)
	cd software && python3 with_digits.py models/mnist_mlp.json build/digits.json $(DIGITS)
	cd software && cargo run --quiet --bin graph_compiler -- build/digits.json --stream
	cd software && cargo run --quiet -- build/digits.asm build/digits.hex
	cd software && python3 send_kernel.py build/digits.hex --load 0x10000 build/digits.weights.hex \
	    --data-hex build/digits.data.hex --pad 1 --read $$(wc -l < build/digits.expect.hex)

sim-nn:         ## AI demo: a neuron written in J++ (nn.jpp) runs on the MAC, computes 64
	cd software && cargo run --quiet --bin jpp -- nn.jpp nn.asm
	cd software && cargo run --quiet -- nn.asm nn.hex
	$(IVERILOG) -g2012 -s tb -o sim_nn test/tb_nn.sv src/*.sv
	$(VVP) sim_nn

bench:          ## Measure real ALU ops/s on the board (needs the max18 bitstream flashed)
	cd software && cargo run --quiet -- bench_ops.asm bench_ops.hex
	python3 software/bench_host.py

demo:           ## Serve the draw-a-digit web demo at http://localhost:8000
	python3 demo/server.py

record:         ## Capture FPGA runs into demo/recordings/ for the Gallery (use --offline for no board)
	python3 demo/record.py

asm:            ## Re-assemble software/test_kernel.asm -> software/kernel.hex
	cd software && cargo run --quiet

build:          ## Synthesize + place & route -> impl/pnr/tiny_gpu.fs
	./build_fpga.sh

build-oss:      ## Open-source bitstream (yosys+nextpnr+apicula). GowinSynthesis crashes on this design; set OSS_CAD_SUITE first
	bash oss_build/run_oss.sh

flash-oss:      ## Flash the open-source-built bitstream into SRAM
	openFPGALoader -b tangnano20k oss_build/tiny_gpu_oss.fs

build-oss-max:  ## MAX AI-capable bitstream: 2 cores x 1 warp x 9 lanes = 18 ALU lanes, per-lane writes (78% LUT, 140 MHz). Set OSS_CAD_SUITE first
	bash oss_build/build_cfg.sh 1 9 9 tiny_gpu_max18

flash-oss-max:  ## Flash the 18-lane MAX bitstream into SRAM
	openFPGALoader -b tangnano20k oss_build/tiny_gpu_max18.fs

flash:          ## Load the bitstream into SRAM (volatile, gone on power cycle)
	./flash.sh

flash-persist:  ## Write the bitstream to external SPI flash (survives reboot)
	./flash.sh flash

clean:
	rm -f gpu_sim *.vcd
	rm -rf impl

# ---- Blackwell-style features (see docs/blackwell.md) ----
# Each target assembles its kernel, then runs a self-checking testbench.
sim-grid:       ## Grid scheduling: 9 blocks over 2 cores, reply in blockIdx order, nothing runs between launches
	cd software && cargo run --quiet -- grid_kernel.asm grid_kernel.hex > /dev/null
	$(IVERILOG) -g2012 -s tb -o sim_grid test/tb_grid.sv src/*.sv
	$(VVP) sim_grid

sim-smem:       ## Shared memory (LDS/STS) + BAR: lanes read neighbours across warps; no-BAR control must fail
	cd software && cargo run --quiet -- smem_kernel.asm smem_kernel.hex > /dev/null
	cd software && cargo run --quiet -- smem_nobar_kernel.asm smem_nobar_kernel.hex > /dev/null
	$(IVERILOG) -g2012 -s tb -o sim_smem test/tb_smem.sv src/*.sv
	$(VVP) sim_smem

MMA_KIND ?= s8
sim-mma:        ## Tensor core: 3 MMAs into TMEM + TLD/TLDQ readback vs the bit-exact model. MMA_KIND=s8
	mkdir -p software/build
	cd software && python3 gen_mma_test.py $(MMA_KIND) --out build/mma_$(MMA_KIND) > /dev/null
	cd software && cargo run --quiet -- build/mma_$(MMA_KIND).asm build/mma_$(MMA_KIND).hex > /dev/null
	$(IVERILOG) -g2012 -s tb -o sim_mma test/tb_mma.sv src/*.sv
	$(VVP) sim_mma +prefix=software/build/mma_$(MMA_KIND)

sim-mma-all:    ## Tensor core, every kind: s8, e4m3 (FP8), e2m1 (FP4), mxf4 (FP4 + E8M0 block scales), u8
	@for k in s8 e4m3 e2m1 mxf4 u8; do $(MAKE) -s sim-mma MMA_KIND=$$k | grep -E 'RESULT|byte'; done

sim-tma:        ## TMA: the copy engine stages tensor-core operands while the previous MMA runs (all kinds)
	@mkdir -p software/build
	@for k in s8 e4m3 e2m1 mxf4; do \
	  (cd software && python3 gen_mma_test.py $$k --tma --out build/tma_$$k > /dev/null && \
	   cargo run --quiet -- build/tma_$$k.asm build/tma_$$k.hex > /dev/null) && \
	  $(IVERILOG) -g2012 -s tb -o sim_mma test/tb_mma.sv src/*.sv && \
	  $(VVP) sim_mma +prefix=software/build/tma_$$k +need_overlap | grep -E 'RESULT|overlap|byte'; \
	done

sim-sdram:      ## SDRAM controller vs the protocol-checking SDRAM model (masked writes, line reads, refresh)
	$(IVERILOG) -g2012 -s tb -o sim_sdram test/tb_sdram.sv test/sdram_model.sv src/sdram_ctrl.sv
	$(VVP) sim_sdram

sim-global:     ## Global memory: SDRAM + L1 + LDG/STG + TMAG->MMA, 4 blocks sharing one SDRAM
	@mkdir -p software/build
	cd software && python3 gen_global_test.py --out build/global > /dev/null
	cd software && cargo run --quiet -- build/global.asm build/global.hex > /dev/null
	$(IVERILOG) -g2012 -s tb -o sim_global test/tb_global.sv test/sdram_model.sv src/*.sv
	$(VVP) sim_global

sim-stream:     ## Weight-streaming engine + SDRAM controller: random commands, 5 competing clients, bandwidth floor
	$(IVERILOG) -g2012 -s tb -o sim_stream test/tb_stream.sv test/sdram_model.sv src/sdram_ctrl.sv \
	  src/mem_arb.sv src/stream_engine.sv src/main_memory.sv
	$(VVP) sim_stream +N=24

sim-llm-engine: ## The decode engine alone: stories15M for 8 users, every word and checkpoint bit for bit (Verilator, numpy, the 56 MB download). Usage: make sim-llm-engine ENGINE="--steps 40"
	cd software && python3 llm_engine.py $(ENGINE)

sim-llm-sdram:  ## The decode engine's SDRAM controller: random runs against a copy, 108 MHz timing, refresh between runs, requests raced with a refresh; an ideal bus, then the board's (CAP 1, the read word late on the pins)
	$(IVERILOG) -g2012 -s tb -o sim_llm_sdram test/tb_llm_sdram.sv test/sdram_model.sv src/llm/llm_sdram.sv
	$(VVP) sim_llm_sdram
	$(IVERILOG) -g2012 -s tb -Ptb.CAP=1 -Ptb.HALF=4.63 -Ptb.D_AC=9.4 -Ptb.D_OH=6.7 -o sim_llm_sdram test/tb_llm_sdram.sv test/sdram_model.sv src/llm/llm_sdram.sv
	$(VVP) sim_llm_sdram

sim-llm-top:    ## The decode engine's board top without its PLL: the PC's W commands over the UART, each answered K, every word in the SDRAM
	$(IVERILOG) -g2012 -s tb -I src/llm -o sim_llm_top test/tb_llm_top.sv test/sdram_model.sv src/llm/llm_top.sv src/llm/llm_engine.sv src/llm/llm_sdram.sv src/uart_rx.sv src/uart_tx.sv
	$(VVP) sim_llm_top

sim-llm:        ## A real language model writes stories on the simulated chip (needs Verilator, numpy and, once, a 56 MB download). Usage: make sim-llm LLM="--users 1 --tokens 60"
	cd software && python3 llm.py $(LLM)

sim-l1:         ## The L1 cache alone: random loads and stores over pages that collide in every set
	$(IVERILOG) -g2012 -s tb -o sim_l1 test/tb_l1.sv src/l1_cache.sv
	$(VVP) sim_l1

sim-wide:       ## 8 MB of global memory (GPAGE, load frames, TMAG over 64 KB) and SMV / SWAIT under load, whole chip
	@mkdir -p software/build
	@for k in wide smv; do \
	  (cd software && python3 gen_stream_test.py $$k --out build/$$k && \
	   cargo run --quiet -- build/$$k.asm build/$$k.hex > /dev/null && \
	   python3 gen_stream_test.py link --out build/$$k) || exit 1; \
	done
	$(IVERILOG) -g2012 -s tb -o sim_wide test/tb_wide.sv test/sdram_model.sv src/*.sv
	$(VVP) sim_wide +prefix=software/build/wide
	$(VVP) sim_wide +prefix=software/build/smv +busy

sim-cluster:    ## Clusters: DSMEM stores/loads across the core pair, CBAR, MMA2 (B split over both cores), s8 + mxf4
	@mkdir -p software/build
	@for k in s8 mxf4; do \
	  (cd software && python3 gen_cluster_test.py $$k --out build/cluster_$$k > /dev/null && \
	   cargo run --quiet -- build/cluster_$$k.asm build/cluster_$$k.hex > /dev/null) && \
	  $(IVERILOG) -g2012 -s tb -o sim_cluster test/tb_cluster.sv src/*.sv && \
	  $(VVP) sim_cluster +prefix=software/build/cluster_$$k | grep -E 'RESULT|core'; \
	done

sim-cpi:        ## Issue rate: cycles per compute instruction, 1 and 2 warps (fails above 3.2)
	cd software && cargo run --quiet -- cpi_kernel.asm cpi_kernel.hex > /dev/null
	$(IVERILOG) -g2012 -s tb -o sim_cpi test/tb_cpi.sv src/*.sv
	$(VVP) sim_cpi | grep -E 'RESULT|cycles/'
	$(IVERILOG) -g2012 -s tb -Ptb.BD=8 -o sim_cpi test/tb_cpi.sv src/*.sv
	$(VVP) sim_cpi | grep -E 'RESULT|cycles/'

sim-drain:      ## A block is not done until its posted global stores drain (8 blocks ending on STG)
	cd software && cargo run --quiet -- drain_kernel.asm drain_kernel.hex > /dev/null
	$(IVERILOG) -g2012 -s tb -o sim_drain test/tb_drain.sv test/sdram_model.sv src/*.sv
	$(VVP) sim_drain

sim-host:       ## On-chip RV32I host CPU (C firmware) loads, launches and checks a GPU kernel over shared SDRAM
	@mkdir -p software/build
	cd software && cargo run --quiet -- host_kernel.asm host_kernel.hex > /dev/null
	cd software && python3 fw/build.py host_kernel.hex build/fw.hex
	$(IVERILOG) -g2012 -s tb -o sim_host test/tb_host.sv test/sdram_model.sv src/*.sv
	$(VVP) sim_host

sim-link:       ## Two boards joined by the board link: an all-reduce of two vectors via remote global stores
	cd software && cargo run --quiet -- link_phase1.asm link_phase1.hex > /dev/null
	cd software && cargo run --quiet -- link_phase2.asm link_phase2.hex > /dev/null
	$(IVERILOG) -g2012 -s tb -o sim_link test/tb_link.sv test/sdram_model.sv src/*.sv
	$(VVP) sim_link

sim-subset:     ## Feature switches off (no tensor core, TMA, global memory, link): the core kernels still run
	@for t in loadrun grid smem cpi; do \
	  case $$t in cpi) (cd software && cargo run --quiet -- cpi_kernel.asm cpi_kernel.hex > /dev/null);; \
	              grid) (cd software && cargo run --quiet -- grid_kernel.asm grid_kernel.hex > /dev/null);; \
	              smem) (cd software && cargo run --quiet -- smem_kernel.asm smem_kernel.hex > /dev/null && \
	                     cargo run --quiet -- smem_nobar_kernel.asm smem_nobar_kernel.hex > /dev/null);; \
	              loadrun) (cd software && cargo run --quiet -- sum_kernel.asm sum_kernel.hex > /dev/null);; esac; \
	  $(IVERILOG) -g2012 -s tb -s cfg -o sim_subset test/tb_$$t.sv test/cfg_subset.v src/*.sv && \
	  $(VVP) sim_subset | grep RESULT; \
	done
