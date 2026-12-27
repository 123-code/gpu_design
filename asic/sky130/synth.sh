#!/usr/bin/env bash
# Synthesize one tiny-gpu module to sky130_fd_sc_hd standard cells with yosys.
#
#   bash asic/sky130/synth.sh <top> <period_ns> <outdir> [chparam settings...]
#   e.g. bash asic/sky130/synth.sh core 10 asic/sky130/runs/core -set BLOCK_DIM 8
#
# Writes <outdir>/<top>.syn.v and synth_stat.txt. Memories become flip-flops
# (there are no SRAM macros in this flow yet).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$here/../.." && pwd)
T=${SKY130_TOOLS:-$here/tools}
TOP=$1; PERIOD=$2
mkdir -p "$3"; OUT=$(cd "$3" && pwd)
shift 3
LIB=$T/hd_tt_synth.lib
[ -f "$LIB" ] || { echo "synth.sh: no $LIB, run asic/sky130/setup.sh first" >&2; exit 1; }
PS=$(python3 -c "print(int($PERIOD * 1000))")
CHPARAM=""
if [ $# -gt 0 ]; then CHPARAM="chparam $* $TOP"; fi

# read_liberty first: without the cells' port directions, yosys's check
# reports every flip-flop output as undriven. The design reads straight into
# yosys (fpu.sv is not part of it). Run from the repo root: fc_mac.sv loads its
# bias table by a relative path.
cat > "$OUT/synth.ys" <<EOF
read_liberty -lib -ignore_miss_dir -setattr blackbox $LIB
read_verilog -defer -sv -DSYNTH $(cd "$REPO" && ls src/*.sv | grep -v fpu.sv | tr '\n' ' ')
$CHPARAM
hierarchy -check -top $TOP
synth -top $TOP -flatten
opt -purge
dfflibmap -liberty $LIB
opt
abc -liberty $LIB -D $PS
opt_clean -purge
hilomap -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO
setundef -zero
insbuf -buf sky130_fd_sc_hd__buf_2 A X
opt_clean -purge
tee -o $OUT/synth_stat.txt stat -liberty $LIB
check
write_verilog -noattr -noexpr -nohex -nodec $OUT/$TOP.syn.v
EOF
(cd "$REPO" && "$T/ys/bin/yosys" -q -l "$OUT/synth.log" "$OUT/synth.ys")
# this OpenROAD's netlist reader does not take 'wire signed'; in a gate-level
# netlist it means nothing
sed -i -E 's/^(\s*)(wire|input|output|inout|reg) signed /\1\2 /' "$OUT/$TOP.syn.v"
grep -E "cells$|Chip area" "$OUT/synth_stat.txt" | tail -2
