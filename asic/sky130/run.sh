#!/usr/bin/env bash
# One tiny-gpu module through the whole sky130 flow: synthesis, place and
# route, a picture of the layout.
#
#   bash asic/sky130/run.sh <top> [period_ns, default 10] [utilization %, default 45] [chparam settings...]
#   bash asic/sky130/run.sh core 10 45 -set BLOCK_DIM 8     # one compute core, as gpu.sv makes it
#   FROM_CTS=1 bash asic/sky130/run.sh core 10 45           # re-route from the clock-tree checkpoint
#
# Results go to asic/sky130/runs/<top>/ (gitignored): the netlist, a
# checkpoint after each stage (2_floorplan .. 6_route.odb), final.def,
# timing / power / design-rule reports, <top>.png, and <top>.glb, a 3D model
# of the layout (def2glb.py). Run setup.sh first.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=${SKY130_TOOLS:-$here/tools}
TOP=${1:?usage: run.sh <top> [period_ns] [utilization] [chparam settings...]}
shift
PERIOD=${1:-10}; [ $# -gt 0 ] && shift
UTIL=${1:-45};   [ $# -gt 0 ] && shift
OUT=$here/runs/$TOP
mkdir -p "$OUT"
openroad() { LD_LIBRARY_PATH="$T/or/lib" QT_QPA_PLATFORM=offscreen "$T/or/bin/openroad" "$@"; }
export FLOW=$here PDK=$T/pdk/share/pdk/sky130A DESIGN=$TOP NETLIST=$OUT/$TOP.syn.v SDC=$OUT/$TOP.sdc OUT UTIL
export THREADS=${THREADS:-$(nproc)}

if [ -z "${FROM_CTS:-}" ]; then
    echo "=== synthesis: $TOP at $PERIOD ns $*"
    bash "$here/synth.sh" "$TOP" "$PERIOD" "$OUT" "$@"
    # constraints: inputs and outputs get 20% of the period each, OpenLane's
    # driving cell and output load
    cat > "$SDC" <<EOF
create_clock -name clk -period $PERIOD [get_ports clk]
set_clock_uncertainty 0.25 [get_clocks clk]
set_input_delay [expr $PERIOD * 0.2] -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay [expr $PERIOD * 0.2] -clock clk [all_outputs]
set_driving_cell -lib_cell sky130_fd_sc_hd__inv_2 -pin Y [delete_from_list [all_inputs] [get_ports clk]]
set_load 0.033442 [all_outputs]
set_max_transition 0.75 [current_design]
set_max_fanout 10 [current_design]
EOF
    openroad -no_init -exit "$here/sta.tcl" 2>&1 | grep -E "after synthesis|worst slack|^tns" || true
    echo "=== place and route ($THREADS threads), log: $OUT/pnr.log"
    openroad -no_init -exit "$here/pnr.tcl" > "$OUT/pnr.log" 2>&1
    LOG=$OUT/pnr.log
else
    echo "=== route from $OUT/4_cts.odb ($THREADS threads), log: $OUT/route.log"
    openroad -no_init -exit "$here/route.tcl" > "$OUT/route.log" 2>&1
    LOG=$OUT/route.log
fi
grep -E "^###|^after|worst slack|^tns|Number of violations" "$LOG" | tail -8

echo "=== layout image and 3D model"
ODB=$OUT/6_route.odb PNG=$OUT/$TOP.png openroad -gui -no_init "$here/image.tcl" > "$OUT/image.log" 2>&1
python3 "$here/def2glb.py" "$OUT/final.def" "$PDK" "$OUT/$TOP.glb" | head -1
echo "=== $TOP: $(grep -E '^Design area' "$LOG" | tail -1)"
sed -n '/^FINAL:/,$p' "$LOG" | grep -E "worst slack|^tns" | head -3
grep -E "^Total" "$OUT/power.rpt" | awk '{print "power (W, typical corner, default activity):", $5}'
echo "$OUT/$TOP.png"
