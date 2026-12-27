#!/usr/bin/env bash
# Synthesize, place and route the decode engine's board (src/llm/llm_top.sv)
# for the Tang Nano 20K and time every path with oss_build/sta.py.
#
#   bash oss_build/build_llm.sh              # FREQ=108 (MHz) by default: nextpnr's target,
#                                            # above the 81 MHz llm_top's PLL makes, so the
#                                            # placer works for the paths sta.py then times
#   PACK=1 bash oss_build/build_llm.sh       # also write oss_build/llm.fs
#
# Tools as for build_board.sh: YOSYS (0.71, not 0.72), NEXTPNR (nextpnr-himbaechel).
# NEXTPNR_OPTS: more nextpnr options, e.g. "--placer-heap-cell-placement-timeout 8000"
# to fail in minutes, not hours, when the placer cannot legalize.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "${OSS_CAD_SUITE:-}" ]; then source "$OSS_CAD_SUITE/environment"; fi
YOSYS="${YOSYS:-yosys}"
NEXTPNR="${NEXTPNR:-nextpnr-himbaechel}"
FREQ="${FREQ:-108}"
out="oss_build/board"
name="llm"
mkdir -p "$out"
srcs="src/llm/llm_top.sv src/llm/llm_engine.sv src/llm/llm_sdram.sv src/uart_rx.sv src/uart_tx.sv"
echo "=== synth: $name"
"$YOSYS" -q -l "$out/$name.synth.log" -p "
  read_verilog -defer -sv -DSYNTH -Isrc/llm $srcs
  hierarchy -top llm_top
  synth_gowin -top llm_top -run begin:map_ram
  memory_libmap -lib +/gowin/lutrams.txt -lib oss_build/gowin/brams_nodp.txt
  techmap -map +/gowin/lutrams_map.v -map +/gowin/brams_map.v
  synth_gowin -top llm_top -run map_ffram: -json $out/$name.json
  tee -q -o $out/$name.stat stat"
echo "=== nextpnr: $name at $FREQ MHz"
set +e
$NEXTPNR --json "$out/$name.json" --write "$out/${name}_pnr.json" \
    --device "GW2AR-LV18QN88C8/I7" --vopt family=GW2A-18C --vopt cst=src/llm/llm.cst \
    --freq "$FREQ" --sdf "$out/$name.sdf" --timing-allow-fail ${NEXTPNR_OPTS:-} > "$out/$name.pnr.log" 2>&1
rc=$?
set -e
grep -E "ERROR|LUT4:|DFF:|ALU:|BSRAM:|MULT18X18:|MULT9X9:|MULT36X36:|MULTALU|RAM16SDP4:" "$out/$name.pnr.log" | tail -12 || true
if [ $rc -ne 0 ]; then echo "nextpnr failed (rc=$rc), see $out/$name.pnr.log"; exit $rc; fi
for corner in slow typ; do
    python3 oss_build/sta.py --corner $corner "$out/${name}_pnr.json" "$out/$name.sdf" > "$out/$name.sta_$corner.txt" || true
    printf "every path, %s corner: " $corner; head -1 "$out/$name.sta_$corner.txt"
done
if [ -n "${PACK:-}" ]; then
    gowin_pack -d GW2A-18C -o "oss_build/$name.fs" "$out/${name}_pnr.json"
    echo "PACKED oss_build/$name.fs"
fi
