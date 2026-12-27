# Place and route one synthesized module on sky130_fd_sc_hd with OpenROAD:
# floorplan, tap cells, power grid, placement, clock tree, timing repair, then
# route.tcl (global and detailed routing, reports). Settings follow OpenLane's
# sky130_fd_sc_hd configuration and OpenROAD-flow-scripts' sky130hd platform.
# Run by run.sh. env: FLOW (this directory) PDK DESIGN NETLIST SDC OUT UTIL THREADS
set pdk    $::env(PDK)
set sc     $pdk/libs.ref/sky130_fd_sc_hd
set ol     $pdk/libs.tech/openlane/sky130_fd_sc_hd
set out    $::env(OUT)
set_thread_count $::env(THREADS)
proc stamp {msg} { puts "### [clock format [clock seconds] -format %T] $msg" }

read_lef $sc/techlef/sky130_fd_sc_hd__nom.tlef
read_lef $sc/lef/sky130_fd_sc_hd.lef
read_lef $sc/lef/sky130_ef_sc_hd.lef
read_liberty $sc/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
read_verilog $::env(NETLIST)
link_design $::env(DESIGN)
read_sdc $::env(SDC)
set_wire_rc -signal -layer met2
set_wire_rc -clock  -layer met5

# cells the resizer and the clock tree must not pick
set dont {}
set f [open $ol/drc_exclude.cells]
foreach l [split [read $f] "\n"] {
    set l [string trim $l]
    if {$l ne "" && [string index $l 0] ne "#"} { lappend dont $l }
}
close $f
foreach p {*lpflow* *probe* *dlygate* *dlymetal*} { lappend dont $p }
foreach c $dont {
    set cells [get_lib_cells -quiet */$c]
    if {[llength $cells]} { set_dont_use $cells }
}

# ---- floorplan: square core, tracks from the PDK, pins on the edges, tap cells
stamp "floorplan"
initialize_floorplan -utilization $::env(UTIL) -aspect_ratio 1.0 -core_space 10 -site unithd
set f [open $ol/tracks.info]
array set tr {}
foreach l [split [read $f] "\n"] {
    if {[llength $l] == 4} { lassign $l layer dir off pitch; set tr($layer,$dir) [list $off $pitch] }
}
close $f
foreach layer {li1 met1 met2 met3 met4 met5} {
    lassign $tr($layer,X) xo xp
    lassign $tr($layer,Y) yo yp
    make_tracks $layer -x_offset $xo -x_pitch $xp -y_offset $yo -y_pitch $yp
}
place_pins -hor_layers met3 -ver_layers met2
tapcell -distance 13 -tapcell_master sky130_fd_sc_hd__tapvpwrvgnd_1 -endcap_master sky130_fd_sc_hd__decap_3

# ---- power grid: met1 rails under the cells, met4 / met5 straps
add_global_connection -net VDD -pin_pattern {^VPWR$} -power
add_global_connection -net VDD -pin_pattern {^VPB$}
add_global_connection -net VSS -pin_pattern {^VGND$} -ground
add_global_connection -net VSS -pin_pattern {^VNB$}
global_connect
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name grid -voltage_domains CORE
add_pdn_stripe -grid grid -layer met1 -width 0.48 -followpins
add_pdn_stripe -grid grid -layer met4 -width 1.6 -pitch 27.14 -offset 13.57
add_pdn_stripe -grid grid -layer met5 -width 1.6 -pitch 27.2 -offset 13.6
add_pdn_connect -grid grid -layers {met1 met4}
add_pdn_connect -grid grid -layers {met4 met5}
pdngen
write_db $out/2_floorplan.odb
report_design_area

# ---- placement
stamp "global placement"
global_placement -density 0.6 -routability_driven -timing_driven
estimate_parasitics -placement
stamp "repair design"
repair_design
repair_tie_fanout -separation 5 sky130_fd_sc_hd__conb_1/HI
repair_tie_fanout -separation 5 sky130_fd_sc_hd__conb_1/LO
stamp "detailed placement"
detailed_placement
check_placement
write_db $out/3_place.odb
estimate_parasitics -placement
puts "after placement:"; report_worst_slack -max; report_tns

# ---- clock tree, then setup and hold repair
stamp "cts"
clock_tree_synthesis -root_buf sky130_fd_sc_hd__clkbuf_16 \
    -buf_list {sky130_fd_sc_hd__clkbuf_8 sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_2} \
    -sink_clustering_enable
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_clock_nets
detailed_placement
estimate_parasitics -placement
stamp "repair timing"
repair_timing -setup
repair_timing -hold -hold_margin 0.05
detailed_placement
check_placement
write_db $out/4_cts.odb
puts "after cts:"; report_worst_slack -max; report_worst_slack -min; report_tns

# (by path from FLOW: OpenROAD's [info script] gives a bare file name)
source $::env(FLOW)/route.tcl
