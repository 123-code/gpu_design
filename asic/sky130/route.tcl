# Global route, antenna repair, filler cells, detailed route and the final
# reports. pnr.tcl ends by sourcing this; with FROM_CTS set it runs on its own
# from the post-clock-tree checkpoint (4_cts.odb), e.g. after detailed routing
# was cut off: FROM_CTS=1 bash asic/sky130/run.sh <top> ...
# env: PDK OUT SDC THREADS (and FROM_CTS)
set out $::env(OUT)
if {[info commands stamp] eq ""} {
    proc stamp {msg} { puts "### [clock format [clock seconds] -format %T] $msg" }
}
if {[info exists ::env(FROM_CTS)]} {
    set sc $::env(PDK)/libs.ref/sky130_fd_sc_hd
    set_thread_count $::env(THREADS)
    read_lef $sc/techlef/sky130_fd_sc_hd__nom.tlef
    read_lef $sc/lef/sky130_fd_sc_hd.lef
    read_lef $sc/lef/sky130_ef_sc_hd.lef
    read_liberty $sc/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
    read_db $out/4_cts.odb
    read_sdc $::env(SDC)
    set_propagated_clock [all_clocks]
    set_wire_rc -signal -layer met2
    set_wire_rc -clock  -layer met5
}

# ---- global route, antennas, fillers
stamp "global route"
set_routing_layers -signal met1-met5 -clock met3-met5
set_global_routing_layer_adjustment met1-met5 0.3
global_route -guide_file $out/route.guide -congestion_iterations 100 -allow_congestion -verbose
estimate_parasitics -global_routing
if {[catch {repair_antennas -iterations 3} err]} { puts "repair_antennas: $err" }
filler_placement {sky130_ef_sc_hd__decap_12 sky130_fd_sc_hd__decap_8 sky130_fd_sc_hd__decap_6
                  sky130_fd_sc_hd__decap_4 sky130_fd_sc_hd__decap_3 sky130_fd_sc_hd__fill_2
                  sky130_fd_sc_hd__fill_1}
check_placement
write_db $out/5_grt.odb
puts "after global route:"; report_worst_slack -max; report_worst_slack -min; report_tns

# ---- detailed route (most of the run time: about an hour for one core)
stamp "detailed route"
detailed_route -output_drc $out/drc.rpt -bottom_routing_layer met1 -top_routing_layer met5 -verbose 1
write_db $out/6_route.odb

# ---- reports. Parasitics are global-route estimates: there is no RC
# extraction in this flow.
stamp "reports"
estimate_parasitics -global_routing
report_checks -path_delay max -format full_clock_expanded -fields {slew cap fanout} -digits 3 > $out/timing_max.rpt
report_checks -path_delay min -format full_clock_expanded -digits 3 > $out/timing_min.rpt
report_check_types -max_slew -max_capacitance -max_fanout -violators > $out/drv.rpt
report_power > $out/power.rpt
puts "FINAL:"
report_design_area
report_worst_slack -max
report_worst_slack -min
report_tns
write_def $out/final.def
write_verilog $out/final.v
stamp "done"
exit
