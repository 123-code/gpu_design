# Timing of the synthesized netlist before placement: gate delays only, and
# nets driving thousands of loads before any buffering, so far worse than
# after place and route. Good for spotting such nets. env: PDK NETLIST DESIGN SDC
set sc $::env(PDK)/libs.ref/sky130_fd_sc_hd
read_lef $sc/techlef/sky130_fd_sc_hd__nom.tlef
read_lef $sc/lef/sky130_fd_sc_hd.lef
read_lef $sc/lef/sky130_ef_sc_hd.lef
read_liberty $sc/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
read_verilog $::env(NETLIST)
link_design $::env(DESIGN)
read_sdc $::env(SDC)
puts "after synthesis (no wires, no buffering yet):"
report_worst_slack -max
report_tns
exit
