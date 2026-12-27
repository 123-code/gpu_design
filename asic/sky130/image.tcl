# Render a checkpoint to PNG, cropped to the die. Needs the GUI build, run
# headless: QT_QPA_PLATFORM=offscreen openroad -gui -no_init image.tcl
# env: PDK ODB PNG [WIDTH, pixels, default 1600]
set sc $::env(PDK)/libs.ref/sky130_fd_sc_hd
read_lef $sc/techlef/sky130_fd_sc_hd__nom.tlef
read_lef $sc/lef/sky130_fd_sc_hd.lef
read_lef $sc/lef/sky130_ef_sc_hd.lef
read_db $::env(ODB)
set block [ord::get_db_block]
set die [$block getDieArea]
set dbu [$block getDbUnitsPerMicron]
set x1 [expr {[$die xMax] / double($dbu)}]
set y1 [expr {[$die yMax] / double($dbu)}]
puts "die: $x1 x $y1 um"
set width [expr {[info exists ::env(WIDTH)] ? $::env(WIDTH) : 1600}]
save_image -area [list 0 0 $x1 $y1] -width $width $::env(PNG)
exit
