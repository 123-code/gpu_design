# Gowin techmap files from yosys 0.71

`brams_nodp.txt` is yosys 0.71's `share/gowin/brams.txt` with two changes,
both for nextpnr-himbaechel. `oss_build/build_board.sh` maps memories with it.

- The true-dual-port `$__GOWIN_DP_` block is removed: nextpnr cannot place DP,
  and every memory here has one write and one read port, which SDP covers.
- Single-port blocks go up to 18 bits, not 36. A 36-bit SP uses the block's
  second port as well, and nextpnr 0.11 reports hold violations on that port
  that the first one, with the same delays, does not have. One such RAM with
  a few flip-flops around it is enough to see it. SDP takes 36-bit memories in
  as many blocks.

`cells_map.v` is 0.71's `share/gowin/cells_map.v`, unchanged. It is only used
by build_board.sh's split flow (`Y71=...`), where an older system yosys runs
ABC on a netlist yosys 0.71 produced and must finish it with the same cell
mapping (older versions emit cell names nextpnr rejects).

yosys is ISC-licensed, Copyright (C) Claire Xenia Wolf and contributors.
