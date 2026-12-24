// The streaming board (`oss_build/build_board.sh stream`), for compiled models:
// built alongside test/tb_mlc.sv with `-s cfg`, so the configuration that fits
// the chip is one that has run them (software/fuzz_mlc.py --board).
module cfg;
    defparam tb.TPB             = 2;
    defparam tb.BLOCK_DIM       = 2;
    defparam tb.dut.TC_ENABLE   = 0;
    defparam tb.dut.TMA_ENABLE  = 0;
    defparam tb.dut.LINK_ENABLE = 0;
endmodule
