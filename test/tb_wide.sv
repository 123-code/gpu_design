`default_nettype none
`timescale 1ns/1ns

// Whole-chip tests of the path a model too big for the data memories takes:
// 8 MB of global memory (GPAGE, load-only frames) and the weight-streaming
// engine (SMV / SWAIT). software/gen_stream_test.py writes the kernels, every
// byte the host sends, and what the memories must hold at the end.
//
//   +prefix=software/build/wide    pages, wide LDG / STG / TMAG, load frames
//   +prefix=software/build/smv +busy
//        8 streaming commands from 4 warps on 2 cores, among other traffic
//
// The SDRAM model holds all 8 MB and checks the timing of a real part at
// 54 MHz. ALL of global memory and of both data memories is compared, the
// moment the launch reports done, so a stray, late or missing write fails.
// With +busy, the run must also have made the engine share each of the ports
// it borrows, or it would not have tested much.
module tb;
    localparam BIT_CYCLES = 8;
    reg  clk = 0;
    reg  uart_line = 1'b1;
    wire uart_tx;
    wire [5:0] led;
    wire sd_clk, sd_cke, sd_cs_n, sd_cas_n, sd_ras_n, sd_we_n;
    wire [3:0] sd_dqm; wire [10:0] sd_addr; wire [1:0] sd_ba; wire [31:0] sd_dq;

    top #(.CLK_FREQ(BIT_CYCLES), .BAUD_RATE(1), .BLOCK_DIM(8), .SDRAM_INIT_CYCLES(200)) dut (
        .clk(clk), .uart_rx_in(uart_line), .uart_tx_out(uart_tx), .led(led),
        .O_sdram_clk(sd_clk), .O_sdram_cke(sd_cke), .O_sdram_cs_n(sd_cs_n),
        .O_sdram_cas_n(sd_cas_n), .O_sdram_ras_n(sd_ras_n), .O_sdram_wen_n(sd_we_n),
        .O_sdram_dqm(sd_dqm), .O_sdram_addr(sd_addr), .O_sdram_ba(sd_ba), .IO_sdram_dq(sd_dq)
    );
    sdram_model #(.ADDR_BITS(21), .T_RCD(2), .T_RP(2), .T_RC(4), .T_RAS(3), .T_RRD(1),
                  .T_REFI_MAX(842)) chip (
        .clk(sd_clk), .cke(sd_cke), .cs_n(sd_cs_n), .ras_n(sd_ras_n), .cas_n(sd_cas_n),
        .we_n(sd_we_n), .ba(sd_ba), .addr(sd_addr), .dqm(sd_dqm), .dq(sd_dq)
    );
    always #5 clk = ~clk;

    `include "test/host_uart.svh"

    // ---- how much the engine had to share (cycles, both cores) ----
    integer n_run = 0, n_ld = 0, n_tma = 0, n_st = 0, n_g = 0, n_park = 0;
    wire running = (dut.uut.smg.u_stream.state != 0);
    `define CORE(k) dut.uut.compute_core_``k
    `define WATCH(k) \
        if (dut.uut.sm_rd_req[k] && `CORE(k).arb_mem_busy) n_ld = n_ld + 1; \
        if (dut.uut.sm_rd_req[k] && `CORE(k).eng_rd_req)   n_tma = n_tma + 1; \
        if (dut.uut.sm_wr_hold[k] && |(`CORE(k).we_req_flat & main_st[k])) n_st = n_st + 1; \
        if (|`CORE(k).core_scheduler.sm_parked) n_park = n_park + 1;
    wire [7:0] main_st [0:1];
    genvar i;
    generate for (i = 0; i < 8; i = i + 1) begin : st
        assign main_st[0][i] = (`CORE(0).wspace_flat[i] == 2'd0);
        assign main_st[1][i] = (`CORE(1).wspace_flat[i] == 2'd0);
    end endgenerate
    always @(posedge dut.sys_clk) begin
        if (running) n_run = n_run + 1;
        if (running && dut.sd_ack) n_g = n_g + 1;
        `WATCH(0)
        `WATCH(1)
    end

    // ---- expected contents ----
    reg [31:0] gwant [0:(1<<21)-1];
    reg [7:0]  dwant0 [0:8191];
    reg [7:0]  dwant1 [0:8191];
    reg [7:0]  frame [0:16383];
    reg [8*128-1:0] prefix;
    integer k, n, fails;

    task cmp(input [8*8-1:0] what, input integer at, input [31:0] got, input [31:0] want);
        begin
            fails = fails + 1;
            if (fails < 12) $display("  %0s %h: got %h, want %h", what, at, got, want);
        end
    endtask

    initial begin
        if (!$value$plusargs("prefix=%s", prefix)) begin $display("RESULT: FAIL - no +prefix"); $finish; end
        for (k = 0; k < (1<<21); k = k + 1) gwant[k] = 32'd0;
        for (k = 0; k < 16384; k = k + 1) frame[k] = 8'hxx;
        #1;
        $readmemh({prefix, ".uart.hex"}, frame);
        $readmemh({prefix, ".sdram.hex"}, chip.mem);
        $readmemh({prefix, ".dinit.hex"}, dut.pipe.u_mem.mem);
        $readmemh({prefix, ".dinit.hex"}, dut.pipe.u_mem_1.mem);
        $readmemh({prefix, ".gwant.hex"}, gwant);
        $readmemh({prefix, ".d0.hex"}, dwant0);
        $readmemh({prefix, ".d1.hex"}, dwant1);
        repeat (300) @(posedge clk);
        n = 0;
        while (^frame[n] !== 1'bx) begin uart_send(frame[n]); n = n + 1; end
        if (!dut.done) @(posedge dut.done);

        fails = 0;
        for (k = 0; k < 8192; k = k + 1) begin
            if (dut.pipe.u_mem.mem[k] !== dwant0[k]) cmp("core 0", k, dut.pipe.u_mem.mem[k], dwant0[k]);
            if (dut.pipe.u_mem_1.mem[k] !== dwant1[k]) cmp("core 1", k, dut.pipe.u_mem_1.mem[k], dwant1[k]);
        end
        for (k = 0; k < (1<<21); k = k + 1)
            if (chip.mem[k] !== gwant[k]) cmp("global", 4*k, chip.mem[k], gwant[k]);
        $display("sent %0d bytes; SDRAM: %0d reads, %0d writes, %0d violations", n, chip.reads, chip.writes, chip.violations);
        if (chip.violations != 0) fails = fails + 1;
        if ($test$plusargs("busy")) begin
            $display("engine ran %0d cycles; in its way: %0d cycles of loads, %0d of copies; it held up stores for %0d, warps for %0d; %0d other SDRAM operations",
                     n_run, n_ld, n_tma, n_st, n_park, n_g);
            if (n_ld == 0 || n_tma == 0 || n_st == 0 || n_park == 0 || n_g == 0) begin
                fails = fails + 1; $display("  the engine never had to share one of them");
            end
        end
        if (fails == 0) $display("RESULT: PASS - %0s: 8 MB of global memory and both data memories exactly right", prefix);
        else            $display("RESULT: FAIL - %0d problem(s)", fails);
        $finish;
    end
    initial begin
        repeat (250000) @(posedge clk);
        $display("RESULT: FAIL - timeout");
        $finish;
    end
endmodule
