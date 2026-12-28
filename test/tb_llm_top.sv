`default_nettype none
`timescale 1ns/1ns

// The decode engine's board top (src/llm/llm_top.sv), without its PLL: the PC's 'W' commands over
// the UART, the 'K' each one is answered with, and the words it leaves in the SDRAM (a model,
// whose protocol checks run too). The UART runs at 16 clocks a bit to keep the run short.
module tb;
    reg clk = 0;
    always #5 clk = ~clk;
    localparam CLK_HZ = 1600000, BAUD = 100000, BIT = CLK_HZ / BAUD;
    localparam BLOCKS = 6;

    reg  rx = 1'b1;
    wire tx;
    wire [5:0] led;
    wire sclk, cke, cs_n, cas_n, ras_n, we_n;
    wire [3:0] dqm; wire [10:0] addr; wire [1:0] ba; wire [31:0] dq;
    llm_top #(.CLK_HZ(CLK_HZ), .BAUD(BAUD), .SDRAM_INIT(200), .T_REFI(1500)) dut (
        .clk(clk), .uart_rx_in(rx), .uart_tx_out(tx), .led(led),
        .O_sdram_clk(sclk), .O_sdram_cke(cke), .O_sdram_cs_n(cs_n), .O_sdram_cas_n(cas_n),
        .O_sdram_ras_n(ras_n), .O_sdram_wen_n(we_n), .O_sdram_dqm(dqm), .O_sdram_addr(addr),
        .O_sdram_ba(ba), .IO_sdram_dq(dq));
    sdram_model #(.ADDR_BITS(21), .T_RCD(3), .T_RP(3), .T_RC(7), .T_RAS(5), .T_RRD(2),
                  .T_REFI_MAX(9 * 1500 + 100), .D_AC(9.4), .D_OH(6.7)) chip (     // (the board's read timing, as llm_top's CAP 1 wants)
        .clk(sclk), .cke(cke), .cs_n(cs_n), .ras_n(ras_n), .cas_n(cas_n), .we_n(we_n),
        .ba(ba), .addr(addr), .dqm(dqm), .dq(dq));

    // ---- the PC's side of the UART (8N1, low bit first)
    task send(input [7:0] b);
        integer i;
        begin
            rx = 1'b0; repeat (BIT) @(posedge clk);
            for (i = 0; i < 8; i = i + 1) begin rx = b[i]; repeat (BIT) @(posedge clk); end
            rx = 1'b1; repeat (BIT) @(posedge clk);
        end
    endtask
    reg [7:0] got [0:255];
    integer ngot = 0, j;
    reg [7:0] rbyte;
    initial forever begin
        @(negedge tx);
        repeat (BIT / 2) @(posedge clk);
        if (tx == 1'b0) begin
            for (j = 0; j < 8; j = j + 1) begin repeat (BIT) @(posedge clk); rbyte[j] = tx; end
            repeat (BIT) @(posedge clk);
            got[ngot] = rbyte; ngot = ngot + 1;
        end
    end

    // ---- the blocks: aligned, across a row (and a bank), the memory's last 64 words, random
    reg [20:0] base [0:BLOCKS-1];
    reg [31:0] word [0:BLOCKS-1][0:63];
    integer b, k, errors = 0, seen, t;
    initial begin
        base[0] = 21'h000400; base[1] = 21'h0123c8; base[2] = 21'h1fffc0;
        for (b = 3; b < BLOCKS; b = b + 1) base[b] = $urandom % (2097152 - 64);
        for (b = 0; b < BLOCKS; b = b + 1)
            for (k = 0; k < 64; k = k + 1) word[b][k] = $urandom;
        // the SDRAM's 200 us (here 200 cycles) and its init: LED 0 low
        t = 0;
        while (led[0] !== 1'b0 && t < 20000) begin @(posedge clk); t = t + 1; end
        if (led[0] !== 1'b0) begin $display("FAIL: the SDRAM never came up"); $finish; end
        for (b = 0; b < BLOCKS; b = b + 1) begin
            seen = ngot;
            send("W"); send(base[b][7:0]); send(base[b][15:8]); send({3'd0, base[b][20:16]});
            for (k = 0; k < 64; k = k + 1) begin
                send(word[b][k][7:0]); send(word[b][k][15:8]); send(word[b][k][23:16]); send(word[b][k][31:24]);
            end
            t = 0;
            while (ngot == seen && t < 40 * BIT * 10) begin @(posedge clk); t = t + 1; end
            if (ngot != seen + 1 || got[seen] != "K") begin
                $display("FAIL: block %0d at %h: no 'K' (%0d bytes back)", b, base[b], ngot - seen);
                errors = errors + 1;
            end
            for (k = 0; k < 64; k = k + 1)
                if (chip.mem[base[b] + k] !== word[b][k]) begin
                    if (errors < 8) $display("block %0d word %0d at %h: %h, wrote %h", b, k, base[b] + k,
                                             chip.mem[base[b] + k], word[b][k]);
                    errors = errors + 1;
                end
        end
        repeat (2000) @(posedge clk);      // a refresh or two more, idle
        if (chip.violations != 0 || dut.u_sdram.check_errors != 0) errors = errors + 1;
        if (errors == 0)
            $display("RESULT: PASS - llm_top: %0d blocks of 64 words written over the UART, each answered 'K', every word in the SDRAM, protocol clean", BLOCKS);
        else
            $display("RESULT: FAIL - llm_top: %0d errors, %0d protocol violations, %0d controller check errors", errors, chip.violations, dut.u_sdram.check_errors);
        $finish;
    end
endmodule
