`default_nettype none
`timescale 1ns/1ns

// ============================================================================
// Generic harness for ANY graph_compiler output: compile once, run per model.
//
//   vvp sim_mlc +PROG=k.hex +DATA=d.hex +EXPECT=e.hex
//               +PROG_WORDS=N +DATA_BYTES=N +N_REPLY=N [+MAX_CYCLES=N]
//               [+WEIGHTS=w.hex +WEIGHT_BYTES=N [+PRELOAD]]
//               [+SEGS=N +PROG1=k.seg1.hex +PROG1_WORDS=N ...] [+GRID=N]
//
// Streams kernel + data image over UART exactly like send_kernel.py, then
// checks every reply byte against the compiler's bit-exact reference. Used by
// software/fuzz_mlc.py (differential fuzzing: random model -> compiler -> RTL).
//
// A kernel the compiler split into segments (+SEGS > 1) runs the way the host
// runs it: segment 0 with the data image, then, each time every block of the
// launch has emitted the marker byte that ends a segment (its number), the
// next segment in a run frame with no payload, so the data memories keep
// their activations.
//
// The weights of a --stream build go to global address 0x10000 first, in
// load-only frames. +PRELOAD puts them and the data image into the memories
// directly: the same bytes, without simulating minutes of UART.
// Default config matches the board bitstream (oss_build tiny_gpu_ml.fs).
// ============================================================================
module tb;
    parameter WARPS     = 1;
    parameter TPB       = 9;
    parameter BLOCK_DIM = 9;
    localparam BIT_CYCLES = 16;

    reg  clk = 0;
    reg  uart_line = 1'b1;
    wire uart_tx;
    wire [5:0] led;
    wire sd_clk, sd_cke, sd_cs_n, sd_cas_n, sd_ras_n, sd_we_n;
    wire [3:0] sd_dqm; wire [10:0] sd_addr; wire [1:0] sd_ba; wire [31:0] sd_dq;

    top #(
        .PAYLOAD_BYTES(1),
        .CLK_FREQ(BIT_CYCLES),
        .BAUD_RATE(1),
        .WARPS_PER_CORE(WARPS),
        .THREADS_PER_BLOCK(TPB),
        .BLOCK_DIM(BLOCK_DIM),
        .SDRAM_INIT_CYCLES(200)
    ) dut (
        .clk(clk),
        .uart_rx_in(uart_line),
        .uart_tx_out(uart_tx),
        .led(led),
        .O_sdram_clk(sd_clk), .O_sdram_cke(sd_cke), .O_sdram_cs_n(sd_cs_n),
        .O_sdram_cas_n(sd_cas_n), .O_sdram_ras_n(sd_ras_n), .O_sdram_wen_n(sd_we_n),
        .O_sdram_dqm(sd_dqm), .O_sdram_addr(sd_addr), .O_sdram_ba(sd_ba), .IO_sdram_dq(sd_dq)
    );
    // the timing of a real part at 54 MHz, checked
    sdram_model #(.ADDR_BITS(19), .T_RCD(2), .T_RP(2), .T_RC(4), .T_RAS(3), .T_RRD(1), .T_REFI_MAX(842)) chip (
        .clk(sd_clk), .cke(sd_cke), .cs_n(sd_cs_n), .ras_n(sd_ras_n), .cas_n(sd_cas_n),
        .we_n(sd_we_n), .ba(sd_ba), .addr(sd_addr), .dqm(sd_dqm), .dq(sd_dq)
    );

    always #5 clk = ~clk;

    reg [15:0] prog [0:255];
    reg [7:0]  data [0:8191];
    reg [7:0]  want [0:1023];  // 'expect' is a reserved SVA keyword
    reg [7:0]  got  [0:1023];
    localparam WEIGHTS_AT = 32'h10000, WEIGHTS_MAX = 2097152 - WEIGHTS_AT;   // 2 MB of SDRAM
    reg [7:0]  weights [0:WEIGHTS_MAX-1];
    reg [8*512-1:0] prog_file, data_file, expect_file, weights_file;
    integer prog_words, data_bytes, n_reply, max_cycles, weight_bytes;
    // segments 1.. of a split kernel, 256 words apart
    reg [15:0] segw [0:64*256-1];
    reg [15:0] seg_tmp [0:255];
    integer seg_words [0:63];
    integer segs, grid, blocks, k, j;
    reg [8*512-1:0] seg_file;
    reg [8*64-1:0] fmt;
    reg [7:0] marker;
    reg last_seg = 1'b0;     // the segment that sends the reply is running
    // kernel run time: from launch (GPU enabled) to done, UART transfer excluded
    // (with segments: their sum)
    integer kcycles = 0;
    always @(posedge clk) if (dut.gpu_enable && !dut.done) kcycles = kcycles + 1;
    // ... and up to the first reply byte: the inference, without waiting for the UART
    integer infer = 0;
    always @(negedge uart_tx) if (infer == 0 && last_seg) infer = kcycles;

    task uart_send(input [7:0] b);
        integer k;
        begin
            uart_line = 1'b0;
            repeat (BIT_CYCLES) @(posedge clk);
            for (k = 0; k < 8; k = k + 1) begin
                uart_line = b[k];
                repeat (BIT_CYCLES) @(posedge clk);
            end
            uart_line = 1'b1;
            repeat (BIT_CYCLES) @(posedge clk);
        end
    endtask

    task uart_recv(output [7:0] b);
        integer k;
        begin
            @(negedge uart_tx);
            repeat (BIT_CYCLES + BIT_CYCLES/2) @(posedge clk);
            for (k = 0; k < 8; k = k + 1) begin
                b[k] = uart_tx;
                repeat (BIT_CYCLES) @(posedge clk);
            end
        end
    endtask

    // one load-only frame: 511, size with bit 15 = global memory, address, bytes
    task send_load(input integer from, input integer n);
        integer j, a;
        begin
            a = WEIGHTS_AT + from;
            uart_send(8'hff); uart_send(8'h01);
            uart_send(n % 256); uart_send(128 + n / 256);
            uart_send(a % 256); uart_send((a >> 8) % 256); uart_send(a >> 16);
            for (j = 0; j < n; j = j + 1) uart_send(weights[from + j]);
        end
    endtask

    integer i, fails, sent;
    initial begin
        if (!$value$plusargs("PROG=%s", prog_file) || !$value$plusargs("DATA=%s", data_file) ||
            !$value$plusargs("EXPECT=%s", expect_file) || !$value$plusargs("PROG_WORDS=%d", prog_words) ||
            !$value$plusargs("DATA_BYTES=%d", data_bytes) || !$value$plusargs("N_REPLY=%d", n_reply)) begin
            $display("RESULT: ERROR - missing plusargs");
            $finish;
        end
        // a harness that compares zero bytes would "pass" anything
        if (prog_words < 1 || prog_words > 256 || data_bytes < 1 || data_bytes > 8191 || n_reply < 2 || n_reply > 1024) begin
            $display("RESULT: ERROR - bad sizes prog=%0d data=%0d reply=%0d", prog_words, data_bytes, n_reply);
            $finish;
        end
        $readmemh(prog_file, prog, 0, prog_words - 1);
        $readmemh(data_file, data, 0, data_bytes - 1);
        $readmemh(expect_file, want, 0, n_reply - 1);
        data[data_bytes] = 8'd0;   // pad absorbs the DMA's dropped final byte
        sent = data_bytes + 1;
        weight_bytes = 0;
        if ($value$plusargs("WEIGHTS=%s", weights_file)) begin
            if (!$value$plusargs("WEIGHT_BYTES=%d", weight_bytes) || weight_bytes < 1 || weight_bytes > WEIGHTS_MAX) begin
                $display("RESULT: ERROR - bad WEIGHT_BYTES %0d", weight_bytes);
                $finish;
            end
            $readmemh(weights_file, weights, 0, weight_bytes - 1);
        end
        if (!$value$plusargs("SEGS=%d", segs)) segs = 1;
        if (!$value$plusargs("GRID=%d", grid)) grid = 0;
        blocks = (grid == 0) ? 2 : grid;                // gridDim 0 = one block per core
        if (segs < 1 || segs > 64) begin
            $display("RESULT: ERROR - bad SEGS %0d", segs);
            $finish;
        end
        for (k = 1; k < segs; k = k + 1) begin
            $sformat(fmt, "PROG%0d=%%s", k);
            if (!$value$plusargs(fmt, seg_file)) begin
                $display("RESULT: ERROR - missing +PROG%0d", k);
                $finish;
            end
            $sformat(fmt, "PROG%0d_WORDS=%%d", k);
            if (!$value$plusargs(fmt, j)) j = 0;        // (into a plain variable: Icarus)
            seg_words[k] = j;
            if (seg_words[k] < 1 || seg_words[k] > 256) begin
                $display("RESULT: ERROR - missing or bad +PROG%0d_WORDS", k);
                $finish;
            end
            $readmemh(seg_file, seg_tmp, 0, seg_words[k] - 1);
            for (j = 0; j < seg_words[k]; j = j + 1) segw[k*256 + j] = seg_tmp[j];
        end
        last_seg = (segs == 1);

        repeat (64) @(posedge clk);
        if ($test$plusargs("PRELOAD")) begin
            for (i = 0; i < weight_bytes; i = i + 1) chip.mem[(WEIGHTS_AT + i) >> 2][8*(i % 4) +: 8] = weights[i];
            for (i = 0; i < data_bytes; i = i + 1) begin
                dut.pipe.u_mem.mem[i]   = data[i];
                dut.pipe.u_mem_1.mem[i] = data[i];
            end
            sent = 2;       // the run frame has to carry something: the first bytes again
        end else
            for (i = 0; i < weight_bytes; i = i + 8192)
                send_load(i, weight_bytes - i > 8192 ? 8192 : weight_bytes - i);
        uart_send(prog_words % 256); uart_send((prog_words / 256) | (grid << 1));
        uart_send(sent % 256);       uart_send(sent / 256);
        for (i = 0; i < prog_words; i = i + 1) begin
            uart_send(prog[i][7:0]); uart_send(prog[i][15:8]);
        end
        for (i = 0; i < sent; i = i + 1) uart_send(data[i]);

        for (k = 1; k < segs; k = k + 1) begin
            for (j = 0; j < blocks; j = j + 1) begin    // one marker per block
                uart_recv(marker);
                if (marker !== k - 1) begin
                    $display("RESULT: FAIL segment %0d ended with %02x, expected marker %02x", k - 1, marker, k - 1);
                    $finish;
                end
            end
            if (k == segs - 1) last_seg = 1'b1;
            uart_send(seg_words[k] % 256); uart_send((seg_words[k] / 256) | (grid << 1));
            uart_send(8'd0); uart_send(8'd0);          // no payload: memory keeps the activations
            for (j = 0; j < seg_words[k]; j = j + 1) begin
                uart_send(segw[k*256 + j][7:0]); uart_send(segw[k*256 + j][15:8]);
            end
        end

        for (i = 0; i < n_reply; i = i + 1) uart_recv(got[i]);

        fails = 0;
        for (i = 0; i < n_reply; i = i + 1)
            if (got[i] !== want[i]) begin
                fails = fails + 1;
                $display("  byte %0d: got %02x expect %02x", i, got[i], want[i]);
            end
        if (chip.violations != 0) $display("RESULT: FAIL %0d SDRAM protocol violations", chip.violations);
        else if (fails == 0) $display("RESULT: PASS cycles=%0d infer=%0d kernel=%0d", $time / 10, infer, kcycles);
        else            $display("RESULT: FAIL %0d of %0d bytes wrong", fails, n_reply);
        $finish;
    end

    initial begin
        if (!$value$plusargs("MAX_CYCLES=%d", max_cycles)) max_cycles = 20000000;
        repeat (max_cycles) @(posedge clk);
        $display("RESULT: TIMEOUT after %0d cycles", max_cycles);
        $display("  core0 state=%0d pc=%0d warp_status=%0d tc_busy=%0b tma_busy=%0b sm_busy=%0b",
                 dut.uut.compute_core_0.core_state, dut.uut.compute_core_0.fetch_addr,
                 dut.uut.compute_core_0.core_scheduler.warp_status[0],
                 dut.uut.compute_core_0.tc_busy, dut.uut.compute_core_0.tma_busy,
                 dut.uut.compute_core_0.sm_busy);
        $finish;
    end
endmodule
