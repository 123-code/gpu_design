`default_nettype none
`timescale 1ns/1ns

// ============================================================================
// A chip that stays on. software/llm.py is its host: it writes commands to
// this simulation's standard input and reads the replies from its output.
//
// Commands are binary, numbers little-endian:
//   'G' addr(4) n(4) bytes      write global memory (the SDRAM)
//   'D' addr(2) n(2) bytes      write both cores' data memories
//   'L' blocks(1) n(2) words    launch a kernel through the UART, as
//                               send_kernel.py does, and wait until it is done.
//                               Replies "cycles violations strays": the
//                               SDRAM's protocol violations, and the blocks
//                               that ran without a launch, both since the start
//   'R' core(1) addr(2) n(2)    reply with n bytes of one data memory, in hex
//   'Q'                         stop
//
// G, D and R reach into the memories directly: they take no simulated time,
// and the cycles reported are those from launch to done. The kernel and the
// launch go in over the UART, so those are the board's own path.
// The chip is the streaming board's (test/cfg_stream.v), with all 8 MB.
// ============================================================================
module tb;
    parameter WARPS     = 1;
    parameter TPB       = 2;
    parameter BLOCK_DIM = 2;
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
        .SDRAM_INIT_CYCLES(200),
        .TC_ENABLE(0), .TMA_ENABLE(0), .LINK_ENABLE(0)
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
    sdram_model #(.ADDR_BITS(21), .T_RCD(2), .T_RP(2), .T_RC(4), .T_RAS(3), .T_RRD(1), .T_REFI_MAX(842)) chip (
        .clk(sd_clk), .cke(sd_cke), .cs_n(sd_cs_n), .ras_n(sd_ras_n), .cas_n(sd_cas_n),
        .we_n(sd_we_n), .ba(sd_ba), .addr(sd_addr), .dqm(sd_dqm), .dq(sd_dq)
    );

    always #5 clk = ~clk;

    // cycles from launch (GPU enabled) to done, and runs finished
    integer kcycles = 0, launched = 0, finished = 0, strays = 0;
    reg     idle = 1'b0;
    always @(posedge clk) begin
        idle <= dut.gpu_enable && dut.done;
        if (dut.gpu_enable && !dut.done)         kcycles  <= kcycles + 1;
        if (dut.gpu_enable &&  dut.done && !idle) finished <= finished + 1;
        if (!dut.gpu_reset && finished >= launched && (dut.uut.core_0_start || dut.uut.core_1_start)) strays <= strays + 1;
    end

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

    localparam CMD = 32'h8000_0000, REPLY = 32'h8000_0001;   // stdin, stdout

    // n bytes of the command stream, little-endian
    function automatic integer num(input integer n);
        integer k;
        begin
            num = 0;
            for (k = 0; k < n; k = k + 1) num = num | ($fgetc(CMD) & 255) << (8 * k);
        end
    endfunction

    integer op, a, n, i, core, blocks, start;
    reg [7:0] b;
    reg [7:0] words [0:511];
    initial begin
        repeat (400) @(posedge clk);     // power-on reset and the SDRAM's own start-up
        op = $fgetc(CMD);
        while (op != "Q" && op >= 0) begin
            case (op)
                "G": begin
                    a = num(4); n = num(4);
                    for (i = 0; i < n; i = i + 1) begin
                        b = $fgetc(CMD);
                        chip.mem[(a + i) >> 2][8*((a + i) % 4) +: 8] = b;
                    end
                end
                "D": begin
                    a = num(2); n = num(2);
                    for (i = 0; i < n; i = i + 1) begin
                        b = $fgetc(CMD);
                        dut.pipe.u_mem.mem[a + i]   = b;
                        dut.pipe.u_mem_1.mem[a + i] = b;
                    end
                end
                "L": begin
                    blocks = num(1); n = num(2);
                    for (i = 0; i < 2 * n; i = i + 1) words[i] = $fgetc(CMD);
                    // the frame has to carry data: two zeros, at address 0
                    uart_send(n % 256);  uart_send(n / 256 + 2 * blocks);
                    uart_send(8'd2);     uart_send(8'd0);
                    for (i = 0; i < 2 * n; i = i + 1) uart_send(words[i]);
                    start = kcycles;
                    launched = launched + 1;
                    uart_send(8'd0);     uart_send(8'd0);
                    wait (finished >= launched);
                    repeat (4) @(posedge clk);               // the DMA is listening again
                    $fwrite(REPLY, "%0d %0d %0d\n", kcycles - start, chip.violations, strays);
                    $fflush(REPLY);
                end
                "R": begin
                    core = num(1); a = num(2); n = num(2);
                    for (i = 0; i < n; i = i + 1)
                        $fwrite(REPLY, "%02x", core == 0 ? dut.pipe.u_mem.mem[a + i] : dut.pipe.u_mem_1.mem[a + i]);
                    $fwrite(REPLY, "\n");
                    $fflush(REPLY);
                end
                default: begin
                    $display("tb_llm: unknown command %0d", op);
                    $finish;
                end
            endcase
            op = $fgetc(CMD);
        end
        $finish;
    end
endmodule
