`default_nettype none
`timescale 1ns/10ps

// The decode engine (src/llm/llm_engine.sv) with its SDRAM controller and the
// SDRAM model at 108 MHz timing. The image comes from software/llm_engine.py
// (+image=FILE, one word per line in hex); the engine runs +steps=N positions
// for 8 users. Every word it chooses, and at every checkpoint the memory that
// the step model (software/llm_int.py, Engine) records there, go to
// +out=FILE, which llm_engine.py compares. Prints the cycles each position took.
module tb;
    reg clk = 0;
    // the board's case: 108 MHz, CAP 1, and a read word on the SDRAM's pins from 9.4 ns after the
    // edge that sends it to 6.7 ns after the next (assumed: access 5.4, hold 2.7, a 4 ns round trip)
    always #4.63 clk = ~clk;
    reg reset = 1;
    reg start = 0;
    reg [7:0] nsteps;

    wire sd_busy, sd_init, rd_go, rd_valid, wr_go, wr_next, running, tok_valid, ckpt;
    wire [20:0] rd_addr, wr_addr;
    wire [18:0] rd_len, wr_len;
    wire [31:0] rd_data, wr_data;
    wire [3:0] wr_be;
    wire [2:0] tok_user;
    wire [12:0] tok_row;
    wire [7:0] tok_pos, ckpt_id, ckpt_pos;
    wire cke, cs_n, ras_n, cas_n, we_n;
    wire [1:0] ba; wire [10:0] addr; wire [3:0] dqm; wire [31:0] dq;

    llm_engine dut (
        .clk(clk), .reset(reset), .start(start), .nsteps(nsteps), .running(running),
        .sd_busy(sd_busy), .rd_go(rd_go), .rd_addr(rd_addr), .rd_len(rd_len), .rd_valid(rd_valid), .rd_data(rd_data),
        .wr_go(wr_go), .wr_addr(wr_addr), .wr_len(wr_len), .wr_next(wr_next), .wr_data(wr_data), .wr_be(wr_be),
        .tok_valid(tok_valid), .tok_user(tok_user), .tok_row(tok_row), .tok_pos(tok_pos),
        .ckpt(ckpt), .ckpt_id(ckpt_id), .ckpt_pos(ckpt_pos));
    llm_sdram #(.CL(3), .CAP(1), .T_RCD(3), .T_RP(3), .T_WR(2), .T_RFC(8), .T_REFI(1500), .INIT_CYCLES(200)) ctrl (
        .clk(clk), .reset(reset), .init_done(sd_init), .busy(sd_busy),
        .rd_go(rd_go), .rd_addr(rd_addr), .rd_len(rd_len), .rd_valid(rd_valid), .rd_data(rd_data),
        .wr_go(wr_go), .wr_addr(wr_addr), .wr_len(wr_len), .wr_next(wr_next), .wr_data(wr_data), .wr_be(wr_be),
        .sdram_cke(cke), .sdram_cs_n(cs_n), .sdram_ras_n(ras_n), .sdram_cas_n(cas_n), .sdram_we_n(we_n),
        .sdram_ba(ba), .sdram_addr(addr), .sdram_dqm(dqm), .sdram_dq(dq));
    sdram_model #(.ADDR_BITS(21), .T_RCD(3), .T_RP(3), .T_RC(7), .T_RAS(5), .T_RRD(2), .T_REFI_MAX(9 * 1500 + 100),
                  .D_AC(9.4), .D_OH(6.7)) chip (
        .clk(~clk), .cke(cke), .cs_n(cs_n), .ras_n(ras_n), .cas_n(cas_n), .we_n(we_n),
        .ba(ba), .addr(addr), .dqm(dqm), .dq(dq));

    integer fo, k, u, n, cyc = 0, last = 0, last_event = 0, steps_arg;
    reg [1023:0] img, outf;
    always @(posedge clk) cyc <= cyc + 1;

    // the memories at a checkpoint, in the step model's order: user by user
    task dump_res;
        for (u = 0; u < 8; u = u + 1)
            for (k = 0; k < 288; k = k + 1) $fwrite(fo, " %0d", $signed(dut.res_mem[u * 36 + k / 8][18 * (k % 8) +: 18]));
    endtask
    task dump_xb(input integer base, input integer len);
        for (u = 0; u < 8; u = u + 1)
            for (k = 0; k < len; k = k + 1) begin
                case (u)
                    0: $fwrite(fo, " %0d", $signed(dut.xbm[0].mem[base + k / 8][8 * (k % 8) +: 8]));
                    1: $fwrite(fo, " %0d", $signed(dut.xbm[1].mem[base + k / 8][8 * (k % 8) +: 8]));
                    2: $fwrite(fo, " %0d", $signed(dut.xbm[2].mem[base + k / 8][8 * (k % 8) +: 8]));
                    3: $fwrite(fo, " %0d", $signed(dut.xbm[3].mem[base + k / 8][8 * (k % 8) +: 8]));
                    4: $fwrite(fo, " %0d", $signed(dut.xbm[4].mem[base + k / 8][8 * (k % 8) +: 8]));
                    5: $fwrite(fo, " %0d", $signed(dut.xbm[5].mem[base + k / 8][8 * (k % 8) +: 8]));
                    6: $fwrite(fo, " %0d", $signed(dut.xbm[6].mem[base + k / 8][8 * (k % 8) +: 8]));
                    default: $fwrite(fo, " %0d", $signed(dut.xbm[7].mem[base + k / 8][8 * (k % 8) +: 8]));
                endcase
            end
    endtask
    task dump_kv(input integer off);
        reg [3:0] nib;
        for (u = 0; u < 8; u = u + 1)
            for (k = 0; k < 288; k = k + 1) begin
                nib = dut.kvw_mem[u * 128 + off + k / 8][4 * (k % 8) +: 4];
                $fwrite(fo, " %0d", $signed(nib));
            end
    endtask

    // the words, as they come (apart from the checkpoints, which wait for writes to land)
    always @(posedge clk) if (tok_valid) begin
        $fwrite(fo, "T %0d %0d %0d\n", tok_pos, tok_user, tok_row);
        if (tok_user == 7) begin
            $display("position %0d: %0d cycles", tok_pos, cyc - last);
            $fwrite(fo, "Y %0d %0d\n", tok_pos, cyc - last);
            last = cyc;
        end
    end

    initial begin
        if (!$value$plusargs("image=%s", img)) img = "software/build/llm/engine.hex";
        if (!$value$plusargs("out=%s", outf)) outf = "software/build/llm/engine_out.txt";
        if (!$value$plusargs("steps=%d", steps_arg)) steps_arg = 2;
        nsteps = steps_arg;
        $readmemh(img, chip.mem);
        fo = $fopen(outf, "w");
        repeat (5) @(posedge clk);
        reset = 0;
        wait (sd_init);
        @(posedge clk); start = 1; @(posedge clk); start = 0;
        last = cyc;
        while (running || start) begin
            @(posedge clk);
            if (ckpt) begin
                // let the last writes land
                @(posedge clk); @(posedge clk);
                $fwrite(fo, "C %0d %0d", ckpt_pos, ckpt_id);
                if (ckpt_id == 1 || ckpt_id % 16 == 3 || ckpt_id % 16 == 6) dump_res;
                else if (ckpt_id == 112 || ckpt_id % 16 == 0 || ckpt_id % 16 == 2 || ckpt_id % 16 == 4) dump_xb(0, 288);
                else if (ckpt_id % 16 == 5) dump_xb(128, 768);
                else if (ckpt_id == 113)
                    for (u = 0; u < 8; u = u + 1) $fwrite(fo, " %0d %0d", dut.best[u], dut.arg[u]);
                else if (ckpt_id % 16 == 1) begin
                    // queries, then (as checkpoints +7, +8, +9) keys, values, scales
                    for (u = 0; u < 8; u = u + 1)
                        for (k = 0; k < 288; k = k + 1) $fwrite(fo, " %0d", $signed(dut.qb_mem[u * 36 + k / 8][8 * (k % 8) +: 8]));
                    $fwrite(fo, "\nC %0d %0d", ckpt_pos, ckpt_id + 6); dump_kv(0);
                    $fwrite(fo, "\nC %0d %0d", ckpt_pos, ckpt_id + 7); dump_kv(36);
                    $fwrite(fo, "\nC %0d %0d", ckpt_pos, ckpt_id + 8);
                    for (u = 0; u < 8; u = u + 1) for (k = 0; k < 12; k = k + 1)
                        $fwrite(fo, " %0d", dut.kvw_mem[u * 128 + 72 + k / 4][8 * (k % 4) +: 8]);
                end
                $fwrite(fo, "\n");
            end
            if (ckpt || tok_valid) last_event = cyc;
            if (cyc > 2000 * 1000 * 1000 || cyc - last_event > 20 * 1000 * 1000) begin
                $display("stuck at cycle %0d: q_state %0d issued %0d sr_mode %0d sr_n %0d sr_len %0d q_idle %0d pos %0d q_u %0d",
                         cyc, dut.q_state, dut.q_issued, dut.sr_mode, dut.sr_n, dut.sr_len, dut.q_idle, dut.pos, dut.q_u);
                $display("  busy: dp %0d pp %0d hj %0d (state %0d) nu %0d eu %0d sm %0d dv %0d ao %0d kw %0d sd_busy %0d flush %0d",
                         dut.dp_busy, dut.pp_busy, dut.hj_busy, dut.hj_state, dut.nu_busy, dut.eu_busy, dut.sm_busy,
                         dut.dv_busy, dut.ao_busy, dut.kw_busy, dut.sd_busy, dut.sr_flush);
                $display("stuck"); $finish;
            end
        end
        repeat (3) @(posedge clk);       // the last word comes with the end of running
        $fwrite(fo, "V %0d\n", chip.violations + ctrl.check_errors);     // (the controller's own checks count too)
        $fclose(fo);
        $display("done: %0d SDRAM protocol violations, %0d controller check errors", chip.violations, ctrl.check_errors);
        $finish;
    end
endmodule
