`default_nettype none
`timescale 1ns/10ps

// Behavioural model of the GW2AR-18's in-package SDR SDRAM (2M x 32: 4 banks
// x 2048 rows x 256 columns), for simulation only.
//
// It decodes the standard command set on its own clock (the controller runs
// it 180 degrees out of phase with sys_clk, as the board does), honours the
// mode register's burst length and CAS latency, applies DQM byte masks on
// writes, and drives read data CL clocks after READ, leaving off the bus the
// bytes whose DQM was high two clocks before (the read mask's latency). It also CHECKS the
// protocol, so a controller bug fails the simulation instead of silently
// reading garbage: access before LOAD MODE, READ/WRITE to a closed bank,
// ACTIVE to an open bank, ACTIVE->READ/WRITE sooner than tRCD, PRECHARGE->
// ACTIVE/REFRESH sooner than tRP, ACTIVE->ACTIVE sooner than tRC (same bank)
// or tRRD (any bank), ACTIVE->PRECHARGE sooner than tRAS, a READ or PRECHARGE
// that cuts a read burst short, a WRITE while read data is on the bus, and a
// missed refresh deadline. Violations print "SDRAM PROTOCOL" and count in
// `violations`.
//
// Read timing (D_AC, D_OH, in ns, as the controller's pins see it): a beat's word is on the bus
// from D_AC after the clock edge that sends it until D_OH after the next one, and X between when
// D_OH < D_AC; on a board, D_AC is the SDRAM's access time plus the clock's way out and the data's
// way back, D_OH its hold time plus the same. The default, 1 and 1, is an ideal bus.
//
// Storage is sparse: only the low ADDR_BITS of the {bank,row,col} word
// address are kept (64K words by default), which is plenty for the tests.
module sdram_model #(
    parameter ADDR_BITS   = 16,
    parameter T_RCD       = 1,       // in clocks of this model's clock
    parameter T_RP        = 1,
    parameter T_RC        = 3,
    parameter T_RAS       = 2,
    parameter T_RRD       = 1,
    parameter T_REFI_MAX  = 1000000, // refresh deadline (clocks), checked
    parameter real D_AC   = 1.0,     // ns: a beat's word is valid this long after its edge
    parameter real D_OH   = 1.0      // ns: and held this long after the next edge
) (
    input  wire        clk,
    input  wire        cke,
    input  wire        cs_n,
    input  wire        ras_n,
    input  wire        cas_n,
    input  wire        we_n,
    input  wire [1:0]  ba,
    input  wire [10:0] addr,
    input  wire [3:0]  dqm,
    inout  wire [31:0] dq
);
    reg [31:0] mem [0:(1<<ADDR_BITS)-1];
    integer i;
    initial for (i = 0; i < (1<<ADDR_BITS); i = i + 1) mem[i] = 32'd0;

    integer violations = 0;
    integer reads = 0, writes = 0, activates = 0, refreshes = 0;

    reg        mode_set = 1'b0;
    reg [2:0]  cl = 3'd2;
    reg [3:0]  bl = 4'd1;
    reg        open_  [0:3];
    reg [10:0] row_   [0:3];
    integer    t_act  [0:3];             // cycle of last ACTIVE
    integer    t_pre  [0:3];             // cycle the bank became precharged
    integer    cyc = 0;
    integer    last_ref = 0;
    integer    t_act_any = -100;         // last ACTIVE to any bank
    integer    t_read    = -100;         // last READ, and its bank
    reg [1:0]  rd_bank   = 2'd0;
    initial for (i = 0; i < 4; i = i + 1) begin
        open_[i] = 1'b0; row_[i] = 0; t_act[i] = -100; t_pre[i] = -100;
    end

    // read pipeline: stage k = data to drive k clocks from now
    reg [31:0] rd_data [0:7];
    reg        rd_v    [0:7];
    initial for (i = 0; i < 8; i = i + 1) rd_v[i] = 1'b0;
    reg [31:0] dq_out;
    reg        dq_oe = 1'b0;
    reg [3:0]  dqm_d1 = 4'b1111;         // DQM at the last edge
    reg [3:0]  dq_be  = 4'b0000;         // the bytes of this beat that DQM let out
    // the bus: a beat D_AC after its edge, the last one gone D_OH after it (X between); in the
    // en ? value : z form both simulators take for a tristate
    reg [31:0] drv_val = 32'd0;
    reg [3:0]  drv_en  = 4'b0000;        // the bytes the model drives
    reg        drv_bad = 1'b0;           // the word is changing: from D_OH to D_AC after an edge
    reg [3:0]  en_last = 4'b0000;        // the last beat's bytes
    reg [3:0]  nen;
    assign dq = {drv_en[3] ? (drv_bad ? 8'bx : drv_val[31:24]) : 8'bz, drv_en[2] ? (drv_bad ? 8'bx : drv_val[23:16]) : 8'bz,
                 drv_en[1] ? (drv_bad ? 8'bx : drv_val[15:8])  : 8'bz, drv_en[0] ? (drv_bad ? 8'bx : drv_val[7:0])   : 8'bz};

    // write burst in progress
    integer    wr_left = 0;
    reg [ADDR_BITS-1:0] wr_addr;
    reg        wr_ap;  reg [1:0] wr_bank;
    integer    rd_ap_cyc [0:3];
    initial for (i = 0; i < 4; i = i + 1) rd_ap_cyc[i] = -1;

    function [ADDR_BITS-1:0] waddr(input [1:0] b, input [10:0] r, input [7:0] c);
        reg [20:0] full;
        begin full = {r, b, c}; waddr = full[ADDR_BITS-1:0]; end
    endfunction

    task violation(input [8*64-1:0] what);
        begin
            violations = violations + 1;
            $display("SDRAM PROTOCOL @%0t: %0s", $time, what);
        end
    endtask

    wire [3:0] cmd = {cs_n, ras_n, cas_n, we_n};
    integer b, k;
    always @(posedge clk) begin
        cyc = cyc + 1;
        // drive the read pipeline
        dq_oe  <= rd_v[0];
        dq_out <= rd_data[0];
        dq_be  <= ~dqm_d1;               // the beat after this edge is the one DQM two edges back masks
        nen = {4{rd_v[0]}} & ~dqm_d1;
        if ((nen != 4'd0 || en_last != 4'd0) && D_OH < D_AC) begin
            drv_bad <= #(D_OH) 1'b1; drv_en <= #(D_OH) en_last | nen;
        end
        drv_bad <= #(D_AC) 1'b0; drv_en <= #(D_AC) nen; drv_val <= #(D_AC) rd_data[0];
        en_last = nen;
        dqm_d1 <= dqm;
        for (k = 0; k < 7; k = k + 1) begin rd_v[k] = rd_v[k+1]; rd_data[k] = rd_data[k+1]; end
        rd_v[7] = 1'b0;
        // auto-precharge after a read burst
        for (b = 0; b < 4; b = b + 1)
            if (rd_ap_cyc[b] == cyc) begin open_[b] = 1'b0; t_pre[b] = cyc; rd_ap_cyc[b] = -1; end

        // continue a write burst
        if (wr_left > 0) begin
            if (!dqm[0]) mem[wr_addr][7:0]   = dq[7:0];
            if (!dqm[1]) mem[wr_addr][15:8]  = dq[15:8];
            if (!dqm[2]) mem[wr_addr][23:16] = dq[23:16];
            if (!dqm[3]) mem[wr_addr][31:24] = dq[31:24];
            wr_addr = {wr_addr[ADDR_BITS-1:2], wr_addr[1:0] + 2'd1};
            wr_left = wr_left - 1;
            if (wr_left == 0 && wr_ap) begin open_[wr_bank] = 1'b0; t_pre[wr_bank] = cyc + 2; end
        end

        if (cyc - last_ref > T_REFI_MAX && mode_set) begin
            violation("refresh deadline missed"); last_ref = cyc;
        end

        if (cke && !cs_n) case (cmd)
            4'b0011: begin // ACTIVE
                if (!mode_set) violation("ACTIVE before LOAD MODE");
                if (open_[ba]) violation("ACTIVE to an open bank");
                if (cyc - t_pre[ba] < T_RP) violation("PRECHARGE->ACTIVE < tRP");
                if (cyc - t_act[ba] < T_RC) violation("ACTIVE->ACTIVE < tRC");
                if (cyc - t_act_any < T_RRD) violation("ACTIVE->ACTIVE < tRRD");
                open_[ba] = 1'b1; row_[ba] = addr; t_act[ba] = cyc; t_act_any = cyc;
                activates = activates + 1;
            end
            4'b0101: begin // READ
                if (!open_[ba]) violation("READ to a closed bank");
                if (cyc - t_act[ba] < T_RCD) violation("ACTIVE->READ < tRCD");
                if (cyc - t_read < bl) violation("READ cuts a read burst short");
                if (rd_ap_cyc[ba] != -1) violation("READ to a bank that is auto-precharging");
                t_read = cyc; rd_bank = ba;
                for (k = 0; k < bl; k = k + 1) begin
                    // stage 0 is driven right after the NEXT edge, so a beat
                    // queued at cl-2 is on the bus from edge CL-1 to edge CL
                    rd_v[cl - 2 + k]    = 1'b1;
                    rd_data[cl - 2 + k] = mem[waddr(ba, row_[ba], {addr[7:2], addr[1:0] + k[1:0]})];
                end
                if (addr[10]) rd_ap_cyc[ba] = cyc + bl;
                reads = reads + 1;
            end
            4'b0100: begin // WRITE (first beat now)
                if (!open_[ba]) violation("WRITE to a closed bank");
                if (cyc - t_act[ba] < T_RCD) violation("ACTIVE->WRITE < tRCD");
                if (cyc - t_read < cl + bl) violation("WRITE while read data is on the bus");
                wr_addr = waddr(ba, row_[ba], addr[7:0]);
                if (!dqm[0]) mem[wr_addr][7:0]   = dq[7:0];
                if (!dqm[1]) mem[wr_addr][15:8]  = dq[15:8];
                if (!dqm[2]) mem[wr_addr][23:16] = dq[23:16];
                if (!dqm[3]) mem[wr_addr][31:24] = dq[31:24];
                wr_addr = {wr_addr[ADDR_BITS-1:2], wr_addr[1:0] + 2'd1};
                wr_left = bl - 1; wr_ap = addr[10]; wr_bank = ba;
                if (wr_left == 0 && wr_ap) begin open_[ba] = 1'b0; t_pre[ba] = cyc + 2; end
                writes = writes + 1;
            end
            4'b0010: begin // PRECHARGE (A10 = all banks)
                for (b = 0; b < 4; b = b + 1)
                    if (addr[10] || b == ba) begin
                        if (open_[b] && cyc - t_act[b] < T_RAS) violation("ACTIVE->PRECHARGE < tRAS");
                        if (open_[b] && rd_bank == b && cyc - t_read < bl) violation("PRECHARGE cuts a read burst short");
                        open_[b] = 1'b0; t_pre[b] = cyc; rd_ap_cyc[b] = -1;
                    end
            end
            4'b0001: begin // AUTO REFRESH
                for (b = 0; b < 4; b = b + 1) begin
                    if (open_[b]) violation("REFRESH with a bank open");
                    if (cyc - t_pre[b] < T_RP) violation("PRECHARGE->REFRESH < tRP");
                end
                last_ref = cyc;
                refreshes = refreshes + 1;
            end
            4'b0000: begin // LOAD MODE
                for (b = 0; b < 4; b = b + 1)
                    if (open_[b]) violation("LOAD MODE with a bank open");
                bl = (addr[2:0] == 3'd0) ? 1 : (addr[2:0] == 3'd1) ? 2 : (addr[2:0] == 3'd2) ? 4 : 8;
                cl = addr[6:4];
                mode_set = 1'b1;
            end
            default: ; // NOP / burst stop: unused
        endcase
    end
endmodule
