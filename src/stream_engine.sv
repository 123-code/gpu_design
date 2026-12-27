`default_nettype none
`timescale 1ns/1ns

// ============================================================================
// Weight-streaming matrix-vector engine.
//
// Running a matrix through the tensor core moves every weight four times:
// SDRAM -> copy engine -> shared memory -> operand register -> multiplier.
// Moving bits is where the time and the energy go, so this engine moves each
// weight once. Rows of the SDRAM stream straight into the multipliers, and
// every word is used by up to USERS activation vectors in the cycle it
// arrives: one weight read, USERS users served.
//
//   SDRAM -> 32 bits a cycle -> 8 nibbles x USERS activations -> accumulators
//
// `SMV Rs` starts it (Rs = the data-memory address of a 16-byte descriptor)
// and does not wait; `SWAIT` parks the warp until the core's command is done.
// A command computes, for each user u and output o,
//
//   y[u][o] = clamp((sum over i of W[o][i] * x[u][i]) >>> shift)
//
// Descriptor, little-endian:
//   byte 0-2    weights: global byte address, 16-byte aligned
//        3      [1:0] users - 1   [2] int8 weights (0 = int4)
//               [3] inputs are s8 (0 = u8)
//               [4] outputs clamp to s8 (0 = to 0..255, which is also a ReLU)
//               [7] chain: when this one is done, run the descriptor at +16
//        4-5    n_in, 1..2048
//        6-7    n_out, 1..2^OW
//        8-9    x: data-memory address of the inputs
//        10-11  y: data-memory address of the outputs
//        12-13  x_stride: bytes from one user's inputs to the next user's,
//               each user's inputs being contiguous. 0 = interleaved.
//        14     shift, 0..31
//        15     0
//
// Interleaved activations: 4 values of user 0, 4 of user 1, ..., then the
// next 4 of user 0. Value i of user u is at (i>>2)*4*users + 4*u + (i&3).
// Outputs are always written this way, so they feed the next command, and
// one TMA of `users` words fetches a whole B operand for the tensor core.
// With one user it is simply contiguous.
//
// Weights: 16-byte bursts. Burst t*n_out + o holds output o's weights for
// input tile t: 32 int4 (low nibble first) or 16 int8. The stream walks it
// front to back, so the activations of a tile stay put for n_out bursts.
//
// int8 costs no extra multipliers. A byte is two nibbles, low (unsigned) and
// high (signed), that multiply the same activation: the even and odd nibble
// lanes are summed apart and the odd sum is shifted left by 4.
//
// The engine sits outside the cores and serves both: one stream already uses
// the whole SDRAM bus, so a second engine would only idle. It borrows the
// issuing core's data-memory ports, one byte a cycle each way: inputs are
// loaded up to 4 tiles ahead while earlier tiles stream, and outputs are
// written during the last tile, at the rate it produces them (USERS bytes
// per 4-cycle burst).
// ============================================================================
module stream_engine #(
    parameter USERS = 4,                 // vectors sharing each weight read (1..4)
    parameter OW    = 9,                 // 2^OW outputs per command
    parameter ACC   = 27                 // 2048 inputs x 255 x 128 < 2^26: cannot overflow
) (
    input  wire        clk,
    input  wire        reset,

    // commands, one at a time per core (core k's fields at index k)
    input  wire [1:0]  start,            // 1-cycle: UPDATE of an SMV
    input  wire [25:0] desc_p,           // descriptor address, [k*13 +: 13]
    output wire [1:0]  busy,             // core k's command is waiting or running

    // the owning core's data memory
    output wire [1:0]  rd_req,
    output wire [12:0] rd_addr,
    input  wire [1:0]  rd_gnt,
    input  wire [15:0] rd_data_p,        // [k*8 +: 8], valid the cycle after a grant
    output wire [1:0]  wr_hold,          // threads' stores wait: the write port is ours
    output wire [1:0]  we,
    output reg  [12:0] waddr,
    output reg  [7:0]  wdata,

    // SDRAM streaming port (sdram_ctrl.sv)
    output wire        s_req,
    output wire [20:0] s_addr,
    input  wire        s_take,
    input  wire        s_valid,
    input  wire [31:0] s_data
);
    localparam E_IDLE = 2'd0, E_DESC = 2'd1, E_SETUP = 2'd2, E_RUN = 2'd3;
    reg [1:0]  state;
    reg        owner;                    // the core being served
    reg [1:0]  pend;                     // commands not started yet
    reg [12:0] pdesc0, pdesc1;

    assign busy[0] = pend[0] || (state != E_IDLE && !owner);
    assign busy[1] = pend[1] || (state != E_IDLE &&  owner);
    // both waiting: the core that was not served last goes first
    wire pick = (pend == 2'b11) ? !owner : pend[1];

    // ---- the descriptor ----
    reg [12:0]  desc;                    // its address
    reg [4:0]   dcnt;                    // bytes asked for so far
    reg [127:0] d;
    wire [1:0]  c_ulast  = d[25:24];     // users - 1
    wire        c_int8   = d[26];
    wire        c_xs     = d[27];
    wire        c_ys     = d[28];
    wire        c_chain  = d[31];
    wire [11:0] c_nin    = d[43:32];
    wire [OW:0] c_nout   = d[48 +: OW+1];
    wire [12:0] c_x      = d[76:64];
    wire [12:0] c_y      = d[92:80];
    wire [12:0] c_stride = d[108:96];
    wire [4:0]  c_shift  = d[116:112];
    wire        c_inter  = (c_stride == 13'd0);
    wire [4:0]  c_group  = {{1'b0, c_ulast} + 3'd1, 2'b00};     // 4 * users
    wire [OW-1:0] o_last = c_nout[OW-1:0] - 1'b1;
    reg  [6:0]  t_last;                  // tiles - 1 (a tile = 32 int4 or 16 int8 inputs)

    // Three walks over the tiles, each following the one before it: lt = tiles
    // whose inputs are loaded, it = tile whose bursts are being requested,
    // ct = tile whose words are arriving. (One bit wider than t_last: they
    // end one past it.)
    reg [7:0]   lt, it, ct;

    // ------------------------------------------------------------------
    // Input side: descriptor bytes and activations, from data memory
    // ------------------------------------------------------------------
    reg [2:0]   lg;                      // group of 4 inputs within the tile
    reg [1:0]   lu, lk;                  // user, byte within the group
    reg [9:0]   lg_all;                  // group index over the whole vector
    reg [12:0]  x_gp, x_up;              // this group's address, for user 0 / user lu
    wire        lg_end = c_int8 ? (lg[1:0] == 2'd3) : (lg == 3'd7);
    // 4 tile slots; a slot frees up once the multipliers are past its tile
    wire [7:0]  ahead  = lt - ct;
    wire        x_want = (state == E_RUN) && (lt <= {1'b0, t_last}) && (ahead < 8'd4);

    wire        rd_want = (state == E_DESC && !dcnt[4]) || x_want;
    wire        rd_ok   = rd_want && rd_gnt[owner];
    wire [7:0]  rd_byte = owner ? rd_data_p[15:8] : rd_data_p[7:0];
    assign rd_req  = rd_want ? (owner ? 2'b10 : 2'b01) : 2'b00;
    assign rd_addr = (state == E_DESC) ? desc + {9'd0, dcnt[3:0]} : x_up + {11'd0, lk};

    reg         rd_v;                    // the byte granted last cycle is here
    reg         xw_v;                    // ... and it is an activation:
    reg         xw_zero;                 //     past n_in, so store 0
    reg [1:0]   xw_slot, xw_u, xw_k;
    reg [2:0]   xw_g;

    // ------------------------------------------------------------------
    // Weight side: the address walk. A tile's bursts are requested only once
    // its activations are in, so the stream never has to stall mid-burst.
    // ------------------------------------------------------------------
    reg [18:0]   s_ptr;                  // burst number (16-byte units)
    reg [OW-1:0] io;                     // output of the next burst
    assign s_addr = {s_ptr, 2'b00};
    assign s_req  = (state == E_RUN) && (it != lt);

    // ------------------------------------------------------------------
    // The datapath, 4 stages behind the word on s_data
    // ------------------------------------------------------------------
    reg [1:0]    b;                      // word within the burst
    reg [OW-1:0] o;                      // output it belongs to
    reg          v1, v2, v3;
    reg [1:0]    b1, b2, b3;
    reg [OW-1:0] o1, o2, o3;
    reg          f1, f2, f3;             // first tile: start from zero
    reg          l1, l2, l3;             // last tile: the sum is the result
    always @(posedge clk) begin
        v1 <= s_valid && !reset; v2 <= v1 && !reset; v3 <= v2 && !reset;
        b1 <= b; b2 <= b1; b3 <= b2;
        o1 <= o; o2 <= o1; o3 <= o2;
        f1 <= (ct == 8'd0);            f2 <= f1; f3 <= f2;
        l1 <= (ct == {1'b0, t_last});  l2 <= l1; l3 <= l2;
    end

    // stage 1: the 8 weight nibbles, as 5-bit signed numbers
    reg [39:0] w1;
    genvar q, u;
    generate for (q = 0; q < 8; q = q + 1) begin : nib
        wire uns = c_int8 && (q % 2 == 0);           // low half of an int8
        always @(posedge clk)
            if (s_valid) w1[q*5 +: 5] <= {s_data[q*4+3] && !uns, s_data[q*4 +: 4]};
    end endgenerate

    wire [USERS*ACC-1:0] fin;            // finished accumulators, per user
    wire [USERS*ACC-1:0] yold;
    generate for (u = 0; u < USERS; u = u + 1) begin : user
        // A user that is not in this command keeps its registers still.
        wire       on = (c_ulast >= u);
        wire [8*14-1:0] p;
        for (q = 0; q < 8; q = q + 1) begin : lane
            // Activations: 4 tiles x 4 words deep, one byte per multiplier.
            // int8 stores input i in both lanes of its byte.
            (* ram_style = "distributed" *)
            reg [7:0] xm [0:15];
            wire      sel = c_int8 ? (xw_k == q / 2) : ({xw_g[0], xw_k} == q);
            always @(posedge clk)
                if (xw_v && xw_u == u && sel)
                    xm[{xw_slot, c_int8 ? xw_g[1:0] : xw_g[2:1]}] <= xw_zero ? 8'd0 : rd_byte;
            wire [7:0]         xr = xm[{ct[1:0], b}];
            reg  signed [8:0]  x1;
            wire signed [4:0]  wn = w1[q*5 +: 5];
            reg  signed [13:0] p2;
            always @(posedge clk) begin
                if (s_valid && on) x1 <= {xr[7] && c_xs, xr};
                if (v1 && on)      p2 <= wn * x1;
            end
            assign p[q*14 +: 14] = p2;
        end
        wire signed [13:0] p0 = p[0*14 +: 14], p1 = p[1*14 +: 14], p2_ = p[2*14 +: 14], p3 = p[3*14 +: 14],
                           p4 = p[4*14 +: 14], p5 = p[5*14 +: 14], p6  = p[6*14 +: 14], p7 = p[7*14 +: 14];
        wire signed [15:0] even = p0 + p2_ + p4 + p6;
        wire signed [15:0] odd  = p1 + p3  + p5 + p7;
        wire signed [20:0] odd_x = c_int8 ? {odd[15], odd, 4'd0} : {{5{odd[15]}}, odd};
        wire signed [20:0] even_x = {{5{even[15]}}, even};
        reg  signed [20:0] s3;
        always @(posedge clk) if (v2 && on) s3 <= even_x + odd_x;

        // the burst's 4 words, then onto the running sum of this output
        reg  signed [ACC-1:0] part;
        wire signed [ACC-1:0] s3x = {{(ACC-21){s3[20]}}, s3};
        wire signed [ACC-1:0] sum = (b3 == 2'd0) ? s3x : part + s3x;
        wire signed [ACC-1:0] old = f3 ? {ACC{1'b0}} : yold[u*ACC +: ACC];
        always @(posedge clk) if (v3 && on) part <= sum;
        assign fin[u*ACC +: ACC] = old + sum;
    end endgenerate

    // Running sums, one row per output: read at a burst's first word, written
    // back at its last. (n_out = 1 is fine: the write lands one cycle before
    // the next burst reads.)
    (* ram_style = "block" *)
    reg [USERS*ACC-1:0] yram [0:(1<<OW)-1];
    reg [USERS*ACC-1:0] yr;
    always @(posedge clk) begin
        if (v3 && b3 == 2'd3 && !l3) yram[o3] <= fin;
        if (v3 && b3 == 2'd0)        yr <= yram[o3];
    end
    assign yold = yr;

    // ------------------------------------------------------------------
    // Output side: requantize and store one user per cycle. A result comes
    // every 4 cycles at most, so up to 4 users keep pace with the stream.
    // ------------------------------------------------------------------
    reg [USERS*ACC-1:0] q_acc;           // users still to store, next one lowest
    reg                 q_v, q_end;
    reg [1:0]           q_u, q_lo;
    reg [12:0]          y_gp;            // this group's address
    reg                 we_r, end_r, hold_r;
    wire signed [ACC-1:0] q_sh = $signed(q_acc[ACC-1:0]) >>> c_shift;
    wire q_big = c_ys ? (q_sh[ACC-1:7] != {(ACC-7){q_sh[ACC-1]}})
                      : (q_sh[ACC-1:8] != {(ACC-8){1'b0}});
    wire [7:0] q_byte = !q_big ? q_sh[7:0]
                      : q_sh[ACC-1] ? (c_ys ? 8'h80 : 8'h00)
                      :               (c_ys ? 8'h7f : 8'hff);
    assign we      = we_r   ? (owner ? 2'b10 : 2'b01) : 2'b00;
    assign wr_hold = hold_r ? (owner ? 2'b10 : 2'b01) : 2'b00;

    always @(posedge clk) begin
        if (reset) begin
            state <= E_IDLE; owner <= 1'b1; pend <= 2'b00;
            dcnt <= 5'd0; rd_v <= 1'b0; xw_v <= 1'b0;
            lt <= 8'd0; it <= 8'd0; ct <= 8'd0; b <= 2'd0; o <= '0; io <= '0;
            q_v <= 1'b0; we_r <= 1'b0; end_r <= 1'b0; hold_r <= 1'b0;
        end else begin
            if (start[0]) begin pend[0] <= 1'b1; pdesc0 <= desc_p[12:0];  end
            if (start[1]) begin pend[1] <= 1'b1; pdesc1 <= desc_p[25:13]; end

            case (state)
                E_IDLE: if (pend != 2'b00) begin
                    owner      <= pick;
                    pend[pick] <= 1'b0;
                    desc       <= pick ? pdesc1 : pdesc0;
                    dcnt       <= 5'd0;
                    state      <= E_DESC;
                end
                E_DESC: begin
                    if (rd_ok) dcnt <= dcnt + 5'd1;
                    if (rd_v) begin
                        d <= {rd_byte, d[127:8]};
                        if (dcnt[4]) state <= E_SETUP;       // that was the 16th
                    end
                end
                E_SETUP: begin
                    t_last <= c_int8 ? (c_nin - 12'd1) >> 4 : (c_nin - 12'd1) >> 5;
                    s_ptr  <= d[22:4];
                    x_gp   <= c_x;  x_up <= c_x;  y_gp <= c_y;
                    lt <= 8'd0; lg <= 3'd0; lg_all <= 10'd0; lu <= 2'd0; lk <= 2'd0;
                    it <= 8'd0; io <= '0;
                    ct <= 8'd0; o  <= '0; b <= 2'd0;
                    state  <= E_RUN;
                end
                E_RUN: if (end_r) begin                      // the last byte is being stored
                    desc  <= desc + 13'd16;
                    dcnt  <= 5'd0;
                    state <= c_chain ? E_DESC : E_IDLE;
                end
            endcase

            // ---- load activations: group by group, user by user ----
            rd_v    <= rd_ok;
            xw_v    <= rd_ok && (state == E_RUN);
            xw_zero <= ({lg_all, lk} >= c_nin);
            xw_slot <= lt[1:0]; xw_g <= lg; xw_u <= lu; xw_k <= lk;
            if (rd_ok && state == E_RUN) begin
                lk <= lk + 2'd1;
                if (lk == 2'd3) begin
                    if (lu != c_ulast) begin
                        lu   <= lu + 2'd1;
                        x_up <= x_up + (c_inter ? 13'd4 : c_stride);
                    end else begin
                        lu     <= 2'd0;
                        x_gp   <= x_gp + (c_inter ? {8'd0, c_group} : 13'd4);
                        x_up   <= x_gp + (c_inter ? {8'd0, c_group} : 13'd4);
                        lg_all <= lg_all + 10'd1;
                        lg     <= lg_end ? 3'd0 : lg + 3'd1;
                        // The last byte lands next cycle, before any word of
                        // this tile can arrive.
                        if (lg_end) lt <= lt + 8'd1;
                    end
                end
            end

            // ---- request bursts ----
            if (s_take) begin
                s_ptr <= s_ptr + 19'd1;
                if (io == o_last) begin io <= '0; it <= it + 8'd1; end
                else              io <= io + 1'b1;
                if (it == {1'b0, t_last}) hold_r <= 1'b1;    // results start soon
            end

            // ---- words arriving ----
            if (s_valid) begin
                b <= b + 2'd1;
                if (b == 2'd3) begin
                    if (o == o_last) begin o <= '0; ct <= ct + 8'd1; end
                    else             o <= o + 1'b1;
                end
            end

            // ---- results leaving ----
            if (v3 && b3 == 2'd3 && l3) begin
                q_acc <= fin;
                q_v   <= 1'b1;
                q_u   <= 2'd0;
                q_lo  <= o3[1:0];
                q_end <= (o3 == o_last);
            end else if (q_v) begin
                q_acc <= q_acc >> ACC;
                q_u   <= q_u + 2'd1;
                if (q_u == c_ulast) q_v <= 1'b0;
            end
            we_r  <= q_v;
            waddr <= y_gp + {9'd0, q_u, q_lo};
            wdata <= q_byte;
            if (q_v && q_u == c_ulast && q_lo == 2'd3) y_gp <= y_gp + {8'd0, c_group};
            end_r <= q_v && (q_u == c_ulast) && q_end;
            if (end_r) hold_r <= 1'b0;
        end
    end
endmodule
