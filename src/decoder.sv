`default_nettype none
`timescale 1ns/1ns

module decoder #(
    parameter DATA_BITS = 16     // datapath width; sizes decoded_immediate
) (
    // ==========================================
    // PART 1: THE INPUT PINS (Wires coming IN)
    // ==========================================
    input wire clk,              // The heartbeat of the system (27MHz on the Tang Nano)
    input wire reset,            // The physical reset button/signal

    input wire [3:0] core_state,
    input wire [15:0] instruction,
    // Latch strobe: DECODE, or RUN when the next instruction issues behind
    // the one executing (scheduler.sv)
    input wire latch,
    
    // ==========================================
    // PART 2: THE OUTPUT PINS (Wires going OUT)
    // ==========================================
    // Group A: Data Slices (routing chunks of the instruction to other places)
    output reg [3:0] decoded_rd_address,
    output reg [3:0] decoded_rs_address,
    output reg [3:0] decoded_rt_address,
    output reg [2:0] decoded_nzp,
    output reg [DATA_BITS-1:0] decoded_immediate,
    
    // Group B: Control Flags (1-bit boolean wires turning other components ON/OFF)
    output reg decoded_reg_write_enable,           
    output reg decoded_mem_read_enable,            
    output reg decoded_mem_write_enable,           
    output reg decoded_nzp_write_enable,           
    
    // Group C: Multiplexers (Multi-bit wires telling components HOW to behave)
    output reg [1:0] decoded_reg_input_mux,
    output reg [1:0] decoded_alu_arithmetic_mux,
    output reg decoded_alu_output_mux,
    output reg decoded_pc_mux,
    output reg decoded_ret,

    // MAC unit control: push an operand into the MAC buffer this instruction
    output reg decoded_mac_load,

    // Address unit: add decoded_immediate to the LSU read base this instruction
    output reg decoded_base_add,
    // ... or to the LSU write base (WBASE = ADDB with instruction[11] set)
    output reg decoded_wbase_add,

    // FC-MAC coprocessor control (opcode 0000 sub-functions)
    output reg decoded_fc_clear,   // FRST : reset the FC engine (acc/digit/best)
    output reg decoded_fc_mac,     // FMAC : acc += rs*rt
    output reg decoded_fc_arg,     // FARG : finalize current digit (add bias, argmax)
    output reg decoded_fc_read,    // FBEST: rd <- best_idx (uses the MAC writeback mux)
    output reg decoded_fc_acc,     // FACC : rd <- byte n of the raw accumulator
    output reg decoded_fc_out,     // FOUT : rd <- requantized+ReLU'd neuron output
    output reg [2:0] decoded_fc_shift, // FOUT : extra right shift beyond 8

    // Which 8-bit slice of the 32-bit MAC/FC result to write back (MAC Rd,#n).
    // 0 = [7:0] (LSB) ... 3 = [31:24] (MSB). 0 for every non-MAC instruction.
    output reg [1:0] decoded_mac_byte,

    // identity register (R15/R13/R14) into rd. The selector reuses the rs field
    // (decoded_rs_address): 1->threadIdx, 2->blockIdx, 3->blockDim.
    output reg decoded_id_read,

    // LUI (MOV-variant, rs field == 4): Rd = (Rd << 6) | imm6. Lets software build
    // a full 16-bit constant in 3 ops (MOV top4 + LUI mid6 + LUI low6). Computed in
    // the register file (no ALU/opcode change); the decoder points rs at Rd so the
    // regfile latches the old Rd to shift.
    output reg decoded_lui,
    
    // Pop the reconvergence stack and switch to sleeping threads
    output reg decoded_sync,

    // LDS/STS: the load/store addresses shared memory (LDR with imm bit 5,
    // STR with rd field bit 0)
    output reg decoded_shared,
    // BAR: block-wide barrier across the core's warps (RET with bit 1)
    output reg decoded_bar,

    // Tensor core (see tensor_core.sv). MMA/TCFG live in MACL's unused rd
    // field, TLD/TLDQ in MAC's unused rs field.
    output reg decoded_mma,        // MMA Ra,Rb,#tile,#acc
    output reg decoded_tcfg,       // TCFG Rs
    output reg decoded_tld,        // TLD Rd,#col,#half : rd <- TMEM row half
    output reg decoded_tldq,       // TLDQ Rd,#col      : rd <- requantized row
    output reg decoded_tc_op,      // any of the above: needs the tensor core idle

    // Bulk copy engine (copy_engine.sv)
    output reg decoded_tma,        // TMA Rs,Rt,#n : ADDB with instruction[10]
    output reg decoded_tmawait,    // TMAWAIT      : RET with bit 2 (0xF004)
    output reg decoded_tma_global, // TMAG: the TMA source is global memory

    // Weight-streaming engine (stream_engine.sv)
    output reg decoded_smv,        // SMV Rs       : MACL with rd field 4
    output reg decoded_swait,      // SWAIT        : RET with bit 4 (0xF010)

    // GPAGE Rs: Rs picks this lane's 64 KB page of global memory (ADDB with
    // rd field 1)
    output reg decoded_gpage,

    // LDG/STG: the load/store addresses global (SDRAM) memory through the L1
    // (LDR with imm bit 4, STR with rd field bit 1)
    output reg decoded_global,

    // Clusters: CBAR = barrier across both blocks of the pair (0xF008);
    // MMA2 = tensor-core MMA with B split across the pair (MACL rd field 3)
    output reg decoded_cbar,
    output reg decoded_mma2,
    // The opcode of the decoded instruction (the ALU must not read the live
    // ROM output: in RUN that is already the NEXT instruction)
    output reg [3:0] decoded_opcode
);

    // Human-readable labels for the physical 4-bit Opcode wire combinations
    localparam FCU  = 4'b0000; // FC-MAC coprocessor; sub-function in instruction[5:4]
    localparam ADD  = 4'b0001;
    localparam MOV  = 4'b0010;
    localparam CMP  = 4'b0011;
    localparam LDR  = 4'b0100;
    localparam ADDI = 4'b0101;
    localparam MUL  = 4'b1010; // general arithmetic primitives (rd = rs op rt)
    localparam SHR  = 4'b1100;
    localparam SHL  = 4'b1101;
    localparam SUB  = 4'b1110;
    localparam MACL = 4'b0110; // push a register into the MAC operand buffer
    localparam MAC  = 4'b0111; // fire the MAC, write result to rd
    localparam BRn  = 4'b1000;
    localparam ADDB = 4'b1001; // base += immediate (data-memory base pointer)
    localparam STR  = 4'b1011; // store/emit: write rt to [rs] (MMIO TX when rs==63)
    localparam RET  = 4'b1111;

    // decoded_reg_input_mux selectors (must match registers.sv)
    localparam MUX_ARITHMETIC = 2'b00;
    localparam MUX_MEMORY     = 2'b01;
    localparam MUX_CONSTANT   = 2'b10;
    localparam MUX_MAC        = 2'b11;

    // ==========================================
    // PART 3: THE INTERNAL LOGIC MACHINERY
    // ==========================================
    // This block tells the hardware: "Every time the 'clk' pin voltage goes from LOW to HIGH, do this."
    always @(posedge clk) begin 
        
        // If the reset pin is triggered, turn all output wires OFF (0 Volts)
        if (reset) begin
            decoded_rd_address <= 0;
            decoded_rs_address <= 0;
            decoded_rt_address <= 0;
            decoded_nzp <= 0;
            decoded_immediate <= 0;

            decoded_reg_write_enable <= 0;
            decoded_mem_read_enable <= 0;
            decoded_mem_write_enable <= 0;
            decoded_nzp_write_enable <= 0;

            decoded_reg_input_mux <= 0;
            decoded_alu_arithmetic_mux <= 0;
            decoded_alu_output_mux <= 0;
            decoded_pc_mux <= 0;
            decoded_ret <= 0;
            decoded_mac_load <= 0;
            decoded_base_add <= 0;
            decoded_wbase_add <= 0;
            decoded_fc_clear <= 0;
            decoded_fc_mac <= 0;
            decoded_fc_arg <= 0;
            decoded_fc_read <= 0;
            decoded_fc_acc <= 0;
            decoded_fc_out <= 0;
            decoded_fc_shift <= 0;
            decoded_mac_byte <= 0;
            decoded_id_read <= 0;
            decoded_lui <= 0;
            decoded_sync <= 0;
            decoded_shared <= 0;
            decoded_bar <= 0;
            decoded_mma <= 0;
            decoded_tcfg <= 0;
            decoded_tld <= 0;
            decoded_tldq <= 0;
            decoded_tc_op <= 0;
            decoded_tma <= 0;
            decoded_tmawait <= 0;
            decoded_tma_global <= 0;
            decoded_smv <= 0;
            decoded_swait <= 0;
            decoded_gpage <= 0;
            decoded_global <= 0;
            decoded_cbar <= 0;
            decoded_mma2 <= 0;
            decoded_opcode <= 0;

        end else begin
            // Only decode in the DECODE stage (4-bit state = 0011)
            if (latch) begin
                decoded_opcode <= instruction[15:12];
                
                // --- THE BIT SLICER ---
                // Physically branching wires from the 16-lane 'instruction' bus to the output pins

                // Grabbing exactly 3 bits for registers to match the assembler ISA
                decoded_rd_address <= {1'b0, instruction[11:9]}; // dest  -> [11:9]
                decoded_rs_address <= {1'b0, instruction[8:6]};  // src1  -> [8:6]
                decoded_rt_address <= {1'b0, instruction[2:0]};  // src2  -> [2:0]

                // The immediate payload is the bottom 6 bits (assembler emits 6-bit imm)
                decoded_immediate  <= {{(DATA_BITS-6){1'b0}}, instruction[5:0]};
                decoded_nzp        <= instruction[11:9];

                // Reset control wires to 0 before the switch logic applies.
                // Every strobe must be cleared here, or a flag set by one
                // instruction (e.g. pc_mux on BRn) would stick on the next one.
                decoded_reg_write_enable <= 0;
                decoded_mem_read_enable  <= 0;
                decoded_mem_write_enable <= 0;
                decoded_nzp_write_enable <= 0;
                decoded_alu_arithmetic_mux <= 0;
                decoded_alu_output_mux <= 0;
                decoded_reg_input_mux <= 0;
                decoded_pc_mux <= 0;
                decoded_ret <= 0;
                decoded_mac_load <= 0;
                decoded_base_add <= 0;
            decoded_wbase_add <= 0;
                decoded_fc_clear <= 0;
                decoded_fc_mac <= 0;
                decoded_fc_arg <= 0;
                decoded_fc_read <= 0;
                decoded_fc_acc <= 0;
                decoded_fc_out <= 0;
                decoded_fc_shift <= 0;
                decoded_mac_byte <= 0;
                decoded_id_read <= 0;
                decoded_lui <= 0;
                decoded_sync <= 0;
                decoded_shared <= 0;
                decoded_bar <= 0;
                decoded_mma <= 0;
                decoded_tcfg <= 0;
                decoded_tld <= 0;
                decoded_tldq <= 0;
                decoded_tc_op <= 0;
                decoded_tma <= 0;
                decoded_tmawait <= 0;
                decoded_tma_global <= 0;
                decoded_smv <= 0;
                decoded_swait <= 0;
                decoded_gpage <= 0;
                decoded_global <= 0;
                decoded_cbar <= 0;
                decoded_mma2 <= 0;

                // --- THE OPCODE SWITCH ---
                // Look at the top 4 wires of the instruction (bits 15, 14, 13, 12)
                case (instruction[15:12])
                    FCU: begin
                        // FC-MAC coprocessor. Sub-function in instruction[5:4]:
                        //   00 FRST  -> reset the FC engine
                        //   01 FMAC  -> acc += rs*rt          (rs=[8:6], rt=[2:0])
                        //   10 FARG  -> finalize digit (add bias, argmax)
                        //   11 FBEST -> rd <- best_idx via the MAC writeback mux
                        case (instruction[5:4])
                            2'b00: decoded_fc_clear <= 1;
                            2'b01: decoded_fc_mac   <= 1;
                            2'b10: begin
                                // instruction[3] splits this slot:
                                //   0 = FARG (finalize a CLASSIFIER digit: add
                                //       bias, argmax, clear acc)
                                //   1 = FOUT (finalize a HIDDEN neuron: shift,
                                //       clamp, ReLU into rd, clear acc)
                                if (instruction[3]) begin
                                    decoded_fc_out           <= 1;
                                    decoded_fc_shift         <= instruction[2:0];
                                    decoded_reg_write_enable <= 1;
                                    decoded_reg_input_mux    <= MUX_MAC;
                                    decoded_fc_read          <= 1;
                                end else begin
                                    decoded_fc_arg           <= 1;
                                end
                            end
                            2'b11: begin
                                // Read the FC unit back into rd. instruction[3]
                                // selects WHAT: 0 = best_idx (FBEST, the legacy
                                // encoding, low bits all zero), 1 = the raw 32-bit
                                // accumulator (FACC). instruction[1:0] selects
                                // which byte, reusing the MAC byte-select mux.
                                decoded_reg_write_enable <= 1;
                                decoded_reg_input_mux    <= MUX_MAC;
                                decoded_fc_read          <= 1;
                                decoded_fc_acc           <= instruction[3];
                                decoded_mac_byte         <= instruction[1:0];
                            end
                        endcase
                    end
                    ADD: begin
                        // rs + rt -> rd
                        decoded_reg_write_enable <= 1;
                    end
                    ADDI: begin
                        // rs + immediate -> rd (ALU selects imm via the opcode)
                        decoded_reg_write_enable <= 1;
                    end
                    MUL, SUB, SHR, SHL: begin
                        // General ALU ops: rd = rs (op) rt, written via ARITHMETIC mux
                        decoded_reg_write_enable <= 1;
                    end
                    MOV: begin
                        decoded_reg_write_enable <= 1;
                        // rs field ([8:6]) selects the MOV variant:
                        //   0       plain MOV: load imm6
                        //   1/2/3   TID/BID/BDIM: copy identity reg R15/R13/R14 into rd
                        //   5       GDIM: gridDim (blocks in the launch) into rd
                        //   6       CRANK: rank in the cluster pair (0/1) into rd
                        //   4       LUI: Rd = (Rd<<6)|imm6 (point rs at Rd to read it)
                        case (instruction[8:6])
                            3'b000: ; // plain MOV, load immediate
                            3'b100: begin
                                decoded_lui <= 1;
                                decoded_rs_address <= {1'b0, instruction[11:9]}; // read old Rd
                            end
                            default: decoded_id_read <= 1; // 1/2/3 identity reads
                        endcase
                    end
                    CMP: begin
                        // Compares don't save to registers; they save N/Z/P flags.
                        decoded_reg_write_enable <= 0;
                        decoded_nzp_write_enable <= 1; // tell pc.sv to latch the flags
                        decoded_alu_output_mux   <= 1; // ALU emits flags, not a number
                    end
                    LDR: begin
                        // Load: read from memory, then write the result back to rd
                        decoded_reg_write_enable <= 1;
                        decoded_mem_read_enable  <= 1;
                        decoded_reg_input_mux    <= MUX_MEMORY;
                        // LDS Rd,[Rs]: bit 5 of the (otherwise unused) low
                        // field picks shared memory, 16-bit halfword
                        decoded_shared           <= instruction[5];
                        // LDG Rd,[Rs]: bit 4 picks global memory, halfword
                        decoded_global           <= instruction[4];
                    end
                    MACL: begin
                        // rd field (unused by MACL) selects:
                        //   0  MACL  push rs into the MAC operand buffer
                        //   1  MMA   tensor-core MMA: A at [rs], B at [rt]
                        //            (shared memory), imm[4:3] TMEM tile,
                        //            imm[5] accumulate
                        //   2  TCFG  tensor-core config from rs
                        //   3  MMA2  MMA with B split across the core pair
                        //   4  SMV   start the weight-streaming engine on
                        //            the descriptor at data-memory [rs]
                        case (instruction[11:9])
                            3'b000: decoded_mac_load <= 1;
                            3'b001: begin decoded_mma  <= 1; decoded_tc_op <= 1; end
                            3'b010: begin decoded_tcfg <= 1; decoded_tc_op <= 1; end
                            3'b011: begin decoded_mma <= 1; decoded_mma2 <= 1; decoded_tc_op <= 1; end
                            3'b100: decoded_smv <= 1;
                            default: ;
                        endcase
                    end
                    MAC: begin
                        // rs field (unused by MAC) selects:
                        //   0  MAC Rd,#n   fire the MAC, write byte n of its
                        //                  32-bit result (bare MAC Rd = #0)
                        //   1  TLD Rd,#c,#h  rd <- half h of TMEM column c,
                        //                  row = this lane
                        //   2  TLDQ Rd,#c   rd <- clamp(row >>> qshift, 0, 255)
                        decoded_reg_write_enable <= 1;
                        case (instruction[8:6])
                            3'b001: begin decoded_tld  <= 1; decoded_tc_op <= 1; end
                            3'b010: begin decoded_tldq <= 1; decoded_tc_op <= 1; end
                            default: begin
                                decoded_reg_input_mux <= MUX_MAC;
                                decoded_mac_byte      <= instruction[1:0];
                            end
                        endcase
                    end
                    BRn: begin
                        // Branch: tell pc.sv to route the jump target into the PC
                        // (gated by the saved N/Z/P flags vs decoded_nzp). The target
                        // is 8-bit (instruction[7:0]) so it can reach the whole 256-word
                        // ROM, not just the low 64 the generic 6-bit immediate allows.
                        decoded_pc_mux   <= 1;
                        decoded_immediate <= instruction[7:0];
                    end
                    ADDB: begin
                        // Advance a data-memory base pointer by the immediate.
                        // instruction[11] picks which: 0 = read base (ADDB),
                        // 1 = write base (WBASE).
                        // instruction[10] = 1 instead makes it TMA: copy
                        // imm[5:3] words (0 = 8) from data memory at [rs] to
                        // shared memory at [rt], asynchronously.
                        // instruction[9] alone (rd field 1) is GPAGE.
                        if (instruction[10]) begin
                            decoded_tma        <= 1;
                            decoded_tma_global <= instruction[9];  // TMAG
                        end
                        else if (instruction[11:9] == 3'b001) decoded_gpage <= 1;
                        else if (instruction[11]) decoded_wbase_add <= 1;
                        else                      decoded_base_add  <= 1;
                    end
                    STR: begin
                        // Store/emit: the LSU writes rt to the address in rs
                        // (rs == 63 routes to the memory-mapped UART TX).
                        decoded_mem_write_enable <= 1;
                        // STS Rt,[Rs]: rd field (unused by STR) bit 0 picks
                        // shared memory, 16-bit halfword
                        decoded_shared           <= instruction[9];
                        // STG Rt,[Rs]: rd field bit 1 picks global memory
                        decoded_global           <= instruction[10];
                    end
                    RET: begin 
                        if (instruction[0] == 1'b1) begin
                            decoded_sync <= 1;
                        end else if (instruction[1] == 1'b1) begin
                            decoded_bar <= 1;             // BAR (0xF002)
                        end else if (instruction[2] == 1'b1) begin
                            decoded_tmawait <= 1;         // TMAWAIT (0xF004)
                        end else if (instruction[3] == 1'b1) begin
                            decoded_bar  <= 1;            // CBAR (0xF008): a BAR that
                            decoded_cbar <= 1;            // also waits for the peer block
                        end else if (instruction[4] == 1'b1) begin
                            decoded_swait <= 1;           // SWAIT (0xF010)
                        end else begin
                            decoded_ret <= 1;                     
                        end
                    end
                endcase
            end
        end
    end
endmodule