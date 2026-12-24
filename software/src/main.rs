use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};

// ============================================================================
// tiny-gpu assembler (two-pass).
//
// 16-bit encoding:  [15:12] opcode  [11:9] rd  [8:6] rs  [5:0] imm / [2:0] rt
//
// Pass 1 assigns an address to every emitted instruction word and records
// labels (`name:`). Pass 2 encodes each line, resolving label references in
// BRn. Pseudo-ops (MAX) expand to several words. Comments start with // or ;.
// ============================================================================

fn reg(s: &str) -> u16 {
    let n = s
        .trim()
        .trim_matches(|c| c == '[' || c == ']')
        .trim_start_matches('R')
        .parse()
        .unwrap_or(0);
    // Instruction register fields are 3-bit: only R0..R7 are addressable.
    // (R13..R15 are SIMT identity regs, unreachable by the encoding.)
    if n > 7 {
        eprintln!("ERROR: R{} is not addressable — instructions can only use R0..R7", n);
        std::process::exit(1);
    }
    n
}

fn imm(s: &str) -> u16 {
    let t = s.trim().trim_start_matches('#');
    if let Some(h) = t.strip_prefix("0x") {
        u16::from_str_radix(h, 16).unwrap_or(0)
    } else {
        t.parse().unwrap_or(0)
    }
}

// Strip comments (// or ;) and surrounding whitespace.
fn clean(line: &str) -> String {
    let no_slash = line.split("//").next().unwrap_or("");
    let no_semi = no_slash.split(';').next().unwrap_or("");
    no_semi.trim().to_string()
}

// Split a cleaned line into an optional label and the remaining tokens.
fn split_label(line: &str) -> (Option<String>, Vec<String>) {
    let mut label = None;
    let mut rest = line.to_string();
    if let Some(idx) = line.find(':') {
        label = Some(line[..idx].trim().to_string());
        rest = line[idx + 1..].trim().to_string();
    }
    let toks: Vec<String> = rest
        .replace(',', " ")
        .split_whitespace()
        .map(|s| s.to_string())
        .collect();
    (label, toks)
}

// How many machine words does this instruction expand to?
fn word_count(mnemonic: &str) -> u16 {
    match mnemonic {
        "MAX" => 4, // pseudo-op: ADDI / CMP / BRn / ADDI
        "LDI" => 3, // pseudo-op: MOV top4 / LUI mid6 / LUI low6
        _ => 1,
    }
}

// Field assembly helper.
fn w(op: u16, rd: u16, rs: u16, low6: u16) -> u16 {
    (op << 12) | ((rd & 7) << 9) | ((rs & 7) << 6) | (low6 & 0x3f)
}

// Encode one source instruction into its machine word(s). `pc` is this line's
// address (needed for the MAX pseudo-op's internal branch); `labels` resolves
// BRn targets.
fn encode(toks: &[String], pc: u16, labels: &HashMap<String, u16>) -> Vec<u16> {
    let m = toks[0].as_str();
    let target = |s: &str| -> u16 {
        if let Some(&a) = labels.get(s) {
            a
        } else {
            imm(s)
        }
    };
    match m {
        // ADD Rd,Rs,Rt  (0001)  |  ADD Rd,Rs,#imm -> ADDI (0101)
        "ADD" => {
            if toks[3].starts_with('#') {
                vec![w(0b0101, reg(&toks[1]), reg(&toks[2]), imm(&toks[3]))]
            } else {
                vec![w(0b0001, reg(&toks[1]), reg(&toks[2]), reg(&toks[3]))]
            }
        }
        "ADDI" => vec![w(0b0101, reg(&toks[1]), reg(&toks[2]), imm(&toks[3]))],
        "MUL" => vec![w(0b1010, reg(&toks[1]), reg(&toks[2]), reg(&toks[3]))],
        "SHR" => vec![w(0b1100, reg(&toks[1]), reg(&toks[2]), reg(&toks[3]))],
        "SHL" => vec![w(0b1101, reg(&toks[1]), reg(&toks[2]), reg(&toks[3]))],
        "SUB" => vec![w(0b1110, reg(&toks[1]), reg(&toks[2]), reg(&toks[3]))],
        "MOV" => vec![w(0b0010, reg(&toks[1]), 0, imm(&toks[2]))],
        // SIMT identity reads: MOV-variant with rs selecting an identity register.
        //   TID  rd -> rd = threadIdx (R15)   BID rd -> rd = blockIdx (R13)
        //   BDIM rd -> rd = blockDim  (R14)
        "TID" => vec![w(0b0010, reg(&toks[1]), 1, 0)],
        "BID" => vec![w(0b0010, reg(&toks[1]), 2, 0)],
        "BDIM" => vec![w(0b0010, reg(&toks[1]), 3, 0)],
        // GDIM rd -> rd = gridDim (blocks in the launch, from the frame header)
        "GDIM" => vec![w(0b0010, reg(&toks[1]), 5, 0)],
        // CRANK rd -> rd = rank in the cluster pair (0/1; 0 outside a cluster launch)
        "CRANK" => vec![w(0b0010, reg(&toks[1]), 6, 0)],
        // LUI Rd,#imm6 -> Rd = (Rd<<6)|imm6 (MOV-variant, rs field == 4).
        "LUI" => vec![w(0b0010, reg(&toks[1]), 4, imm(&toks[2]))],
        // LDI Rd,#imm16 (pseudo): load an arbitrary 16-bit constant with no scratch
        // register. top4<<12 | mid6<<6 | low6 = the full 16-bit value.
        "LDI" => {
            let (rd, v) = (reg(&toks[1]), imm(&toks[2]));
            vec![
                w(0b0010, rd, 0, (v >> 12) & 0x3f), // MOV Rd,#top4  (bits 15:12)
                w(0b0010, rd, 4, (v >> 6) & 0x3f),  // LUI Rd,#mid6  (bits 11:6)
                w(0b0010, rd, 4, v & 0x3f),         // LUI Rd,#low6  (bits 5:0)
            ]
        }
        "CMP" => vec![w(0b0011, 0, reg(&toks[1]), reg(&toks[2]))],
        "LDR" => vec![w(0b0100, reg(&toks[1]), reg(&toks[2]), 0)],
        // LDS Rd,[Rs] : Rd = shared-memory halfword at byte address Rs (bit 0
        // ignored). LDR with bit 5 set; no base pointer.
        "LDS" => vec![w(0b0100, reg(&toks[1]), reg(&toks[2]), 0b100000)],
        // LDG Rd,[Rs] : Rd = global-memory halfword at byte address Rs (SDRAM,
        // through the core's L1). LDR with bit 4 set.
        "LDG" => vec![w(0b0100, reg(&toks[1]), reg(&toks[2]), 0b010000)],
        // MACL Rpix           -> push (pixel=Rpix, weight=R0)
        // MACL Rpix, Rweight   -> push (pixel=Rpix, weight=Rweight)
        "MACL" => vec![w(0b0110, 0, reg(&toks[1]), toks.get(2).map_or(0, |t| reg(t) & 7))],
        // MAC Rd       -> write byte 0 (LSB) of the 32-bit MAC result into Rd
        // MAC Rd, #n   -> write byte n (0..3) — read the full 32-bit result in 4 ops
        "MAC" => vec![w(0b0111, reg(&toks[1]), 0,
                        toks.get(2).map_or(0, |t| imm(t) & 0b11))],

        // ---- tensor core (see src/tensor_core.sv) ----
        // MMA Ra, Rb, #tile, #acc : TMEM tile (0..3) (+)= A x B, with A and B
        // at the shared-memory byte addresses in Ra / Rb. Async: the warp
        // keeps going; the next tensor-core instruction waits for the unit.
        // MACL opcode, rd field = 1, imm[5] = acc, imm[4:3] = tile, rt = Rb.
        "MMA" => vec![w(0b0110, 1, reg(&toks[1]),
                        ((imm(&toks[4]) & 1) << 5) | ((imm(&toks[3]) & 3) << 3) | (reg(&toks[2]) & 7))],
        // TCFG Rs : kind = Rs[2:0], TLDQ shift = Rs[7:3]. MACL rd field = 2.
        "TCFG" => vec![w(0b0110, 2, reg(&toks[1]), 0)],
        // MMA2 Ra, Rb, #tile, #acc : 2-SM MMA in a cluster launch. B's columns
        // 0..3 are in rank 0's shared memory, 4..7 in rank 1's (same address);
        // D (4x8) lands in TMEM tiles tile and tile+1. MACL rd field = 3.
        "MMA2" => vec![w(0b0110, 3, reg(&toks[1]),
                        ((imm(&toks[4]) & 1) << 5) | ((imm(&toks[3]) & 3) << 3) | (reg(&toks[2]) & 7))],
        // SMV Rs : start the weight-streaming engine on the 16-byte descriptor
        // at data-memory address Rs (src/stream_engine.sv has the format).
        // Does not wait. MACL rd field = 4.
        "SMV" => vec![w(0b0110, 4, reg(&toks[1]), 0)],
        // TLD Rd, #col, #half : Rd = low (0) / high (1) 16 bits of this lane's
        // row of TMEM column col (0..15). MAC opcode, rs field = 1.
        "TLD" => vec![w(0b0111, reg(&toks[1]), 1,
                        ((imm(&toks[2]) & 15) << 2) | (imm(&toks[3]) & 1))],
        // TLDQ Rd, #col : Rd = clamp(row >>> qshift, 0, 255). rs field = 2.
        "TLDQ" => vec![w(0b0111, reg(&toks[1]), 2, (imm(&toks[2]) & 15) << 2)],
        // Branch family: opcode 1000, condition mask N/Z/P in [11:9], 8-bit target
        // in [7:0]. pc.sv branches when (saved_nzp & mask) != 0. CMP sets
        // N=(a<b), Z=(a==b), P=(a>b), so after any CMP exactly one flag is set and
        // BR (mask 111) is an unconditional jump.
        "BRn" => vec![(0b1000 << 12) | (0b100 << 9) | (target(&toks[1]) & 0xff)],
        "BRz" => vec![(0b1000 << 12) | (0b010 << 9) | (target(&toks[1]) & 0xff)],
        "BRp" => vec![(0b1000 << 12) | (0b001 << 9) | (target(&toks[1]) & 0xff)],
        "BRnz" => vec![(0b1000 << 12) | (0b110 << 9) | (target(&toks[1]) & 0xff)],
        "BRnp" => vec![(0b1000 << 12) | (0b101 << 9) | (target(&toks[1]) & 0xff)],
        "BRzp" => vec![(0b1000 << 12) | (0b011 << 9) | (target(&toks[1]) & 0xff)],
        "BR" => vec![(0b1000 << 12) | (0b111 << 9) | (target(&toks[1]) & 0xff)],
        "ADDB" => vec![w(0b1001, 0, 0, imm(&toks[1]))],
        // WBASE: advance the write base. ADDB opcode with instruction[11] set
        // (rd field = 0b100) so the decoder routes it to wbase, no new opcode.
        "WBASE" => vec![w(0b1001, 0b100, 0, imm(&toks[1]))],
        // TMA Rsrc, Rdst, #n : asynchronously copy n words (1..8) from data
        // memory at byte address Rsrc to shared memory at Rdst. ADDB opcode,
        // rd field 0b010 (instruction[10]), imm[5:3] = n (8 encodes as 0),
        // rt = Rdst.
        "TMA" => vec![w(0b1001, 0b010, reg(&toks[1]),
                        ((imm(&toks[3]) & 7) << 3) | (reg(&toks[2]) & 7))],
        // TMAG Rsrc, Rdst, #n : the same, from GLOBAL memory (Rsrc 16-byte
        // aligned). rd field 0b011.
        "TMAG" => vec![w(0b1001, 0b011, reg(&toks[1]),
                        ((imm(&toks[3]) & 7) << 3) | (reg(&toks[2]) & 7))],
        // GPAGE Rs : this lane's global addresses (LDG, STG, TMAG) become
        // Rs * 65536 + register, so a kernel reaches all 8 MB. Page 0 at the
        // start of a block. ADDB opcode, rd field 0b001.
        "GPAGE" => vec![w(0b1001, 0b001, reg(&toks[1]), 0)],
        // STR Rdata,[Raddr]  ->  addr in [8:6], data in [2:0]
        "STR" => vec![w(0b1011, 0, reg(&toks[2]), reg(&toks[1]) & 7)],
        // STS Rt,[Rs] : shared halfword at byte address Rs = Rt. STR with the
        // (unused) rd field = 1.
        "STS" => vec![w(0b1011, 1, reg(&toks[2]), reg(&toks[1]) & 7)],
        // STG Rt,[Rs] : global halfword at byte address Rs = Rt (write-through
        // L1, posted). STR with rd field = 2.
        "STG" => vec![w(0b1011, 2, reg(&toks[2]), reg(&toks[1]) & 7)],
        "RET" => vec![0xF000],
        // SYNC: RET opcode with bit 0 set -> decoder raises decoded_sync, which
        // pops the warp's reconvergence stack (run the other side of a divergent
        // branch). No new opcode needed.
        "SYNC" => vec![0xF001],
        // BAR: block-wide barrier. Every warp of the block parks here until
        // all live warps have arrived (CUDA __syncthreads). RET with bit 1.
        "BAR" => vec![0xF002],
        // TMAWAIT: park until every TMA this core issued has landed.
        "TMAWAIT" => vec![0xF004],
        // SWAIT: park until this core's SMV has finished.
        "SWAIT" => vec![0xF010],
        // CBAR: barrier across both blocks of a cluster pair (BAR outside one).
        "CBAR" => vec![0xF008],

        // ---- FC-MAC + argmax coprocessor (opcode 0000, sub-fn in [5:4]) ----
        "FRST" => vec![0x0000],                                   // [5:4]=00 reset engine
        "FMAC" => vec![w(0b0000, 0, reg(&toks[1]), 0b010_000 | (reg(&toks[2]) & 7))], // [5:4]=01
        "FARG" => vec![w(0b0000, 0, 0, 0b100_000)],               // [5:4]=10 finalize digit
        // FOUT Rd,#t : finalize a HIDDEN neuron -> rd = clamp(acc >>> (8+t), 0, 255),
        // then clear acc. Requantize + saturate + ReLU in one instruction. Shares
        // the FARG slot; bit 3 picks FOUT over FARG. t is 0..7, so the effective
        // shift is 8..15 — which covers any layer with >= 2 taps (below that the
        // accumulator cannot exceed 16 bits anyway).
        "FOUT" => vec![w(0b0000, reg(&toks[1]), 0,
                          0b101_000 | (toks.get(2).map_or(0, |t| imm(t) & 7)))],
        "FBEST" => vec![w(0b0000, reg(&toks[1]), 0, 0b110_000)],  // [5:4]=11 rd <- best_idx
        // FACC Rd,#n : rd <- byte n (0..3) of the raw 32-bit FC accumulator.
        // Shares the [5:4]=11 readback slot with FBEST; bit 3 picks acc over
        // best_idx, bits [1:0] pick the byte. A hidden layer reads its dot
        // product out this way, then requantizes it in software.
        "FACC" => vec![w(0b0000, reg(&toks[1]), 0,
                          0b111_000 | toks.get(2).map_or(0, |t| imm(t) & 0b11))],

        // ---- MAX Rd,Ra,Rb  (pseudo): Rd = max(Ra,Rb) ----
        // ADDI Rd,Ra,#0 ; CMP Rb,Ra ; BRn skip ; ADDI Rd,Rb,#0 ; skip:
        "MAX" => {
            let (rd, ra, rb) = (reg(&toks[1]), reg(&toks[2]), reg(&toks[3]));
            let skip = pc + 4;
            vec![
                w(0b0101, rd, ra, 0),                       // Rd = Ra + 0
                w(0b0011, 0, rb, ra),                       // CMP Rb,Ra  (N if Rb<Ra)
                (0b1000 << 12) | (0b100 << 9) | (skip & 0xff), // BRn skip (Ra is max)
                w(0b0101, rd, rb, 0),                       // Rd = Rb + 0
            ]
        }

        other => {
            eprintln!("Unknown instruction: {}", other);
            vec![]
        }
    }
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let in_path = args.get(1).map(String::as_str).unwrap_or("test_kernel.asm");
    let out_path = args.get(2).map(String::as_str).unwrap_or("kernel.hex");

    let reader = BufReader::new(File::open(in_path)?);
    let raw: Vec<String> = reader.lines().collect::<Result<_, _>>()?;

    // Parse into (label, tokens) per non-empty line.
    let mut parsed: Vec<(Option<String>, Vec<String>)> = Vec::new();
    for line in &raw {
        let c = clean(line);
        if c.is_empty() {
            continue;
        }
        let (label, toks) = split_label(&c);
        // Skip lines that are only a label with no instruction (still record label).
        parsed.push((label, toks));
    }

    // Pass 1: assign addresses + collect labels.
    let mut labels: HashMap<String, u16> = HashMap::new();
    let mut pc: u16 = 0;
    for (label, toks) in &parsed {
        if let Some(l) = label {
            if !l.is_empty() {
                labels.insert(l.clone(), pc);
            }
        }
        if !toks.is_empty() {
            pc += word_count(&toks[0]);
        }
    }

    // Pass 2: encode.
    let mut out = File::create(out_path)?;
    println!("{:<24} | {:<16} | {}", "Assembly", "Binary", "Hex");
    println!("{:-<52}", "");
    let mut pc: u16 = 0;
    for (_label, toks) in &parsed {
        if toks.is_empty() {
            continue;
        }
        let words = encode(toks, pc, &labels);
        for word in words {
            writeln!(out, "{:04X}", word)?;
            println!(
                "{:<24} | {:016b} | {:04X}",
                toks.join(" "),
                word,
                word
            );
            pc += 1;
        }
    }
    println!("{:-<52}", "");
    println!("Wrote {} ({} words) to {}", in_path, pc, out_path);
    Ok(())
}
