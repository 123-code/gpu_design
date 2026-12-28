// The kernel of every launch llm.py makes: block b runs the chain of streaming
// commands whose address the host left in data memory at 2 + 2*b, and ends
// when the last one is done.
        BID  R1
        ADD  R1, R1, R1
        ADDI R1, R1, #2
        LDR  R2, [R1]            // low byte
        ADDI R1, R1, #1
        LDR  R3, [R1]            // high byte
        MOV  R4, #8
        SHL  R3, R3, R4
        ADD  R2, R2, R3
        SMV  R2
        SWAIT
        RET
