#!/usr/bin/env python3
"""Load an arbitrary kernel onto the GPU over UART, run it, read the reply.

  python3 send_kernel.py <kernel.hex> [d0,d1,d2,...] [--load ADDR FILE]... [--seg K.hex]... [--read N] [--port DEV]

Streams the header-driven frame the current data_pipeline DMA expects (same
protocol as test/tb_loadrun.sv):

    header : instr_size (16-bit WORDS, LE; bits 15:9 = gridDim) | data_size (bytes, LE)
    program: each 16-bit word low byte then high byte
    data   : raw payload bytes (broadcast into BOTH cores' memory)

--load puts a file (hex bytes if it is named *.hex, else raw) at a byte address
of the 8 MB global memory before the kernel starts, in as many load-only frames
as it needs:

    header : 511 (LE16) | data_size, bit 15 = global memory (LE16) | address (LE24)
    data   : raw payload bytes; nothing starts, and the next frame may follow

--seg runs a kernel that graph_compiler split into segments (NAME.hex, then
NAME.seg1.hex, ...): each segment but the last ends by emitting one byte, its
number, from every block of the launch. The DMA ignores the UART while the GPU
runs, so the next segment goes out only once those bytes are in, as a run frame
with no payload: the data memories keep what the last segment left there.

The DMA loads the program into instruction RAM and the data into memory, then
starts the GPU. Each core emits whatever the kernel frames (the demo convention
is [len][bytes...]); we print the raw reply bytes, core 0 then core 1.

macOS note: FTDI baud must be set with the IOSSIOSPEED ioctl — stty/termios
silently leave the port at 9600 (lifted from send_mnist.py).
"""
import os, termios, time, select, fcntl, struct, sys

PORT = "/dev/cu.usbserial-20250303171"   # higher-numbered port = FTDI iface 1 = UART
IOSS = 0x80045402
BAUD = 115200


def load_hex(path):
    words = []
    for line in open(path):
        s = line.split("//")[0].split(";")[0].strip()
        if s:
            words.append(int(s, 16) & 0xFFFF)
    return words


def load_bytes(path):
    """A payload file: one hex byte per token if named *.hex (what $readmemh
    reads), raw bytes otherwise."""
    if path.endswith(".hex"):
        return bytes(int(t, 16) & 0xFF for t in open(path).read().split())
    return open(path, "rb").read()


def load_frames(addr, data, to_global=True, chunk=8192):
    """Load-only frames: put `data` at byte address `addr` of global memory (or
    of both cores' data memories) without starting the GPU."""
    limit = 1 << 23 if to_global else 1 << 13
    assert 0 <= addr and addr + len(data) <= limit, "load runs past the end of the memory"
    assert 0 < chunk < 1 << 14
    out = bytearray()
    for i in range(0, len(data), chunk):
        part = data[i:i + chunk]
        out += struct.pack("<HH", 511, len(part) | (0x8000 if to_global else 0))
        out += (addr + i).to_bytes(3, "little") + part
    return bytes(out)


def run_frame(prog, data=b"", grid=0, to_global=False, cluster=False):
    """One launch: program, payload, go."""
    assert len(prog) <= 256 and 0 <= grid <= 127 and len(data) < 1 << 14
    # header word 0: instr_size in bits [8:0], gridDim in bits [15:9]
    # header word 1: data_size, bit 15 = payload to global memory,
    # bit 14 = cluster launch
    out = bytearray(struct.pack("<HH", len(prog) | (grid << 9),
                                len(data) | (0x8000 if to_global else 0) | (0x4000 if cluster else 0)))
    for w in prog:                                  # program: low byte then high byte
        out += bytes([w & 0xFF, (w >> 8) & 0xFF])
    return bytes(out + data)


def main():
    args = [a for a in sys.argv[1:]]
    read_n = 16
    port = PORT
    data_hex = None   # optional: read the data payload from a hex-byte file
    pad = 0           # optional: extra zero bytes to absorb the DMA final-byte drop
    grid = 0          # optional: gridDim (blocks in the launch); 0 = one block per core
    to_global = False # optional: payload goes to global memory (SDRAM), not data memory
    cluster = False   # optional: cluster launch (blocks 2k, 2k+1 co-scheduled as pairs)
    loads = []        # optional: (global byte address, file) to send before the launch
    segs = []         # optional: further segments of a split kernel, run in turn
    # pull options
    rest = []
    i = 0
    while i < len(args):
        if args[i] == "--read":
            read_n = int(args[i + 1]); i += 2
        elif args[i] == "--port":
            port = args[i + 1]; i += 2
        elif args[i] == "--data-hex":
            data_hex = args[i + 1]; i += 2
        elif args[i] == "--pad":
            pad = int(args[i + 1]); i += 2
        elif args[i] == "--grid":
            grid = int(args[i + 1]); i += 2
        elif args[i] == "--global":
            to_global = True; i += 1
        elif args[i] == "--cluster":
            cluster = True; i += 1
        elif args[i] == "--load":
            loads.append((int(args[i + 1], 0), args[i + 2])); i += 3
        elif args[i] == "--seg":
            segs.append(args[i + 1]); i += 2
        else:
            rest.append(args[i]); i += 1

    if not rest:
        print("usage: send_kernel.py <kernel.hex> [d0,d1,...] [--data-hex F] [--pad N] [--grid N] [--global] [--cluster] [--load ADDR FILE]... [--seg K.hex]... [--read N] [--port DEV]")
        sys.exit(2)

    kernel = rest[0]
    if data_hex:
        data = load_bytes(data_hex) + bytes(pad)
    else:
        data = bytes(int(x, 0) & 0xFF for x in rest[1].split(",")) if len(rest) > 1 and rest[1] else b""

    prog = load_hex(kernel)
    frame = b""
    for addr, path in loads:
        part = load_bytes(path)
        frame += load_frames(addr, part)
        print(f"load {os.path.basename(path)}: {len(part)} bytes -> global {addr:#x}")
    frame += run_frame(prog, data, grid, to_global, cluster)

    print(f"kernel {os.path.basename(kernel)}: {len(prog)} words, {len(data)} data bytes "
          f"-> {len(frame)} frame bytes on {port}")
    seg_progs = [load_hex(f) for f in segs]
    for f, p in zip(segs, seg_progs):
        print(f"  then {os.path.basename(f)}: {len(p)} words")
    blocks = grid or 2                               # gridDim 0 = one block per core

    fd = os.open(port, os.O_RDWR | os.O_NOCTTY)
    attr = termios.tcgetattr(fd); attr[0] = 0; attr[1] = 0; attr[3] = 0
    attr[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attr[6][termios.VMIN] = 0; attr[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attr)
    fcntl.ioctl(fd, IOSS, struct.pack('I', BAUD))
    termios.tcflush(fd, termios.TCIOFLUSH)

    def send(frame):
        for j in range(0, len(frame), 64):          # no host flow control; FPGA RX always ready
            os.write(fd, frame[j:j + 64]); time.sleep(0.002)

    def read(n, wait):
        buf = b""; end = time.time() + wait
        while time.time() < end and len(buf) < n:
            r, _, _ = select.select([fd], [], [], 0.5)
            if r:
                d = os.read(fd, n - len(buf))
                if d:
                    buf += d; end = time.time() + 0.5   # extend a bit after each chunk
        return buf

    send(frame)
    for k, p in enumerate(seg_progs):
        marks = read(blocks, 10)
        if marks != bytes([k] * blocks):
            print(f"segment {k} ended with {marks.hex(' ') or 'nothing'}, expected {blocks} x {k:02x}: stopping")
            os.close(fd)
            sys.exit(1)
        send(run_frame(p, b"", grid, False, cluster))

    buf = read(read_n, 5)
    os.close(fd)

    print(f"reply ({len(buf)} bytes): " + " ".join(f"{b:02x}" for b in buf))
    print(f"           decimal     : " + " ".join(f"{b:>3d}" for b in buf))


if __name__ == "__main__":
    main()
