// tiny-gpu ML compiler: a quantized graph -> (data image, kernel, expected output).
//
//   models/*.json  --[lower]-->  legalize + fuse (Linear/Conv2d + Relu, MaxPool2d, Flatten)
//                  --[plan]-->  byte image the host DMAs to address 0
//                  --[codegen]->  tiny-gpu assembly
//                  --[eval]---->  the bytes the hardware must emit
//
// The point of this file is that all three come from the SAME Model value. The
// old flow had a Python script choose a memory layout and a hand-written J++
// loop re-implement that choice independently; when they drifted the model
// silently predicted nonsense. Here the planner assigns every address and the
// code generator asks the planner for them, so they cannot disagree.
//
// Usage: cargo run --bin graph_compiler -- [models/foo.json] [--tc | --stream] [--rom-words N]
//
//   --tc  lower every Linear onto the tensor core (MMA kind u8: int8 weights x
//         uint8 activations) instead of FMAC loops: TMA stages a 4x4 weight
//         tile and 4 activations into shared memory, MMA accumulates into TMEM,
//         TLDQ does the requantize + ReLU on the way out (same math as FOUT,
//         so eval() is unchanged and the output must match bit for bit).
//         Needs a 1-warp launch (as fc_mac already does).
//
//   --stream  leave the Linear weights in global memory and let the streaming
//         engine (SMV, src/stream_engine.sv) run them from there: int4 where a
//         layer's weights all fit in -8..7, int8 otherwise. The 8 KB data
//         memory then holds activations only. Also writes
//         build/NAME.weights.hex, which the host loads at global address
//         WEIGHTS_AT before the launch (send_kernel.py --load).
//
// Segments. A kernel longer than the 256-word instruction memory is cut at
// layer boundaries into segments, NAME.asm then NAME.seg1.asm ..., that the
// host launches one after another, with the data image only in the first; see
// split_segments() below. --rom-words N splits as if the memory held N words (tests).
//
// Several users. If the input tensor holds 2 to 8 times as many values as
// its shape says, they are that many separate inputs, back to back. Every
// weight is then read once and used for all of them: --tc multiplies a weight
// tile by one column of activations per user, --stream feeds each word off the
// SDRAM to all users at once. The reply is one frame per user, in order.
//
// Two cores. The launch runs one block on each core, and both data memories
// get the same image. Where it pays, core 1 serves the second half of the
// users (see choose_cores): it copies their inputs over core 0's, then runs the
// same program on them, and its frames follow core 0's on the wire. Otherwise
// core 1 stops at once rather than compute core 0's answer a second time.

use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs;

// ---- hardware limits the compiler is required to respect ----
const ROM_WORDS: usize = 256; // program_memory.sv DEPTH (branch targets are 8-bit)
const MMIO_TX: usize = 63;    // lsu.sv: a STR to this address is the UART, not memory
const IMM_MAX: usize = 63;    // ADDI / MOV immediates are 6-bit unsigned
const MAX_USERS: usize = 4;   // tensor-core columns; stream_engine.sv USERS
const STREAM_IN: usize = 2048;  // stream_engine.sv: inputs per command
const STREAM_OUT: usize = 512;  // ... and outputs (longer layers are split)
const GLOBAL_BYTES: usize = 1 << 23;
/// Where the host loads the weights of a --stream build: page 1 of global
/// memory, which leaves page 0 to kernels that never set a page (GPAGE).
const WEIGHTS_AT: usize = 1 << 16;
/// Shared-memory halfword that keeps the user number while the layers that run
/// once per user have every register.
const USER_AT: usize = 32;
/// ... and the one that keeps where this block's reply frames end, when the
/// two cores serve different numbers of users.
const END_AT: usize = 34;
/// A two-core build puts the inputs here, past the memory-mapped UART at 63:
/// core 1 writes over them, and a store to 63 would go out on the wire.
const SPLIT_AT: usize = 64;
/// Bytes between core 0's inputs and core 1's: the copy may run up to
/// blockDim - 1 bytes past the end (every lane loops the same number of times).
const SPLIT_GAP: usize = 32;

/// What runs the Linear layers.
#[derive(Clone, Copy, PartialEq)]
enum Mode { Fmac, Tc, Stream }

/// Several users' vectors in one buffer are interleaved 4 values at a time:
/// values 0..3 of user 0, of user 1, ..., then 4..7 of user 0. One TMA then
/// stages a whole tensor-core operand, and the streaming engine writes its
/// outputs this way. With one user it is a plain vector.
fn slot(users: usize, u: usize, i: usize) -> usize {
    i / 4 * 4 * users + 4 * u + i % 4
}
/// Bytes such a buffer takes for `n` values per user.
fn slots(users: usize, n: usize) -> usize {
    (n + 3) / 4 * 4 * users
}

// ---- graph IR (what the frontend writes) --------------------------------

#[derive(Deserialize)]
struct Tensor {
    shape: Vec<usize>,
    /// Present for constants (weights) and the graph input; absent for activations.
    #[serde(default)]
    data: Option<Vec<i32>>,
}

#[derive(Deserialize, Default)]
struct Attrs {
    #[serde(default)]
    shift: u32,
    #[serde(default)]
    kernel_size: Option<usize>,
    #[serde(default)]
    stride: Option<usize>,
    #[serde(default)]
    padding: Option<usize>,
}

#[derive(Deserialize)]
struct Node {
    op: String,
    #[serde(default)]
    name: Option<String>,
    inputs: Vec<String>,
    output: String,
    #[serde(default)]
    attrs: Attrs,
}

#[derive(Deserialize)]
struct Graph {
    model_name: String,
    memory_budget_bytes: usize,
    tensors: BTreeMap<String, Tensor>,
    nodes: Vec<Node>,
}

// ---- lowered model (what codegen consumes) -------------------------------

#[derive(Clone)]
enum Kind {
    /// Linear (+ Relu). Row-major: weights[m*in_f + k] is output m's weight on input k.
    Dense { in_f: usize, out_f: usize, shift: u32, weights: Vec<i32> },
    /// Conv2d 1->cout, KxK, stride 1, no padding (+ Relu).
    /// weights[m*k*k + ky*k + kx]; output is [cout, h-k+1, w-k+1], channel-major.
    Conv { h: usize, w: usize, cout: usize, k: usize, shift: u32, weights: Vec<i32> },
    /// MaxPool2d kxk, stride k, over [c, h, w]; output [c, h/k, w/k].
    Pool { c: usize, h: usize, w: usize, k: usize },
}

#[derive(Clone)]
struct Layer {
    name: String,
    kind: Kind,
}

impl Layer {
    fn out_len(&self) -> usize {
        match &self.kind {
            Kind::Dense { out_f, .. } => *out_f,
            Kind::Conv { h, w, cout, k, .. } => cout * (h - k + 1) * (w - k + 1),
            Kind::Pool { c, h, w, k } => c * (h / k) * (w / k),
        }
    }
    fn is_dense(&self) -> bool {
        matches!(self.kind, Kind::Dense { .. })
    }
    fn weights(&self) -> &[i32] {
        match &self.kind {
            Kind::Dense { weights, .. } | Kind::Conv { weights, .. } => weights,
            Kind::Pool { .. } => &[],
        }
    }
}

#[derive(Clone)]
struct Model {
    model_name: String,
    memory_budget_bytes: usize,
    /// One input vector per user, back to back.
    input: Vec<u8>,
    users: usize,
    layers: Vec<Layer>,
}

impl Model {
    fn in_len(&self) -> usize {
        self.input.len() / self.users
    }
    /// With several users, how many layers (the Conv / MaxPool ones, always
    /// first) keep the users apart and have to run once for each.
    fn per_user(&self) -> usize {
        if self.users == 1 { return 0; }
        self.layers.iter().position(Layer::is_dense).unwrap_or(self.layers.len())
    }
}

/// Legalize + fuse. The graph must be a chain ending in Argmax, over
///   Conv2d -> Relu | MaxPool2d | Flatten | Linear -> (Relu | <Argmax>)
/// Every Conv2d and Linear is fused with its Relu into FMAC loops + FOUT, because
/// FOUT is the only way the hardware can read a neuron back.
fn lower(g: Graph) -> Result<Model, String> {
    const LEGAL: [&str; 6] = ["Linear", "Conv2d", "MaxPool2d", "Flatten", "Relu", "Argmax"];
    for n in &g.nodes {
        if !LEGAL.contains(&n.op.as_str()) {
            return Err(format!("unsupported op '{}' (output {}): legal ops are {}", n.op, n.output, LEGAL.join(", ")));
        }
    }
    let tensor = |name: &str| g.tensors.get(name).ok_or_else(|| format!("undefined tensor {}", name));

    let first = g.nodes.first().ok_or("empty graph")?;
    let x0 = first.inputs.first().ok_or("first node has no input")?;
    let x0t = tensor(x0)?;
    let input: Vec<u8> = x0t.data.as_ref()
        .ok_or_else(|| format!("graph input {} has no data", x0))?
        .iter().map(|&v| u8::try_from(v).map_err(|_| format!("input {}: value {} is not u8", x0, v)))
        .collect::<Result<_, _>>()?;
    let one: usize = x0t.shape.iter().product();
    let users = if one > 0 { input.len() / one } else { 0 };
    if !(1..=2 * MAX_USERS).contains(&users) || users * one != input.len() {
        return Err(format!("input {}: {} data bytes are not 1 to {} inputs of shape {:?}",
                           x0, input.len(), 2 * MAX_USERS, x0t.shape));
    }

    let mut layers = Vec::new();
    let (mut cur, mut shape) = (x0.clone(), x0t.shape.clone());
    let mut it = g.nodes.iter().peekable();
    while let Some(n) = it.next() {
        if n.inputs.first() != Some(&cur) {
            return Err(format!("{} {}: input {:?} is not the previous output {} (only chains are supported)",
                               n.op, n.output, n.inputs.first(), cur));
        }
        let name = n.name.clone().unwrap_or_else(|| n.output.clone());
        let weight = |n: &Node| -> Result<(&Tensor, Vec<i32>), String> {
            match n.inputs.as_slice() {
                [_, w] => {
                    let wt = tensor(w)?;
                    Ok((wt, wt.data.clone().ok_or_else(|| format!("weight {} has no data", w))?))
                }
                _ => Err(format!("{} {}: expected [x, w] (bias is not supported by the hardware)", n.op, n.output)),
            }
        };
        // FOUT always clamps at 0, so a Linear/Conv2d only lowers when its
        // consumer is Relu (exact) or, for Linear, Argmax (see below).
        let next = it.peek().map(|m| (m.op.clone(), m.inputs == [n.output.clone()], m.output.clone()));
        match n.op.as_str() {
            "Linear" => {
                let (wt, data) = weight(n)?;
                let (out_f, in_f) = match wt.shape.as_slice() {
                    [o, i] => (*o, *i),
                    s => return Err(format!("weight {}: shape {:?}, expected [out, in]", n.inputs[1], s)),
                };
                if shape.len() != 1 || shape[0] != in_f {
                    return Err(format!("Linear {}: weight {} expects [{}], got {:?} (insert Flatten)", n.output, n.inputs[1], in_f, shape));
                }
                cur = match next {
                    Some((op, true, out)) if op == "Relu" => { it.next(); out }
                    // ponytail: Linear->Argmax lowers through FOUT's ReLU clamp too, so
                    // negative logits tie at 0 and argmax picks the first. Exact fix = FACC
                    // 32-bit compare, if calibration shows the clamp costs accuracy.
                    Some((op, true, _)) if op == "Argmax" => n.output.clone(),
                    _ => return Err(format!("Linear {} is not followed by Relu or Argmax: a bare Linear has no lowering", n.output)),
                };
                layers.push(Layer { name, kind: Kind::Dense { in_f, out_f, shift: n.attrs.shift, weights: data } });
                shape = vec![out_f];
            }
            "Conv2d" => {
                let (wt, data) = weight(n)?;
                let (cout, cin, k) = match wt.shape.as_slice() {
                    [o, i, kh, kw] if kh == kw => (*o, *i, *kh),
                    s => return Err(format!("Conv2d {}: weight shape {:?}, expected square [out, in, k, k]", n.output, s)),
                };
                let (h, w) = match shape.as_slice() {
                    [1, h, w] => (*h, *w),
                    s => return Err(format!("Conv2d {}: input shape {:?}, expected [1, h, w]", n.output, s)),
                };
                // ponytail: one input channel only (a first-layer conv). Conv after conv
                // needs a plane-skip in the tap walk; add it when a model needs it.
                if cin != 1 {
                    return Err(format!("Conv2d {}: in_channels = {} (only 1 is supported)", n.output, cin));
                }
                if n.attrs.stride.unwrap_or(1) != 1 || n.attrs.padding.unwrap_or(0) != 0 {
                    return Err(format!("Conv2d {}: only stride 1, padding 0 are supported", n.output));
                }
                if k > h || k > w {
                    return Err(format!("Conv2d {}: kernel {} larger than input {}x{}", n.output, k, h, w));
                }
                cur = match next {
                    Some((op, true, out)) if op == "Relu" => { it.next(); out }
                    _ => return Err(format!("Conv2d {} is not followed by Relu: a bare Conv2d has no lowering", n.output)),
                };
                layers.push(Layer { name, kind: Kind::Conv { h, w, cout, k, shift: n.attrs.shift, weights: data } });
                shape = vec![cout, h - k + 1, w - k + 1];
            }
            "MaxPool2d" => {
                let k = n.attrs.kernel_size.ok_or_else(|| format!("MaxPool2d {}: missing kernel_size", n.output))?;
                if n.attrs.stride.unwrap_or(k) != k || n.attrs.padding.unwrap_or(0) != 0 {
                    return Err(format!("MaxPool2d {}: only stride = kernel_size, padding 0 are supported", n.output));
                }
                let (c, h, w) = match shape.as_slice() {
                    [c, h, w] if k >= 1 && *h >= k && *w >= k => (*c, *h, *w),
                    s => return Err(format!("MaxPool2d {}: input shape {:?} cannot take a {}x{} window", n.output, s, k, k)),
                };
                layers.push(Layer { name, kind: Kind::Pool { c, h, w, k } });
                shape = vec![c, h / k, w / k];
                cur = n.output.clone();
            }
            "Flatten" => {
                // no code: the buffer is already contiguous, channel-major, row-major
                shape = vec![shape.iter().product()];
                cur = n.output.clone();
            }
            "Argmax" => {
                if it.peek().is_some() {
                    return Err(format!("Argmax {} must be the last node", n.output));
                }
                if layers.is_empty() {
                    return Err("Argmax with no layer before it".into());
                }
                return Ok(Model { model_name: g.model_name, memory_budget_bytes: g.memory_budget_bytes, input, users, layers });
            }
            _ => return Err(format!("Relu {} does not follow a Linear or Conv2d", n.output)),
        }
    }
    Err("graph does not end in Argmax (the epilogue emits scores + argmax)".into())
}

/// Where every tensor lives, and the bytes the host must load.
struct Plan {
    /// xin[i] = where layer i reads its input; one more entry for the epilogue.
    xin: Vec<usize>,
    /// xout[i] = layer i's output buffer. Usually xin[i + 1]; not where the
    /// users come together (Model::per_user), which takes a copy.
    xout: Vec<usize>,
    /// w[i] = layer i's weight block (unused for weightless layers). With
    /// --stream a Linear's is a global address.
    w: Vec<usize>,
    /// Bytes to DMA to address 0. Covers the input and all weights; the
    /// activation buffers live past the end and are written by the GPU.
    image: Vec<u8>,
    /// The buffers the GPU's threads write, as (name, start, end).
    written: Vec<(String, usize, usize)>,
    total: usize,
    /// --stream: the first descriptor of the chain, the number of them, and
    /// the bytes the host loads at WEIGHTS_AT.
    desc: usize,
    n_desc: usize,
    global: Vec<u8>,
    /// Where the input region starts (0, or SPLIT_AT in a two-core build),
    /// its length, and where core 1's users' inputs start (two-core builds).
    in_at: usize,
    in_bytes: usize,
    b_at: usize,
}

/// Core 1's share of a two-core build: its users' inputs, padded with zero
/// users to as many as core 0 has (it runs the same program).
struct Split {
    input: Vec<u8>,
}

/// How many users each core serves, (core 0, core 1). Both run one program,
/// so core 0 never has fewer. A second core pays when one alone cannot hold
/// the users (more than 4, or more than 1 with FMAC loops), and when the model
/// starts with Conv / MaxPool layers, which run once per user. It does not
/// for --stream (the cores share one engine, so each weight would be read
/// twice) or for a tensor-core model of Linears alone (one pass already serves
/// up to 4 users).
fn choose_cores(m: &Model, mode: Mode) -> Result<(usize, usize), String> {
    let u = m.users;
    let per_user_first = !m.layers.first().is_some_and(Layer::is_dense);
    match mode {
        Mode::Stream if u > MAX_USERS => Err(format!(
            "{} inputs: --stream serves at most {} (the two cores share one streaming engine)", u, MAX_USERS)),
        Mode::Stream => Ok((u, 0)),
        _ if u == 1 => Ok((1, 0)),
        _ if u > MAX_USERS || mode == Mode::Fmac || per_user_first => Ok(((u + 1) / 2, u / 2)),
        _ => Ok((u, 0)),
    }
}

/// Bytes a layer's output buffer occupies. A tensor-core Linear writes whole
/// 4-neuron groups, and every lane stores (lanes past the 4-row tile store 0
/// a few bytes on), so it gets the rounded-up size plus 8 bytes of slack.
/// (Those zeros land on the next user's or next group's values, which are
/// stored after them.)
fn buf_len(l: &Layer, mode: Mode, users: usize) -> usize {
    match &l.kind {
        Kind::Dense { out_f, .. } if mode == Mode::Tc => slots(users, *out_f) + 8,
        Kind::Dense { out_f, .. } if mode == Mode::Stream => slots(users, *out_f),
        _ => l.out_len(),
    }
}

/// Zero bytes after layer i's output that whatever reads it will touch: a
/// tensor-core Linear fetches activations 4 at a time, and so does the copy
/// that interleaves the users, so an output whose length is not a multiple of
/// 4 is over-read by up to 3 bytes. Those bytes meet zero weights, so their
/// value never matters on hardware, but they must be defined (in simulation
/// X * 0 is X). A tensor-core Linear's own output is already written in whole
/// groups of 4, so only other producers need it. (The streaming engine ignores
/// what lies past n_in by itself.)
fn pad(m: &Model, i: usize, mode: Mode) -> usize {
    let dense = |i: usize| m.layers.get(i).is_some_and(Layer::is_dense);
    let read_by_4 = (mode == Mode::Tc && dense(i + 1)) || i + 1 == m.per_user();
    let written_by_4 = mode == Mode::Tc && dense(i);
    if read_by_4 && !written_by_4 { (4 - m.layers[i].out_len() % 4) % 4 } else { 0 }
}

/// One Linear for the streaming engine: its weights in the order the SDRAM
/// stream delivers them (16-byte bursts; burst t * n_out + o holds output o's
/// weights for input tile t, 32 int4 or 16 int8), appended to `global`, and
/// its descriptors. A layer with more than STREAM_OUT outputs takes several.
/// `x_stride` 0 = interleaved users.
fn stream_layer(l: &Layer, users: usize, x: usize, x_stride: usize, y: usize,
                global: &mut Vec<u8>, descs: &mut Vec<[u8; 16]>) {
    let Kind::Dense { in_f, out_f, shift, weights } = &l.kind else { unreachable!() };
    let int8 = weights.iter().any(|v| !(-8..=7).contains(v));
    let per = if int8 { 16 } else { 32 };
    for lo in (0..*out_f).step_by(STREAM_OUT) {
        let outs = lo..(lo + STREAM_OUT).min(*out_f);
        let mut d = [0u8; 16];
        d[0..3].copy_from_slice(&(WEIGHTS_AT + global.len()).to_le_bytes()[..3]);
        d[3] = (users - 1) as u8 | (int8 as u8) << 2;           // u8 in, clamp to 0..255
        d[4..6].copy_from_slice(&(*in_f as u16).to_le_bytes());
        d[6..8].copy_from_slice(&(outs.len() as u16).to_le_bytes());
        d[8..10].copy_from_slice(&(x as u16).to_le_bytes());
        d[10..12].copy_from_slice(&((y + slot(users, 0, lo)) as u16).to_le_bytes());
        d[12..14].copy_from_slice(&(x_stride as u16).to_le_bytes());
        d[14] = 8 + *shift as u8;                               // same as FOUT
        descs.push(d);
        for t in (0..*in_f).step_by(per) {
            for o in outs.clone() {
                let w = |k: usize| if t + k < *in_f { weights[o * in_f + t + k] } else { 0 };
                for b in 0..16 {
                    global.push(if int8 { w(b) as u8 } else { (w(2 * b) & 15 | (w(2 * b + 1) & 15) << 4) as u8 });
                }
            }
        }
    }
}

fn plan(m: &Model, mode: Mode, split: Option<&Split>) -> Result<Plan, String> {
    let (n, users, k) = (m.layers.len(), m.users, m.per_user());
    let mut image: Vec<u8> = Vec::new();
    let mut w = Vec::new();

    // Everything the host has to supply goes first, contiguously from address 0,
    // because the DMA writes the payload sequentially starting there.
    let lay = |input: &[u8]| -> Vec<u8> {
        if mode == Mode::Tc && users > 1 && k == 0 {
            // read straight off the image by the tensor core: interleave it here
            let mut v = vec![0; slots(users, m.in_len())];
            for (j, &x) in input.iter().enumerate() {
                v[slot(users, j / m.in_len(), j % m.in_len())] = x;
            }
            v
        } else {
            input.to_vec()
        }
    };
    let in_at = if split.is_some() { SPLIT_AT } else { 0 };
    image.resize(in_at, 0);
    image.extend(lay(&m.input));
    let in_bytes = image.len() - in_at;
    let mut b_at = 0;
    if let Some(s) = split {
        image.resize(image.len() + SPLIT_GAP, 0);
        b_at = image.len();
        image.extend(lay(&s.input));
    }
    for l in &m.layers {
        w.push(image.len());
        let want = match &l.kind {
            Kind::Dense { in_f, out_f, .. } => in_f * out_f,
            Kind::Conv { cout, k, .. } => cout * k * k,
            Kind::Pool { .. } => 0,
        };
        if l.weights().len() != want {
            return Err(format!("layer {}: {} weights, shape needs {}", l.name, l.weights().len(), want));
        }
        for &v in l.weights() {
            if !(-128..=127).contains(&v) {
                return Err(format!("layer {}: weight {} is not int8", l.name, v));
            }
        }
        match &l.kind {
            // tensor core: 4x4 tiles in (neuron block, input block) order, each
            // tile 4 rows of 4 consecutive inputs, zero-padded at the edges
            Kind::Dense { in_f, out_f, weights, .. } if mode == Mode::Tc => {
                let (mb, kb) = ((out_f + 3) / 4, (in_f + 3) / 4);
                for b in 0..mb {
                    for c in 0..kb {
                        for i in 0..4 {
                            for kk in 0..4 {
                                let (o, k) = (4 * b + i, 4 * c + kk);
                                let v = if o < *out_f && k < *in_f { weights[o * in_f + k] } else { 0 };
                                image.push(v as i8 as u8);
                            }
                        }
                    }
                }
            }
            Kind::Dense { in_f, .. } if mode == Mode::Stream => {
                if *in_f > STREAM_IN {
                    return Err(format!("layer {}: {} inputs, a streaming command takes at most {}", l.name, in_f, STREAM_IN));
                }
            }
            _ => image.extend(l.weights().iter().map(|&v| v as i8 as u8)),
        }
    }
    // --stream: one chain of descriptors for all the Linear layers
    let desc = image.len();
    let n_desc = if mode != Mode::Stream { 0 } else {
        m.layers.iter().map(|l| if l.is_dense() { l.out_len().div_ceil(STREAM_OUT) } else { 0 }).sum()
    };
    image.resize(desc + 16 * n_desc, 0);

    // Activation buffers: written by the GPU, never loaded, so they sit after
    // the image and cost nothing on the wire.
    let mut cursor = image.len();
    let mut written = Vec::new();
    if split.is_some() {
        // core 1 copies its users' inputs over these (and a little past them)
        written.push(("block 1's copy of its users' inputs".to_string(), in_at, in_at + in_bytes + SPLIT_GAP));
    }
    let mut alloc = |name: String, len: usize| {
        // a store to MMIO_TX is the UART, not memory: never place a GPU-written buffer over it
        if (cursor..cursor + len).contains(&MMIO_TX) {
            cursor = MMIO_TX + 1;
        }
        let at = cursor;
        cursor += len;
        written.push((name, at, cursor));
        at
    };
    // Layers that run once per user find that user's input, and leave their
    // result, in the same place every time; copies on either side sort it out.
    let mut xin = vec![if k > 0 { alloc("one user's input".into(), m.in_len()) } else { in_at }];
    let mut xout = Vec::new();
    for (i, l) in m.layers.iter().enumerate() {
        let at = alloc(format!("layer {} output", l.name), buf_len(l, mode, users) + pad(m, i, mode));
        xout.push(at);
        xin.push(if i + 1 == k { alloc("all users' features".into(), slots(users, l.out_len())) } else { at });
    }

    let mut global = Vec::new();
    if n_desc > 0 {
        let mut descs = Vec::new();
        for i in (0..n).filter(|&i| m.layers[i].is_dense()) {
            w[i] = WEIGHTS_AT + global.len();
            // the host's inputs are back to back, everything else is interleaved
            let stride = if i == 0 && users > 1 { m.in_len() } else { 0 };
            stream_layer(&m.layers[i], users, xin[i], stride, xout[i], &mut global, &mut descs);
        }
        for d in &mut descs[..n_desc - 1] {
            d[3] |= 0x80;                       // the next descriptor follows
        }
        image[desc..].copy_from_slice(&descs.concat());
        if WEIGHTS_AT + global.len() > GLOBAL_BYTES {
            return Err(format!("out of global memory: {} bytes of weights from address {}", global.len(), WEIGHTS_AT));
        }
    }
    Ok(Plan { xin, xout, w, image, written, total: cursor, desc, n_desc, global, in_at, in_bytes, b_at })
}

/// Reject anything the hardware would execute incorrectly, instead of emitting
/// a program that silently computes the wrong thing.
fn check(m: &Model, p: &Plan, mode: Mode) -> Result<(), String> {
    if p.total > m.memory_budget_bytes {
        return Err(format!(
            "out of memory: model needs {} bytes, main_memory.sv holds {}",
            p.total, m.memory_budget_bytes
        ));
    }
    if m.users > 1 && mode == Mode::Fmac && m.layers.iter().any(Layer::is_dense) {
        return Err(format!("{} inputs on a core: FMAC loops run a Linear for one user at a time (2 users over both cores), use --tc or --stream", m.users));
    }
    for (name, lo, hi) in &p.written {
        // A store to address 63 goes to the UART instead of memory, so no buffer the
        // GPU WRITES may contain it. (Read-only tensors are fine.)
        if (*lo..*hi).contains(&MMIO_TX) {
            return Err(format!("{} spans address {} (the memory-mapped UART)", name, MMIO_TX));
        }
    }
    for l in &m.layers {
        let (shift, taps) = match &l.kind {
            Kind::Dense { in_f, shift, .. } => (*shift, *in_f),
            Kind::Conv { w, k, shift, .. } => {
                // the window walk steps by these as 6-bit immediates
                if w - k + 1 > IMM_MAX || k * k > IMM_MAX {
                    return Err(format!("layer {}: width {} / kernel {} exceed the 6-bit pointer step", l.name, w, k));
                }
                (*shift, k * k)
            }
            Kind::Pool { w, k, .. } => {
                if w - k + 1 > IMM_MAX || *k > IMM_MAX {
                    return Err(format!("layer {}: width {} / kernel {} exceed the 6-bit pointer step", l.name, w, k));
                }
                continue;
            }
        };
        if shift > 7 {
            return Err(format!("layer {}: shift {} exceeds FOUT's 3-bit field", l.name, shift));
        }
        // fc_mac accumulates in 32 bits; prove the worst case cannot wrap.
        let worst = (taps as i64) * 255 * 128;
        if worst > i32::MAX as i64 {
            return Err(format!("layer {}: {} taps can overflow the 32-bit accumulator (worst case {})", l.name, taps, worst));
        }
    }
    let n = m.layers.last().unwrap().out_len();
    if n + 1 > 255 {
        return Err(format!("final layer has {} outputs; the reply length is one byte", n));
    }
    Ok(())
}

// ---- codegen ------------------------------------------------------------

/// Load a constant: one word when it fits the 6-bit MOV immediate, else the
/// 3-word LDI expansion.
fn lit(reg: usize, val: usize) -> String {
    if val <= IMM_MAX {
        format!("    MOV  R{}, #{}", reg, val)
    } else {
        format!("    LDI  R{}, #{}", reg, val)
    }
}

/// reg += val, via one ADDI when it fits, else LDI into `scratch` + ADD.
fn bump(asm: &mut Vec<String>, reg: usize, val: usize, scratch: usize) {
    if val == 0 {
    } else if val <= IMM_MAX {
        asm.push(format!("    ADDI R{}, R{}, #{}", reg, reg, val));
    } else {
        asm.push(lit(scratch, val));
        asm.push(format!("    ADD  R{}, R{}, R{}", reg, reg, scratch));
    }
}

// Register plan, per Dense kernel:
//   R0 weight pointer (walks the whole row-major block, never resets)
//   R1 feature pointer (reset to the layer's input base for each neuron)
//   R2 feature end pointer (input base + K)
//   R3 output pointer
//   R4/R5 scratch: the loaded feature and weight
//   R6 output end pointer
//   R7 the requantized neuron output
fn gen_dense(asm: &mut Vec<String>, i: usize, l: &Layer, p: &Plan) {
    let Kind::Dense { in_f, out_f, shift, .. } = l.kind else { unreachable!() };
    let (xin, xout, wb) = (p.xin[i], p.xout[i], p.w[i]);
    let (outer, inner, done_in, end) = (
        format!("L{}_neuron", i), format!("L{}_tap", i),
        format!("L{}_fire", i), format!("L{}_end", i),
    );

    asm.push(format!("// ---- layer {} : {} -> {} , acc >>> {} , relu ----", l.name, in_f, out_f, 8 + shift));
    asm.push(lit(0, wb));
    asm.push(lit(2, xin + in_f));
    asm.push(lit(3, xout));
    asm.push(lit(6, xout + out_f));

    asm.push(format!("{}:", outer));
    asm.push("    CMP  R3, R6".into());
    asm.push(format!("    BRzp {}", end));          // out_ptr >= out_end -> layer done
    asm.push(lit(1, xin));                          // restart the input vector

    asm.push(format!("{}:", inner));
    asm.push("    CMP  R1, R2".into());
    asm.push(format!("    BRzp {}", done_in));
    asm.push("    LDR  R4, [R1]".into());           // feature
    asm.push("    LDR  R5, [R0]".into());           // weight
    asm.push("    FMAC R4, R5".into());             // acc += feature * weight (32-bit)
    asm.push("    ADDI R1, R1, #1".into());
    asm.push("    ADDI R0, R0, #1".into());
    asm.push(format!("    BR   {}", inner));

    asm.push(format!("{}:", done_in));
    asm.push(format!("    FOUT R7, #{}", shift));   // requantize + saturate + ReLU, clears acc
    asm.push("    STR  R7, [R3]".into());
    asm.push("    ADDI R3, R3, #1".into());
    asm.push(format!("    BR   {}", outer));
    asm.push(format!("{}:", end));
}

// Tensor-core Linear. Shared memory: A tile at 0 (16 B), B at 16, where word u
// holds 4 activations of user u; the words past the last user are zeroed once
// by the prologue. Column u of D is then user u's 4 neurons (and the columns
// past the last user stay 0): one weight tile serves every user.
// Register plan:
//   R0 weight-tile pointer (walks the tiled block, never resets)
//   R1 activation pointer (reset per neuron group)   R2 its end
//   R3 output pointer (neuron group base)            R6 its end
//   R4 = 0 / R5 = 16: shared addresses of A / B      R7 scratch
fn gen_dense_tc(asm: &mut Vec<String>, i: usize, l: &Layer, p: &Plan, users: usize) {
    let Kind::Dense { in_f, out_f, shift, .. } = l.kind else { unreachable!() };
    let (xin, xout, wb) = (p.xin[i], p.xout[i], p.w[i]);
    let (mb, kb) = ((out_f + 3) / 4, (in_f + 3) / 4);
    let lb = |s: &str| format!("L{}_{}", i, s);

    asm.push(format!("// ---- layer {} : {} -> {} on the tensor core (u8 x s8), TLDQ >>> {} ----",
                     l.name, in_f, out_f, 8 + shift));
    asm.push(lit(7, ((8 + shift as usize) << 3) | 4));
    asm.push("    TCFG R7".into());                 // kind u8, readout shift 8+shift
    asm.push("    MOV  R4, #0".into());
    asm.push("    MOV  R5, #16".into());
    asm.push(lit(0, wb));
    asm.push(lit(2, xin + 4 * kb * users));
    asm.push(lit(3, xout));
    asm.push(lit(6, xout + 4 * mb * users));
    asm.push(format!("{}:", lb("group")));
    asm.push("    CMP  R3, R6".into());
    asm.push(format!("    BRzp {}", lb("end")));
    asm.push(lit(1, xin));
    // first input block overwrites D, the rest accumulate
    for acc in [0, 1] {
        if acc == 1 {
            asm.push(format!("{}:", lb("blk")));
            asm.push("    CMP  R1, R2".into());
            asm.push(format!("    BRzp {}", lb("out")));
        }
        // a TMA issued right after an MMA waits (in hardware) until the MMA
        // has fetched its operands, so the copy overlaps the multiply safely
        asm.push("    TMA  R0, R4, #4".into());      // weight tile -> shared A
        asm.push(format!("    TMA  R1, R5, #{}", users)); // 4 activations per user -> shared B
        asm.push("    TMAWAIT".into());
        asm.push(format!("    MMA  R4, R5, #0, #{}", acc));
        asm.push("    ADDI R0, R0, #16".into());
        asm.push(format!("    ADDI R1, R1, #{}", 4 * users));
        if acc == 1 {
            asm.push(format!("    BR   {}", lb("blk")));
        }
    }
    asm.push(format!("{}:", lb("out")));
    for u in 0..users {
        asm.push(format!("    TLDQ R7, #{}", u));   // lane t: user u's neuron group+t, requantized + ReLU
        if u == 0 {
            asm.push("    TID  R4".into());
            asm.push("    ADD  R4, R4, R3".into());
        } else {
            asm.push("    ADDI R4, R4, #4".into());
        }
        asm.push("    STR  R7, [R4]".into());       // each lane stores its own neuron
    }
    asm.push("    MOV  R4, #0".into());
    asm.push(format!("    ADDI R3, R3, #{}", 4 * users));
    asm.push(format!("    BR   {}", lb("group")));
    asm.push(format!("{}:", lb("end")));
}

/// Zero the B columns of every tensor-core Linear that belong to no user
/// (shared-memory words 4+users..7), which are never written afterwards.
fn gen_tc_prologue(asm: &mut Vec<String>, users: usize) {
    if users == 4 { return; }
    asm.push(format!("// ---- tensor-core prologue: zero B columns {}..3 in shared memory ----", users));
    asm.push("    MOV  R7, #0".into());
    asm.push(format!("    MOV  R1, #{}", 16 + 4 * users));
    for _ in 0..2 * (4 - users) {
        asm.push("    STS  R7, [R1]".into());
        asm.push("    ADDI R1, R1, #2".into());
    }
}

/// Zero the padding after every output that needs it (see `pad`). R7 = 0
/// already if the tensor-core prologue ran.
fn gen_pads(asm: &mut Vec<String>, m: &Model, p: &Plan, mode: Mode, mut r7_zero: bool) {
    for (i, l) in m.layers.iter().enumerate() {
        let pad = pad(m, i, mode);
        if pad > 0 {
            asm.push(format!("// zero {} byte(s) of padding after layer {}'s output", pad, l.name));
            if !r7_zero { asm.push("    MOV  R7, #0".into()); r7_zero = true; }
            asm.push(lit(1, p.xout[i] + l.out_len()));
            for b in 0..pad {
                if b > 0 { asm.push("    ADDI R1, R1, #1".into()); }
                asm.push("    STR  R7, [R1]".into());
            }
        }
    }
}

/// All the Linear layers of a --stream build: the descriptors in the image say
/// everything, so this is one instruction and a wait.
fn gen_stream(asm: &mut Vec<String>, p: &Plan) {
    asm.push(format!("// ---- the Linear layers: {} chained command(s), weights streamed from global memory ----", p.n_desc));
    asm.push(lit(0, p.desc));
    asm.push("    SMV  R0".into());
    asm.push("    SWAIT".into());
}

/// Conv and MaxPool layers with several users run once per user. This is the
/// top of that loop: fetch the user's input from the image (they are back to
/// back from address 0) to where the first layer reads it.
fn gen_users_top(asm: &mut Vec<String>, m: &Model, p: &Plan) {
    let n = m.in_len();
    asm.push(format!("// ---- once per user ({}) up to the first Linear; the user number is in shared memory ----", m.users));
    asm.push("    MOV  R0, #0".into());
    asm.push("Luser:".into());
    asm.push(format!("    MOV  R1, #{}", USER_AT));
    asm.push("    STS  R0, [R1]".into());
    asm.push(lit(2, n));
    asm.push("    MUL  R2, R2, R0".into());
    bump(asm, 2, p.in_at, 3);
    asm.push(lit(3, p.xin[0]));
    asm.push(lit(4, p.xin[0] + n));
    asm.push("Luser_in:".into());
    asm.push("    LDR  R5, [R2]".into());
    asm.push("    STR  R5, [R3]".into());
    asm.push("    ADDI R2, R2, #1".into());
    asm.push("    ADDI R3, R3, #1".into());
    asm.push("    CMP  R3, R4".into());
    asm.push("    BRn  Luser_in".into());
}

/// The bottom of that loop: interleave the user's result with the others'.
fn gen_users_bottom(asm: &mut Vec<String>, m: &Model, p: &Plan) {
    let k = m.per_user();
    let src = p.xout[k - 1];
    asm.push("// ---- interleave this user's result with the others', 4 values at a time ----".into());
    asm.push(format!("    MOV  R1, #{}", USER_AT));
    asm.push("    LDS  R0, [R1]".into());
    asm.push(lit(2, src));
    asm.push(lit(4, src + m.layers[k - 1].out_len()));
    asm.push(lit(3, p.xin[k]));
    for _ in 0..4 {
        asm.push("    ADD  R3, R3, R0".into());
    }
    asm.push("Luser_out:".into());
    for _ in 0..4 {
        asm.push("    LDR  R5, [R2]".into());
        asm.push("    STR  R5, [R3]".into());
        asm.push("    ADDI R2, R2, #1".into());
        asm.push("    ADDI R3, R3, #1".into());
    }
    asm.push(format!("    ADDI R3, R3, #{}", 4 * (m.users - 1)));
    asm.push("    CMP  R2, R4".into());
    asm.push("    BRn  Luser_out".into());
    asm.push("    ADDI R0, R0, #1".into());
    asm.push(format!("    MOV  R5, #{}", m.users));
    asm.push("    CMP  R0, R5".into());
    asm.push("    BRn  Luser".into());
}

// Register plan, per Conv kernel (one output pixel = one neuron over a KxK window):
//   R0 this channel's weight base      R1 window top-left pointer (walks the input)
//   R2 input tap pointer               R3 output pointer
//   R4/R5 scratch (pixel, weight)      R6 weight tap pointer
//   R7 end of this output row, in R1 space
// The K*K taps are unrolled at compile time: K is known, and unrolling costs
// fewer words than a tap loop that would need two more registers.
fn gen_conv(asm: &mut Vec<String>, i: usize, l: &Layer, p: &Plan) {
    let Kind::Conv { h, w, cout, k, shift, .. } = l.kind else { unreachable!() };
    let (xin, xout, wb) = (p.xin[i], p.xout[i], p.w[i]);
    let (oh, ow) = (h - k + 1, w - k + 1);
    let lb = |s: &str| format!("L{}_{}", i, s);

    asm.push(format!("// ---- layer {} : conv {}x{} 1 -> {} on {}x{} , acc >>> {} , relu ----",
                     l.name, k, k, cout, h, w, 8 + shift));
    asm.push(lit(0, wb));
    asm.push(lit(3, xout));
    asm.push(format!("{}:", lb("chan")));
    asm.push(lit(5, xout + l.out_len()));
    asm.push("    CMP  R3, R5".into());
    asm.push(format!("    BRzp {}", lb("end")));
    asm.push(lit(1, xin));                          // every channel slides over the same input
    asm.push(format!("{}:", lb("row")));
    asm.push(lit(5, xin + oh * w));
    asm.push("    CMP  R1, R5".into());
    asm.push(format!("    BRzp {}", lb("chan_next")));
    if ow <= IMM_MAX {
        asm.push(format!("    ADDI R7, R1, #{}", ow));
    } else {
        asm.push(lit(7, ow));
        asm.push("    ADD  R7, R7, R1".into());
    }
    asm.push(format!("{}:", lb("pix")));
    asm.push("    CMP  R1, R7".into());
    asm.push(format!("    BRzp {}", lb("row_next")));
    asm.push("    ADDI R2, R1, #0".into());
    asm.push("    ADDI R6, R0, #0".into());
    for ky in 0..k {
        for kx in 0..k {
            asm.push("    LDR  R4, [R2]".into());   // pixel
            asm.push("    LDR  R5, [R6]".into());   // weight
            asm.push("    FMAC R4, R5".into());
            if (ky, kx) != (k - 1, k - 1) {
                asm.push("    ADDI R6, R6, #1".into());
                let step = if kx + 1 < k { 1 } else { w - k + 1 };
                asm.push(format!("    ADDI R2, R2, #{}", step));
            }
        }
    }
    asm.push(format!("    FOUT R4, #{}", shift));   // requantize + saturate + ReLU, clears acc
    asm.push("    STR  R4, [R3]".into());
    asm.push("    ADDI R3, R3, #1".into());
    asm.push("    ADDI R1, R1, #1".into());
    asm.push(format!("    BR   {}", lb("pix")));
    asm.push(format!("{}:", lb("row_next")));
    bump(asm, 1, k - 1, 5);                          // row start + OW -> next row start
    asm.push(format!("    BR   {}", lb("row")));
    asm.push(format!("{}:", lb("chan_next")));
    bump(asm, 0, k * k, 5);                          // next channel's weights
    asm.push(format!("    BR   {}", lb("chan")));
    asm.push(format!("{}:", lb("end")));
}

// Register plan, per MaxPool kernel:
//   R0 end of this channel's output    R1 window top-left pointer (walks the input)
//   R2 tap pointer                     R3 output pointer
//   R4 running max   R5 loaded value   R6 scratch for wide constants
//   R7 end of this output row, in R3 space
fn gen_pool(asm: &mut Vec<String>, i: usize, l: &Layer, p: &Plan) {
    let Kind::Pool { c, h, w, k } = l.kind else { unreachable!() };
    let (xin, xout) = (p.xin[i], p.xout[i]);
    let (oh, ow) = (h / k, w / k);
    let lb = |s: &str| format!("L{}_{}", i, s);

    asm.push(format!("// ---- layer {} : maxpool {}x{} on {}x{}x{} ----", l.name, k, k, c, h, w));
    asm.push(lit(1, xin));
    asm.push(lit(3, xout));
    asm.push(lit(0, xout));
    asm.push(format!("{}:", lb("chan")));
    asm.push(lit(5, xout + l.out_len()));
    asm.push("    CMP  R3, R5".into());
    asm.push(format!("    BRzp {}", lb("end")));
    bump(asm, 0, oh * ow, 6);
    asm.push(format!("{}:", lb("row")));
    asm.push("    CMP  R3, R0".into());
    asm.push(format!("    BRzp {}", lb("chan_next")));
    if ow <= IMM_MAX {
        asm.push(format!("    ADDI R7, R3, #{}", ow));
    } else {
        asm.push(lit(7, ow));
        asm.push("    ADD  R7, R7, R3".into());
    }
    asm.push(format!("{}:", lb("pix")));
    asm.push("    CMP  R3, R7".into());
    asm.push(format!("    BRzp {}", lb("row_next")));
    asm.push("    LDR  R4, [R1]".into());
    asm.push("    ADDI R2, R1, #0".into());
    for t in 1..k * k {
        let step = if t % k != 0 { 1 } else { w - k + 1 };
        asm.push(format!("    ADDI R2, R2, #{}", step));
        asm.push("    LDR  R5, [R2]".into());
        asm.push("    MAX  R4, R4, R5".into());
    }
    asm.push("    STR  R4, [R3]".into());
    asm.push("    ADDI R3, R3, #1".into());
    asm.push(format!("    ADDI R1, R1, #{}", k));
    asm.push(format!("    BR   {}", lb("pix")));
    asm.push(format!("{}:", lb("row_next")));
    bump(asm, 1, k * (w - ow), 6);                  // skip the rest of this window row + k-1 rows
    asm.push(format!("    BR   {}", lb("row")));
    asm.push(format!("{}:", lb("chan_next")));
    bump(asm, 1, (h - k * oh) * w, 6);              // rows the floor division dropped
    asm.push(format!("    BR   {}", lb("chan")));
    asm.push(format!("{}:", lb("end")));
}

/// Emit every score of the last layer, then the argmax, as [len][scores][pred].
/// Emitting the scores (not just the prediction) is what makes the result
/// checkable: a wrong weight changes a score, whereas argmax hides it.
fn gen_epilogue(asm: &mut Vec<String>, m: &Model, p: &Plan, core1_users: Option<usize>) {
    let last = m.layers.len() - 1;
    let (xl, n) = (p.xin[last + 1], m.layers[last].out_len());
    if m.users > 1 {
        return gen_epilogue_users(asm, m.users, xl, n, core1_users);
    }

    asm.push("// ---- emit [len][scores...][argmax] ----".into());
    asm.push(lit(2, MMIO_TX));
    asm.push(lit(3, n + 1));
    asm.push("    STR  R3, [R2]".into());           // frame length
    asm.push(lit(0, xl));
    asm.push(lit(1, xl + n));
    asm.push("    MOV  R4, #0".into());             // best score
    asm.push("    MOV  R5, #0".into());             // best index
    asm.push("    MOV  R6, #0".into());             // current index
    asm.push("Lemit:".into());
    asm.push("    CMP  R0, R1".into());
    asm.push("    BRzp Lemit_done".into());
    asm.push("    LDR  R7, [R0]".into());
    asm.push("    STR  R7, [R2]".into());           // emit this score
    asm.push("    CMP  R7, R4".into());
    asm.push("    BRnz Lemit_next".into());         // skip unless score > best
    asm.push("    ADDI R4, R7, #0".into());
    asm.push("    ADDI R5, R6, #0".into());
    asm.push("Lemit_next:".into());
    asm.push("    ADDI R6, R6, #1".into());
    asm.push("    ADDI R0, R0, #1".into());
    asm.push("    BR   Lemit".into());
    asm.push("Lemit_done:".into());
    asm.push("    STR  R5, [R2]".into());           // the prediction
    asm.push("    RET".into());
    asm.push("    RET  // sacrificial: the UART->DMA loader can drop the last word".into());
}

/// The same frame for each user in turn, off interleaved scores.
///   R0 this user's first score    R1 scores per user    R2 the UART
///   R3 scratch   R4 best score   R5 best index   R6 index   R7 scratch / score
fn gen_epilogue_users(asm: &mut Vec<String>, users: usize, xl: usize, n: usize, core1: Option<usize>) {
    asm.push(format!("// ---- for each of {} users: emit [len][scores...][argmax] ----", users));
    asm.push(lit(2, MMIO_TX));
    asm.push(lit(1, n));
    asm.push(lit(0, xl));
    if let Some(u1) = core1 {
        // block 1's last users are padding: where its frames end goes to shared memory
        asm.push(format!("// block 1 serves {} of them: its frames end sooner", u1));
        asm.push(lit(7, xl + 4 * users));
        asm.push("    BID  R3".into());
        asm.push("    MOV  R4, #0".into());
        asm.push("    CMP  R3, R4".into());
        asm.push("    BRz  Lframes".into());
        asm.push(lit(7, xl + 4 * u1));
        asm.push("Lframes:".into());
        asm.push(format!("    MOV  R3, #{}", END_AT));
        asm.push("    STS  R7, [R3]".into());
    }
    asm.push("Lframe:".into());
    asm.push("    ADDI R7, R1, #1".into());
    asm.push("    STR  R7, [R2]".into());           // frame length
    asm.push("    MOV  R4, #0".into());
    asm.push("    MOV  R5, #0".into());
    asm.push("    MOV  R6, #0".into());
    asm.push("Lemit:".into());
    asm.push("    CMP  R6, R1".into());
    asm.push("    BRzp Lemit_done".into());
    asm.push("    MOV  R3, #2".into());
    asm.push("    SHR  R7, R6, R3".into());         // whole groups of 4 before this score,
    asm.push(format!("    MOV  R3, #{}", 4 * (users - 1)));
    asm.push("    MUL  R7, R7, R3".into());         // each followed by the other users' groups
    asm.push("    ADD  R7, R7, R6".into());
    asm.push("    ADD  R7, R7, R0".into());
    asm.push("    LDR  R7, [R7]".into());
    asm.push("    STR  R7, [R2]".into());           // emit this score
    asm.push("    CMP  R7, R4".into());
    asm.push("    BRnz Lemit_next".into());         // skip unless score > best
    asm.push("    ADDI R4, R7, #0".into());
    asm.push("    ADDI R5, R6, #0".into());
    asm.push("Lemit_next:".into());
    asm.push("    ADDI R6, R6, #1".into());
    asm.push("    BR   Lemit".into());
    asm.push("Lemit_done:".into());
    asm.push("    STR  R5, [R2]".into());           // the prediction
    asm.push("    ADDI R0, R0, #4".into());
    if core1.is_some() {
        asm.push(format!("    MOV  R7, #{}", END_AT));
        asm.push("    LDS  R7, [R7]".into());
    } else {
        asm.push(lit(7, xl + 4 * users));
    }
    asm.push("    CMP  R0, R7".into());
    asm.push("    BRn  Lframe".into());
    asm.push("    RET".into());
    asm.push("    RET  // sacrificial: the UART->DMA loader can drop the last word".into());
}

// ---- two cores ----------------------------------------------------------

/// Core 1 of a two-core build serves the users after core 0's. Both data
/// memories hold the same image, so it first copies its users' inputs (at
/// b_at) over core 0's (at in_at), then runs the same code on them. Every lane
/// copies every blockDim-th byte, and all lanes loop the same number of times
/// (no divergence), so the last pass may write up to blockDim - 1 bytes past
/// the inputs: into the SPLIT_GAP bytes the planner leaves there.
fn gen_split_copy(asm: &mut Vec<String>, p: &Plan) {
    asm.push(format!("// ---- block 1 serves the later users: copy their {} input bytes over block 0's ----", p.in_bytes));
    asm.push("    BID  R0".into());
    asm.push("    MOV  R1, #0".into());
    asm.push("    CMP  R0, R1".into());
    asm.push("    BRz  Lsplit_done".into());
    asm.push("    TID  R1".into());
    asm.push("    BDIM R5".into());
    asm.push(lit(2, p.b_at));
    asm.push("    ADD  R2, R2, R1".into());               // source: core 1's inputs + lane
    bump(asm, 1, p.in_at, 3);                              // destination: core 0's + lane
    asm.push("    MOV  R6, #0".into());                    // bytes covered, the same in every lane
    asm.push(lit(3, p.in_bytes));
    asm.push("Lsplit:".into());
    asm.push("    CMP  R6, R3".into());
    asm.push("    BRzp Lsplit_done".into());
    asm.push("    LDR  R4, [R2]".into());
    asm.push("    STR  R4, [R1]".into());
    asm.push("    ADD  R1, R1, R5".into());
    asm.push("    ADD  R2, R2, R5".into());
    asm.push("    ADD  R6, R6, R5".into());
    asm.push("    BR   Lsplit".into());
    asm.push("Lsplit_done:".into());
}

/// Core 1 has no users (one user, --stream, or a tensor-core pass that serves
/// them all): it stops at the top of every segment instead of computing core
/// 0's answer a second time, after the marker that ends the segment if this is
/// not the last one (the host counts one per block).
fn gen_idle_core1(marker: Option<usize>) -> Vec<String> {
    let mut asm = vec!["// ---- block 1 has no users: stop ----".to_string()];
    asm.push("    BID  R0".into());
    asm.push("    MOV  R1, #0".into());
    asm.push("    CMP  R0, R1".into());
    asm.push("    BRz  Lbusy".into());
    if let Some(k) = marker {
        asm.push(lit(2, MMIO_TX));
        asm.push(lit(3, k));
        asm.push("    STR  R3, [R2]".into());
    }
    asm.push("    RET".into());
    asm.push("Lbusy:".into());
    asm
}

// ---- segments: models whose code does not fit the instruction memory ----
//
// The kernel is cut at layer boundaries into segments that the host launches
// one after another. Nothing has to be carried over but memory: every layer
// sets up its own registers, the data memories keep their contents across
// launches (a run frame with no payload writes none of them), and so does
// shared memory, though each segment with a tensor-core Linear redoes the
// tensor-core prologue rather than rely on that. Every segment but the last
// ends by emitting one byte, its number: the DMA ignores the UART while the
// GPU runs, so the host sends the next segment only once that byte arrives
// (one per block of the launch).

/// A piece of the kernel that has to stay inside one launch.
struct Unit {
    asm: Vec<String>,
    /// has a tensor-core Linear (needs the prologue in its segment)
    tc: bool,
}

/// The end of segment k: emit k, then stop.
fn gen_segment_end(asm: &mut Vec<String>, k: usize) {
    asm.push(format!("// ---- end of segment {}: emit {} so the host sends segment {} ----", k, k, k + 1));
    asm.push(lit(2, MMIO_TX));
    asm.push(lit(3, k));
    asm.push("    STR  R3, [R2]".into());
    asm.push("    RET".into());
    asm.push("    RET  // sacrificial: the UART->DMA loader can drop the last word".into());
}

/// Pack the units into as few segments as fit `rom` words each, in order.
fn split_segments(title: &str, head: Vec<String>, units: Vec<Unit>, tail: Vec<String>, rom: usize,
         tc_prologue: bool, users: usize) -> Result<Vec<Vec<String>>, String> {
    let mut pro = Vec::new();
    if tc_prologue {
        gen_tc_prologue(&mut pro, users);
    }
    let mut end = Vec::new();
    gen_segment_end(&mut end, 63);              // the longest a marker gets
    let (pro_w, end_w, tail_w) = (word_count(&pro), word_count(&end), word_count(&tail));

    let mut segs: Vec<Vec<String>> = Vec::new();
    let mut seg = vec![title.to_string()];
    seg.extend(head);
    let mut has_pro = tc_prologue;              // the head starts with it
    let mut empty = true;                       // no unit in `seg` yet
    let n = units.len();
    for (j, u) in units.into_iter().enumerate() {
        let finish = if j + 1 == n { tail_w } else { end_w };
        let cost = |has_pro: bool| word_count(&u.asm) + if u.tc && !has_pro { pro_w } else { 0 } + finish;
        if !empty && word_count(&seg) + cost(has_pro) > rom {
            let k = segs.len();
            gen_segment_end(&mut seg, k);
            segs.push(seg);
            seg = vec![format!("{} - segment {}", title, k + 1)];
            has_pro = false;
        }
        if u.tc && !has_pro {
            seg.extend(pro.iter().cloned());
            has_pro = true;
        }
        seg.extend(u.asm);
        empty = false;
        if word_count(&seg) + finish > rom {
            return Err(format!("segment {} alone is {} words, more than the {} an instruction memory holds",
                               segs.len(), word_count(&seg) + finish, rom));
        }
    }
    seg.extend(tail);
    segs.push(seg);
    if segs.len() > 64 {
        return Err(format!("{} segments; a marker byte numbers at most 64", segs.len()));
    }
    Ok(segs)
}

/// Words the assembler will emit, so the 256-word ROM limit is a compile error
/// rather than a wrapped branch target at runtime.
fn word_count(asm: &[String]) -> usize {
    asm.iter()
        .filter_map(|l| {
            let t = l.trim();
            if t.is_empty() || t.starts_with("//") || t.ends_with(':') {
                return None;
            }
            let mnem = t.split_whitespace().next().unwrap_or("");
            Some(match mnem {
                "LDI" => 3,
                "MAX" => 4,
                _ => 1,
            })
        })
        .sum()
}

// ---- reference ----------------------------------------------------------

/// FOUT, bit-exact: arithmetic shift, then clamp to 0..255 (fc_mac.sv relu_out).
fn fout(acc: i64, shift: u32) -> u8 {
    (acc >> (8 + shift)).clamp(0, 255) as u8
}

/// Bit-exact model of what the hardware computes for one user, from the same
/// Model the code was generated from: the scores and their argmax.
fn eval(m: &Model, user: usize) -> (Vec<u8>, usize) {
    let mut x: Vec<u8> = m.input[user * m.in_len()..][..m.in_len()].to_vec();
    for l in &m.layers {
        let out: Vec<u8> = match &l.kind {
            Kind::Dense { in_f, out_f, shift, weights } => (0..*out_f)
                .map(|o| fout((0..*in_f).map(|k| x[k] as i64 * weights[o * in_f + k] as i64).sum(), *shift))
                .collect(),
            Kind::Conv { h, w, cout, k, shift, weights } => {
                let (oh, ow) = (h - k + 1, w - k + 1);
                let mut out = Vec::with_capacity(l.out_len());
                for c in 0..*cout {
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let mut acc = 0i64;
                            for ky in 0..*k {
                                for kx in 0..*k {
                                    acc += x[(oy + ky) * w + ox + kx] as i64 * weights[c * k * k + ky * k + kx] as i64;
                                }
                            }
                            out.push(fout(acc, *shift));
                        }
                    }
                }
                out
            }
            Kind::Pool { c, h, w, k } => {
                let (oh, ow) = (h / k, w / k);
                let mut out = Vec::with_capacity(l.out_len());
                for ch in 0..*c {
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let mut best = 0u8;
                            for ky in 0..*k {
                                for kx in 0..*k {
                                    best = best.max(x[ch * h * w + (oy * k + ky) * w + ox * k + kx]);
                                }
                            }
                            out.push(best);
                        }
                    }
                }
                out
            }
        };
        x = out;
    }
    // argmax, first-wins, matching the epilogue's strict `>` comparison
    let scores = x;
    let mut best = 0usize;
    for (i, &v) in scores.iter().enumerate() {
        if v > scores[best] {
            best = i;
        }
    }
    (scores, best)
}

fn main() {
    let path = std::env::args().skip(1).find(|a| !a.starts_with("--"))
        .unwrap_or_else(|| "models/mlp_169_32_10.json".into());
    let src = fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {}", path, e));
    let graph: Graph = serde_json::from_str(&src).expect("bad graph JSON");
    let full = lower(graph).unwrap_or_else(|e| { eprintln!("ERROR: {}", e); std::process::exit(1) });

    let flag = |f: &str| std::env::args().any(|a| a == f);
    let mode = match (flag("--tc"), flag("--stream")) {
        (false, false) => Mode::Fmac,
        (true, false) => Mode::Tc,
        (false, true) => Mode::Stream,
        _ => { eprintln!("ERROR: --tc and --stream are two ways to run the same layers, pick one"); std::process::exit(1) }
    };
    // the program both cores run is compiled for core 0's users; core 1 gets
    // its own users' inputs in a second region of the image
    let (c0, c1) = choose_cores(&full, mode).unwrap_or_else(|e| { eprintln!("ERROR: {}", e); std::process::exit(1) });
    let mut model = full.clone();
    model.users = c0;
    model.input = full.input[..c0 * full.in_len()].to_vec();
    let split = (c1 > 0).then(|| {
        let mut input = full.input[c0 * full.in_len()..].to_vec();
        input.resize(c0 * full.in_len(), 0);            // padding users: computed, never sent
        Split { input }
    });
    let p = plan(&model, mode, split.as_ref()).unwrap_or_else(|e| { eprintln!("ERROR: {}", e); std::process::exit(1) });
    check(&model, &p, mode).unwrap_or_else(|e| { eprintln!("ERROR: {}", e); std::process::exit(1) });

    // --rom-words N: pretend the instruction memory is smaller, so tests can
    // force a model to split into segments
    let rom_words = std::env::args().skip_while(|a| a != "--rom-words").nth(1)
        .map(|v| v.parse::<usize>().unwrap_or_else(|_| { eprintln!("ERROR: --rom-words takes a number"); std::process::exit(1) }))
        .unwrap_or(ROM_WORDS)
        .min(ROM_WORDS);
    let title = format!("// {} - generated by graph_compiler{}, do not edit",
                        model.model_name,
                        match mode { Mode::Fmac => "", Mode::Tc => " --tc", Mode::Stream => " --stream" });

    // The kernel as pieces that must each stay inside one launch: what runs
    // once at the start, one unit per layer (the per-user loop and a chain of
    // streamed Linears are one unit each), and the epilogue.
    let tc_prologue = mode == Mode::Tc && model.layers.iter().any(Layer::is_dense);
    let mut head = Vec::new();
    if split.is_some() {
        gen_split_copy(&mut head, &p);
    }
    if tc_prologue {
        gen_tc_prologue(&mut head, model.users);
    }
    gen_pads(&mut head, &model, &p, mode, tc_prologue && model.users < 4);
    let per_user = model.per_user();
    let mut units: Vec<Unit> = Vec::new();
    let mut cur = Unit { asm: Vec::new(), tc: false };
    if per_user > 0 {
        gen_users_top(&mut cur.asm, &model, &p);
    }
    for (i, l) in model.layers.iter().enumerate() {
        match l.kind {
            Kind::Dense { .. } => match mode {
                Mode::Fmac => gen_dense(&mut cur.asm, i, l, &p),
                Mode::Tc => { gen_dense_tc(&mut cur.asm, i, l, &p, model.users); cur.tc = true; }
                // one chain runs them all
                Mode::Stream => if i == 0 || !model.layers[i - 1].is_dense() { gen_stream(&mut cur.asm, &p) },
            },
            Kind::Conv { .. } => gen_conv(&mut cur.asm, i, l, &p),
            Kind::Pool { .. } => gen_pool(&mut cur.asm, i, l, &p),
        }
        if i + 1 == per_user {
            gen_users_bottom(&mut cur.asm, &model, &p);
        }
        let in_user_loop = i + 1 < per_user;
        let chain_goes_on = mode == Mode::Stream && l.is_dense()
            && model.layers.get(i + 1).is_some_and(Layer::is_dense);
        if !in_user_loop && !chain_goes_on {
            units.push(std::mem::replace(&mut cur, Unit { asm: Vec::new(), tc: false }));
        }
    }
    let mut tail = Vec::new();
    gen_epilogue(&mut tail, &model, &p, (c1 > 0 && c1 < c0).then_some(c1));

    let mut whole = vec![title.clone()];
    whole.extend(head.iter().cloned());
    for u in &units {
        whole.extend(u.asm.iter().cloned());
    }
    whole.extend(tail.iter().cloned());
    // core 1 with no users stops at the top of every segment: leave room
    let idle = c1 == 0;
    let (stop_last, stop_mid) = (word_count(&gen_idle_core1(None)), word_count(&gen_idle_core1(Some(63))));
    let mut segments = if word_count(&whole) + if idle { stop_last } else { 0 } <= rom_words {
        vec![whole]
    } else {
        split_segments(&title, head, units, tail, rom_words - if idle { stop_mid } else { 0 }, tc_prologue, model.users)
            .unwrap_or_else(|e| { eprintln!("ERROR: {}", e); std::process::exit(1) })
    };
    if idle {
        let n = segments.len();
        for (k, seg) in segments.iter_mut().enumerate() {
            seg.splice(1..1, gen_idle_core1((k + 1 < n).then_some(k)));
        }
    }
    let words: Vec<usize> = segments.iter().map(|s| word_count(s)).collect();

    fs::create_dir_all("build").unwrap();
    let base = format!("build/{}", model.model_name);
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{:02X}\n", b)).collect::<String>();
    // segment 0 is NAME.asm, as before; segment k > 0 is NAME.segK.asm
    for k in 1.. {
        let stale = format!("{}.seg{}.asm", base, k);
        if k >= segments.len() && !std::path::Path::new(&stale).exists() { break; }
        if k >= segments.len() {
            let _ = fs::remove_file(&stale);
            let _ = fs::remove_file(format!("{}.seg{}.hex", base, k));
        }
    }
    for (k, s) in segments.iter().enumerate() {
        let name = if k == 0 { format!("{}.asm", base) } else { format!("{}.seg{}.asm", base, k) };
        fs::write(name, s.join("\n") + "\n").unwrap();
    }
    fs::write(format!("{}.data.hex", base), hex(&p.image)).unwrap();
    let weights_file = format!("{}.weights.hex", base);
    if mode == Mode::Stream {
        fs::write(&weights_file, hex(&p.global)).unwrap();
    } else {
        let _ = fs::remove_file(&weights_file);     // left by an earlier --stream build
    }
    // one frame per user
    let replies: Vec<(Vec<u8>, usize)> = (0..full.users).map(|u| eval(&full, u)).collect();
    let mut expect: Vec<u8> = Vec::new();
    for (scores, pred) in &replies {
        expect.push((scores.len() + 1) as u8);
        expect.extend_from_slice(scores);
        expect.push(*pred as u8);
    }
    fs::write(format!("{}.expect.hex", base), hex(&expect)).unwrap();

    println!("model  {}", model.model_name);
    for (i, l) in model.layers.iter().enumerate() {
        let what = match &l.kind {
            Kind::Dense { in_f, out_f, shift, .. } => format!("linear {} -> {}, acc>>>{}", in_f, out_f, 8 + shift),
            Kind::Conv { h, w, cout, k, shift, .. } => format!("conv{}x{} 1x{}x{} -> {}, acc>>>{}", k, k, h, w, cout, 8 + shift),
            Kind::Pool { c, h, w, k } => format!("maxpool{}x{} {}x{}x{}", k, k, c, h, w),
        };
        println!("  layer {:<8} {:<34} weights@{:<6} out@{:<6} ({} bytes)",
                 l.name, what, p.w[i], p.xout[i], l.out_len());
    }
    if c1 > 0 {
        println!("cores  core 0 serves users 0..{}, core 1 users {}..{} (its inputs at {}, copied over core 0's)",
                 c0 - 1, c0, full.users - 1, p.b_at);
    } else {
        println!("cores  core 0 serves {}; core 1 has no users and stops at once", if full.users > 1 { "all users" } else { "the user" });
    }
    println!("memory {} / {} bytes  ({} loaded, {} GPU-written)",
             p.total, model.memory_budget_bytes, p.image.len(), p.total - p.image.len());
    if segments.len() == 1 {
        println!("kernel {} / {} words", words[0], rom_words);
    } else {
        println!("kernel {} segments, {} words (at most {} each): run in turn, data stays in memory",
                 segments.len(), words.iter().map(|w| w.to_string()).collect::<Vec<_>>().join(" + "), rom_words);
    }
    for (u, (scores, pred)) in replies.iter().enumerate() {
        let who = if model.users > 1 { format!("user {}: ", u) } else { String::new() };
        println!("{}scores {:?}", who, scores);
        println!("{}pred   {}", who, pred);
    }
    println!("wrote  {}.asm  {}.data.hex  {}.expect.hex", base, base, base);
    if segments.len() > 1 {
        println!("       {}.seg1.asm .. {}.seg{}.asm : segments 1..{}", base, base, segments.len() - 1, segments.len() - 1);
    }
    if mode == Mode::Stream {
        println!("       {} : {} bytes, send_kernel.py --load {:#x} {}", weights_file, p.global.len(), WEIGHTS_AT, weights_file);
    }
}
