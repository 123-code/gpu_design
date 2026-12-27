"""A 3D model (binary glTF, .glb) of a routed sky130 layout, from its DEF.

    python3 def2glb.py <final.def> <pdk sky130A dir> <out.glb> [--min-m12 10] [--z 20] [--thick 2]

An exploded view: each layer sits at the height the sky130 stack gives it,
lifted --z times (so the layers stand apart on a die over a millimetre wide),
and is drawn --thick times its real thickness. (Stretching the thickness 20
times too would turn the met1 power rails, 2.7 um apart, into a solid wall.)

What is in it:

- the die, and one slab for the standard-cell rows (fill, decap and tap
  cells are not drawn one by one)
- every other cell as a block: flip-flops, clock buffers, the rest of the logic
- the routing on met3, met4 and met5, all of it, and on met1 / met2 the wires
  at least --min-m12 micrometres long (the short ones are most of the count
  and little of the length; all of them would make the file several times
  bigger)
- the power grid (met1 rails, met4 / met5 straps; not the via stacks between
  them) and the pins
- no vias, and nothing inside the cells

Units are millimetres, centred on the die, +Y up, layout y going away from the
viewer. Plain glTF 2.0: no extensions, so any viewer opens it.
"""
import json, re, struct, sys
import numpy as np

args = sys.argv[1:]
opt = lambda k, d: float(args[args.index(k) + 1]) if k in args else d
DEF, PDK, OUT = [a for a in args if not a.startswith('--') and a not in {args[i + 1] for i, x in enumerate(args) if x.startswith('--')}][:3]
MIN_M12 = opt('--min-m12', 10.0)
ZX = opt('--z', 20.0)
TX = opt('--thick', 2.0)
SC = f'{PDK}/libs.ref/sky130_fd_sc_hd'

# sky130 metal stack, bottom and top of each layer in micrometres
STACK = {'met1': (1.376, 1.736), 'met2': (2.006, 2.366), 'met3': (2.786, 3.631),
         'met4': (4.021, 4.866), 'met5': (5.371, 6.631)}
CELL_TOP, ROWS_TOP, SUB = 1.2 * TX, 0.9 * TX, -2.0 * TX   # cell blocks, the row slab, substrate (stylised)


def zr(layer):
    """Bottom and top of a metal layer in the model, um."""
    lo, hi = STACK[layer]
    return lo * ZX, lo * ZX + (hi - lo) * TX


# ---- LEF: routing widths and cell sizes ----------------------------------
def lef_layer_widths(path):
    w, cur, routing = {}, None, False
    for line in open(path):
        t = line.split()
        if not t:
            continue
        if t[0] == 'LAYER' and len(t) == 2:
            cur, routing = t[1], False
        elif cur and t[0] == 'TYPE':
            routing = t[1].startswith('ROUTING')
        elif cur and routing and t[0] == 'WIDTH' and cur not in w:
            w[cur] = float(t[1])
        elif t[0] == 'END' and len(t) == 2 and t[1] == cur:
            cur = None
    return w


def lef_sizes(*paths):
    size, cur = {}, None
    for p in paths:
        for line in open(p):
            t = line.split()
            if len(t) >= 2 and t[0] == 'MACRO':
                cur = t[1]
            elif cur and len(t) >= 4 and t[0] == 'SIZE':
                size[cur] = (float(t[1]), float(t[3]))
            elif len(t) == 2 and t[0] == 'END' and t[1] == cur:
                cur = None
    return size


WIDTH = lef_layer_widths(f'{SC}/techlef/sky130_fd_sc_hd__nom.tlef')
SIZE = lef_sizes(f'{SC}/lef/sky130_fd_sc_hd.lef', f'{SC}/lef/sky130_ef_sc_hd.lef')

# ---- DEF ---------------------------------------------------------------------
boxes = {k: [] for k in ('substrate', 'rows', 'logic', 'flipflop', 'clock', 'met1', 'met2', 'met3', 'met4',
                         'met5', 'power', 'pin')}
PT = re.compile(r'\(\s*([-\d*]+)\s+([-\d*]+)(?:\s+-?\d+)?\s*\)')
dbu, die, rows = 1000.0, None, []
skipped = {'met1': 0, 'met2': 0}


def add_wire(layer, a, b, w, kind=None):
    (x1, y1), (x2, y2) = a, b
    h = w / 2
    lo, hi = zr(layer)
    x0, x1_ = min(x1, x2) - h, max(x1, x2) + h
    y0, y1_ = min(y1, y2) - h, max(y1, y2) + h
    boxes[kind or layer].append((x0, y0, lo, x1_, y1_, hi))


def points(text):
    out, prev = [], None
    for x, y in PT.findall(text):
        px = prev[0] if x == '*' else int(x) / dbu
        py = prev[1] if y == '*' else int(y) / dbu
        prev = (px, py)
        out.append(prev)
    return out


section, pin = None, ''
with open(DEF) as f:
    for line in f:
        t = line.strip()
        if t.startswith('UNITS DISTANCE MICRONS'):
            dbu = float(t.split()[3])
        elif t.startswith('DIEAREA'):
            (a, b) = points(t)[:2]
            die = (a[0], a[1], b[0], b[1])
        elif t.startswith('ROW '):
            rows.append(t)
        elif t.startswith(('COMPONENTS', 'NETS', 'SPECIALNETS', 'PINS')) and t.endswith(';'):
            section = t.split()[0]
        elif t.startswith('END '):
            section = None
        elif section == 'COMPONENTS' and t.startswith('-'):
            m = re.search(r'^-\s+\S+\s+(\S+).*?(?:PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\w+)', t)
            if not m:
                continue
            macro, x, y, orient = m.group(1), int(m.group(2)) / dbu, int(m.group(3)) / dbu, m.group(4)
            if re.search(r'__(fill|decap|tap)', macro):
                continue
            w, h = SIZE.get(macro, (0.46, 2.72))
            if orient in ('E', 'W', 'FE', 'FW'):
                w, h = h, w
            kind = 'flipflop' if re.search(r'__(df|edf|sdf|dl)', macro) else 'clock' if 'clkbuf' in macro else 'logic'
            boxes[kind].append((x, y, 0.0, x + w, y + h, CELL_TOP))
        elif section in ('NETS', 'SPECIALNETS'):
            special = section == 'SPECIALNETS'
            m = re.search(r'(?:ROUTED|NEW)\s+(met[1-5])\s+(\d+)?\s*(?:\+\s*SHAPE\s+\w+\s*)?(.*)', t) if special else \
                re.search(r'(?:ROUTED|NEW)\s+(met[1-5])\s+()(.*)', t)
            if not m:
                continue
            layer, rest = m.group(1), m.group(3)
            if 'RECT' in rest:                      # a patch: ( x y ) RECT ( dx1 dy1 dx2 dy2 )
                p = points(rest.split('RECT')[0])
                r = [int(v) / dbu for v in re.findall(r'-?\d+', rest.split('RECT')[1])[:4]]
                if p and len(r) == 4:
                    lo, hi = zr(layer)
                    boxes[layer].append((p[0][0] + r[0], p[0][1] + r[1], lo, p[0][0] + r[2], p[0][1] + r[3], hi))
                continue
            path = re.split(r'\)\s+[A-Za-z_]\w*', rest)[0]   # stop at a via: the rest is on another layer
            ps = points(path)
            w = int(m.group(2)) / dbu if special and m.group(2) else WIDTH.get(layer, 0.14)
            if special and (w == 0 or layer in ('met2', 'met3')):
                continue                            # vias, and the met2 / met3 pads of the via stacks
            for a, b in zip(ps, ps[1:]):
                if not special and layer in ('met1', 'met2') and abs(a[0] - b[0]) + abs(a[1] - b[1]) < MIN_M12:
                    skipped[layer] += 1
                    continue
                add_wire(layer, a, b, w, 'power' if special else None)
        elif section == 'PINS':
            pin += ' ' + t
            if t.endswith(';'):
                lay = re.search(r'LAYER\s+(met[1-5])\s+(\(.*?\))\s*(\(.*?\))', pin)
                pl = re.search(r'(?:PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)', pin)
                if lay and pl:
                    (ax, ay), (bx, by) = points(lay.group(2) + lay.group(3))
                    cx, cy = int(pl.group(1)) / dbu, int(pl.group(2)) / dbu
                    lo, hi = zr(lay.group(1))
                    boxes['pin'].append((cx + ax, cy + ay, lo, cx + bx, cy + by, hi + 0.4 * TX))
                pin = ''

# the core rows as one slab, the die as the substrate
if rows:
    rx = [(int(r.split()[3]) / dbu, int(r.split()[4]) / dbu, r) for r in rows]
    step = lambda r: (int(re.search(r'DO\s+(\d+)\s+BY\s+(\d+)\s+STEP\s+(\d+)\s+(\d+)', r).group(1)),
                      int(re.search(r'STEP\s+(\d+)\s+(\d+)', r).group(1)) / dbu)
    x0 = min(x for x, _, _ in rx)
    x1 = max(x + step(r)[0] * step(r)[1] for x, _, r in rx)
    y0 = min(y for _, y, _ in rx)
    y1 = max(y for _, y, _ in rx) + 2.72
    boxes['rows'].append((x0, y0, 0.0, x1, y1, ROWS_TOP))
boxes['substrate'].append((die[0], die[1], SUB, die[2], die[3], 0.0))


def merge_runs(bs):
    """Join collinear pieces that touch: the power grid writes each rail as
    one piece per gap between straps."""
    runs = {}
    for x0, y0, z0, x1, y1, z1 in bs:
        horiz = x1 - x0 >= y1 - y0
        key = (horiz, z0, z1, y0, y1) if horiz else (horiz, z0, z1, x0, x1)
        runs.setdefault(key, []).append((x0, x1) if horiz else (y0, y1))
    out = []
    for (horiz, z0, z1, a, b), spans in runs.items():
        spans.sort()
        lo, hi = spans[0]
        for s, e in spans[1:] + [(float('inf'), 0)]:
            if s <= hi + 1e-6:
                hi = max(hi, e)
                continue
            out.append((lo, a, z0, hi, b, z1) if horiz else (a, lo, z0, b, hi, z1))
            lo, hi = s, e
    return out


boxes['power'] = merge_runs(boxes['power'])

# ---- meshes ----------------------------------------------------------------
cx, cy = (die[0] + die[2]) / 2, (die[1] + die[3]) / 2
# box corners, then two triangles per face, counter-clockwise seen from outside
FACES = np.array([[4, 5, 6], [4, 6, 7],          # top
                  [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],     # -y, +y
                  [3, 0, 4], [3, 4, 7], [1, 2, 6], [1, 6, 5],     # -x, +x
                  [0, 2, 1], [0, 3, 2]], dtype=np.uint16)          # bottom
PER = 8000                                        # boxes per primitive: 64,000 vertices, uint16 indices


def box_mesh(b, bottom):
    b = np.asarray(b, dtype=np.float64)
    x0, y0, z0, x1, y1, z1 = b.T
    xs = np.stack([x0, x1, x1, x0, x0, x1, x1, x0], 1)
    ys = np.stack([y0, y0, y1, y1, y0, y0, y1, y1], 1)
    zs = np.stack([z0, z0, z0, z0, z1, z1, z1, z1], 1)
    # layout (x, y, z) -> glTF (X, Y, Z) = (x, z, -y), in mm
    v = np.stack([(xs - cx) / 1000, zs / 1000, -(ys - cy) / 1000], 2).reshape(-1, 3).astype(np.float32)
    f = FACES if bottom else FACES[:10]
    idx = (f[None, :, :] + (np.arange(len(b), dtype=np.uint32) * 8)[:, None, None]).reshape(-1).astype(np.uint16)
    return v, idx


MATERIALS = {   # name: (RGBA, metallic, roughness)
    'substrate': ((0.10, 0.10, 0.12, 1), 0.0, 0.9), 'rows': ((0.32, 0.33, 0.36, 1), 0.0, 0.8),
    'logic': ((0.16, 0.62, 0.52, 1), 0.0, 0.6), 'flipflop': ((0.22, 0.42, 0.95, 1), 0.0, 0.6),
    'clock': ((0.95, 0.33, 0.22, 1), 0.0, 0.6),
    'met1': ((0.48, 0.58, 1.00, 1), 0.3, 0.45), 'met2': ((0.95, 0.45, 0.80, 1), 0.3, 0.45),
    'met3': ((0.30, 0.88, 0.95, 1), 0.3, 0.45), 'met4': ((0.55, 0.95, 0.40, 1), 0.3, 0.45),
    'met5': ((1.00, 0.74, 0.28, 1), 0.3, 0.45), 'power': ((0.90, 0.82, 0.55, 1), 0.5, 0.35),
    'pin': ((1.00, 0.95, 0.20, 1), 0.2, 0.5),
}
gl = {'asset': {'version': '2.0', 'generator': 'tiny-gpu asic/sky130/def2glb.py',
                'extras': {'units': 'millimetres', 'layers_lifted': ZX, 'thickness_scale': TX,
                           'met1_met2_min_length_um': MIN_M12}},
      'scene': 0, 'scenes': [{'nodes': []}], 'nodes': [], 'meshes': [], 'materials': [],
      'accessors': [], 'bufferViews': [], 'buffers': []}
bin_ = bytearray()


def view(data, target):
    while len(bin_) % 4:
        bin_.append(0)
    gl['bufferViews'].append({'buffer': 0, 'byteOffset': len(bin_), 'byteLength': len(data), 'target': target})
    bin_.extend(data)
    return len(gl['bufferViews']) - 1


counts = {}
for name, (rgba, metal, rough) in MATERIALS.items():
    b = boxes[name]
    counts[name] = len(b)
    if not b:
        continue
    gl['materials'].append({'name': name, 'pbrMetallicRoughness': {
        'baseColorFactor': list(rgba), 'metallicFactor': metal, 'roughnessFactor': rough}})
    mat = len(gl['materials']) - 1
    prims = []
    for i in range(0, len(b), PER):
        v, idx = box_mesh(b[i:i + PER], bottom=name == 'substrate')
        pv = view(v.tobytes(), 34962)
        gl['accessors'].append({'bufferView': pv, 'componentType': 5126, 'count': len(v), 'type': 'VEC3',
                                'min': v.min(0).tolist(), 'max': v.max(0).tolist()})
        iv = view(idx.tobytes(), 34963)
        gl['accessors'].append({'bufferView': iv, 'componentType': 5123, 'count': len(idx), 'type': 'SCALAR'})
        prims.append({'attributes': {'POSITION': len(gl['accessors']) - 2},
                      'indices': len(gl['accessors']) - 1, 'material': mat})
    gl['meshes'].append({'name': name, 'primitives': prims})
    gl['nodes'].append({'name': name, 'mesh': len(gl['meshes']) - 1})
    gl['scenes'][0]['nodes'].append(len(gl['nodes']) - 1)

while len(bin_) % 4:
    bin_.append(0)
gl['buffers'].append({'byteLength': len(bin_)})
js = json.dumps(gl, separators=(',', ':')).encode()
js += b' ' * (-len(js) % 4)
with open(OUT, 'wb') as f:
    f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_)))
    f.write(struct.pack('<II', len(js), 0x4E4F534A) + js)
    f.write(struct.pack('<II', len(bin_), 0x004E4942) + bin_)
print(f'{OUT}: {(12 + 16 + len(js) + len(bin_)) / 1e6:.1f} MB, die {die[2] - die[0]:.0f} x {die[3] - die[1]:.0f} um, '
      f'layers lifted x{ZX:g}, drawn x{TX:g} thick')
print('  ' + ', '.join(f'{k} {v}' for k, v in counts.items() if v) +
      f'; left out: {skipped["met1"]} met1 and {skipped["met2"]} met2 wires under {MIN_M12:g} um')
