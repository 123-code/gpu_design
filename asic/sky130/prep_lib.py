"""Write a synthesis copy of the sky130_fd_sc_hd typical liberty without the
cells OpenLane keeps out of synthesis (no_synth.cells, drc_exclude.cells) and
the low-power / probe cells that need extra power pins.

usage: python3 prep_lib.py <in.lib> <openlane_dir> <out.lib>
"""
import fnmatch
import re
import sys

src, ol, dst = sys.argv[1:4]
names = set()
for f in ("no_synth.cells", "drc_exclude.cells"):
    for line in open(f"{ol}/{f}"):
        line = line.split("#")[0].strip()
        if line:
            names.add(line)
patterns = ["*lpflow*", "*probe*"]


def excluded(cell):
    return cell in names or any(fnmatch.fnmatch(cell, p) for p in patterns)


text = open(src).read()
out = []
pos = 0
removed = kept = 0
for m in re.finditer(r'\n\s*cell\s*\(\s*"?([A-Za-z0-9_]+)"?\s*\)\s*\{', text):
    if m.start() < pos:
        continue
    # find the matching closing brace of this cell group
    i = m.end()
    depth = 1
    while depth:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == '"':  # skip strings
            i = text.index('"', i + 1)
        i += 1
    cell = m.group(1)
    if excluded(cell):
        out.append(text[pos:m.start()])
        pos = i
        removed += 1
    else:
        kept += 1
out.append(text[pos:])
open(dst, "w").write("".join(out))
print(f"{kept} cells kept, {removed} removed -> {dst}")
