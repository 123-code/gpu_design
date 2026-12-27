#!/usr/bin/env python3
"""Give a model several users: the same graph, with MNIST test images as its input.

graph_compiler takes an input tensor that holds 1 to 4 inputs back to back and
runs them together (see "Several users" there). This writes such a graph from
an exported one and the test images in mnist_data/, for models that read the
raw 28x28 image or the 13x13 average-pooled one. Needs no torch.

Usage: python3 with_digits.py models/mnist_mlp.json build/digits.json 0 1 2 3
"""
import json, os, sys
from mnist_ref import DATA, load_hex, load_labels


def pooled(img, n=13, side=28):
    """adaptive_avg_pool2d(img, n).round(), as export_torch.py feeds the MLP."""
    span = [(i * side // n, -(-(i + 1) * side // n)) for i in range(n)]
    mean = lambda r, c: sum(sum(img[y * side + c[0]:y * side + c[1]]) for y in range(*r)) / ((r[1] - r[0]) * (c[1] - c[0]))
    return [round(mean(r, c)) for r in span for c in span]


def main(src, dst, *picks):
    path = os.path.join(DATA, "images_batch.hex")
    batch, labels = load_hex(path), load_labels(path)
    picks = [int(p) for p in picks]
    g = json.load(open(src))
    x0 = g["tensors"][g["nodes"][0]["inputs"][0]]
    size = 1
    for d in x0["shape"]:
        size *= d
    if size not in (784, 169):
        raise SystemExit(f"{src}: takes {size} values, not a 28x28 or 13x13 image")
    if not picks or not all(p in labels for p in picks):
        raise SystemExit(f"pick 1 to 4 images out of 0..{len(labels) - 1}")
    images = [batch[784 * p:784 * (p + 1)] for p in picks]
    x0["data"] = [v for img in images for v in (img if size == 784 else pooled(img))]
    g["model_name"] = os.path.splitext(os.path.basename(dst))[0]
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    json.dump(g, open(dst, "w"))
    print(f"wrote {dst}: {len(picks)} user(s), labels {[labels[p] for p in picks]}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
