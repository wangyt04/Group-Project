"""How much does relighting actually change the image? Light-pair statistics of a LI_VRCaps delivery.

For every scene and every ordered light pair (a, b), a != a, treat the input image (s, a) as the prediction of (s, b):
  psnr_input     PSNR of input vs target (display space, [0, 1])
  psnr_gain      same after one least-squares gain per channel (what a global exposure/colour fix can explain)
  changed_frac   fraction of pixels whose display value moves by more than 0.05
High psnr_gain means the light change is close to a global scale and teaches little about geometry.

Optional --compare <other root>: for scenes present in both, the median linear ratio other/this of dir_00
(camera/pose check; with EV23 vs EV22 it should be 0.5 everywhere).

Usage: python -I light_pair_stats.py <root> --out stats.csv [--scenes s21_0003,...] [--compare <root2>]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from PIL import Image

CHANGED = 0.05


def category(lid):
    for p, c in (("N60", "narrow"), ("L0", "base"), ("L1", "intensity"), ("L2", "direction"),
                 ("L3", "position"), ("L4", "colour"), ("C_", "combined")):
        if lid.startswith(p):
            return c
    return "other"


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)[::2, ::2] / 255.0


def psnr(x, y):
    return 10 * np.log10(1.0 / max(np.mean((x - y) ** 2), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", default="")
    ap.add_argument("--compare", default="")
    args = ap.parse_args()

    lights = {l["k"]: l["id"] for l in json.load(open(f"{args.root}/lights.json"))["lights"]}
    want = set(filter(None, args.scenes.split(",")))
    dirs = sorted(d for d in glob.glob(f"{args.root}/*/*") if os.path.isdir(d)
                  and (not want or os.path.basename(d) in want))
    rows = []
    for d in dirs:
        imgs = {k: load(f"{d}/dir_{k:02d}.png") for k in lights}
        for a in lights:
            for b in lights:
                if a == b:
                    continue
                x, y = imgs[a], imgs[b]
                g = (x * y).sum((0, 1)) / np.maximum((x * x).sum((0, 1)), 1e-12)
                rows.append({"scene": os.path.basename(d), "light_in": lights[a], "light_target": lights[b],
                             "cat_target": category(lights[b]), "psnr_input": psnr(x, y),
                             "psnr_gain": psnr(np.clip(x * g, 0, 1), y),
                             "changed_frac": float((np.abs(x - y).max(2) > CHANGED).mean())})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def show(name, rs):
        print(f"{name:<12} n={len(rs):>5}  psnr_input {np.mean([r['psnr_input'] for r in rs]):6.2f}  "
              f"psnr_gain {np.mean([r['psnr_gain'] for r in rs]):6.2f}  "
              f"changed {np.mean([r['changed_frac'] for r in rs]):.3f}")
    print(f"{args.root}: {len(dirs)} scenes")
    show("all", rows)
    for c in sorted({r["cat_target"] for r in rows}):
        show(c, [r for r in rows if r["cat_target"] == c])

    if args.compare:
        print(f"dir_00 linear ratio {args.compare} / {args.root} (lit pixels):")
        for d in dirs:
            s = os.path.basename(d)
            other = glob.glob(f"{args.compare}/*/{s}/dir_00.png")
            if not other:
                continue
            x = load(f"{d}/dir_00.png") ** 2.2
            y = load(other[0]) ** 2.2
            m = (x > 0.002) & (x < 0.9) & (y > 0.002) & (y < 0.9)
            r = y[m] / x[m]
            print(f"  {s}: median {np.median(r):.4f}  p5 {np.percentile(r, 5):.4f}  p95 {np.percentile(r, 95):.4f}")


if __name__ == "__main__":
    main()
