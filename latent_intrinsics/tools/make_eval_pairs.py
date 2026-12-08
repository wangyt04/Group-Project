"""Fixed evaluation pairs for Latent Intrinsics relighting (interface doc section 8).

For every test scene s and every light a, draw 12 references: another test scene s' (s' != s) under a light
b != a. The model relights (s, a) with the lighting of (s', b); the ground truth is (s, b).
This mirrors the official eval (one random (s', b) per input per pass, 12 passes in main_relight.py), but with
a fixed seed so every model is scored on the same pairs.

Usage: python -I make_eval_pairs.py <LI_VRCaps root> <out.csv> [--split test] [--refs 12] [--seed 0]
"""
import argparse
import csv
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--split", default="test")
    ap.add_argument("--refs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    scenes = sorted(s["scene_id"] for s in json.load(open(f"{args.root}/scenes.json"))["scenes"]
                    if s["split"] == args.split)
    lights = sorted(l["k"] for l in json.load(open(f"{args.root}/lights.json"))["lights"])
    if len(scenes) < 2:
        raise SystemExit("need at least two scenes in the split")
    for s in scenes:
        for k in lights:
            if not os.path.exists(f"{args.root}/{args.split}/{s}/dir_{k:02d}.png"):
                raise SystemExit(f"missing {args.split}/{s}/dir_{k:02d}.png")

    rng = np.random.default_rng(args.seed)
    rows = []
    for s in scenes:
        others = [x for x in scenes if x != s]
        for a in lights:
            targets = [b for b in lights if b != a]
            for r in range(args.refs):
                rows.append({"pair_id": len(rows), "split": args.split, "scene": s, "light_in": a,
                             "ref_scene": others[rng.integers(len(others))],
                             "light_target": targets[rng.integers(len(targets))], "ref_index": r})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{args.out}: {len(rows)} pairs = {len(scenes)} scenes x {len(lights)} lights x {args.refs} refs "
          f"(seed {args.seed})")


if __name__ == "__main__":
    main()
