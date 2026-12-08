"""Expose an LI_VRCaps delivery in the folder layout the official Latent Intrinsics code reads.

The official loaders read <root>/<scene>/dir_{k}_mip2.jpg (k = 0..24, no zero padding), and the training
loader takes every '*.jpg' in a scene folder. This script makes symlinks with those names that point at our
lossless PNGs (PIL detects the format from the file content, not the extension), so no JPEG re-encoding is done.

--exclude PREFIX (repeatable) leaves out every light whose lights.json id starts with PREFIX. For D2 we train
with --exclude N60_: the nine N60 spots leave 66-83 % of each image near black (8-bit <= 5), so ~60 % of random
training pairs would contain an image with almost no scene content. Needs the patched official utils.py
(MIT_Dataset_PreLoad draws lights from len(images) instead of a hard-coded 25).

Usage: python -I make_official_layout.py <LI_VRCaps root> <out dir> [--exclude N60_]
Then train with:  main_cls.py --data_path <out dir>/train
"""
import argparse
import glob
import json
import os

K = 25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--exclude", action="append", default=[], help="light id prefix to leave out, e.g. N60_")
    args = ap.parse_args()
    root, n = os.path.abspath(args.root), 0
    ids = {l["k"]: l["id"] for l in json.load(open(f"{root}/lights.json"))["lights"]}
    keep = [k for k in range(K) if not any(ids[k].startswith(p) for p in args.exclude)]
    print(f"keeping {len(keep)}/{K} lights: {[ids[k] for k in keep]}")
    for split in ("train", "val", "test"):
        for d in sorted(glob.glob(f"{root}/{split}/*")):
            dst = os.path.join(args.out, split, os.path.basename(d))
            os.makedirs(dst, exist_ok=True)
            for k in range(K):
                link = f"{dst}/dir_{k}_mip2.jpg"
                if os.path.lexists(link):
                    os.remove(link)          # also clears links of lights excluded on this run
                if k not in keep:
                    continue
                src = f"{d}/dir_{k:02d}.png"
                if not os.path.exists(src):
                    raise SystemExit(f"missing {src}")
                os.symlink(src, link)
                n += 1
    print(f"{n} links under {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
