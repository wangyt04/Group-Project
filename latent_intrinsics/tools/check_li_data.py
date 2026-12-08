"""Acceptance checks for a VR-Caps Latent Intrinsics delivery (interface doc section 9, checks 1-8).

Usage: python -I check_li_data.py <LI_VRCaps root> [--out report.json]
Checks 9 (parity with B2) and 10 (re-render repeatability) need extra data and are reported as skipped.
"""
import argparse
import glob
import hashlib
import json
import os
from collections import Counter

import numpy as np
from PIL import Image

K = 25
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def read_exr(path):
    import OpenEXR
    with OpenEXR.File(path) as f:
        ch = f.channels()
        if "RGB" in ch:
            return np.asarray(ch["RGB"].pixels, np.float32)
        return np.stack([np.asarray(ch[c].pixels, np.float32) for c in "RGB"], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = args.root.rstrip("/")
    res = {}

    def report(name, ok, summary, **extra):
        res[name] = {"status": "pass" if ok else "FAIL", "summary": summary, **extra}
        print(f"[{'pass' if ok else 'FAIL'}] {name}: {summary}")

    scenes = json.load(open(f"{root}/scenes.json"))["scenes"]
    lights = json.load(open(f"{root}/lights.json"))["lights"]
    ids = {l["k"]: l["id"] for l in lights}
    dirs = {os.path.relpath(d, root): d for sp in ("train", "val", "test") for d in sorted(glob.glob(f"{root}/{sp}/*"))}

    # 1. completeness + manifest
    missing = [f"{s}/dir_{k:02d}.png" for s in dirs for k in range(K) if not os.path.exists(f"{dirs[s]}/dir_{k:02d}.png")]
    bad_sha, listed = [], set()
    for line in open(f"{root}/manifest.sha256", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        listed.add(rel)
        p = f"{root}/{rel}"
        if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != digest:
            bad_sha.append(rel)
    on_disk = {os.path.relpath(p, root) for p in glob.glob(f"{root}/**/*", recursive=True)
               if os.path.isfile(p) and not p.endswith("manifest.sha256")}
    unlisted = sorted(on_disk - listed)
    report("1_completeness", not (missing or bad_sha or unlisted) and len(lights) == K,
           f"{len(dirs)} scenes, {len(lights)} lights, missing {len(missing)}, sha mismatches {len(bad_sha)}, "
           f"files not in manifest {len(unlisted)}", missing=missing[:20], bad_sha=bad_sha[:20], unlisted=unlisted[:20])

    # 2. sizes / modes
    shapes = {}
    for s, d in dirs.items():
        for k in range(K):
            im = Image.open(f"{d}/dir_{k:02d}.png")
            shapes.setdefault(s.split("/")[0], Counter())[(im.size, im.mode)] += 1
    ok = all(len(c) == 1 and next(iter(c))[1] == "RGB" for c in shapes.values())
    report("2_size", ok, "; ".join(f"{sp}: {dict(c)}" for sp, c in shapes.items()))

    # 3. split vs scenes.json, segment exclusivity and adjacency
    js = {f"{s['split']}/{s['scene_id']}": s for s in scenes}
    seg = {}
    for s in scenes:
        seg.setdefault(s["segment"], set()).add(s["split"])
    shared = {g: sorted(v) for g, v in seg.items() if len(v) > 1}
    train_segs = {g for g, v in seg.items() if "train" in v}
    adjacent = sorted(g for g, v in seg.items() if v & {"val", "test"} and ({g - 1, g + 1} & train_segs))
    counts = Counter(s["split"] for s in scenes)
    report("3_split", set(js) == set(dirs) and not shared and not adjacent,
           f"splits {dict(counts)}; segments in >1 split: {shared or 'none'}; val/test segments next to a train "
           f"segment: {adjacent or 'none'}; segments per split: "
           + ", ".join(f"{sp} {sorted(g for g, v in seg.items() if sp in v)}" for sp in ("train", "val", "test")))

    # 4. saturation (any channel >= 254 on <= 1% of pixels) and all-black images (max < 5/255)
    worst, black, means = [], [], []
    for s, d in dirs.items():
        for k in range(K):
            a = np.asarray(Image.open(f"{d}/dir_{k:02d}.png"))
            sat = float((a >= 254).any(-1).mean())
            worst.append((sat, f"{s}/dir_{k:02d}.png"))
            if a.max() < 5:
                black.append(f"{s}/dir_{k:02d}.png")
            means.append(float(a.mean()))
    worst.sort(reverse=True)
    report("4_saturation", worst[0][0] <= 0.01 and not black,
           f"max saturated fraction {100 * worst[0][0]:.3f}% ({worst[0][1]}); all-black images {len(black)}; "
           f"mean 8-bit level over all images {np.mean(means):.1f}/255 (median image {np.median(means):.1f})",
           black=black[:20])

    # 5. alignment: phase correlation of each image against dir_00 must peak at zero shift.
    # Only lights at the camera centre are tested: a moved light moves the shadows, which shifts the
    # phase peak even when the camera is fixed. Offset lights are reported for information.
    def shift(a, b):
        A, B = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
        R = A * np.conj(B)
        r = np.fft.ifft2(R / (np.abs(R) + 1e-9)).real
        i = np.unravel_index(np.argmax(r), r.shape)
        return tuple(int(x if x < n // 2 else x - n) for x, n in zip(i, r.shape))
    centred = [l["k"] for l in lights if l["k"] and not any(l["offset_dref"])]
    shifted, offset_shifted, n_off = [], 0, 0
    for s, d in dirs.items():
        y = {k: np.log(np.asarray(Image.open(f"{d}/dir_{k:02d}.png"), np.float32) @ LUMA + 2.0) for k in range(K)}
        for k in range(1, K):
            o = shift(y[k], y[0])
            if k in centred and o != (0, 0):
                shifted.append(f"{s} {ids[k]} {o}")
            elif k not in centred:
                n_off += 1
                offset_shifted += o != (0, 0)
    report("5_alignment", not shifted,
           f"camera-centred lights: {len(shifted)}/{len(dirs) * len(centred)} images shifted against dir_00; "
           f"(info) offset lights: {offset_shifted}/{n_off} phase peaks off zero, expected from moved shadows",
           shifted=shifted[:20],
           shifted_by_light=dict(Counter(x.split()[1] for x in shifted)))

    # EXR-based checks use test scenes (the only split with EXRs in D1)
    exr_scenes = [d for s, d in dirs.items() if os.path.isdir(f"{d}/exr")]

    def lum(d, k):
        return read_exr(f"{d}/exr/dir_{k:02d}.exr") @ LUMA

    # 6. intensity labels
    r2, r1 = [], []
    for d in exr_scenes:
        y0 = lum(d, 0)
        m = y0 > np.percentile(y0[y0 > 0], 5)
        r2.append(float(np.median(lum(d, 2)[m] / y0[m])))
        r1.append(float(np.median(lum(d, 1)[m] / y0[m])))
    ok = bool(exr_scenes) and np.allclose(r2, 2, atol=0.05) and np.allclose(r1, 0.5, atol=0.0125)
    report("6_intensity", ok, f"{len(exr_scenes)} EXR scenes; dir_02/dir_00 median {np.median(r2):.4f} "
           f"[{min(r2):.4f}, {max(r2):.4f}]; dir_01/dir_00 median {np.median(r1):.4f} [{min(r1):.4f}, {max(r1):.4f}]")

    # 7. direction labels, relative to dir_03 (forward spot)
    def half_gain(d, k, axis):
        y3, yk = lum(d, 3), lum(d, k)
        m = y3 > np.percentile(y3[y3 > 0], 5)
        r = np.where(m, yk / np.maximum(y3, 1e-9), np.nan)
        h = r.shape[axis] // 2
        a, b = (r[:, :h], r[:, h:]) if axis == 1 else (r[:h], r[h:])
        return float(np.nanmean(b) - np.nanmean(a))               # right - left, or bottom - top
    checks = {"dir_04 yaw+10 right": (4, 1, +1), "dir_05 yaw-10 left": (5, 1, -1),
              "dir_06 yaw+20 right": (6, 1, +1), "dir_07 yaw-20 left": (7, 1, -1),
              "dir_08 pitch+20 up": (8, 0, -1), "dir_09 pitch-20 down": (9, 0, +1)}
    out = {}
    for name, (k, axis, sign) in checks.items():
        v = [sign * half_gain(d, k, axis) for d in exr_scenes]
        out[name] = sum(x > 0 for x in v)
    report("7_direction", bool(exr_scenes) and all(n == len(exr_scenes) for n in out.values()),
           "; ".join(f"{n}: {c}/{len(exr_scenes)}" for n, c in out.items()))

    # 8. colour labels: dir_17/18/19 vs dir_00, channel gains
    tbl, ok = [], bool(exr_scenes)
    for k, want in ((17, 0), (18, 1), (19, 2)):
        g = []
        for d in exr_scenes:
            a0, ak = read_exr(f"{d}/exr/dir_00.exr"), read_exr(f"{d}/exr/dir_{k:02d}.exr")
            m = (a0 > 1e-4).all(-1)
            g.append([float(np.median(ak[m][:, c] / a0[m][:, c])) for c in range(3)])
        g = np.median(g, 0)
        ok &= int(np.argmax(g)) == want
        tbl.append(f"dir_{k} gains R/G/B {g[0]:.3f}/{g[1]:.3f}/{g[2]:.3f}")
    report("8_colour", ok, "; ".join(tbl))

    # extra: PNG is the documented encoding of the EXR
    errs = []
    for d in exr_scenes:
        for k in range(K):
            a = read_exr(f"{d}/exr/dir_{k:02d}.exr")
            p = np.asarray(Image.open(f"{d}/dir_{k:02d}.png"), np.int16)
            errs.append(int(np.abs(np.round(255 * np.clip(a, 0, 1) ** (1 / 2.2)).astype(np.int16) - p).max()))
    report("x_png_encoding", bool(errs) and max(errs) <= 1,
           f"max |round(255*clip(EXR,0,1)^(1/2.2)) - PNG| over {len(errs)} test images: {max(errs) if errs else 'n/a'}")

    for name in ("9_b2_parity", "10_repeatability"):
        res[name] = {"status": "skipped", "summary": "needs D3 / a re-render of 5 scenes"}
        print(f"[skip] {name}: needs D3 / a re-render of 5 scenes")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
