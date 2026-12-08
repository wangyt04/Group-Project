"""Build exposure-matched copies of the VR-Caps lighting conditions.

The delivery sets A to 50,000 cd and B1/B2 to 200,000 cd, so the three
conditions differ in overall exposure as well as in angular uniformity. On the
as-delivered images the exposure difference dominates, which makes the
uniformity question unanswerable from them alone.

This writes a parallel set of scenes, <seq>_Am / <seq>_B1m / <seq>_B2m, in which
a single global gain per condition equalises the median linear radiance. The
gain is applied in the float32 linear EXR domain and the result is encoded to
gamma-2.2 RGB8 exactly once, with the same formula the delivery used:

    png = round(255 * clip(gain * linear, 0, 1) ** (1/2.2))

so every condition goes through one, identical quantisation step. A gain cannot
change where the light falls, so spatial non-uniformity is preserved and only
the exposure confound is removed.

Depth, poses, mesh and intrinsics are shared with the as-delivered scenes
through relative symlinks; only the colour images differ.
"""

import argparse
import json
import os
import shutil
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np

CONDITIONS = ("A", "B1", "B2")
GAMMA = 2.2


def read_exr(path):
    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise RuntimeError(f"cannot read {path}")
    return arr[..., :3].astype(np.float64)[..., ::-1]  # BGR -> RGB


def encode_png(linear_rgb, gain):
    v = np.clip(linear_rgb * gain, 0.0, 1.0) ** (1.0 / GAMMA)
    return np.rint(255.0 * v).astype(np.uint8)[..., ::-1]  # RGB -> BGR for cv2


def luminance(linear_rgb):
    return linear_rgb @ np.array([0.2126, 0.7152, 0.0722])


def measure_condition(src_dir, cond, ids, sample_every=10):
    """Median linear luminance over lit tissue, pooled across sampled frames."""
    vals = []
    for fid in ids[::sample_every]:
        lin = read_exr(os.path.join(src_dir, cond, "exr", f"{fid}.exr"))
        y = luminance(lin)
        lit = y[y > 1e-5]  # drop the unlit background, which carries no exposure
        if lit.size:
            vals.append(np.random.default_rng(0).choice(lit, min(lit.size, 50000),
                                                        replace=False))
    return float(np.median(np.concatenate(vals)))


def process_sequence(raw_dir, scene_root, seq, sample_every=10):
    ids = sorted(f[:-4] for f in os.listdir(os.path.join(raw_dir, seq, "A", "exr"))
                 if f.endswith(".exr"))
    held_ids = sorted(f[:-4] for f in
                      os.listdir(os.path.join(raw_dir, seq, "heldout", "A", "exr"))
                      if f.endswith(".exr"))

    medians = {c: measure_condition(os.path.join(raw_dir, seq), c, ids, sample_every)
               for c in CONDITIONS}
    # Target the geometric mean so no condition is pushed far from its native
    # exposure: A brightens, B1/B2 dim, and clipping stays negligible either way.
    target = float(np.exp(np.mean(np.log(list(medians.values())))))
    gains = {c: target / medians[c] for c in CONDITIONS}

    report = {"sequence": seq, "median_linear_luminance": medians,
              "target": target, "gains": gains, "conditions": {}}

    for cond in CONDITIONS:
        src_scene = os.path.join(scene_root, f"{seq}_{cond}")
        dst_scene = os.path.join(scene_root, f"{seq}_{cond}m")
        os.makedirs(os.path.join(dst_scene, "color"), exist_ok=True)
        os.makedirs(os.path.join(dst_scene, "heldout", "color"), exist_ok=True)

        for name, target_rel in (
            ("depth_gt", f"../_shared/{seq}/depth_gt"),
            ("mesh_mm.ply", f"../_shared/{seq}/mesh_mm.ply"),
        ):
            p = os.path.join(dst_scene, name)
            if os.path.islink(p):
                os.unlink(p)
            os.symlink(target_rel, p)
        p = os.path.join(dst_scene, "heldout", "depth_gt")
        if os.path.islink(p):
            os.unlink(p)
        os.symlink(f"../../_shared/{seq}/heldout_depth_gt", p)

        for f in ("pose.txt", "intrinsics.json"):
            shutil.copyfile(os.path.join(src_scene, f), os.path.join(dst_scene, f))
        shutil.copyfile(os.path.join(src_scene, "heldout", "pose.txt"),
                        os.path.join(dst_scene, "heldout", "pose.txt"))

        gain = gains[cond]
        clipped, total, grey_sum = 0, 0, 0.0
        for group, frame_ids, sub in (("main", ids, ""), ("heldout", held_ids, "heldout")):
            for fid in frame_ids:
                lin = read_exr(os.path.join(raw_dir, seq, sub, cond, "exr", f"{fid}.exr")
                               if sub else
                               os.path.join(raw_dir, seq, cond, "exr", f"{fid}.exr"))
                bgr = encode_png(lin, gain)
                cv2.imwrite(os.path.join(dst_scene, sub, "color", f"{fid}.png"), bgr)
                if group == "main":
                    clipped += int((lin * gain >= 1.0).any(axis=2).sum())
                    total += lin.shape[0] * lin.shape[1]
                    grey_sum += float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())

        report["conditions"][cond] = {
            "gain": gain,
            "frac_clipped_after_gain": clipped / total,
            "mean_grey_after_gain": grey_sum / len(ids),
        }
        print(f"  {seq}_{cond}m: gain {gain:.4f}  mean_grey {grey_sum/len(ids):.1f}  "
              f"clipped {100*clipped/total:.4f}%")

    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="raw/organs root")
    ap.add_argument("--scenes", required=True, help="converted scene root (work/data)")
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--sample-every", type=int, default=10,
                    help="frame stride when measuring exposure")
    args = ap.parse_args()

    seqs = args.sequences or sorted(
        d for d in os.listdir(args.raw) if os.path.isdir(os.path.join(args.raw, d)))

    out = {}
    for seq in seqs:
        print(f"[{seq}]")
        out[seq] = process_sequence(args.raw, args.scenes, seq, args.sample_every)

    path = os.path.join(args.scenes, "exposure_matching.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    sys.exit(main())
