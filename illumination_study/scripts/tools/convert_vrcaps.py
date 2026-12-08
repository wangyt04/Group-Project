"""Convert the VR-Caps three-organ relighting delivery into EndoGSLAM scene folders.

Output layout, one folder per (organ_path, lighting condition):

    work/data/<organ>_<path>_<cond>/
        color/000000.png ...        official gamma-2.2 PNG, copied unchanged
        depth_gt/000000.tiff        -> ../_shared/<organ>_<path>/depth_gt
        pose.txt                    row-major OpenCV c2w, 16 comma-separated floats,
                                    translation in millimetres
        heldout/color/*.png
        heldout/depth_gt/*.tiff
        heldout/pose.txt
        mesh_mm.ply                 ground-truth mesh, vertices in millimetres
        intrinsics.json
        stats.json                  per-frame illumination statistics

Depth is written in millimetres, not metres: EndoGSLAM's default hyper-parameters
(means3D lr, scene_radius_depth_ratio, pruning thresholds) are tuned for C3VD's
10-100 depth magnitude, and metre-scale depth (0.014-0.14) makes the position
learning rate comparable to the whole scene extent.
"""

import argparse
import json
import os
import shutil
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
from PIL import Image

M_TO_MM = 1000.0
CONDITIONS = ("A", "B1", "B2")

# Depth is stored as uint16 counts of 1/DEPTH_SCALE mm, deflate-compressed.
# The scenes span 2.8-165.4 mm, so 300 counts/mm leaves headroom to 218 mm and
# quantises at 3.3 um -- three orders of magnitude below any error we measure,
# and it keeps the upload to the cluster near 1.4 GB instead of 10 GB.
DEPTH_SCALE = 300.0
DEPTH_MAX_MM = 65535.0 / DEPTH_SCALE


def read_depth_exr(path):
    """Read a float32 axial-depth EXR in metres. Returns (H, W) float32."""
    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise RuntimeError(f"cannot read {path}")
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.float32)


def write_depth_tiff(path, depth_mm):
    """Write depth as uint16 counts of 1/DEPTH_SCALE mm, deflate-compressed."""
    if depth_mm.max() > DEPTH_MAX_MM:
        raise ValueError(f"{path}: depth {depth_mm.max():.1f} mm exceeds the "
                         f"{DEPTH_MAX_MM:.1f} mm uint16 ceiling")
    counts = np.rint(np.clip(depth_mm, 0.0, DEPTH_MAX_MM) * DEPTH_SCALE).astype(np.uint16)
    Image.fromarray(counts).save(path, format="TIFF", compression="tiff_deflate")


def pose_line(c2w):
    """Row-major 4x4 camera-to-world, translation already in millimetres."""
    return ",".join(f"{v:.9g}" for v in np.asarray(c2w, dtype=np.float64).reshape(-1))


def angular_map(h, w, fx, cx, cy):
    yy, xx = np.mgrid[0:h, 0:w]
    rad = np.sqrt((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2)
    return np.degrees(np.arctan(rad / fx)), rad, xx


def frame_stats(png_path, depth_m, ang, rad, fx, xx=None, cx=None):
    """Brightness statistics and the r^2-normalised angular illumination profile."""
    bgr = cv2.imread(png_path, cv2.IMREAD_COLOR)
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    linear = (grey / 255.0) ** 2.2

    valid = depth_m > 0
    rng = depth_m * np.sqrt(1.0 + (rad / fx) ** 2)  # euclidean range from axial Z
    normalised = linear * rng ** 2

    bands = ((0, 10), (10, 25), (25, 40), (40, 60))
    profile = []
    for lo, hi in bands:
        sel = valid & (grey > 2) & (ang >= lo) & (ang < hi)
        profile.append(float(normalised[sel].mean()) if sel.sum() > 50 else float("nan"))
    if profile[0] and np.isfinite(profile[0]):
        profile = [p / profile[0] for p in profile]

    # B1 and B2 share an angular profile; only a lateral shift separates them,
    # which a radially averaged profile cannot see.
    left = valid & (grey > 2) & (ang < 50) & (xx < cx - 80)
    right = valid & (grey > 2) & (ang < 50) & (xx > cx + 80)
    asym = (float(normalised[right].mean() / normalised[left].mean())
            if left.sum() > 50 and right.sum() > 50 else float("nan"))

    return {
        "lateral_asymmetry_rl": asym,
        "mean_grey": float(grey.mean()),
        "median_grey": float(np.median(grey)),
        "frac_dark_lt10": float((grey < 10).mean()),
        "frac_saturated_ge254": float((grey >= 254).mean()),
        "angular_profile": profile,
        "non_uniformity": float(1.0 - profile[3]) if np.isfinite(profile[3]) else float("nan"),
    }


def link(path, target):
    """Create or refresh a relative symlink, so rsync -a carries it across."""
    if os.path.islink(path) or os.path.exists(path):
        if os.path.islink(path):
            os.unlink(path)
        else:
            shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    os.symlink(target, path)


def convert_mesh(src, dst):
    """Copy mesh.ply with vertex coordinates scaled from metres to millimetres."""
    import trimesh

    mesh = trimesh.load(src, process=False)
    mesh.apply_scale(M_TO_MM)
    mesh.export(dst)


def convert_sequence(src_dir, out_root, seq_name, limit=None, skip_mesh=False):
    cams = json.load(open(os.path.join(src_dir, "cameras.json")))
    intr = cams["intrinsics"]
    assert cams["convention"] == "opencv" and cams["depth_type"] == "z", cams["convention"]
    assert cams["unit"] == "m", cams["unit"]

    fx, cx, cy = intr["fx"], intr["cx"], intr["cy"]
    h, w = intr["height"], intr["width"]
    ang, rad, xx = angular_map(h, w, fx, cx, cy)

    main_frames = cams["frames"]
    held_frames = cams.get("heldout_frames", [])
    if limit:
        main_frames = main_frames[:limit]

    depth_cache = {}  # each depth EXR is read once and reused by all conditions

    # Depth, poses and mesh are identical across the three lighting conditions,
    # so they live once under _shared/ and each scene folder links to them.
    shared = os.path.join(out_root, "_shared", seq_name)
    os.makedirs(os.path.join(shared, "depth_gt"), exist_ok=True)
    os.makedirs(os.path.join(shared, "heldout_depth_gt"), exist_ok=True)

    summary = {}
    for cond in CONDITIONS:
        out_dir = os.path.join(out_root, f"{seq_name}_{cond}")
        for sub in ("color", "heldout/color"):
            os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
        link(os.path.join(out_dir, "depth_gt"), f"../_shared/{seq_name}/depth_gt")
        link(os.path.join(out_dir, "heldout", "depth_gt"),
             f"../../_shared/{seq_name}/heldout_depth_gt")

        stats = []
        for group, frames, png_root, depth_root, prefix in (
            ("main", main_frames, os.path.join(src_dir, cond, "png"),
             os.path.join(src_dir, "depth"), ""),
            ("heldout", held_frames, os.path.join(src_dir, "heldout", cond, "png"),
             os.path.join(src_dir, "heldout", "depth"), "heldout/"),
        ):
            lines = []
            for fr in frames:
                fid = fr["id"]
                src_png = os.path.join(png_root, f"{fid}.png")
                dst_png = os.path.join(out_dir, prefix, "color", f"{fid}.png")
                if not os.path.exists(dst_png):
                    shutil.copyfile(src_png, dst_png)

                key = (depth_root, fid)
                if key not in depth_cache:
                    depth_cache[key] = read_depth_exr(os.path.join(depth_root, f"{fid}.exr"))
                depth_m = depth_cache[key]

                dst_tiff = os.path.join(
                    shared, "depth_gt" if group == "main" else "heldout_depth_gt",
                    f"{fid}.tiff")
                if not os.path.exists(dst_tiff):
                    write_depth_tiff(dst_tiff, depth_m * M_TO_MM)

                c2w = np.array(fr["c2w"], dtype=np.float64)
                c2w[:3, 3] *= M_TO_MM
                lines.append(pose_line(c2w))

                if group == "main":
                    s = frame_stats(src_png, depth_m, ang, rad, fx, xx, cx)
                    s["id"] = fid
                    stats.append(s)

            pose_file = "pose.txt" if group == "main" else "heldout/pose.txt"
            with open(os.path.join(out_dir, pose_file), "w") as f:
                f.write("\n".join(lines) + "\n")

        with open(os.path.join(out_dir, "intrinsics.json"), "w") as f:
            json.dump({
                "fx": intr["fx"], "fy": intr["fy"], "cx": cx, "cy": cy,
                "width": w, "height": h,
                "depth_unit": "mm", "pose_unit": "mm",
                "png_depth_scale": DEPTH_SCALE,
                "convention": "opencv c2w, row-major",
            }, f, indent=1)

        prof = np.array([s["angular_profile"] for s in stats], dtype=np.float64)
        agg = {
            "sequence": seq_name,
            "condition": cond,
            "num_frames": len(stats),
            "mean_grey": float(np.mean([s["mean_grey"] for s in stats])),
            "frac_dark_lt10": float(np.mean([s["frac_dark_lt10"] for s in stats])),
            "frac_saturated_ge254": float(np.mean([s["frac_saturated_ge254"] for s in stats])),
            "angular_profile_mean": np.nanmean(prof, axis=0).tolist(),
            "angular_profile_std": np.nanstd(prof, axis=0).tolist(),
            "lateral_asymmetry_rl_mean": float(np.nanmean([s["lateral_asymmetry_rl"] for s in stats])),
            "non_uniformity_mean": float(np.nanmean([s["non_uniformity"] for s in stats])),
            "non_uniformity_std": float(np.nanstd([s["non_uniformity"] for s in stats])),
        }
        with open(os.path.join(out_dir, "stats.json"), "w") as f:
            json.dump({"aggregate": agg, "per_frame": stats}, f, indent=1)

        if not skip_mesh:
            shared_mesh = os.path.join(shared, "mesh_mm.ply")
            if not os.path.exists(shared_mesh):
                convert_mesh(os.path.join(src_dir, "mesh.ply"), shared_mesh)
            link(os.path.join(out_dir, "mesh_mm.ply"), f"../_shared/{seq_name}/mesh_mm.ply")

        summary[cond] = agg
        print(f"  {seq_name}_{cond}: {len(main_frames)} main + {len(held_frames)} heldout, "
              f"mean_grey {agg['mean_grey']:.1f}, NU {agg['non_uniformity_mean']:.3f}")

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory holding <organ>_<path>/ folders")
    ap.add_argument("--out", required=True, help="output root for EndoGSLAM scenes")
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only first N main frames")
    ap.add_argument("--skip-mesh", action="store_true")
    args = ap.parse_args()

    seqs = args.sequences or sorted(
        d for d in os.listdir(args.src) if os.path.isdir(os.path.join(args.src, d))
    )
    os.makedirs(args.out, exist_ok=True)

    all_summary = {}
    for seq in seqs:
        print(f"[{seq}]")
        all_summary[seq] = convert_sequence(
            os.path.join(args.src, seq), args.out, seq,
            limit=args.limit, skip_mesh=args.skip_mesh,
        )

    with open(os.path.join(args.out, "illumination_summary.json"), "w") as f:
        json.dump(all_summary, f, indent=1)
    print(f"\nwrote {os.path.join(args.out, 'illumination_summary.json')}")


if __name__ == "__main__":
    sys.exit(main())
