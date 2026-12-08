"""Compute stats.json (illumination characterisation) for any converted scene.

tools/convert_vrcaps.py writes this for the as-delivered scenes as it goes; the
exposure-matched scenes produced by tools/match_exposure.py need the same
numbers, which is what this recomputes from the colour images on disk.
"""

import argparse
import json
import os
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_vrcaps import DEPTH_SCALE, angular_map, frame_stats  # noqa: E402


def scene_stats(scene_dir):
    intr = json.load(open(os.path.join(scene_dir, "intrinsics.json")))
    ang, rad, xx = angular_map(intr["height"], intr["width"],
                               intr["fx"], intr["cx"], intr["cy"])
    ids = sorted(f[:-4] for f in os.listdir(os.path.join(scene_dir, "color"))
                 if f.endswith(".png"))

    stats = []
    for fid in ids:
        counts = np.array(Image.open(os.path.join(scene_dir, "depth_gt", f"{fid}.tiff")),
                          dtype=np.float64)
        depth_m = counts / DEPTH_SCALE / 1000.0  # frame_stats expects metres
        s = frame_stats(os.path.join(scene_dir, "color", f"{fid}.png"),
                        depth_m, ang, rad, intr["fx"], xx, intr["cx"])
        s["id"] = fid
        stats.append(s)

    prof = np.array([s["angular_profile"] for s in stats], dtype=np.float64)
    name = os.path.basename(scene_dir)
    agg = {
        "sequence": name.rsplit("_", 1)[0],
        "condition": name.rsplit("_", 1)[1],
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
    with open(os.path.join(scene_dir, "stats.json"), "w") as f:
        json.dump({"aggregate": agg, "per_frame": stats}, f, indent=1)
    print(f"  {name}: NU {agg['non_uniformity_mean']:.3f}  "
          f"asym {agg['lateral_asymmetry_rl_mean']:.3f}  "
          f"grey {agg['mean_grey']:.1f}  dark {100*agg['frac_dark_lt10']:.3f}%")
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    args = ap.parse_args()
    for s in args.scenes:
        scene_stats(s)


if __name__ == "__main__":
    sys.exit(main())
