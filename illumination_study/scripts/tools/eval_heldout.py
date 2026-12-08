"""Novel-view evaluation on the eight off-path held-out cameras.

The every-eighth-frame split that EndoGSLAM evaluates on is temporal
interpolation: those cameras sit on the same trajectory as the mapped ones. The
delivery also ships eight cameras deliberately offset from the path, which test
whether the map holds up away from the trajectory. This renders the final
Gaussians from those poses and scores them.

Only runs with ground-truth poses are evaluated. Under native tracking the map
sits in a slightly drifted frame, so rendering ground-truth held-out poses into
it would charge the novel-view metric for tracking error.

    python tools/eval_heldout.py --scene work/data/<scene> \\
        --run work/runs/VRCaps_<src>_gtpose/<scene> --endogslam EndoGSLAM
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

DEPTH_SCALE = 300.0


def read_pose_file(path):
    rows = []
    with open(path) as f:
        for ln in f:
            vals = [float(v) for v in ln.split(",") if v.strip()]
            if len(vals) == 16:
                rows.append(np.array(vals).reshape(4, 4))
    return rows


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--endogslam", default=None)
    ap.add_argument("--save-renders", action="store_true")
    args = ap.parse_args()

    repo = args.endogslam or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "EndoGSLAM")
    sys.path.insert(0, os.path.abspath(repo))
    from utils.recon_helpers import setup_camera
    from utils.slam_helpers import (transform_to_frame_eval,
                                    transformed_params2rendervar,
                                    transformed_params2depthplussilhouette)
    from diff_gaussian_rasterization import GaussianRasterizer as Renderer
    import lpips
    from pytorch_msssim import ms_ssim

    intr = json.load(open(os.path.join(args.scene, "intrinsics.json")))
    K = np.array([[intr["fx"], 0, intr["cx"]],
                  [0, intr["fy"], intr["cy"]],
                  [0, 0, 1]])
    h, w = intr["height"], intr["width"]

    params = dict(np.load(os.path.join(args.run, "params.npz"), allow_pickle=True))
    params = {k: torch.tensor(v).cuda().float() for k, v in params.items()
              if isinstance(v, np.ndarray) and v.dtype != object}

    # The map lives in the first mapped frame's camera coordinates.
    main_poses = read_pose_file(os.path.join(args.scene, "pose.txt"))
    to_map = np.linalg.inv(main_poses[0])
    held_poses = read_pose_file(os.path.join(args.scene, "heldout", "pose.txt"))
    held_ids = sorted(f[:-4] for f in
                      os.listdir(os.path.join(args.scene, "heldout", "color"))
                      if f.endswith(".png"))

    first_w2c = np.eye(4)
    cam = setup_camera(w, h, K, first_w2c, use_simplification=True)

    lpips_model = lpips.LPIPS(net="alex")
    out = {"scene": os.path.basename(args.scene), "run": args.run,
           "psnr": [], "ms_ssim": [], "lpips": [],
           "depth_l1_mm": [], "depth_rmse_mm": [], "coverage": []}

    if args.save_renders:
        rdir = os.path.join(args.run, "heldout_render")
        os.makedirs(rdir, exist_ok=True)

    for fid, c2w in zip(held_ids, held_poses):
        w2c = torch.tensor(np.linalg.inv(to_map @ c2w)).cuda().float()
        pts = transform_to_frame_eval(params, rel_w2c=w2c)

        with torch.no_grad():
            im, _, _ = Renderer(raster_settings=cam)(
                **transformed_params2rendervar(params, pts))
            depth_sil, _, _ = Renderer(raster_settings=cam)(
                **transformed_params2depthplussilhouette(
                    params, torch.tensor(first_w2c).cuda().float(), pts))
        render_rgb = torch.clamp(im, 0, 1)
        render_depth = depth_sil[0]

        gt_rgb = np.asarray(Image.open(os.path.join(
            args.scene, "heldout", "color", f"{fid}.png")).convert("RGB"), dtype=np.float64)
        gt_depth = np.array(Image.open(os.path.join(
            args.scene, "heldout", "depth_gt", f"{fid}.tiff")), dtype=np.float64) / DEPTH_SCALE

        rgb_np = (render_rgb.permute(1, 2, 0).cpu().numpy() * 255.0)
        out["psnr"].append(psnr(gt_rgb, rgb_np))
        g = torch.from_numpy(gt_rgb.transpose(2, 0, 1)[None] / 255.0).float()
        r = render_rgb[None].cpu().float()
        out["ms_ssim"].append(float(ms_ssim(r, g, data_range=1.0)))
        with torch.no_grad():
            out["lpips"].append(float(lpips_model(r * 2 - 1, g * 2 - 1).item()))

        rd = render_depth.cpu().numpy()
        m = (gt_depth > 0) & (rd > 0) & np.isfinite(rd)
        if m.sum() > 100:
            d = rd[m] - gt_depth[m]
            out["depth_l1_mm"].append(float(np.abs(d).mean()))
            out["depth_rmse_mm"].append(float(np.sqrt((d ** 2).mean())))
            out["coverage"].append(float(m.mean()))

        if args.save_renders:
            Image.fromarray(np.clip(rgb_np, 0, 255).astype(np.uint8)).save(
                os.path.join(rdir, f"{fid}.png"))

    summary = {k: (float(np.mean(v)) if isinstance(v, list) and v else v)
               for k, v in out.items()}
    summary["per_view"] = {k: v for k, v in out.items() if isinstance(v, list)}
    path = os.path.join(args.run, "heldout_metrics.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"{summary['scene']} heldout: PSNR {summary['psnr']:.2f}  "
          f"depthL1 {summary['depth_l1_mm']:.3f} mm  "
          f"coverage {summary['coverage']:.3f}  -> {path}")


if __name__ == "__main__":
    sys.exit(main())
