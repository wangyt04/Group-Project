"""Reconstruction metrics for one EndoGSLAM run on a VR-Caps scene.

Reported per run:

  appearance  PSNR, MS-SSIM, LPIPS on held-out frames, against that scene's own
              ground-truth images. NOT comparable across lighting conditions --
              the images themselves differ in brightness and contrast.
  geometry    rendered-depth L1 and RMSE against ground-truth depth, plus
              accuracy / completeness / Chamfer of the Gaussian centres against
              the observed surface. Comparable across lighting conditions, so
              these carry the conclusion.
  tracking    ATE RMSE after Horn alignment, and the number of frames whose
              translation error exceeds a threshold ("lost" frames).

The geometry reference is the point cloud obtained by back-projecting the
ground-truth depth of the mapped frames through the ground-truth poses, expressed
in the first frame's camera coordinates to match EndoGSLAM's map. The delivered
mesh covers the whole organ including parts the camera never saw, so completeness
against it would be dominated by unobservable surface.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import open3d as o3d
import torch
from PIL import Image

DEPTH_SCALE = 300.0  # matches tools/convert_vrcaps.py
LOST_FRAME_MM = 5.0  # translation error above which a tracked frame counts as lost


def read_depth(path):
    return np.array(Image.open(path), dtype=np.float64) / DEPTH_SCALE


def read_pose_file(path):
    """16 comma-separated floats per line, row-major. eval_save leaves a trailing
    comma on each line, so empty tokens are dropped."""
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


def appearance_metrics(gt_color_dir, render_color_dir, lpips_model, ms_ssim):
    renders = sorted(glob.glob(os.path.join(render_color_dir, "*.png")))
    out = {"psnr": [], "ms_ssim": [], "lpips": []}
    for r in renders:
        idx = int(os.path.basename(r).split("_")[-1].split(".")[0])
        g = os.path.join(gt_color_dir, f"{idx:06d}.png")
        if not os.path.exists(g):
            continue
        ri = np.asarray(Image.open(r).convert("RGB"), dtype=np.float64)
        gi = np.asarray(Image.open(g).convert("RGB"), dtype=np.float64)
        out["psnr"].append(psnr(gi, ri))

        rt = torch.from_numpy(ri.transpose(2, 0, 1)[None] / 255.0).float()
        gt_ = torch.from_numpy(gi.transpose(2, 0, 1)[None] / 255.0).float()
        out["ms_ssim"].append(float(ms_ssim(rt, gt_, data_range=1.0)))
        with torch.no_grad():
            out["lpips"].append(float(lpips_model(rt * 2 - 1, gt_ * 2 - 1).item()))
    return out


def depth_metrics(gt_depth_dir, render_depth_dir):
    renders = sorted(glob.glob(os.path.join(render_depth_dir, "*.tiff")))
    l1, rmse, cov = [], [], []
    for r in renders:
        idx = int(os.path.basename(r).split("_")[-1].split(".")[0])
        g = os.path.join(gt_depth_dir, f"{idx:06d}.tiff")
        if not os.path.exists(g):
            continue
        rd = np.array(Image.open(r), dtype=np.float64)  # float32 tiff, millimetres
        gd = read_depth(g)
        m = (gd > 0) & (rd > 0) & np.isfinite(rd)
        if m.sum() < 100:
            continue
        d = rd[m] - gd[m]
        l1.append(float(np.abs(d).mean()))
        rmse.append(float(np.sqrt((d ** 2).mean())))
        cov.append(float(m.mean()))
    return {"depth_l1_mm": l1, "depth_rmse_mm": rmse, "render_coverage": cov}


def backproject(depth_mm, c2w, fx, fy, cx, cy, stride=4):
    h, w = depth_mm.shape
    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    z = depth_mm[::stride, ::stride]
    m = z > 0
    xs, ys, z = xs[m], ys[m], z[m]
    x = (xs + 0.5 - cx) / fx * z
    y = (ys + 0.5 - cy) / fy * z
    pts = np.stack([x, y, z, np.ones_like(z)], axis=0)
    return (c2w @ pts)[:3].T


def reference_cloud(scene_dir, intr, frame_stride=8, voxel_mm=0.3):
    """Observed surface from the ground-truth depth of the mapped frames.

    EndoGSLAM loads poses with relative_pose=True, so its map lives in the first
    frame's camera coordinates, not world coordinates. The reference cloud has to
    be expressed the same way or the Chamfer distance compares two different
    frames of reference.
    """
    poses = read_pose_file(os.path.join(scene_dir, "pose.txt"))
    to_first = np.linalg.inv(poses[0])
    files = sorted(glob.glob(os.path.join(scene_dir, "depth_gt", "*.tiff")))
    pts = []
    for i in range(0, len(files), frame_stride):
        pts.append(backproject(read_depth(files[i]), to_first @ poses[i],
                               intr["fx"], intr["fy"], intr["cx"], intr["cy"]))
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.concatenate(pts))
    return cloud.voxel_down_sample(voxel_mm)


def cloud_metrics(means3d_ply, ref_cloud, trim_percentile=95):
    """Accuracy, completeness and Chamfer in millimetres.

    Gaussian centres outside the observed region (floaters behind surfaces) would
    otherwise dominate the mean, so accuracy is also reported trimmed at the 95th
    percentile. Both the raw and trimmed numbers are given.
    """
    est = o3d.io.read_point_cloud(means3d_ply)
    est = est.voxel_down_sample(0.3)
    if len(est.points) == 0:
        return {}

    d_est_to_ref = np.asarray(est.compute_point_cloud_distance(ref_cloud))
    d_ref_to_est = np.asarray(ref_cloud.compute_point_cloud_distance(est))

    acc = float(d_est_to_ref.mean())
    acc_trim = float(d_est_to_ref[d_est_to_ref <= np.percentile(d_est_to_ref, trim_percentile)].mean())
    comp = float(d_ref_to_est.mean())
    return {
        "accuracy_mm": acc,
        "accuracy_mm_trim95": acc_trim,
        "completeness_mm": comp,
        "chamfer_mm": 0.5 * (acc + comp),
        "chamfer_mm_trim95": 0.5 * (acc_trim + comp),
        "recall_1mm": float((d_ref_to_est < 1.0).mean()),
        "num_gaussians": len(est.points),
    }


def horn_align(model, data):
    """Closed-form similarity-free rigid alignment (Horn). Columns are points."""
    mc = model - model.mean(1, keepdims=True)
    dc = data - data.mean(1, keepdims=True)
    W = dc @ mc.T
    U, _, Vh = np.linalg.svd(W)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vh) < 0:
        S[2, 2] = -1
    rot = U @ S @ Vh
    trans = data.mean(1, keepdims=True) - rot @ model.mean(1, keepdims=True)
    err = (rot @ model + trans) - data
    return np.sqrt((err ** 2).sum(axis=0))


def tracking_metrics(eval_dir):
    gp = os.path.join(eval_dir, "gt_train_w2c.txt")
    ep = os.path.join(eval_dir, "est_w2c.txt")
    if not (os.path.exists(gp) and os.path.exists(ep)):
        return {}
    gt, est = read_pose_file(gp), read_pose_file(ep)
    n = min(len(gt), len(est))
    # Both files are written by eval_save in the first frame's reference, and
    # horn_align removes any residual rigid offset anyway.
    # w2c -> camera centre in world
    gc = np.array([-(g[:3, :3].T @ g[:3, 3]) for g in gt[:n]]).T
    ec = np.array([-(e[:3, :3].T @ e[:3, 3]) for e in est[:n]]).T
    err = horn_align(ec, gc)
    return {
        "ate_rmse_mm": float(np.sqrt((err ** 2).mean())),
        "ate_mean_mm": float(err.mean()),
        "ate_max_mm": float(err.max()),
        "lost_frames": int((err > LOST_FRAME_MM).sum()),
        "num_poses": int(n),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="converted scene folder")
    ap.add_argument("--run", required=True, help="EndoGSLAM run folder")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import lpips
    from pytorch_msssim import ms_ssim

    eval_dir = os.path.join(args.run, "eval")
    intr = json.load(open(os.path.join(args.scene, "intrinsics.json")))

    lpips_model = lpips.LPIPS(net="alex")
    result = {
        "scene": os.path.basename(args.scene),
        "run": args.run,
    }
    app = appearance_metrics(os.path.join(args.scene, "color"),
                             os.path.join(eval_dir, "color"), lpips_model, ms_ssim)
    dep = depth_metrics(os.path.join(args.scene, "depth_gt"),
                        os.path.join(eval_dir, "depth_f32"))
    for k, v in list(app.items()) + list(dep.items()):
        result[k] = float(np.mean(v)) if v else None
        result[k + "_per_frame"] = v

    result.update(tracking_metrics(eval_dir))

    means = os.path.join(args.run, "means3D.ply")
    if os.path.exists(means):
        ref = reference_cloud(args.scene, intr)
        result["reference_points"] = len(ref.points)
        result.update(cloud_metrics(means, ref))

    out = args.out or os.path.join(args.run, "recon_metrics.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=1)

    # A diverged run can leave metrics undefined (no valid rendered depth at all).
    # That is a result worth recording, so it must not crash the summary line.
    def show(key, nd=3):
        v = result.get(key)
        return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "n/a"

    print(f"{result['scene']}  PSNR {show('psnr', 2)}  "
          f"depthL1 {show('depth_l1_mm')} mm  "
          f"chamfer {show('chamfer_mm_trim95')} mm  "
          f"ATE {show('ate_rmse_mm')} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
