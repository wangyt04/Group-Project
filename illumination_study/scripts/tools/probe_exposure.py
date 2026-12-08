"""Diagnose why uniform illumination (A) scores worse than the spotlights (B1/B2).

Runs EndoDAC over several variants of the same sequence and decomposes the error
by field angle, which separates three competing explanations:

  H-exposure      A is simply under-exposed for a SCARED-trained network.
                  Control: apply a global gain to A so its mean linear radiance
                  matches B1. A global gain cannot change the angular profile,
                  so if the ordering flips, exposure was the driver.
  H-uniformity-null  the network is insensitive to angular falloff.
  H-masked        the uniformity effect exists but is hidden by exposure. Then
                  B1/B2 must be relatively worse in the periphery, where the
                  spotlight falls off, even while better overall.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import models.endodac as endodac
from utils.layers import disp_to_depth

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_vrcaps import DEPTH_SCALE, load_model, MIN_DEPTH

BANDS = ((0, 10), (10, 25), (25, 40), (40, 60))


def linear(img_u8):
    return (img_u8.astype(np.float64) / 255.0) ** 2.2


def encode(lin):
    return np.clip(255.0 * np.clip(lin, 0, 1) ** (1 / 2.2), 0, 255).astype(np.uint8)


@torch.no_grad()
def predict(depther, feed_hw, images, out_h, out_w):
    feed_height, feed_width = feed_hw
    to_tensor = transforms.ToTensor()
    preds = np.empty((len(images), out_h, out_w), dtype=np.float32)
    for i, arr in enumerate(images):
        im = Image.fromarray(arr).resize((feed_width, feed_height), Image.LANCZOS)
        out = depther(to_tensor(im).unsqueeze(0).cuda())
        sd, _ = disp_to_depth(out[("disp", 0)], 0.1, 150.0)
        sd = torch.nn.functional.interpolate(sd, size=(out_h, out_w),
                                             mode="bilinear", align_corners=False)
        preds[i] = (1.0 / sd[0, 0]).cpu().numpy()
    return preds


def load_images(scene, ids):
    return [np.asarray(Image.open(os.path.join(scene, "color", f"{i}.png")).convert("RGB"))
            for i in ids]


def load_depth(scene, ids):
    return np.stack([np.array(Image.open(os.path.join(scene, "depth_gt", f"{i}.tiff")),
                              dtype=np.float32) / DEPTH_SCALE for i in ids])


def gain_match(src_imgs, ref_imgs):
    """Scale src linear radiance so its mean matches ref. Angular profile intact."""
    s = np.mean([linear(a).mean() for a in src_imgs])
    r = np.mean([linear(a).mean() for a in ref_imgs])
    k = r / s
    return [encode(linear(a) * k) for a in src_imgs], float(k)


def evaluate(gt, pred, ang):
    """Global AbsRel/d1 plus AbsRel within each field-angle band."""
    rows, band_rows = [], []
    for i in range(len(gt)):
        g, p = gt[i], pred[i]
        m = (g > MIN_DEPTH) & np.isfinite(p) & (p > 0)
        if m.sum() < 100:
            continue
        scale = np.median(g[m]) / np.median(p[m])
        ps = p * scale
        rel = np.abs(g - ps) / np.maximum(g, MIN_DEPTH)
        thr = np.maximum(g / np.maximum(ps, 1e-9), ps / np.maximum(g, 1e-9))
        rows.append((rel[m].mean(), (thr[m] < 1.25).mean()))
        band_rows.append([rel[m & (ang >= lo) & (ang < hi)].mean() for lo, hi in BANDS])
    rows = np.array(rows)
    bands = np.array(band_rows)
    # Peripheral degradation: the 40-60 deg band minus the 25-40 deg band, within
    # the same frame. Differencing inside a frame cancels exposure and domain
    # offsets, leaving the spatial signature the spotlight actually imposes.
    periph = bands[:, 3] - bands[:, 2]
    return {
        "abs_rel": float(rows[:, 0].mean()),
        "d1": float(rows[:, 1].mean()),
        "abs_rel_per_frame": rows[:, 0].tolist(),
        "abs_rel_by_band": np.nanmean(bands, axis=0).tolist(),
        "abs_rel_by_band_per_frame": bands.tolist(),
        "periph_index": float(periph.mean()),
        "periph_index_per_frame": periph.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sequence", default="colon_forward")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    depther, fh, fw = load_model(args.weights, args.pretrained)

    scenes = {c: os.path.join(args.data, f"{args.sequence}_{c}") for c in ("A", "B1", "B2")}
    intr = json.load(open(os.path.join(scenes["A"], "intrinsics.json")))
    h, w, fx, cx, cy = intr["height"], intr["width"], intr["fx"], intr["cx"], intr["cy"]
    yy, xx = np.mgrid[0:h, 0:w]
    ang = np.degrees(np.arctan(np.sqrt((xx + .5 - cx) ** 2 + (yy + .5 - cy) ** 2) / fx))

    ids = sorted(f[:-4] for f in os.listdir(os.path.join(scenes["A"], "color"))
                 if f.endswith(".png"))[::args.stride]
    gt = load_depth(scenes["A"], ids)
    imgs = {c: load_images(scenes[c], ids) for c in scenes}

    variants = dict(imgs)
    variants["A_gain_to_B1"], k_up = gain_match(imgs["A"], imgs["B1"])
    variants["B1_gain_to_A"], k_dn = gain_match(imgs["B1"], imgs["A"])
    print(f"gain A->B1 = {k_up:.3f}x   gain B1->A = {k_dn:.3f}x")
    for c in ("A", "B1", "B2"):
        variants[f"{c}_matched"], k = gain_match(imgs[c], imgs["B1"])
        print(f"gain {c}->common = {k:.3f}x")

    results = {}
    for name, ims in variants.items():
        pred = predict(depther, (fh, fw), ims, h, w)
        r = evaluate(gt, pred, ang)
        r["mean_grey"] = float(np.mean([im.mean() for im in ims]))
        results[name] = r
        bands = "  ".join(f"{v:.4f}" for v in r["abs_rel_by_band"])
        print(f"{name:14s} grey {r['mean_grey']:5.1f}  AbsRel {r['abs_rel']:.4f}  "
              f"d1 {r['d1']:.4f}  periph {r['periph_index']:.4f}  | by band {bands}")

    with open(args.out, "w") as f:
        json.dump({"sequence": args.sequence, "frames": len(ids),
                   "bands_deg": BANDS, "results": results}, f, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
