#!/usr/bin/env python3
"""What PR-ENDO loses when the light stops being bound to the camera.

Same header layout as tools/make_compare_gifs.py: the config, frame and
"PRENDO" on the left, and on the right the change in PSNR caused by moving the
light -- negative means PR-ENDO got worse once the light left the camera.
Each pane is a PR-ENDO render; the Unity GT is what the PSNR is measured
against, not something the panel shows.

The comparison is PR-ENDO against itself, across one variable:

    L0        light bound to the camera, offset (0,0,0)  <- reference condition
    L3_*      light translated off the optical centre by a multiple of d_ref

Every pane is PR-ENDO vs the Unity GT for that same light position, so the PSNR
in the header is directly comparable between the two conditions, and the drop
from L0 to L3 is the cost of decoupling the light from the camera.

    ~/miniconda3/envs/pr-endo/bin/python demo/make_l3_light_decoupling.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]      # Group-Project/
sys.path.insert(0, str(REPO / "relight_eval"))
DATA = REPO.parent                               # my_repo/, where PR-ENDO-data sits

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import relight_io as io

W, H = 600, 480
HEADER_H = 56
GAP = 4

# The reference condition, then the six L3 offsets that have ground truth.
BOUND = ("L0", "light bound to the camera, offset (0,0,0)")
OFFSETS = [
    ("L3_r0.10", "light offset right 0.10 d_ref"),
    ("L3_r0.25", "light offset right 0.25 d_ref"),
    ("L3_r0.50", "light offset right 0.50 d_ref"),
    ("L3_u0.25", "light offset up 0.25 d_ref"),
    ("L3_f+0.25", "light offset forward +0.25 d_ref"),
    ("L3_f-0.25", "light offset back -0.25 d_ref"),
]


def load_font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT = load_font(18)
FONT_SMALL = load_font(14)


def psnr(a, b, mask):
    if a is None or not mask.any():
        return float("nan")
    return float(-10 * np.log10(max(float(((a - b) ** 2)[mask].mean()), 1e-12)))


def to_pil(rgb, gain=1.0):
    """gain brightens the pane for viewing only; PSNR is computed before this."""
    return Image.fromarray(
        np.round(np.clip(rgb * gain, 0, 1) * 255).astype(np.uint8)).resize(
        (W, H), Image.Resampling.LANCZOS)


def label(im, text):
    draw = ImageDraw.Draw(im)
    bbox = draw.textbbox((0, 0), text, font=FONT)
    draw.rectangle((0, 0, bbox[2] + 8, bbox[3] + 6), fill=(0, 0, 0))
    draw.text((4, 2), text, fill=(255, 255, 255), font=FONT)
    return im


def pane_image(pred_rgb, title, subtitle, delta, gain):
    """delta is the PSNR change against the bound-light condition; None on the
    bound pane itself, which is the reference every other pane is measured from."""
    canvas = Image.new("RGB", (W, HEADER_H + H), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 5), title, fill=(255, 255, 255), font=FONT)
    if delta is None:
        right, colour = "reference", (200, 230, 255)
    else:
        right = f"{delta:+.2f} dB"
        colour = (255, 140, 120) if delta < 0 else (150, 230, 170)
    tw = draw.textbbox((0, 0), right, font=FONT)[2]
    draw.text((W - tw - 6, 6), right, fill=colour, font=FONT)
    draw.text((6, 33), subtitle, fill=(150, 150, 150), font=FONT_SMALL)
    canvas.paste(to_pil(pred_rgb, gain), (0, HEADER_H))
    return canvas


def choose_frames(frames, n):
    frames = sorted(frames)
    if len(frames) <= n:
        return frames
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return [frames[i] for i in sorted(set(idx))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", type=Path,
                    default=DATA / "PR-ENDO-data/P1_611_eval/VRCaps_lumen_100_v2")
    ap.add_argument("--pred", type=Path,
                    default=DATA / "PR-ENDO-data/P1_download/nonl2")
    ap.add_argument("--out", type=Path, default=REPO / "demo")
    ap.add_argument("--n-frames", type=int, default=4)
    ap.add_argument("--sweep-frame", default="0020")
    ap.add_argument("--gain", type=float, default=1.5,
                    help="display-only brightness gain; PSNR uses the unscaled images")
    args = ap.parse_args()

    ds = io.Dataset(args.eval_root.resolve())
    pred_root = args.pred.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    depth_cache: dict[str, np.ndarray] = {}

    def valid_mask(frame):
        if frame not in depth_cache:
            d = ds.load_depth(frame)
            depth_cache[frame] = np.isfinite(d) & (d > 0)
        return depth_cache[frame]

    def one(cfg, frame, variant, caption, bound_db=None):
        """One PRENDO-over-GT pane for (cfg, frame). Returns (image, psnr)."""
        gt_lin = ds.load_gt(cfg, variant, frame)
        pred_path = pred_root / cfg / f"{frame}.png"
        if gt_lin is None or not pred_path.exists():
            return None, float("nan")
        gt = io.encode(gt_lin)
        pred = io.read_png(pred_path)
        db = psnr(pred, gt, valid_mask(frame))
        if bound_db is not None and np.isfinite(bound_db):
            delta = db - bound_db
            sub = f"{caption}   |   PSNR {db:.2f} dB   vs bound {bound_db:.2f} dB"
        else:
            delta = None
            sub = f"{caption}   |   PSNR {db:.2f} dB"
        return pane_image(pred, f"{cfg}  frame {frame}  PRENDO",
                          sub, delta, args.gain), db

    def save(images, name, duration):
        if not images:
            print("skip", name, "- nothing to write")
            return
        images[0].save(out / name, save_all=True, append_images=images[1:],
                       duration=duration, loop=0, optimize=True)
        print(f"{name}  {len(images)} panes  {(out / name).stat().st_size / 1e6:.2f} MB")

    def gt_frames(cfg, variant):
        return sorted(p.stem for p in (ds.relight / "gt" / cfg / variant).glob("*.exr"))

    frame = args.sweep_frame
    bound_im, bound_db = one(*BOUND[:1], frame, "noshadow", BOUND[1])

    # Two rows of four, each row opening with the bound-light reference so the
    # offsets in that row are read against something on the same line:
    #   row 1  reference, then the lateral sweep right 0.10 / 0.25 / 0.50
    #   row 2  reference, then up / forward / back
    rows = [["L3_r0.10", "L3_r0.25", "L3_r0.50"],
            ["L3_u0.25", "L3_f+0.25", "L3_f-0.25"]]
    captions = dict(OFFSETS)
    grid, scored = [], []
    for row in rows:
        panes = [bound_im]
        for cfg in row:
            im, db = one(cfg, frame, "noshadow", captions[cfg], bound_db)
            if im is None:
                continue
            panes.append(im)
            scored.append((cfg, db))
        grid.append(panes)

    cols = max(len(r) for r in grid)
    pane_h = bound_im.height
    title_h = 40
    sheet = Image.new("RGB", (W * cols, title_h + pane_h * len(grid)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 4), f"PR-ENDO  frame {frame}:  light bound to the camera vs light "
                      f"moved off the optical centre", fill=(255, 255, 255), font=FONT)
    draw.text((8, 24), "Each pane is a PR-ENDO render; the header shows the PSNR "
                       "change against the bound-light reference on the left of its row.",
              fill=(150, 150, 150), font=FONT_SMALL)
    for r, panes in enumerate(grid):
        for c, im in enumerate(panes):
            sheet.paste(im, (W * c, title_h + pane_h * r))
    name = f"l3_light_decoupling_{frame}.png"
    sheet.save(out / name)
    print(f"{name}  {sheet.size}  {(out / name).stat().st_size / 1e6:.2f} MB")

    save([bound_im] + [one(cfg, frame, "noshadow", captions[cfg], bound_db)[0]
                       for row in rows for cfg in row],
         f"l3_light_decoupling_{frame}.gif", 1300)

    print(f"  L0 light bound {bound_db:.2f} dB")
    for cfg, db in scored:
        print(f"    {cfg:<12} {db:6.2f} dB   {db - bound_db:+6.2f} vs bound")


if __name__ == "__main__":
    main()
