"""Our counterpart of the paper's Figure 9: one camera position, different light angles.
Rows: narrow spotlight (old L2, 60 deg cone) and wide spotlight (new L2, 160 deg cone), PR-ENDO and Unity truth.
Usage: make_fig9_style.py <gt_dir> <old_pred_dir> <new_eval_dir> <out.png> [frame]
"""
import sys
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont

GT, PRED, EVAL, OUT = sys.argv[1:5]
FR = sys.argv[5] if len(sys.argv) > 5 else "0048"
W, H, GAP, LEFT, TOP = 480, 384, 8, 150, 78
COLS = [("L2_yaw-20", "beam 20 deg left"), ("L2_fwd", "beam forward"), ("L2_yaw+20", "beam 20 deg right")]
big = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)


def old_gt(cfg):
    with OpenEXR.File(f"{GT}/relight/gt/{cfg}/noshadow/{FR}.exr") as f:
        a = np.asarray(f.channels()["RGB"].pixels, np.float32)
    a = np.clip(a, 0, 1) ** (1 / 2.2)
    return Image.fromarray((a * 255).round().astype(np.uint8)).resize((W, H), Image.LANCZOS)


def old_pred(cfg): return Image.open(f"{PRED}/{cfg}/{FR}.png").convert("RGB").resize((W, H), Image.LANCZOS)


def panel(cfg, i):                                    # tiles in compare.py panels: 320x256 at x = 4 + i*322, y = 48
    p = Image.open(f"{EVAL}/panels/{cfg}/noshadow/{FR}.jpg").convert("RGB")
    return p.crop((4 + i * 322, 48, 4 + i * 322 + 320, 48 + 256)).resize((W, H), Image.LANCZOS)


ROWS = [("Narrow spotlight", "(60 deg cone)", "PR-ENDO", old_pred),
        ("Narrow spotlight", "(60 deg cone)", "Unity truth", old_gt),
        ("Wide spotlight", "(160 deg cone, x4)", "PR-ENDO", lambda c: panel(c, 2)),
        ("Wide spotlight", "(160 deg cone, x4)", "Unity truth", lambda c: panel(c, 1))]

canvas = Image.new("RGB", (LEFT + 3 * W + 4 * GAP, TOP + 4 * (H + GAP) + 8), "white")
d = ImageDraw.Draw(canvas)
title = f"One camera position (view {FR}), different light angles"
d.text(((canvas.width - d.textlength(title, font=big)) / 2, 12), title, font=big, fill="black")
for j, (_, lab) in enumerate(COLS):
    x = LEFT + GAP + j * (W + GAP)
    d.text((x + (W - d.textlength(lab, font=font)) / 2, 50), lab, font=font, fill=(60, 60, 60))
for i, (a, b, c, fn) in enumerate(ROWS):
    y = TOP + i * (H + GAP)
    for k, (t, col) in enumerate([(a, "black"), (b, (90, 90, 90)), (c, (20, 80, 170) if c == "PR-ENDO" else (150, 90, 20))]):
        d.text((10, y + H / 2 - 36 + k * 24), t, font=font, fill=col)
    for j, (cfg, _) in enumerate(COLS):
        canvas.paste(fn(cfg), (LEFT + GAP + j * (W + GAP), y))
canvas.save(OUT)
print(OUT, canvas.size)
