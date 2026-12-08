"""Side-by-side GIF: Unity ground truth (left) vs PR-ENDO relit prediction (right), cycling through light configs."""
import json
import os
import sys

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont

GT, PRED, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
FRAME = sys.argv[4] if len(sys.argv) > 4 else None
L = json.load(open(f"{GT}/relight/lights.json"))

# (config, caption, seconds)
SEQ = [("L0", "Base light: point light at the camera", 1.6)]
SEQ += [("L1_s0.5", "Intensity x 0.5", 1.2), ("L1_s2.0", "Intensity x 2", 1.2), ("L0", "Base light", 0.8)]
SEQ += [("L2_fwd", "Spotlight, pointing forward", 1.2)]
for y in [10, 20, 40, 20, 10, 0, -10, -20, -40, -20, -10, 0]:
    SEQ.append((f"L2_yaw{y:+d}" if y else "L2_fwd", f"Spotlight, yaw {y:+d} deg" if y else "Spotlight, pointing forward", 0.6))
for p in [20, 0, -20, 0]:
    SEQ.append((f"L2_pitch{p:+d}" if p else "L2_fwd", f"Spotlight, pitch {p:+d} deg" if p else "Spotlight, pointing forward", 0.7))
SEQ += [("L0", "Base light", 0.8),
        ("L3_r0.10", "Light moved right by 0.10 x working distance", 1.0),
        ("L3_r0.25", "Light moved right by 0.25 x working distance", 1.0),
        ("L3_r0.50", "Light moved right by 0.50 x working distance", 1.2),
        ("L3_u0.25", "Light moved up by 0.25 x working distance", 1.2),
        ("L3_f+0.25", "Light moved forward by 0.25 x working distance", 1.2),
        ("L3_f-0.25", "Light moved back by 0.25 x working distance", 1.2),
        ("L0", "Base light", 0.8),
        ("L4_red", "Light colour: red", 1.0), ("L4_green", "Light colour: green", 1.0), ("L4_blue", "Light colour: blue", 1.0)]


def gt_path(cfg, fr):
    v = "shadow" if cfg.startswith("L3") else "noshadow"
    return f"{GT}/relight/gt/{cfg}/{v}/{fr}.exr"


def pred_path(cfg, fr): return f"{PRED}/{cfg}/{fr}.png"


need = sorted({c for c, _, _ in SEQ})
valid = {}
for e in L["frames"]:
    if e["valid"] and os.path.exists(gt_path(e["config"], e["frame"])) and os.path.exists(pred_path(e["config"], e["frame"])):
        valid.setdefault(e["frame"], set()).add(e["config"])
full = sorted(f for f, s in valid.items() if set(need) <= s)
print("frames with every config:", full)
fr = FRAME or full[len(full) // 2]
print("using frame", fr)

W, H, PAD, TOP, BOT = 540, 432, 8, 34, 40
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)


def load_gt(cfg):
    with OpenEXR.File(gt_path(cfg, fr)) as f:
        a = np.asarray(f.channels()["RGB"].pixels, np.float32)
    a = np.clip(a, 0, 1) ** (1 / 2.2)                       # same display encoding as the training PNGs
    return Image.fromarray((a * 255).round().astype(np.uint8)).resize((W, H), Image.LANCZOS)


def load_pred(cfg):
    return Image.open(pred_path(cfg, fr)).convert("RGB").resize((W, H), Image.LANCZOS)


frames, durations = [], []
for cfg, caption, sec in SEQ:
    canvas = Image.new("RGB", (2 * W + 3 * PAD, TOP + H + BOT), (18, 18, 20))
    d = ImageDraw.Draw(canvas)
    canvas.paste(load_gt(cfg), (PAD, TOP))
    canvas.paste(load_pred(cfg), (2 * PAD + W, TOP))
    d.text((PAD + 2, 8), "Unity ground truth", font=font, fill=(235, 235, 235))
    d.text((2 * PAD + W + 2, 8), "PR-ENDO relighting", font=font, fill=(235, 235, 235))
    d.text((PAD + 2, TOP + H + 11), caption, font=font, fill=(255, 214, 102))
    tag = f"{cfg}  |  view {fr}"
    d.text((canvas.width - PAD - d.textlength(tag, font=small), TOP + H + 13), tag, font=small, fill=(150, 150, 155))
    frames.append(canvas)
    durations.append(int(sec * 1000))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
pal = [f.quantize(colors=256, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG) for f in frames]
pal[0].save(OUT, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=False, disposal=1)
print(OUT, f"{os.path.getsize(OUT) / 1e6:.1f} MB", len(frames), "frames", sum(durations) / 1000, "s")
frames[0].save(OUT.replace(".gif", "_first.png"))
frames[8].save(OUT.replace(".gif", "_check_spot.png"))
frames[25].save(OUT.replace(".gif", "_check_offset.png"))
