"""L3 (light position) comparison GIF: Unity truth with shadows | Unity truth without shadows | PR-ENDO.
Usage: make_gif_l3_compare.py <gt_dir> <pred_dir> <out.gif> [frame]
"""
import os, sys
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont

GT, PRED, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
FR = sys.argv[4] if len(sys.argv) > 4 else "0048"
W, H, PAD, TOP, BOT = 450, 360, 8, 34, 40
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)


def load(path):
    with OpenEXR.File(path) as f:
        ch = f.channels()
        a = np.asarray(ch["RGB"].pixels, np.float32) if "RGB" in ch else np.stack([np.asarray(ch[k].pixels, np.float32) for k in "RGB"], -1)
    a = np.clip(a, 0, 1) ** (1 / 2.2)
    return Image.fromarray((a * 255).round().astype(np.uint8)).resize((W, H), Image.LANCZOS)


B = ("L0", "Base light: point light at the camera", 1.0)
seq = [("L0", B[1], 1.6),
       ("L3_r0.10", "Light moved right by 0.10 x working distance", 1.1),
       ("L3_r0.25", "Light moved right by 0.25 x working distance", 1.1),
       ("L3_r0.50", "Light moved right by 0.50 x working distance", 1.4),
       ("L3_r0.25", "Light moved right by 0.25 x working distance", 0.8),
       ("L3_r0.10", "Light moved right by 0.10 x working distance", 0.8), B,
       ("L3_u0.25", "Light moved up by 0.25 x working distance", 1.4), B,
       ("L3_f+0.25", "Light moved forward by 0.25 x working distance", 1.4), B,
       ("L3_f-0.25", "Light moved back by 0.25 x working distance", 1.4), B]
seq = [s for s in seq if os.path.exists(f"{PRED}/{s[0]}/{FR}.exr") and os.path.exists(f"{GT}/relight/gt/{s[0]}/noshadow/{FR}.exr")]
frames, dur = [], []
for cfg, cap, sec in seq:
    c = Image.new("RGB", (3 * W + 4 * PAD, TOP + H + BOT), (18, 18, 20))
    d = ImageDraw.Draw(c)
    sh = f"{GT}/relight/gt/{cfg}/shadow/{FR}.exr"
    ns = f"{GT}/relight/gt/{cfg}/noshadow/{FR}.exr"
    tiles = [(load(sh if os.path.exists(sh) else ns), "Unity truth, with shadows"), (load(ns), "Unity truth, no shadows"),
             (load(f"{PRED}/{cfg}/{FR}.exr"), "PR-ENDO relighting")]
    for i, (im, lab) in enumerate(tiles):
        x = PAD + i * (W + PAD)
        c.paste(im, (x, TOP))
        d.text((x + 2, 8), lab, font=font, fill=(235, 235, 235))
    d.text((PAD + 2, TOP + H + 11), cap, font=font, fill=(255, 214, 102))
    tag = f"{cfg}  |  view {FR}"
    d.text((c.width - PAD - d.textlength(tag, font=small), TOP + H + 13), tag, font=small, fill=(150, 150, 155))
    frames.append(c); dur.append(int(sec * 1000))
pal = [f.quantize(colors=256, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG) for f in frames]
pal[0].save(OUT, save_all=True, append_images=pal[1:], duration=dur, loop=0, disposal=1)
print(OUT, f"{os.path.getsize(OUT)/1e6:.1f} MB", len(frames), "frames", sum(dur) / 1000, "s", c.size, [s[0] for s in seq])
sheet = Image.new("RGB", (c.width, c.height * 3))
for k, i in enumerate([0, 3, 9]): sheet.paste(frames[i], (0, k * c.height))
sheet.save(os.environ["CHECK"])
