"""Our counterpart of the official PR-ENDO 'rotatelight' GIFs: one view, PR-ENDO only, spotlight beam sweeping.
Uses the real rendered configurations only (no interpolated frames).
Usage: make_gif_official_style.py <old_pred_dir> <out.gif> [frame] [exposure_gain]
"""
import os, sys
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont

PRED, OUT = sys.argv[1], sys.argv[2]
FR = sys.argv[3] if len(sys.argv) > 3 else "0048"
GAIN = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
W, H = 600, 480
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)


def load(cfg):
    with OpenEXR.File(f"{PRED}/{cfg}/{FR}.exr") as f:
        ch = f.channels()
        a = np.stack([np.asarray(ch[k].pixels, np.float32) for k in "RGB"], -1) if "R" in ch else np.asarray(ch["RGB"].pixels, np.float32)
    a = np.clip(a * GAIN, 0, 1) ** (1 / 2.2)                 # linear prediction, display gain, same gamma as training
    return Image.fromarray((a * 255).round().astype(np.uint8)).resize((W, H), Image.LANCZOS)


yaw = [-40, -20, -10, 0, 10, 20, 40]
seq = [(f"L2_yaw{y:+d}" if y else "L2_fwd", f"yaw {y:+d} deg") for y in yaw + yaw[-2:0:-1]]
seq += [("L2_fwd", "forward"), ("L2_pitch+20", "pitch +20 deg"), ("L2_fwd", "forward"), ("L2_pitch-20", "pitch -20 deg"), ("L2_fwd", "forward")]
frames = []
for cfg, lab in seq:
    im = load(cfg)
    d = ImageDraw.Draw(im)
    d.text((10, H - 26), f"PR-ENDO, view {FR}, spotlight 60 deg cone: {lab}", font=font, fill=(255, 220, 120))
    d.text((W - 10 - d.textlength(f"display gain x{GAIN:g}", font=font), 8), f"display gain x{GAIN:g}", font=font, fill=(170, 170, 170))
    frames.append(im)
pal = [f.quantize(colors=256, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG) for f in frames]
pal[0].save(OUT, save_all=True, append_images=pal[1:], duration=350, loop=0, disposal=1)
print(OUT, f"{os.path.getsize(OUT)/1e6:.1f} MB", len(frames), "frames")
sheet = Image.new("RGB", (W * 4, H))
for k, i in enumerate([0, 3, 6, 13]): sheet.paste(frames[i], (k * W, 0))
sheet.resize((1600, 320)).save(os.environ["CHECK"])
