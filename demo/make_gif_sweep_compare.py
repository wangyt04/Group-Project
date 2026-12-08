"""Light-sweep comparison GIF: Unity ground truth (left) vs PR-ENDO (right), one view, spotlight beam sweeping.
Real rendered configurations only (no interpolated frames).
Usage: make_gif_sweep_compare.py <gt_dir> <old_pred_dir> <out.gif> [frame] [exposure_gain]
"""
import os, sys
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont

GT, PRED, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
FR = sys.argv[4] if len(sys.argv) > 4 else "0048"
GAIN = float(sys.argv[5]) if len(sys.argv) > 5 else 4.0
W, H, PAD, TOP, BOT = 540, 432, 8, 34, 40
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)


def load(path):
    with OpenEXR.File(path) as f:
        ch = f.channels()
        a = np.asarray(ch["RGB"].pixels, np.float32) if "RGB" in ch else np.stack([np.asarray(ch[k].pixels, np.float32) for k in "RGB"], -1)
    a = np.clip(a * GAIN, 0, 1) ** (1 / 2.2)             # same display gain and gamma on both sides
    return Image.fromarray((a * 255).round().astype(np.uint8)).resize((W, H), Image.LANCZOS)


yaw = [-40, -20, -10, 0, 10, 20, 40]
seq = [(f"L2_yaw{y:+d}" if y else "L2_fwd", f"Spotlight (60 deg cone), yaw {y:+d} deg", 0.45) for y in yaw + yaw[-2:0:-1]]
seq += [("L2_fwd", "Spotlight (60 deg cone), forward", 0.7), ("L2_pitch+20", "Spotlight (60 deg cone), pitch +20 deg", 0.7),
        ("L2_fwd", "Spotlight (60 deg cone), forward", 0.7), ("L2_pitch-20", "Spotlight (60 deg cone), pitch -20 deg", 0.7),
        ("L2_fwd", "Spotlight (60 deg cone), forward", 0.7)]
frames, dur = [], []
for cfg, cap, sec in seq:
    c = Image.new("RGB", (2 * W + 3 * PAD, TOP + H + BOT), (18, 18, 20))
    d = ImageDraw.Draw(c)
    c.paste(load(f"{GT}/relight/gt/{cfg}/noshadow/{FR}.exr"), (PAD, TOP))
    c.paste(load(f"{PRED}/{cfg}/{FR}.exr"), (2 * PAD + W, TOP))
    d.text((PAD + 2, 8), "Unity ground truth", font=font, fill=(235, 235, 235))
    d.text((2 * PAD + W + 2, 8), "PR-ENDO relighting", font=font, fill=(235, 235, 235))
    d.text((PAD + 2, TOP + H + 11), cap, font=font, fill=(255, 214, 102))
    tag = f"{cfg}  |  view {FR}  |  display gain x{GAIN:g}"
    d.text((c.width - PAD - d.textlength(tag, font=small), TOP + H + 13), tag, font=small, fill=(150, 150, 155))
    frames.append(c); dur.append(int(sec * 1000))
pal = [f.quantize(colors=256, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG) for f in frames]
pal[0].save(OUT, save_all=True, append_images=pal[1:], duration=dur, loop=0, disposal=1)
print(OUT, f"{os.path.getsize(OUT)/1e6:.1f} MB", len(frames), "frames", sum(dur) / 1000, "s", c.size)
frames[6].save(os.environ["CHECK"])
