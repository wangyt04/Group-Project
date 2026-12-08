"""Side-by-side GIF for the new L2 (4x, 160 deg cone): Unity ground truth (left) vs PR-ENDO (right).

Built from the evaluation panels committed in the repo, because the full-resolution L2 4x images are not stored there.
Usage: make_gif_l2_4x.py <eval_dir> <out.gif> [frame] [l0_pred.png]
"""
import csv
import os
import sys

from PIL import Image, ImageDraw, ImageFont

EVAL, OUT = sys.argv[1], sys.argv[2]
FR = sys.argv[3] if len(sys.argv) > 3 else "0048"
L0_PRED = sys.argv[4] if len(sys.argv) > 4 else None

TW, TH, X0, Y0, GAP = 320, 256, 4, 48, 2          # tile layout written by relight_eval/compare.py make_panel
W, H, PAD, TOP, BOT = 480, 384, 8, 34, 40
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)

psnr = {r["config"]: float(r["psnr"]) for r in csv.DictReader(open(f"{EVAL}/per_image.csv")) if r["frame"] == FR}


def tile(cfg, i):
    p = Image.open(f"{EVAL}/panels/{cfg}/noshadow/{FR}.jpg").convert("RGB")
    x = X0 + i * (TW + GAP)
    return p.crop((x, Y0, x + TW, Y0 + TH)).resize((W, H), Image.LANCZOS)


def name(cfg):
    if cfg == "L2_fwd":
        return "Spotlight x4, pointing forward"
    kind, deg = ("yaw", cfg[6:]) if "yaw" in cfg else ("pitch", cfg[8:])
    return f"Spotlight x4, {kind} {deg} deg"


SEQ = []
if L0_PRED and os.path.exists(L0_PRED):
    SEQ.append(("L0", 1.6))
SEQ.append(("L2_fwd", 1.4))
for c in ["L2_yaw+10", "L2_yaw+20", "L2_yaw+10", "L2_fwd", "L2_yaw-10", "L2_yaw-20", "L2_yaw-10", "L2_fwd",
          "L2_pitch+20", "L2_fwd", "L2_pitch-20", "L2_fwd"]:
    SEQ.append((c, 0.9 if c != "L2_fwd" else 0.7))

frames, durations = [], []
for cfg, sec in SEQ:
    canvas = Image.new("RGB", (2 * W + 3 * PAD, TOP + H + BOT), (18, 18, 20))
    d = ImageDraw.Draw(canvas)
    if cfg == "L0":
        left = tile("L2_fwd", 0)                                         # G0 = Unity truth under the base light
        right = Image.open(L0_PRED).convert("RGB").resize((W, H), Image.LANCZOS)
        caption, tag = "Base light: point light at the camera", f"L0  |  view {FR}"
    else:
        left, right = tile(cfg, 1), tile(cfg, 2)
        caption, tag = name(cfg), f"{cfg}  |  view {FR}  |  PSNR {psnr[cfg]:.1f} dB"
    canvas.paste(left, (PAD, TOP))
    canvas.paste(right, (2 * PAD + W, TOP))
    d.text((PAD + 2, 8), "Unity ground truth", font=font, fill=(235, 235, 235))
    d.text((2 * PAD + W + 2, 8), "PR-ENDO relighting", font=font, fill=(235, 235, 235))
    d.text((PAD + 2, TOP + H + 11), caption, font=font, fill=(255, 214, 102))
    d.text((canvas.width - PAD - d.textlength(tag, font=small), TOP + H + 13), tag, font=small, fill=(150, 150, 155))
    frames.append(canvas)
    durations.append(int(sec * 1000))

pal = [f.quantize(colors=256, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG) for f in frames]
pal[0].save(OUT, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=False, disposal=1)
print(OUT, f"{os.path.getsize(OUT) / 1e6:.1f} MB", len(frames), "frames", sum(durations) / 1000, "s", pal[0].size)
frames[3].save(os.path.join(os.environ.get("CHECK_DIR", os.path.dirname(OUT)), "l2_4x_check.png"))
