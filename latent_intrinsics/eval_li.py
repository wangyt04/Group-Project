"""Evaluate Latent Intrinsics relighting on an LI_VRCaps split with a fixed pair list.

For each pair (scene s, light a) + reference (scene s', light b), the model takes the intrinsics of (s, a) and
the lighting code of (s', b) and predicts (s, b). Ground truth is the rendered (s, b).

Preprocessing is the official test transform (eval_utils.get_eval_relight_dataloder): shorter side resized to
256, centre crop 256 x 256, then normalised to [-1, 1]. The official UNet only runs at 256 x 256.

Metrics per pair
  paper (official eval_utils.eval_relight, values in [-1, 1]):
    rmse, ssim                raw prediction
    rmse_shift, ssim_shift    after subtracting the per-channel mean difference (what the official code calls
                              "correct"; additive, not a scale fit)
  added:
    rmse_scale, ssim_scale    after a per-channel least-squares scale in [0, 1] display space
    psnr                      display space [0, 1]
    psnr_changed              PSNR on pixels whose truth changes by more than 0.05 between light a and b
    ratio_rmse / ratio_bias / ratio_corr / ratio_cover
                              log luminance ratio target/input, prediction vs truth, from the linear EXRs
                              (truth) and gamma-decoded prediction; same definition as relight_eval/compare.py
  every metric is also computed for the "input image" baseline (prediction = the unchanged input), as in the
  Input Img row of the paper's Table 1.

Usage:
  python eval_li.py --data <LI_VRCaps root> --pairs eval_pairs/LI_VRCaps_v1_test.csv \
      --ckpt <checkpoint.pth.tar> --out runs/E1_mit_zero_shot
  --random-weights runs the whole pipeline with an untrained network (smoke test only; results are meaningless).
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from skimage.metrics import structural_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
GAMMA = 2.2
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
SAT = 0.98          # display value treated as saturated, as in relight_eval
CHANGED = 0.05      # display difference that counts as "lighting changed here", as in relight_eval
NAN = float("nan")

TEST_TF = T.Compose([T.Resize(256), T.CenterCrop((256, 256)), T.ToTensor(),
                     T.Normalize(mean=[0.5] * 3, std=[0.5] * 3)])


def category(light_id):
    return {"L0": "base", "L1": "intensity", "L2": "direction", "L3": "position", "L4": "colour",
            "C_": "combined", "N6": "narrow_spot"}.get(light_id[:2], "other")  # N60_*: D2's 60-degree spots


def read_exr(path):
    import OpenEXR
    with OpenEXR.File(path) as f:
        ch = f.channels()
        a = np.asarray(ch["RGB"].pixels, np.float32) if "RGB" in ch else \
            np.stack([np.asarray(ch[c].pixels, np.float32) for c in "RGB"], -1)
    return a


def exr_like_test_tf(a):
    """Same geometry as TEST_TF, applied to a linear HDR image (H, W, 3) -> (256, 256, 3)."""
    t = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))
    t = TF.resize(t, 256, interpolation=T.InterpolationMode.BILINEAR, antialias=True)
    t = TF.center_crop(t, [256, 256])
    return t.numpy().transpose(1, 2, 0)


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(args, device):
    sys.path.insert(0, args.official)
    from unets import UNet  # official architecture, same constructor as main_relight.init_model
    torch.manual_seed(0)    # only matters for --random-weights
    model = UNet(img_resolution=256, in_channels=3, out_channels=3, num_blocks_list=[1, 2, 2, 4, 4, 4],
                 attn_resolutions=[0], model_channels=32, channel_mult=[1, 2, 4, 4, 8, 16],
                 affine_scale=float(args.affine_scale))
    info = {"checkpoint": None, "weights": "random" if args.random_weights else args.weights}
    if args.random_weights:
        print("WARNING: --random-weights, results are meaningless (pipeline smoke test)")
    else:
        if not args.ckpt or not os.path.isfile(args.ckpt):
            raise SystemExit(f"checkpoint not found: {args.ckpt!r} (the official script would silently run "
                             f"random weights here; this one refuses)")
        try:
            ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        except Exception as e:
            if not args.trust_pickle:
                raise SystemExit(f"checkpoint needs full unpickling ({type(e).__name__}); rerun with "
                                 f"--trust-pickle only if you trust the file's source")
            ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        key = {"model": "state_dict", "ema": "ema_state_dict"}[args.weights]
        sd = ck[key] if isinstance(ck, dict) and key in ck else ck
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise SystemExit(f"state dict mismatch: missing {missing[:5]}..., unexpected {unexpected[:5]}...")
        info.update(checkpoint=os.path.abspath(args.ckpt), checkpoint_sha256=sha256(args.ckpt),
                    checkpoint_epoch=ck.get("epoch") if isinstance(ck, dict) else None)
        print(f"loaded {args.ckpt} [{key}] epoch {info['checkpoint_epoch']}")
    return model.to(device).eval(), info


# ---------- metrics ----------

def ssim11(a, b):
    """Official call: skimage SSIM on (3, H, W) arrays in [-1, 1], data_range 2."""
    return float(structural_similarity(a, b, data_range=2, channel_axis=0))


def paper_metrics(P, G, tag):
    """P, G: (3, 256, 256) in [-1, 1]."""
    out = {f"rmse{tag}": float(np.sqrt(((P - G) ** 2).mean())), f"ssim{tag}": ssim11(P, G)}
    Ps = P - (P - G).mean(axis=(1, 2), keepdims=True)
    out[f"rmse_shift{tag}"], out[f"ssim_shift{tag}"] = float(np.sqrt(((Ps - G) ** 2).mean())), ssim11(Ps, G)
    p, g = (P + 1) / 2, (G + 1) / 2
    s = (p * g).sum(axis=(1, 2), keepdims=True) / np.maximum((p * p).sum(axis=(1, 2), keepdims=True), 1e-12)
    Pk = 2 * (p * s) - 1
    out[f"rmse_scale{tag}"], out[f"ssim_scale{tag}"] = float(np.sqrt(((Pk - G) ** 2).mean())), ssim11(Pk, G)
    out[f"psnr{tag}"] = float(-10 * np.log10(max(float(((p - g) ** 2).mean()), 1e-12)))
    return out


def psnr_mask(p, g, m):
    return float(-10 * np.log10(max(float(((p - g) ** 2)[m].mean()), 1e-12))) if m.any() else NAN


def ratio_metrics(p, i, g, I_lin, G_lin, lit, tag):
    """p, i, g: display (256, 256, 3) in [0, 1]; I_lin, G_lin: linear EXR truth for the input and target light.

    The mask depends on the truth only, so the model and the input baseline are scored on the same pixels.
    Both ratios use the lossless EXR input as denominator (the 8-bit input adds quantisation noise at these
    brightness levels)."""
    P_lin = np.clip(p, 0, 1) ** GAMMA
    m = (np.maximum(g.max(-1), i.max(-1)) < SAT) & (I_lin @ LUMA > lit) & (G_lin @ LUMA > lit)
    rp = np.log(np.maximum(P_lin @ LUMA, lit)) - np.log(np.maximum(I_lin @ LUMA, lit))
    rg = np.log(np.maximum(G_lin @ LUMA, lit)) - np.log(np.maximum(I_lin @ LUMA, lit))
    out = {f"ratio_cover{tag}": float(m.mean())}
    if m.sum() > 1:
        d = rp[m] - rg[m]
        out[f"ratio_rmse{tag}"], out[f"ratio_bias{tag}"] = float(np.sqrt((d ** 2).mean())), float(d.mean())
        sp, sg = rp[m].std(), rg[m].std()
        out[f"ratio_corr{tag}"] = float(np.corrcoef(rp[m], rg[m])[0, 1]) if sp > 1e-3 and sg > 1e-3 else NAN
    else:
        out[f"ratio_rmse{tag}"] = out[f"ratio_bias{tag}"] = out[f"ratio_corr{tag}"] = NAN
    return out


def nanmean(v):
    a = np.array([x for x in v if x is not None], float)
    return float(np.nanmean(a)) if a.size and not np.isnan(a).all() else NAN


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="LI_VRCaps root (has scenes.json, lights.json, <split>/)")
    ap.add_argument("--pairs", required=True, help="CSV from tools/make_eval_pairs.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--weights", choices=["model", "ema"], default="model",
                    help="official main_relight.py evaluates 'state_dict' (= model)")
    ap.add_argument("--trust-pickle", action="store_true")
    ap.add_argument("--random-weights", action="store_true")
    ap.add_argument("--official", default=os.path.join(HERE, "official"), help="clone of xiao7199/Latent_Intrinsics")
    ap.add_argument("--affine-scale", type=float, default=5e-3)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lit", type=float, default=0.001,
                    help="linear luminance below which a pixel is too dark for ratios (relight_eval uses 0.01; "
                         "D1 is much darker: median L0 luminance 0.0018, see README)")
    ap.add_argument("--limit", type=int, default=None, help="first N pairs only")
    ap.add_argument("--panels", type=int, default=24, help="number of example panels to save")
    ap.add_argument("--save-pred", action="store_true", help="also save every prediction as PNG")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu"))
    lights = {l["k"]: l for l in json.load(open(f"{args.data}/lights.json"))["lights"]}
    pairs = list(csv.DictReader(open(args.pairs)))
    if args.limit:
        pairs = pairs[:args.limit]
    for r in pairs:
        for k in ("pair_id", "light_in", "light_target", "ref_index"):
            r[k] = int(r[k])
    os.makedirs(args.out, exist_ok=True)
    model, info = load_model(args, device)

    # preload every image the pairs touch (display tensors and, if present, linear EXRs)
    need = sorted({(r["split"], r["scene"], k) for r in pairs for k in (r["light_in"], r["light_target"])} |
                  {(r["split"], r["ref_scene"], r["light_target"]) for r in pairs})
    disp, lin = {}, {}
    for split, s, k in need:
        disp[(split, s, k)] = TEST_TF(Image.open(f"{args.data}/{split}/{s}/dir_{k:02d}.png").convert("RGB"))
        e = f"{args.data}/{split}/{s}/exr/dir_{k:02d}.exr"
        if os.path.exists(e):
            lin[(split, s, k)] = exr_like_test_tf(read_exr(e))
    have_exr = all((r["split"], r["scene"], k) in lin for r in pairs for k in (r["light_in"], r["light_target"]))
    print(f"{len(pairs)} pairs, {len(disp)} images preloaded, EXR ratio metrics: {have_exr}, device {device}")

    rows, t0 = [], time.time()
    pred_dir, panel_dir = os.path.join(args.out, "pred"), os.path.join(args.out, "panels")
    panel_ids = set(np.linspace(0, len(pairs) - 1, min(args.panels, len(pairs))).round().astype(int).tolist())
    with torch.no_grad():
        for b0 in range(0, len(pairs), args.batch):
            batch = pairs[b0:b0 + args.batch]
            I = torch.stack([disp[(r["split"], r["scene"], r["light_in"])] for r in batch]).to(device)
            R = torch.stack([disp[(r["split"], r["ref_scene"], r["light_target"])] for r in batch]).to(device)
            intr_i, _ = model(I, run_encoder=True)
            _, extr_r = model(R, run_encoder=True)
            P = model([intr_i, extr_r], run_encoder=False).clamp(-1, 1).float().cpu().numpy()
            for j, r in enumerate(batch):
                key_i, key_g = (r["split"], r["scene"], r["light_in"]), (r["split"], r["scene"], r["light_target"])
                Pn, In, Gn = P[j], disp[key_i].numpy(), disp[key_g].numpy()
                p, i, g = ((x.transpose(1, 2, 0) + 1) / 2 for x in (Pn, In, Gn))
                lid_in, lid_t = lights[r["light_in"]]["id"], lights[r["light_target"]]["id"]
                row = {**r, "id_in": lid_in, "id_target": lid_t, "cat_in": category(lid_in),
                       "cat_target": category(lid_t)}
                row.update(paper_metrics(Pn, Gn, ""))
                row.update(paper_metrics(In, Gn, "_input"))
                changed = np.abs(g - i).max(-1) > CHANGED
                row["changed_frac"] = float(changed.mean())
                row["psnr_changed"], row["psnr_changed_input"] = psnr_mask(p, g, changed), psnr_mask(i, g, changed)
                if have_exr:
                    row.update(ratio_metrics(p, i, g, lin[key_i], lin[key_g], args.lit, ""))
                    # input baseline: predicted ratio is 0 everywhere
                    row.update(ratio_metrics(i, i, g, lin[key_i], lin[key_g], args.lit, "_input"))
                rows.append(row)
                if args.save_pred:
                    os.makedirs(pred_dir, exist_ok=True)
                    Image.fromarray(np.round(p * 255).astype(np.uint8)).save(f"{pred_dir}/{r['pair_id']:05d}.png")
                if r["pair_id"] in panel_ids or len(rows) - 1 in panel_ids:
                    save_panel(f"{panel_dir}/{r['pair_id']:05d}_{r['scene']}_{lid_in}_to_{lid_t}.png",
                               i, (R[j].cpu().numpy().transpose(1, 2, 0) + 1) / 2, p, g, row, r)
            done = b0 + len(batch)
            if done % (args.batch * 20) < args.batch or done == len(pairs):
                print(f"  {done}/{len(pairs)}  {time.time() - t0:.0f}s")

    write_outputs(args, rows, info, device, have_exr)


def save_panel(path, i, ref, p, g, row, r):
    from PIL import ImageDraw
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tiles = [i, ref, p, g, np.clip(np.abs(p - g) * 4, 0, 1)]
    labels = [f"input {r['scene']} {row['id_in']}", f"reference {r['ref_scene']} {row['id_target']}",
              "prediction", f"truth {r['scene']} {row['id_target']}", "|pred - truth| x4"]
    canvas = Image.new("RGB", (5 * 258 + 2, 256 + 40), "white")
    d = ImageDraw.Draw(canvas)
    for n, (t, lab) in enumerate(zip(tiles, labels)):
        canvas.paste(Image.fromarray(np.round(np.clip(t, 0, 1) * 255).astype(np.uint8)), (2 + n * 258, 38))
        d.text((4 + n * 258, 22), lab, fill=(60, 60, 60))
    d.text((4, 4), f"pair {r['pair_id']}   RMSE {row['rmse']:.3f} (input {row['rmse_input']:.3f})   "
                   f"SSIM {row['ssim']:.3f} (input {row['ssim_input']:.3f})   PSNR {row['psnr']:.2f} dB",
           fill=(0, 0, 0))
    canvas.save(path)


METRICS = ["rmse", "ssim", "rmse_shift", "ssim_shift", "rmse_scale", "ssim_scale", "psnr", "psnr_changed",
           "ratio_rmse", "ratio_bias", "ratio_corr", "ratio_cover"]


def summarise(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    out = []
    for g, rs in groups.items():
        s = {"group": g, "n_pairs": len(rs), "changed_frac": nanmean([r["changed_frac"] for r in rs])}
        for m in METRICS:
            if m in rs[0]:
                s[m] = nanmean([r[m] for r in rs])
                s[f"{m}_input"] = nanmean([r.get(f"{m}_input") for r in rs])
        out.append(s)
    return out


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def write_outputs(args, rows, info, device, have_exr):
    order = ["base", "intensity", "direction", "position", "colour", "combined", "narrow_spot", "other"]
    write_csv(os.path.join(args.out, "per_pair.csv"), rows)
    overall = summarise(rows, lambda r: "all")
    by_cat = sorted(summarise(rows, lambda r: r["cat_target"]), key=lambda s: order.index(s["group"]))
    by_light = sorted(summarise(rows, lambda r: f"{r['light_target']:02d}_{r['id_target']}"),
                      key=lambda s: s["group"])
    write_csv(os.path.join(args.out, "summary.csv"), overall + by_cat)
    write_csv(os.path.join(args.out, "summary_by_target_light.csv"), by_light)
    run = {"data": os.path.abspath(args.data), "pairs": os.path.abspath(args.pairs),
           "pairs_sha256": sha256(args.pairs), "n_pairs": len(rows), "device": str(device),
           "preprocess": "Resize(256) shorter side, CenterCrop 256, [-1,1] (official test transform)",
           "ratio_metrics": have_exr, "lit": args.lit, "affine_scale": args.affine_scale, **info,
           "official_code": official_commit(args.official), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(run, open(os.path.join(args.out, "run.json"), "w"), indent=2)

    print(f"\n{'group':11s} {'pairs':>5s} | {'RMSE':>6s} {'SSIM':>6s} {'RMSEsh':>6s} {'SSIMsh':>6s} {'PSNR':>6s} "
          f"| input: {'RMSE':>6s} {'SSIM':>6s} {'PSNR':>6s}" + (" | ratio corr  rmse  cover" if have_exr else ""))
    for s in overall + by_cat:
        line = (f"{s['group']:11s} {s['n_pairs']:5d} | {s['rmse']:6.3f} {s['ssim']:6.3f} {s['rmse_shift']:6.3f} "
                f"{s['ssim_shift']:6.3f} {s['psnr']:6.2f} |        {s['rmse_input']:6.3f} {s['ssim_input']:6.3f} "
                f"{s['psnr_input']:6.2f}")
        if have_exr:
            line += f" |      {s['ratio_corr']:5.2f} {s['ratio_rmse']:5.2f} {s['ratio_cover']:5.2f}"
        print(line)
    print(f"\nwritten to {os.path.abspath(args.out)}")


def official_commit(path):
    head = os.path.join(path, ".git", "HEAD")
    try:
        ref = open(head).read().strip()
        if ref.startswith("ref: "):
            return open(os.path.join(path, ".git", ref[5:])).read().strip()
        return ref
    except OSError:
        return None


if __name__ == "__main__":
    main()
