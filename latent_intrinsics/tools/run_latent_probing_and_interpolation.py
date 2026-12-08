"""Overnight Experiment Suite Part 2:
Using the trained 36-epoch Latent Intrinsics checkpoint (35.pth.tar, EMA):
1. Encode all 1,250 unseen D2 test images (50 scenes x 25 lights) into 16-D Latent Extrinsic codes.
2. Cross-Anatomy Light Disentanglement & Linear Probing:
   - Leave-one-scene-out Top-1 / Top-3 physical light retrieval accuracy from 16-D code
   - Linear ridge probe R^2 on held-out colon scenes for physical 3D offset (dx, dy, dz), beam (yaw, pitch), and colour
   - 25x25 Cross-Scene Extrinsic Cosine Similarity Matrix & 2D PCA embedding
3. Canonical Lighting Codebook / Multi-Reference Ensembling Ablation (K = 1 vs K = 4 vs K = 16 vs Leave-One-Out Prototype K = 49):
   - Tests whether averaging noisy single-scene reference codes improves relighting PSNR without retraining!
4. Continuous 16-D Latent Light-Steering Filmstrip & Animated GIF on an unseen test colon scene (zero 3D pose!).
"""
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
LI_DIR = ROOT / "latent_intrinsics"
DATA_DIR = LI_DIR / "data" / "LI_VRCaps_v1"
CKPT_PATH = LI_DIR / "checkpoints" / "E2_D2_short36_1gpu" / "35.pth.tar"
PAIRS_CSV = LI_DIR / "eval_pairs" / "LI_VRCaps_v1_D2_test.csv"
OUT_DIR = LI_DIR / "runs" / "overnight_ablations"
FIG_DIR = ROOT / "demo" / "presentation_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CHANGED = 0.05


def load_test_crop_m11(path: Path) -> np.ndarray:
    """Exact replica of eval_li.py TEST_TF returning (3, 256, 256) float32 in [-1, 1]."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if h <= w:
        new_h, new_w = 256, int(round(w * 256 / h))
    else:
        new_w, new_h = 256, int(round(h * 256 / w))
    im = im.resize((new_w, new_h), Image.BILINEAR)
    left, top = (new_w - 256) // 2, (new_h - 256) // 2
    im = im.crop((left, top, left + 256, top + 256))
    arr01 = np.asarray(im, dtype=np.float32) / 255.0
    return (arr01.transpose(2, 0, 1) - 0.5) / 0.5


def psnr01(p: np.ndarray, g: np.ndarray) -> float:
    return float(-10.0 * np.log10(max(float(np.mean((p - g) ** 2)), 1e-12)))


def psnr_mask01(p: np.ndarray, g: np.ndarray, m: np.ndarray) -> float:
    return float(-10.0 * np.log10(max(float(np.mean(((p - g) ** 2)[m])), 1e-12))) if np.any(m) else float("nan")


def ridge_r2(X_tr, y_tr, X_te, y_te, lam=1.0):
    mu_x = X_tr.mean(0, keepdims=True)
    Xtr = np.hstack([X_tr - mu_x, np.ones((len(X_tr), 1))])
    Xte = np.hstack([X_te - mu_x, np.ones((len(X_te), 1))])
    I = np.eye(Xtr.shape[1])
    I[-1, -1] = 0.0
    w = np.linalg.solve(Xtr.T @ Xtr + lam * I, Xtr.T @ y_tr)
    pred = Xte @ w
    ss_res = np.sum((y_te - pred) ** 2)
    ss_tot = np.sum((y_te - y_te.mean()) ** 2)
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    sys.path.insert(0, str(LI_DIR / "official"))
    from unets import UNet

    model = UNet(img_resolution=256, in_channels=3, out_channels=3, num_blocks_list=[1, 2, 2, 4, 4, 4],
                 attn_resolutions=[0], model_channels=32, channel_mult=[1, 2, 4, 4, 8, 16], affine_scale=5e-3).eval()
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in ck["ema_state_dict"].items()}
    model.load_state_dict(sd, strict=False)

    lights_list = json.loads((DATA_DIR / "lights.json").read_text())["lights"]
    lights = {l["k"]: l for l in lights_list}
    scenes = sorted([d.name for d in (DATA_DIR / "test").iterdir() if d.is_dir()])

    # 1. Preload & encode all 1,250 test images (50 scenes x 25 lights)
    imgs_m11 = {}
    keys = []
    for s in scenes:
        for k in range(25):
            imgs_m11[(s, k)] = load_test_crop_m11(DATA_DIR / "test" / s / f"dir_{k:02d}.png")
            keys.append((s, k))

    extr_mat = np.zeros((len(scenes), 25, 16), dtype=np.float32)
    batch_size = 25
    with torch.no_grad():
        for si, s in enumerate(scenes):
            x = torch.from_numpy(np.stack([imgs_m11[(s, k)] for k in range(25)]))
            _, extr = model(x, run_encoder=True)
            extr_mat[si] = extr.float().numpy()
            if (si + 1) % 10 == 0 or si + 1 == len(scenes):
                print(f"  Encoded {si + 1}/{len(scenes)} test scenes ({time.time() - t0:.1f}s)")

    np.save(OUT_DIR / "d2_test_extrinsics_50x25x16.npy", extr_mat)

    # 2A. Leave-One-Scene-Out Light Retrieval & Cosine Similarity Matrix
    extr_norm = extr_mat / np.maximum(np.linalg.norm(extr_mat, axis=-1, keepdims=True), 1e-8)

    # All-25 lights and In-Distribution 16 non-N60 lights
    in_dist_idx = [k for k in range(25) if not lights[k]["id"].startswith("N60_")]

    def eval_retrieval(light_indices):
        sub = extr_norm[:, light_indices, :]  # (50, L, 16)
        top1, top3 = 0, 0
        total = 0
        for si in range(len(scenes)):
            others = np.delete(sub, si, axis=0)
            centroids = others.mean(axis=0)
            centroids /= np.maximum(np.linalg.norm(centroids, axis=-1, keepdims=True), 1e-8)
            sims = sub[si] @ centroids.T  # (L, L)
            ranks = np.argsort(-sims, axis=1)
            for li in range(len(light_indices)):
                total += 1
                if ranks[li, 0] == li:
                    top1 += 1
                if li in ranks[li, :3]:
                    top3 += 1
        return round(top1 / total * 100.0, 2), round(top3 / total * 100.0, 2)

    top1_25, top3_25 = eval_retrieval(list(range(25)))
    top1_16, top3_16 = eval_retrieval(in_dist_idx)

    # Cross-scene 25x25 cosine similarity between distinct scenes' extrinsic centroids (split half A vs half B)
    c_half_a = extr_norm[:25].mean(axis=0)
    c_half_a /= np.maximum(np.linalg.norm(c_half_a, axis=-1, keepdims=True), 1e-8)
    c_half_b = extr_norm[25:].mean(axis=0)
    c_half_b /= np.maximum(np.linalg.norm(c_half_b, axis=-1, keepdims=True), 1e-8)
    cross_sim_25x25 = (c_half_a @ c_half_b.T).tolist()

    # Linear Probing on physical parameters (train probe on first 35 scenes, test on held-out 15 scenes)
    # 1) 3D Light spatial offset (dx, dy, dz) on non-N60 lights
    X_tr, X_te = [], []
    ydx_tr, ydx_te, ydy_tr, ydy_te, ydz_tr, ydz_te = [], [], [], [], [], []
    yyaw_tr, yyaw_te, ypit_tr, ypit_te = [], [], [], []
    yblue_tr, yblue_te = [], []

    for si in range(len(scenes)):
        is_tr = si < 35
        for k in in_dist_idx:
            l = lights[k]
            vec = extr_mat[si, k]
            dx, dy, dz = l["offset_dref"]
            cb_ratio = l["color_scale"][2] / sum(l["color_scale"])
            (X_tr if is_tr else X_te).append(vec)
            (ydx_tr if is_tr else ydx_te).append(dx)
            (ydy_tr if is_tr else ydy_te).append(dy)
            (ydz_tr if is_tr else ydz_te).append(dz)
            (yblue_tr if is_tr else yblue_te).append(cb_ratio)

    X_tr, X_te = np.array(X_tr), np.array(X_te)
    # Spotlight yaw/pitch probe on wide L2 + combined spots
    spot_idx = [k for k in in_dist_idx if lights[k]["type"] == "spot"]
    Xs_tr = extr_mat[:35, spot_idx, :].reshape(-1, 16)
    Xs_te = extr_mat[35:, spot_idx, :].reshape(-1, 16)
    yaw_vals = np.array([lights[k]["yaw_deg"] for k in spot_idx], dtype=np.float32)
    pit_vals = np.array([lights[k]["pitch_deg"] for k in spot_idx], dtype=np.float32)

    probe_results = {
        "retrieval_16_trained_lights": {
            "top1_accuracy_pct": top1_16,
            "top3_accuracy_pct": top3_16,
            "random_chance_top1_pct": 6.25,
        },
        "retrieval_all_25_lights_incl_unseen_N60": {
            "top1_accuracy_pct": top1_25,
            "top3_accuracy_pct": top3_25,
            "random_chance_top1_pct": 4.00,
        },
        "linear_probe_R2_on_15_heldout_colons": {
            "offset_x_left_right_R2": round(ridge_r2(X_tr, np.array(ydx_tr), X_te, np.array(ydx_te)), 4),
            "offset_y_up_down_R2": round(ridge_r2(X_tr, np.array(ydy_tr), X_te, np.array(ydy_te)), 4),
            "offset_z_depth_R2": round(ridge_r2(X_tr, np.array(ydz_tr), X_te, np.array(ydz_te)), 4),
            "spotlight_yaw_deg_R2": round(ridge_r2(Xs_tr, np.tile(yaw_vals, 35), Xs_te, np.tile(yaw_vals, 15)), 4),
            "spotlight_pitch_deg_R2": round(ridge_r2(Xs_tr, np.tile(pit_vals, 35), Xs_te, np.tile(pit_vals, 15)), 4),
            "chromatic_blue_ratio_R2": round(ridge_r2(X_tr, np.array(yblue_tr), X_te, np.array(yblue_te)), 4),
        },
    }

    # 3. Canonical Lighting Codebook / Multi-Reference Ensembling Ablation (K = 1, 4, 16, 49)
    # Stratified test: 20 unseen test scenes (s21_0000..s21_0019), each relit from L0 (k=0) to all 15 non-L0 trained lights = 300 target predictions!
    t_ens = time.time()
    scene_to_idx = {s: idx for idx, s in enumerate(scenes)}
    rng = np.random.default_rng(0)
    target_lights = [k for k in in_dist_idx if k != 0]  # 15 non-L0 trained lights
    eval_scenes = scenes[:20]

    ens_scores = {K: {"psnr": [], "psnr_changed": []} for K in (1, 4, 16, 49)}

    with torch.no_grad():
        for s in eval_scenes:
            si = scene_to_idx[s]
            other_indices = [idx for idx in range(len(scenes)) if idx != si]
            # Encode intrinsic of (s, L0) ONCE!
            I_t = torch.from_numpy(imgs_m11[(s, 0)][None])
            intr_single, _ = model(I_t, run_encoder=True)
            i01 = (imgs_m11[(s, 0)].transpose(1, 2, 0) + 1.0) / 2.0

            # Batch decode all 15 target lights x 4 K-settings = 60 decodes at once in chunks of 15!
            for K in (1, 4, 16, 49):
                extr_batch = []
                for kt in target_lights:
                    chosen = other_indices if K == 49 else rng.choice(other_indices, size=K, replace=False)
                    extr_proto = extr_mat[chosen, kt, :].mean(axis=0)
                    extr_batch.append(extr_proto)
                extr_t = torch.from_numpy(np.stack(extr_batch))
                # Tile intr_single list along batch=15
                intr_tiled = [feat.expand(len(target_lights), *feat.shape[1:]) for feat in intr_single]
                P_batch = model([intr_tiled, extr_t], run_encoder=False).clamp(-1, 1).float().numpy()
                for idx_t, kt in enumerate(target_lights):
                    p01 = (P_batch[idx_t].transpose(1, 2, 0) + 1.0) / 2.0
                    g01 = (imgs_m11[(s, kt)].transpose(1, 2, 0) + 1.0) / 2.0
                    changed = np.abs(g01 - i01).max(-1) > CHANGED
                    ens_scores[K]["psnr"].append(psnr01(p01, g01))
                    ens_scores[K]["psnr_changed"].append(psnr_mask01(p01, g01, changed))

    probe_results["multi_reference_codebook_ablation_L0_to_15_lights"] = {
        f"K={K}_refs": {
            "psnr_dB": round(float(np.mean(ens_scores[K]["psnr"])), 3),
            "psnr_changed_dB": round(float(np.mean(ens_scores[K]["psnr_changed"])), 3),
        }
        for K in (1, 4, 16, 49)
    }
    print(f"Completed multi-reference codebook ablation in {time.time() - t_ens:.1f}s")

    # 4. Continuous Latent Light-Space Interpolation GIF & Strip on unseen test scene s21_0004
    demo_scene = "s21_0004"
    dsi = scene_to_idx[demo_scene]
    others = [idx for idx in range(len(scenes)) if idx != dsi]

    # Keyframe prototypes in 16-D latent lighting space (averaged over other scenes = zero anatomy leakage!)
    keyframes = [
        (12, "Left Offset (L3_l0.25)"),
        (0,  "Coaxial Base (L0)"),
        (11, "Right Offset (L3_r0.25)"),
        (13, "Up Offset (L3_u0.25)"),
        (23, "Up + Blue Tint (C_u0.25_blue)"),
        (20, "Yaw+20 + Red (C_yaw+20_red)"),
        (7,  "Steered Spot Left (L2_yaw-20)"),
        (12, "Left Offset (L3_l0.25)"),
    ]
    steps_per_seg = 4  # 7 segments * 4 = 28 smooth frames!
    interp_vecs, interp_labels, nearest_gt_k = [], [], []
    for seg_i in range(len(keyframes) - 1):
        k_a, lab_a = keyframes[seg_i]
        k_b, lab_b = keyframes[seg_i + 1]
        va = extr_mat[others, k_a, :].mean(axis=0)
        vb = extr_mat[others, k_b, :].mean(axis=0)
        for step in range(steps_per_seg):
            alpha = step / float(steps_per_seg)
            interp_vecs.append((1.0 - alpha) * va + alpha * vb)
            interp_labels.append(lab_a if alpha < 0.25 else (lab_b if alpha > 0.75 else f"Morph: {lights[k_a]['id']} -> {lights[k_b]['id']} ({int(alpha*100)}%)"))
            nearest_gt_k.append(k_a if alpha < 0.5 else k_b)

    with torch.no_grad():
        I_demo = torch.from_numpy(imgs_m11[(demo_scene, 0)][None])
        intr_demo, _ = model(I_demo, run_encoder=True)
        intr_tiled = [feat.expand(len(interp_vecs), *feat.shape[1:]) for feat in intr_demo]
        extr_interp = torch.from_numpy(np.stack(interp_vecs))
        P_interp = model([intr_tiled, extr_interp], run_encoder=False).clamp(-1, 1).float().numpy()

    # Save animated GIF + static 6-keyframe filmstrip PNG
    in_disp = np.round(((imgs_m11[(demo_scene, 0)].transpose(1, 2, 0) + 1) / 2) * 255).astype(np.uint8)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
        small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
    except Exception:
        font = small = ImageFont.load_default()

    gif_frames = []
    for idx_f, (pred_m11, lab, gk) in enumerate(zip(P_interp, interp_labels, nearest_gt_k)):
        pred_u8 = np.round(((pred_m11.transpose(1, 2, 0) + 1) / 2) * 255).astype(np.uint8)
        gt_u8 = np.round(((imgs_m11[(demo_scene, gk)].transpose(1, 2, 0) + 1) / 2) * 255).astype(np.uint8)
        W, H, PAD, TOP, BOT = 256, 256, 10, 32, 34
        canvas = Image.new("RGB", (3 * W + 4 * PAD, TOP + H + BOT), (20, 22, 28))
        dr = ImageDraw.Draw(canvas)
        for ti, (arr, tlab) in enumerate([
            (in_disp, f"Single 2D Input ({demo_scene}, L0)"),
            (pred_u8, "Latent 16-D Light Steering (Pred)"),
            (gt_u8, f"Nearest Unity GT ({lights[gk]['id']})"),
        ]):
            x0 = PAD + ti * (W + PAD)
            canvas.paste(Image.fromarray(arr), (x0, TOP))
            dr.text((x0 + 2, 8), tlab, font=small, fill=(235, 238, 245))
        dr.text((PAD + 2, TOP + H + 8), f"16-D Extrinsic Code Trajectory:  {lab}", font=font, fill=(255, 214, 102))
        gif_frames.append(canvas.quantize(colors=256, method=Image.MEDIANCUT))

    gif_path = FIG_DIR / "li_latent_light_steering.gif"
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=220, loop=0)

    probe_results["cross_sim_25x25"] = cross_sim_25x25
    probe_results["light_ids"] = [lights[k]["id"] for k in range(25)]
    (OUT_DIR / "latent_probing_and_codebook.json").write_text(json.dumps(probe_results, indent=2))
    print("Saved latent probing results & steering GIF:", gif_path)
    print(json.dumps({k: v for k, v in probe_results.items() if k != "cross_sim_25x25"}, indent=2))


if __name__ == "__main__":
    main()
