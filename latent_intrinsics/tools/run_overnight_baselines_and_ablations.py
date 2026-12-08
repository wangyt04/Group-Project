"""Overnight Experiment Suite Part 1:
1. Full 15,000-pair D2 Classical & Oracle Relighting Baselines + Stratified D2 Untrained UNet (--random-weights)
2. 5x5 Source->Target Relighting Transition Matrix & Reference-Anatomy Sensitivity from E2_D2_short36_ep35_ema
3. PR-ENDO P1 Unreported Decompositions: L2 Beam-Shaping vs Beam-Steering & L3 Shadow-Area Penalty Regression
4. D2 25-Light Radiometric Darkness & Saturation Audit (1,250 test images)
"""
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
LI_DIR = ROOT / "latent_intrinsics"
DATA_DIR = LI_DIR / "data" / "LI_VRCaps_v1"
PAIRS_CSV = LI_DIR / "eval_pairs" / "LI_VRCaps_v1_D2_test.csv"
OUT_DIR = LI_DIR / "runs" / "overnight_ablations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
CHANGED = 0.05


def category(light_id: str) -> str:
    return {
        "L0": "base",
        "L1": "intensity",
        "L2": "direction",
        "L3": "position",
        "L4": "colour",
        "C_": "combined",
        "N6": "narrow_spot",
    }.get(light_id[:2], "other")


def load_test_crop_01(path: Path) -> np.ndarray:
    """Exact replica of eval_li.py TEST_TF mapped to [0, 1] float32 (256, 256, 3)."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if h <= w:
        new_h = 256
        new_w = int(round(w * 256 / h))
    else:
        new_w = 256
        new_h = int(round(h * 256 / w))
    im = im.resize((new_w, new_h), Image.BILINEAR)
    left = (new_w - 256) // 2
    top = (new_h - 256) // 2
    im = im.crop((left, top, left + 256, top + 256))
    return np.asarray(im, dtype=np.float32) / 255.0


def psnr01(p: np.ndarray, g: np.ndarray) -> float:
    mse = float(np.mean((p - g) ** 2))
    return float(-10.0 * np.log10(max(mse, 1e-12)))


def psnr_mask01(p: np.ndarray, g: np.ndarray, m: np.ndarray) -> float:
    if not np.any(m):
        return float("nan")
    mse = float(np.mean(((p - g) ** 2)[m]))
    return float(-10.0 * np.log10(max(mse, 1e-12)))


def rmse_m11(p01: np.ndarray, g01: np.ndarray) -> float:
    # In [-1, 1], P - G = 2 * (p01 - g01)
    return float(2.0 * np.sqrt(np.mean((p01 - g01) ** 2)))


def approx_log_ratio_corr(p01: np.ndarray, i01: np.ndarray, g01: np.ndarray, lit: float = 0.001, gamma: float = 2.2) -> float:
    """Display-decoded linear luminance log-ratio correlation (consistent across all baselines)."""
    P_lin = np.clip(p01, 0, 1) ** gamma
    I_lin = np.clip(i01, 0, 1) ** gamma
    G_lin = np.clip(g01, 0, 1) ** gamma
    m = (np.maximum(g01.max(-1), i01.max(-1)) < 0.98) & (I_lin @ LUMA > lit) & (G_lin @ LUMA > lit)
    if m.sum() <= 10:
        return float("nan")
    rp = np.log(np.maximum(P_lin @ LUMA, lit)) - np.log(np.maximum(I_lin @ LUMA, lit))
    rg = np.log(np.maximum(G_lin @ LUMA, lit)) - np.log(np.maximum(I_lin @ LUMA, lit))
    sp, sg = rp[m].std(), rg[m].std()
    if sp <= 1e-3 or sg <= 1e-3:
        return float("nan")
    return float(np.corrcoef(rp[m], rg[m])[0, 1])


def main():
    t0 = time.time()
    lights_meta = json.loads((DATA_DIR / "lights.json").read_text())["lights"]
    lights = {l["k"]: l for l in lights_meta}
    pairs = list(csv.DictReader(open(PAIRS_CSV)))
    for r in pairs:
        for k in ("pair_id", "light_in", "light_target", "ref_index"):
            r[k] = int(r[k])

    # Preload all 1,250 test images (50 scenes x 25 lights)
    scenes = sorted([d.name for d in (DATA_DIR / "test").iterdir() if d.is_dir()])
    imgs = {}
    raw_stats = defaultdict(lambda: {"medians": [], "near_black_frac": [], "sat_frac": [], "mean_level": []})

    for s in scenes:
        for k in range(25):
            p = DATA_DIR / "test" / s / f"dir_{k:02d}.png"
            raw_u8 = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            gray_u8 = (0.2126 * raw_u8[..., 0] + 0.7152 * raw_u8[..., 1] + 0.0722 * raw_u8[..., 2])
            lid = lights[k]["id"]
            raw_stats[lid]["medians"].append(float(np.median(gray_u8)))
            raw_stats[lid]["mean_level"].append(float(np.mean(gray_u8)))
            raw_stats[lid]["near_black_frac"].append(float(np.mean(gray_u8 < 5.0)))
            raw_stats[lid]["sat_frac"].append(float(np.mean(raw_u8.max(-1) >= 250)))
            imgs[(s, k)] = load_test_crop_01(p)

    print(f"Preloaded {len(imgs)} D2 test images + radiometric stats in {time.time() - t0:.1f}s")

    # Save D2 25-light radiometric audit
    d2_light_audit = []
    for k in range(25):
        lid = lights[k]["id"]
        st = raw_stats[lid]
        d2_light_audit.append({
            "k": k,
            "light_id": lid,
            "category": category(lid),
            "mean_8bit": round(float(np.mean(st["mean_level"])), 2),
            "median_8bit": round(float(np.mean(st["medians"])), 2),
            "near_black_pct_lt5": round(float(np.mean(st["near_black_frac"])) * 100.0, 2),
            "saturated_pct_ge250": round(float(np.mean(st["sat_frac"])) * 100.0, 4),
        })
    with open(OUT_DIR / "d2_light_radiometric_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(d2_light_audit[0].keys()))
        w.writeheader()
        w.writerows(d2_light_audit)

    # 1. Evaluate Classical & Oracle Baselines across ALL 15,000 pairs
    t1 = time.time()
    methods = ["input_unchanged", "ref_luma_scale", "ref_rgb_gain", "ref_reinhard", "oracle_gt_rgb_scale"]
    agg = {m: defaultdict(lambda: defaultdict(list)) for m in methods}

    for r in pairs:
        s, sr = r["scene"], r["ref_scene"]
        ki, kt = r["light_in"], r["light_target"]
        i = imgs[(s, ki)]
        ref = imgs[(sr, kt)]
        g = imgs[(s, kt)]
        cat_t = category(lights[kt]["id"])
        changed = np.abs(g - i).max(-1) > CHANGED

        # Baseline 1: Input unchanged
        preds = {"input_unchanged": i}

        # Baseline 2: Reference scalar luminance exposure match
        yi = float(np.mean(i @ LUMA)) + 1e-6
        yr = float(np.mean(ref @ LUMA))
        preds["ref_luma_scale"] = np.clip(i * (yr / yi), 0.0, 1.0)

        # Baseline 3: Reference 3-channel RGB gain transfer
        mi = np.mean(i, axis=(0, 1), keepdims=True) + 1e-6
        mr = np.mean(ref, axis=(0, 1), keepdims=True)
        preds["ref_rgb_gain"] = np.clip(i * (mr / mi), 0.0, 1.0)

        # Baseline 4: Reference Reinhard per-channel mean + std transfer
        si = np.std(i, axis=(0, 1), keepdims=True) + 1e-6
        sr_std = np.std(ref, axis=(0, 1), keepdims=True)
        preds["ref_reinhard"] = np.clip(mr + (i - mi) * (sr_std / si), 0.0, 1.0)

        # Baseline 5: Oracle per-channel least-squares scale to Ground Truth (theoretical ceiling of global scaling!)
        s_oracle = np.sum(i * g, axis=(0, 1), keepdims=True) / np.maximum(np.sum(i * i, axis=(0, 1), keepdims=True), 1e-12)
        preds["oracle_gt_rgb_scale"] = np.clip(i * s_oracle, 0.0, 1.0)

        for m_name, p in preds.items():
            ps = psnr01(p, g)
            psc = psnr_mask01(p, g, changed)
            rm = rmse_m11(p, g)
            rc = approx_log_ratio_corr(p, i, g) if m_name != "input_unchanged" else 0.0
            for grp in ("all", cat_t, "non_N60" if cat_t != "narrow_spot" else None):
                if grp is None:
                    continue
                agg[m_name][grp]["psnr"].append(ps)
                agg[m_name][grp]["psnr_changed"].append(psc)
                agg[m_name][grp]["rmse"].append(rm)
                agg[m_name][grp]["ratio_corr"].append(rc)

    print(f"Evaluated 5 classical/oracle baselines x 15,000 pairs in {time.time() - t1:.1f}s")

    # 1b. Untrained Random-Weight UNet (--random-weights, seed=0) on stratified 500-pair D2 sample (20 per target light)
    t2 = time.time()
    sys.path.insert(0, str(LI_DIR / "official"))
    from unets import UNet
    torch.set_num_threads(8)
    torch.manual_seed(0)
    rand_net = UNet(img_resolution=256, in_channels=3, out_channels=3, num_blocks_list=[1, 2, 2, 4, 4, 4],
                    attn_resolutions=[0], model_channels=32, channel_mult=[1, 2, 4, 4, 8, 16], affine_scale=5e-3).eval()

    by_kt = defaultdict(list)
    for r in pairs:
        by_kt[r["light_target"]].append(r)
    strat_pairs = []
    for kt in range(25):
        strat_pairs.extend(by_kt[kt][:20])  # 25 * 20 = 500 pairs across all 25 lights

    rand_agg = defaultdict(lambda: defaultdict(list))
    with torch.no_grad():
        for b0 in range(0, len(strat_pairs), 20):
            batch = strat_pairs[b0:b0 + 20]
            I_t = torch.from_numpy(np.stack([2.0 * imgs[(r["scene"], r["light_in"])].transpose(2, 0, 1) - 1.0 for r in batch]))
            R_t = torch.from_numpy(np.stack([2.0 * imgs[(r["ref_scene"], r["light_target"])].transpose(2, 0, 1) - 1.0 for r in batch]))
            intr_i, _ = rand_net(I_t, run_encoder=True)
            _, extr_r = rand_net(R_t, run_encoder=True)
            P_n = rand_net([intr_i, extr_r], run_encoder=False).clamp(-1, 1).numpy()
            for j, r in enumerate(batch):
                p = (P_n[j].transpose(1, 2, 0) + 1.0) / 2.0
                i = imgs[(r["scene"], r["light_in"])]
                g = imgs[(r["scene"], r["light_target"])]
                cat_t = category(lights[r["light_target"]]["id"])
                changed = np.abs(g - i).max(-1) > CHANGED
                ps, psc, rm = psnr01(p, g), psnr_mask01(p, g, changed), rmse_m11(p, g)
                rc = approx_log_ratio_corr(p, i, g)
                for grp in ("all", cat_t, "non_N60" if cat_t != "narrow_spot" else None):
                    if grp is None:
                        continue
                    rand_agg[grp]["psnr"].append(ps)
                    rand_agg[grp]["psnr_changed"].append(psc)
                    rand_agg[grp]["rmse"].append(rm)
                    rand_agg[grp]["ratio_corr"].append(rc)

    print(f"Evaluated untrained random-weight UNet on 500 stratified D2 pairs in {time.time() - t2:.1f}s")

    # Merge with Trained E2 (raw model & EMA) from existing 15,000-pair per_pair.csv
    e2_ema_rows = list(csv.DictReader(open(LI_DIR / "runs/E2_D2_short36_ep35_ema/per_pair.csv")))
    e2_mod_rows = list(csv.DictReader(open(LI_DIR / "runs/E2_D2_short36_ep35_model/per_pair.csv")))

    def summarize_e2(rows, m_label):
        res = defaultdict(lambda: defaultdict(list))
        for r in rows:
            cat_t = r["cat_target"]
            for grp in ("all", cat_t, "non_N60" if cat_t != "narrow_spot" else None):
                if grp is None:
                    continue
                for col in ("psnr", "psnr_changed", "rmse", "ratio_corr"):
                    val = float(r[col]) if r[col] != "" else float("nan")
                    res[grp][col].append(val)
        return m_label, res

    all_method_summaries = []
    for m_name in methods:
        for grp in ("all", "non_N60", "base", "direction", "position", "combined", "narrow_spot"):
            d = agg[m_name][grp]
            all_method_summaries.append({
                "method": m_name,
                "group": grp,
                "n_pairs": len(d["psnr"]),
                "psnr": round(float(np.nanmean(d["psnr"])), 3),
                "psnr_changed": round(float(np.nanmean(d["psnr_changed"])), 3),
                "rmse": round(float(np.nanmean(d["rmse"])), 4),
                "ratio_corr": round(float(np.nanmean(d["ratio_corr"])), 4),
            })
    for grp in ("all", "non_N60", "base", "direction", "position", "combined", "narrow_spot"):
        d = rand_agg[grp]
        all_method_summaries.append({
            "method": "untrained_random_unet",
            "group": grp,
            "n_pairs": len(d["psnr"]),
            "psnr": round(float(np.nanmean(d["psnr"])), 3),
            "psnr_changed": round(float(np.nanmean(d["psnr_changed"])), 3),
            "rmse": round(float(np.nanmean(d["rmse"])), 4),
            "ratio_corr": round(float(np.nanmean(d["ratio_corr"])), 4),
        })
    for m_label, rows in [("trained_li_e2_raw_ep36", e2_mod_rows), ("trained_li_e2_ema_ep36", e2_ema_rows)]:
        _, res = summarize_e2(rows, m_label)
        for grp in ("all", "non_N60", "base", "direction", "position", "combined", "narrow_spot"):
            d = res[grp]
            all_method_summaries.append({
                "method": m_label,
                "group": grp,
                "n_pairs": len(d["psnr"]),
                "psnr": round(float(np.nanmean(d["psnr"])), 3),
                "psnr_changed": round(float(np.nanmean(d["psnr_changed"])), 3),
                "rmse": round(float(np.nanmean(d["rmse"])), 4),
                "ratio_corr": round(float(np.nanmean(d["ratio_corr"])), 4),
            })

    with open(OUT_DIR / "d2_baselines_vs_e2_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_method_summaries[0].keys()))
        w.writeheader()
        w.writerows(all_method_summaries)

    # 2. 5x5 Source -> Target Transition Matrix & Reference-Anatomy Variance on 15,000 E2 EMA pairs
    cats = ["base", "position", "direction", "combined", "narrow_spot"]
    trans = {(ci, ct): {"psnr_changed": [], "gain_changed": [], "ratio_corr": []} for ci in cats for ct in cats}
    by_triplet = defaultdict(list)  # (scene, id_in, id_target) -> list of PSNR across different ref_scenes

    for r in e2_ema_rows:
        ci, ct = r["cat_in"], r["cat_target"]
        psc = float(r["psnr_changed"])
        psci = float(r["psnr_changed_input"])
        rc = float(r["ratio_corr"]) if r["ratio_corr"] else float("nan")
        trans[(ci, ct)]["psnr_changed"].append(psc)
        trans[(ci, ct)]["gain_changed"].append(psc - psci)
        trans[(ci, ct)]["ratio_corr"].append(rc)
        by_triplet[(r["scene"], r["id_in"], r["id_target"])].append(float(r["psnr"]))

    trans_rows = []
    for ci in cats:
        for ct in cats:
            d = trans[(ci, ct)]
            trans_rows.append({
                "source_cat": ci,
                "target_cat": ct,
                "n_pairs": len(d["psnr_changed"]),
                "psnr_changed": round(float(np.nanmean(d["psnr_changed"])), 3) if d["psnr_changed"] else None,
                "gain_psnr_changed": round(float(np.nanmean(d["gain_changed"])), 3) if d["gain_changed"] else None,
                "ratio_corr": round(float(np.nanmean(d["ratio_corr"])), 4) if d["ratio_corr"] else None,
            })
    with open(OUT_DIR / "li_5x5_transition_matrix.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trans_rows[0].keys()))
        w.writeheader()
        w.writerows(trans_rows)

    multi_ref_stds = [float(np.std(v)) for v in by_triplet.values() if len(v) >= 2]

    # 3. PR-ENDO P1 Unreported Decompositions (Spotlight Beam-Shaping vs Beam-Steering + Shadow Regression)
    p1_per_img = list(csv.DictReader(open(ROOT / "prendo/runs/20261118-p1-p7/eval/VRCaps_lumen_100_v2/P1_611_fast/per_image.csv")))
    l2_decomp = defaultdict(lambda: {"psnr": [], "psnr_base": [], "psnr_spotfwd": [], "ratio_corr": []})
    l3_shadow_pairs = {}

    for r in p1_per_img:
        if r.get("split") != "test":
            continue
        cfg = r["config"]
        lvl = r["level"]
        var = r["ref_variant"]
        if lvl == "L2" and var == "noshadow":
            l2_decomp[cfg]["psnr"].append(float(r["psnr"]))
            l2_decomp[cfg]["psnr_base"].append(float(r["psnr_base"]))
            if r.get("psnr_base_spotfwd"):
                l2_decomp[cfg]["psnr_spotfwd"].append(float(r["psnr_base_spotfwd"]))
            if r.get("ratio_corr"):
                l2_decomp[cfg]["ratio_corr"].append(float(r["ratio_corr"]))
        if lvl == "L3":
            key = (cfg, r["frame"])
            l3_shadow_pairs.setdefault(key, {})[var] = r

    l2_rows = []
    for cfg in sorted(l2_decomp.keys()):
        d = l2_decomp[cfg]
        pb = float(np.mean(d["psnr_base"]))
        psf = float(np.mean(d["psnr_spotfwd"])) if d["psnr_spotfwd"] else float("nan")
        p = float(np.mean(d["psnr"]))
        l2_rows.append({
            "config": cfg,
            "n_test_frames": len(d["psnr"]),
            "psnr_no_relight_L0": round(pb, 2),
            "psnr_unrotated_spotfwd": round(psf, 2),
            "psnr_steered_P1": round(p, 2),
            "gain_from_cone_shaping_dB": round(psf - pb, 2),
            "gain_from_beam_steering_dB": round(p - psf, 2),
            "total_relight_gain_dB": round(p - pb, 2),
            "ratio_corr": round(float(np.mean(d["ratio_corr"])), 4),
        })
    with open(OUT_DIR / "prendo_p1_l2_steering_decomposition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(l2_rows[0].keys()))
        w.writeheader()
        w.writerows(l2_rows)

    shadow_fracs, shadow_drops = [], []
    shadow_by_cfg = defaultdict(lambda: {"sfrac": [], "psnr_ns": [], "psnr_sh": [], "drop": []})
    for (cfg, fr), variants in l3_shadow_pairs.items():
        if "noshadow" in variants and "shadow" in variants:
            p_ns = float(variants["noshadow"]["psnr"])
            p_sh = float(variants["shadow"]["psnr"])
            sf = float(variants["shadow"]["shadow_frac"]) * 100.0
            shadow_fracs.append(sf)
            shadow_drops.append(p_ns - p_sh)
            shadow_by_cfg[cfg]["sfrac"].append(sf)
            shadow_by_cfg[cfg]["psnr_ns"].append(p_ns)
            shadow_by_cfg[cfg]["psnr_sh"].append(p_sh)
            shadow_by_cfg[cfg]["drop"].append(p_ns - p_sh)

    slope, intercept = np.polyfit(shadow_fracs, shadow_drops, 1)
    r_corr_sh = float(np.corrcoef(shadow_fracs, shadow_drops)[0, 1])

    summary_json = {
        "multi_reference_anatomy_invariance": {
            "n_multi_ref_triplets": len(multi_ref_stds),
            "mean_psnr_std_across_diff_ref_colons_dB": round(float(np.mean(multi_ref_stds)), 3),
            "median_psnr_std_across_diff_ref_colons_dB": round(float(np.median(multi_ref_stds)), 3),
        },
        "prendo_p1_shadow_regression": {
            "n_paired_L3_test_frames": len(shadow_fracs),
            "linear_fit_drop_dB_per_10pct_shadow": round(float(slope * 10.0), 3),
            "intercept_dB": round(float(intercept), 3),
            "pearson_r_shadow_frac_vs_psnr_drop": round(r_corr_sh, 4),
            "per_config": {
                cfg: {
                    "mean_shadow_pct": round(float(np.mean(v["sfrac"])), 2),
                    "psnr_noshadow": round(float(np.mean(v["psnr_ns"])), 2),
                    "psnr_shadow": round(float(np.mean(v["psnr_sh"])), 2),
                    "shadow_penalty_dB": round(float(np.mean(v["drop"])), 2),
                }
                for cfg, v in sorted(shadow_by_cfg.items())
            },
        },
    }
    (OUT_DIR / "ablation_summary.json").write_text(json.dumps(summary_json, indent=2))
    print("Saved Part 1 outputs to", OUT_DIR)
    print(json.dumps(summary_json, indent=2))


if __name__ == "__main__":
    main()
