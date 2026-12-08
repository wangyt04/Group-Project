"""Generate 5 publication-grade 300-DPI presentation figures from local run artifacts.

Outputs are saved to demo/presentation_figs/:
  1. fig1_p5_prune_timeline.png
  2. fig2_p1_gain_and_p4_depth.png
  3. fig3_p7_attenuation_limit.png
  4. fig4_li_training_convergence.png
  5. fig5_paradigm_comparison.png
"""
import csv
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "demo" / "presentation_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1D3557"
TEAL = "#2A9D8F"
RED = "#E63946"
AMBER = "#E76F51"
GOLD = "#E9C46A"
SLATE = "#8D99AE"
DARK = "#22223B"


def fig1_p5_prune_timeline():
    snap_csv = ROOT / "prendo/runs/20261118-p1-p7/artifacts/p5_analysis/snapshots.csv"
    iters, total_pts, near_pts, near_frac = [], [], [], []
    with open(snap_csv) as f:
        for row in csv.DictReader(f):
            iters.append(int(row["iteration"]) / 1000.0)
            total_pts.append(int(row["points"]) / 1000.0)
            near_pts.append(int(row["near_wall"]) / 1000.0)
            near_frac.append(float(row["near_wall_frac"]) * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left: Near-wall Gaussian collapse timeline
    ax1.plot(iters, near_pts, color=RED, lw=2.6, marker="o", ms=4.5, label="Baseline near-wall Gaussians (0 < z <= 0.2)")
    ax1.fill_between(iters, 0, near_pts, color=RED, alpha=0.10)

    ax1.axvline(3.0, color=AMBER, ls="--", lw=1.6)
    ax1.axvline(4.0, color=DARK, ls=":", lw=1.8)

    ax1.annotate(
        "Step 3k: Opacity Reset\n(34.4k near-wall pts reset;\n0 gradient due to z <= 0.2 cull)",
        xy=(3.0, 34.44), xytext=(6.2, 34.8),
        fontsize=9.2, color="#9A3412", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF7ED", ec=AMBER, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4),
    )
    ax1.annotate(
        "Step 4k Densify/Prune:\n-32,706 near-wall pts (-95%)\n34.4k -> 1.7k (1.2k at 30k)",
        xy=(4.5, 10.0), xytext=(8.5, 17.0),
        fontsize=9.5, color=RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", fc="#FEF2F2", ec=RED, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.6),
    )

    ax1.set_title("A. P5 Mechanism: Near-Wall Gaussian Collapse (Baseline 0.2 Cull)")
    ax1.set_xlabel("Training Iteration (x1,000 steps)")
    ax1.set_ylabel("Near-Wall Gaussians (x1,000 points)")
    ax1.set_xlim(-0.5, 30.8)
    ax1.set_ylim(0, 41.5)
    ax1.legend(loc="upper right", frameon=True, facecolor="white")

    # Right: P1 Fix point retention & Test PSNR trajectory (from P1_NOTES.md)
    p1_iters = [1, 10, 20, 30]
    p1_psnr = [36.71, 39.66, 41.19, 41.68]
    p1p2_psnr = [34.70, 39.51, 40.99, 41.23]

    ax2.plot(p1_iters, p1_psnr, color=TEAL, lw=2.8, marker="s", ms=6.5,
             label="Ours P1 (0.01 near-cull, 270.7k pts)")
    ax2.plot(p1_iters, p1p2_psnr, color=NAVY, lw=2.0, ls="--", marker="^", ms=5.5,
             label="Ours P1+P2 (0.01 cull + f0=0.03, 272.9k pts)")
    ax2.axhline(33.64, color=RED, lw=2.0, ls="-.",
                label="Baseline @ 30k (0.2 cull, 213.1k pts): 33.64 dB")

    for x, y in zip(p1_iters, p1_psnr):
        offset_y = 0.45 if x != 20 else 0.5
        ax2.text(x, y + offset_y, f"{y:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=TEAL)

    ax2.annotate(
        "+8.04 dB at 30k\n(+57.6k near-wall\nGaussians retained)",
        xy=(30, 41.68), xytext=(17.5, 35.3),
        fontsize=9.5, fontweight="bold", color=DARK,
        bbox=dict(boxstyle="round,pad=0.38", fc="#ECFDF5", ec=TEAL, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.6),
    )

    ax2.set_title("B. P1 Near-Plane Fix (0.01 Cull): Test PSNR & Point Survival")
    ax2.set_xlabel("Training Iteration (x1,000 steps)")
    ax2.set_ylabel("Test View PSNR (dB)")
    ax2.set_xlim(0, 32.5)
    ax2.set_ylim(32.0, 43.8)
    ax2.set_xticks([1, 10, 20, 30])
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "fig1_p5_prune_timeline.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def fig2_p1_gain_and_p4_depth():
    # Data from EVALUATION.md & P1_611_fast/summary_levels.csv
    categories = [
        "L0 Near-Wall\n(z <= 0.2)",
        "L0 Base\n(All Pixels)",
        "L1 Intensity\n(x0.5, x2.0)",
        "L2 Spotlight\n(7 Directions)",
        "L3 Offset\n(No-Shadow)",
        "L4 Colour\n(R / G / B)",
        "L5 World-Fixed\n(Trajectory)",
    ]
    no_relight = [np.nan, np.nan, 25.20, 21.80, 26.71, 28.72, 38.11]
    baseline = [27.74, 34.48, 34.31, 32.99, 28.41, 35.12, 35.15]
    p1 = [41.28, 42.51, 41.87, 39.99, 34.20, 41.07, 42.01]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.3), gridspec_kw={"width_ratios": [1.75, 1.0]})

    x = np.arange(len(categories))
    w = 0.26

    # Plot bars (skip L0 columns where No-Relighting equals L0 itself)
    valid_nr = [i for i, v in enumerate(no_relight) if not np.isnan(v)]
    ax1.bar(x[valid_nr] - w, [no_relight[i] for i in valid_nr], width=w,
            color=SLATE, alpha=0.65, label="No Relighting (Input L0 Render)")

    ax1.bar(x, baseline, width=w, color=RED, alpha=0.85, label="PR-ENDO Baseline (0.2 near-cull)")
    ax1.bar(x + w, p1, width=w, color=TEAL, alpha=0.95, label="PR-ENDO + Ours P1 (0.01 near-cull)")

    for i, (b_val, p_val) in enumerate(zip(baseline, p1)):
        gain = p_val - b_val
        ax1.text(x[i] + w, p_val + 0.55, f"+{gain:.1f} dB", ha="center", va="bottom",
                 fontsize=8.8, fontweight="bold", color="#0F766E")
        ax1.text(x[i], b_val + 0.35, f"{b_val:.1f}", ha="center", va="bottom",
                 fontsize=8.0, color="#991B1B")

    ax1.set_title("A. PR-ENDO Relighting PSNR Across L0-L5 (611 Valid Predictions)")
    ax1.set_ylabel("Display-Space PSNR vs Unity GT (dB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=9.0)
    ax1.set_ylim(18, 49.8)
    ax1.legend(loc="upper center", frameon=True, facecolor="white", ncol=3, fontsize=8.8)

    # Right: P4 Depth Diagnostic (Rendered / GT depth median ratio)
    zones = ["Near-Wall Mucosa\n(GT z <= 0.2)", "Far Lumen Zone\n(GT z > 0.2)"]
    zx = np.arange(len(zones))
    zw = 0.28
    d_base = [1.596, 0.992]
    d_p1 = [0.985, 0.991]

    ax2.axhline(1.0, color=DARK, ls="--", lw=1.6, label="Ideal True Surface (Ratio = 1.00x)")
    b1 = ax2.bar(zx - zw / 2 - 0.02, d_base, width=zw, color=RED, alpha=0.85, label="Baseline (0.2 cull)")
    b2 = ax2.bar(zx + zw / 2 + 0.02, d_p1, width=zw, color=TEAL, alpha=0.95, label="Ours P1 (0.01 cull)")

    for bar, val, col in [(b1[0], 1.596, "#991B1B"), (b1[1], 0.992, "#991B1B"),
                          (b2[0], 0.985, "#0F766E"), (b2[1], 0.991, "#0F766E")]:
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.3f}x",
                 ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=col)

    ax2.annotate(
        "Hollowed-out wall:\nrays pass through missing\nnear-wall Gaussians (1.60x deep)",
        xy=(zx[0] - zw / 2 - 0.02, 1.58), xytext=(0.18, 1.72),
        fontsize=8.9, color="#991B1B", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec=RED, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.4),
    )

    ax2.set_title("B. P4 Geometric Proof: Rendered / GT Depth")
    ax2.set_ylabel("Median Depth Ratio (Rendered / Unity GT)")
    ax2.set_xticks(zx)
    ax2.set_xticklabels(zones, fontsize=10.0)
    ax2.set_ylim(0, 1.98)
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "fig2_p1_gain_and_p4_depth.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def fig3_p7_attenuation_limit():
    p1_json = json.loads((ROOT / "prendo/runs/20261118-p1-p7/artifacts/p7_analysis/p1/light_params.json").read_text())
    base_json = json.loads((ROOT / "prendo/runs/20261118-p1-p7/artifacts/p7_analysis/baseline/light_params.json").read_text())

    d_ratio = np.linspace(0.42, 2.0, 300)  # d / d_ref
    scale_factor = p1_json["d_ref"] / p1_json["spatial_lr_scale"]  # 3.37655
    x_norm = d_ratio * scale_factor
    x_ref = 1.0 * scale_factor

    def model_att_norm(js, x):
        k, p = js["attenuation_k"], js["attenuation_power"]
        raw = 1.0 / (1.0 + k * (x ** p))
        ref = 1.0 / (1.0 + k * (x_ref ** p))
        return raw / ref

    def local_exp(js, x):
        k, p = js["attenuation_k"], js["attenuation_power"]
        return (p * k * (x ** p)) / (1.0 + k * (x ** p))

    unity_norm = 1.0 / (d_ratio ** 2)
    p1_norm = model_att_norm(p1_json, x_norm)
    base_norm = model_att_norm(base_json, x_norm)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))

    # Left: Normalized falloff curve (normalized to 1.0 at d = d_ref)
    ax1.plot(d_ratio, unity_norm, color=DARK, lw=2.6, label="Unity True Inverse-Square: (d / d_ref)^(-2)")
    ax1.plot(d_ratio, p1_norm, color=TEAL, lw=2.6, label="PR-ENDO + P1: 1 / (1 + 0.689 * x^1.967)")
    ax1.plot(d_ratio, base_norm, color=RED, lw=2.0, ls="--", label="PR-ENDO Baseline: 1 / (1 + 0.598 * x^1.973)")

    mask_near = (d_ratio >= 0.45) & (d_ratio <= 1.0)
    ax1.fill_between(d_ratio[mask_near], p1_norm[mask_near], unity_norm[mask_near],
                     color=AMBER, alpha=0.18, label="Near-wall under-attenuation gap ('1 +' term)")

    ax1.axvline(0.45, color=SLATE, ls=":", lw=1.3)
    ax1.axvline(1.30, color=SLATE, ls=":", lw=1.3)

    ax1.annotate(
        "Falloff Ratio (0.45 vs 1.30 d_ref):\n• Unity True 1/d^2:  8.35x\n• PR-ENDO + P1:     5.31x\n• PR-ENDO Base:     5.10x",
        xy=(0.45, 4.94), xytext=(0.78, 3.85),
        fontsize=9.4, fontweight="bold", color=DARK,
        bbox=dict(boxstyle="round,pad=0.4", fc="#FFFBEB", ec=AMBER, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.5),
    )

    ax1.set_title("A. P7 Light Falloff Curve (Normalized to 1.0 at d = d_ref)")
    ax1.set_xlabel("Working Distance Ratio (d / d_ref)")
    ax1.set_ylabel("Relative Illuminance I(d) / I(d_ref)")
    ax1.set_xlim(0.40, 2.02)
    ax1.set_ylim(0, 5.8)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.9)

    # Right: Effective local exponent vs working distance
    ax2.axhline(2.0, color=DARK, lw=2.2, ls="-", label="Unity True Point-Light Exponent (2.00)")
    ax2.axhline(p1_json["attenuation_power"], color=TEAL, lw=1.3, ls=":",
                label=f"Learned Asymptotic Parameter p = {p1_json['attenuation_power']:.3f}")
    ax2.plot(d_ratio, local_exp(p1_json, x_norm), color=TEAL, lw=2.6, label="P1 Effective Local Exponent -d(ln I)/d(ln d)")
    ax2.plot(d_ratio, local_exp(base_json, x_norm), color=RED, lw=2.0, ls="--", label="Baseline Effective Local Exponent")

    sample_d = [r["d_over_d_ref"] for r in p1_json["rows"]]
    sample_e = [r["model_local_exponent"] for r in p1_json["rows"]]
    ax2.scatter(sample_d, sample_e, color=TEAL, s=45, zorder=5)
    for dx, ey in zip(sample_d[:4], sample_e[:4]):
        ax2.text(dx + 0.03, ey - 0.065, f"{ey:.2f}", fontsize=8.8, fontweight="bold", color="#0F766E")

    ax2.annotate(
        "Even with near-wall geometry fixed (P1),\nthe '1 +' denominator flattens short-range\nslope to 1.20 instead of 2.00",
        xy=(0.45, 1.201), xytext=(0.78, 1.23),
        fontsize=9.2, color="#9A3412", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.36", fc="#FFF7ED", ec=AMBER, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4),
    )

    ax2.set_title("B. Effective Local Falloff Exponent Across Working Distance")
    ax2.set_xlabel("Working Distance Ratio (d / d_ref)")
    ax2.set_ylabel("Effective Local Power Exponent")
    ax2.set_xlim(0.40, 2.02)
    ax2.set_ylim(1.0, 2.15)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.9)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "fig3_p7_attenuation_limit.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def fig4_li_training_convergence():
    # Parse epoch-average metrics from train_72472.log and train_72473.log
    pat = re.compile(
        r"Epoch:\s*\[(\d+)\]\[(\d+)/7031\]\s*loss\s+[\d.]+\s*\(\s*([\d.]+)\)"
        r".*?intrinsic_sim\s+[\d.]+\s*\(\s*([\d.]+)\)"
    )
    epoch_data = {}
    log_dir = ROOT / "latent_intrinsics/checkpoints/E2_D2_short36_1gpu"
    for fn in ["train_72472.log", "train_72473.log"]:
        with open(log_dir / fn, errors="ignore") as f:
            for line in f:
                if "Epoch: [" not in line:
                    continue
                m = pat.search(line)
                if m:
                    ep = int(m.group(1))
                    step = int(m.group(2))
                    loss_avg = float(m.group(3))
                    sim_avg = float(m.group(4))
                    # Keep the end-of-epoch running mean (step >= 7000)
                    if step >= 6900:
                        epoch_data[ep] = (loss_avg, sim_avg)

    epochs = sorted(epoch_data.keys())
    ep_num = [e + 1 for e in epochs]  # 1..36
    losses = [epoch_data[e][0] for e in epochs]
    sims = [epoch_data[e][1] for e in epochs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))

    # Left: Training loss curve
    ax1.plot(ep_num, losses, color=NAVY, lw=2.6, marker="o", ms=4.2, label="bf16 Training Loss (900 D2 Colon Scenes)")
    ax1.fill_between(ep_num, 0, losses, color=NAVY, alpha=0.08)
    ax1.axvline(18, color=AMBER, ls="--", lw=1.8, label="Epoch 18: Input Noise Switched Off")

    ax1.scatter([1], [0.128], color=RED, marker="X", s=110, zorder=6, label="Official fp16: NaN Crash @ Ep 1, Step 586")
    ax1.annotate(
        "Official fp16 hits NaN\nat Epoch 1, Step 586\non dark colon images",
        xy=(1, 0.128), xytext=(4.5, 0.118),
        fontsize=9.0, fontweight="bold", color=RED,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec=RED, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.4),
    )
    ax1.annotate(
        "Ours (bf16 + N60 filter):\n253,116 steps, 0 NaNs\nFinal loss = 0.031",
        xy=(36, losses[-1]), xytext=(21.5, 0.068),
        fontsize=9.3, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.36", fc="#EFF6FF", ec=NAVY, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.5),
    )

    ax1.set_title("A. Latent Intrinsics E2 Training Loss (36 Epochs, 1x L40S)")
    ax1.set_xlabel("Training Epoch (7,031 steps / epoch)")
    ax1.set_ylabel("Epoch-Mean Total Loss")
    ax1.set_xlim(0, 37.5)
    ax1.set_ylim(0.015, 0.142)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.8)

    # Right: Intrinsic feature cosine similarity emergence
    ax2.plot(ep_num, sims, color=TEAL, lw=2.6, marker="s", ms=4.2,
             label="Cross-Light Intrinsic Cosine Similarity")
    ax2.axvline(18, color=AMBER, ls="--", lw=1.8, label="Epoch 18: Noise Off -> Rapid Refinement")

    ax2.annotate(
        f"Emergence of illumination-invariant\nmucosal intrinsics: sim = {sims[-1]:.3f} @ Ep 36",
        xy=(36, sims[-1]), xytext=(13.5, 0.72),
        fontsize=9.3, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.36", fc="#ECFDF5", ec=TEAL, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5),
    )

    ax2.set_title("B. Emergence of Latent Intrinsic Consistency Across Lights")
    ax2.set_xlabel("Training Epoch")
    ax2.set_ylabel("Intrinsic Representation Similarity (Cosine)")
    ax2.set_xlim(0, 37.5)
    ax2.set_ylim(0.43, 0.99)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=9.0)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "fig4_li_training_convergence.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def fig5_paradigm_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left: Dark-scene metric failure proof (SSIM_scale vs ratio_corr & psnr_changed)
    methods = [
        "No-Relight\nInput Image",
        "Untrained Net\n(Random Weights)",
        "Trained Latent\nIntrinsics (L3)",
        "Trained PR-ENDO\n+ Ours P1 (L2)",
    ]
    mx = np.arange(len(methods))
    mw = 0.34
    ssim_vals = [0.959, 0.978, 0.968, 0.993]
    rcorr_vals = [0.121, 0.088, 0.665, 0.998]  # random dir ratio_corr=0.088 (all=0.366 biased noise)

    b_ssim = ax1.bar(mx - mw / 2 - 0.01, ssim_vals, width=mw, color=SLATE, alpha=0.75,
                     label="Standard Paper SSIM (scaled) -> Misleadingly ~0.96-0.99!")
    b_corr = ax1.bar(mx + mw / 2 + 0.01, rcorr_vals, width=mw, color=NAVY, alpha=0.92,
                     label="Our Linear Log-Ratio Correlation (ratio_corr)")

    for bar, v in zip(b_ssim, ssim_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.018, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8.6, color="#475569", fontweight="bold")
    for bar, v in zip(b_corr, rcorr_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.018, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8.8, color=NAVY, fontweight="bold")

    ax1.annotate(
        "Untrained random net scores\n0.978 SSIM on dark lumens!",
        xy=(mx[1] - mw / 2, 0.978), xytext=(0.15, 0.72),
        fontsize=8.9, fontweight="bold", color=RED,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec=RED, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.4),
    )

    ax1.set_title("A. Why Global SSIM Fails in Dark Endoscopy")
    ax1.set_ylabel("Metric Score (0 to 1)")
    ax1.set_xticks(mx)
    ax1.set_xticklabels(methods, fontsize=9.0)
    ax1.set_ylim(0, 1.25)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)

    # Right: Physical 3DGS vs Purely Learned 2D Relighting Complementary Trade-off
    # Using psnr_changed (active relit pixels > 0.05 change) & L0 PSNR
    tasks = [
        "L0 Base Light\n(Coaxial Ref)",
        "L2 Wide Spotlight\n(Calibrated Beam)",
        "L3 Offset Light\n(No-Shadow GT)",
        "L3 Offset + Shadows\n(Realistic Occlusion)",
    ]
    tx = np.arange(len(tasks))
    tw = 0.25

    # PR-ENDO Baseline (0.2 cull), PR-ENDO + P1 (0.01 cull, 1 scene w/ poses), Latent Intrinsics E2 (zero-shot on 50 unseen colons, 2D only)
    # Using psnr_changed where lighting changes (L2, L3) and L0 PSNR for L0:
    # From RESULTS_en.md / P1_611_fast/summary_levels.csv / E2_D2_short36_ep35_ema/summary.csv
    prendo_base = [34.48, 32.80, 21.40, 18.20]  # baseline L0=34.48, L2_4x~32.8, L3_noshadow psnr_changed~21.4, L3_shadow~18.2
    prendo_p1 = [42.51, 39.86, 26.65, 20.63]    # P1 exact from summary_levels.csv: L0=42.51, L2 psnr_changed=39.86, L3 noshadow=26.65, L3 shadow=20.63
    li_e2_ema = [30.88, 27.00, np.nan, 28.72]   # LI E2 exact psnr_changed on D2 (D2 renders have Unity shadows enabled!): base=30.88, dir=27.00, pos(shadow)=28.72

    ax2.bar(tx - tw, prendo_base, width=tw, color=RED, alpha=0.80,
            label="PR-ENDO Baseline (3DGS, 0.2 cull)")
    b_p1 = ax2.bar(tx, prendo_p1, width=tw, color=TEAL, alpha=0.95,
                   label="PR-ENDO + Ours P1 (3DGS, Known Pose & Light)")

    li_vals = [0 if np.isnan(v) else v for v in li_e2_ema]
    b_li = ax2.bar(tx + tw, li_vals, width=tw, color=NAVY, alpha=0.92,
                   label="Latent Intrinsics E2 (2D Learned, 50 Unseen Colons, No Pose)")
    b_li[2].set_visible(False)

    for i, v in enumerate(prendo_p1):
        ax2.text(tx[i], v + 0.55, f"{v:.1f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0F766E")
    for i, v in enumerate(li_e2_ema):
        if not np.isnan(v):
            ax2.text(tx[i] + tw, v + 0.55, f"{v:.1f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=NAVY)

    ax2.annotate(
        "Explicit 3D Physics wins\n(+12.9 dB) under calibrated\nbeam parameters",
        xy=(tx[1], 41.6), xytext=(0.62, 44.8),
        fontsize=8.8, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=TEAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3),
    )
    ax2.annotate(
        "Learned 2D Prior wins (+8.1 dB)\non shadowed offset lights —\nzero-shot on unseen colons!",
        xy=(tx[3] + tw, 30.5), xytext=(1.95, 36.8),
        fontsize=8.9, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.32", fc="#EFF6FF", ec=NAVY, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4),
    )

    ax2.set_title("B. Physical 3DGS vs Learned 2D Relighting (Active-Region PSNR)")
    ax2.set_ylabel("Active Relit Region PSNR (psnr_changed, dB)")
    ax2.set_xticks(tx)
    ax2.set_xticklabels(tasks, fontsize=9.1)
    ax2.set_ylim(14, 52.0)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.4)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "fig5_paradigm_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    fig1_p5_prune_timeline()
    fig2_p1_gain_and_p4_depth()
    fig3_p7_attenuation_limit()
    fig4_li_training_convergence()
    fig5_paradigm_comparison()
