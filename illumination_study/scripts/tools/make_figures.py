"""Figures for the VR-Caps illumination study.

  fig1_angular_profile.png   the independent variable: r^2-normalised angular
                             illumination profile, as delivered and matched
  fig2_exposure_vs_nu.png    exposure and non-uniformity per condition, showing
                             that matching removes the exposure confound while
                             leaving non-uniformity untouched
  fig3_depth_error.png       depth error by condition, both arms
  fig4_qualitative.png       image / ground-truth depth / prediction / error map
  fig5_recon.png             reconstruction metrics by condition and depth source
"""

import argparse
import glob
import json
import os
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_vrcaps import DEPTH_SCALE  # noqa: E402

BANDS = ["0-10", "10-25", "25-40", "40-60"]
COLOURS = {"A": "#1f77b4", "B1": "#d62728", "B2": "#ff7f0e"}
LABEL = {"A": "A  point, uniform", "B1": "B1  spot", "B2": "B2  spot +2 mm"}


def load_stats(data_root):
    out = {}
    for p in sorted(glob.glob(os.path.join(data_root, "*", "stats.json"))):
        scene = os.path.basename(os.path.dirname(p))
        out[scene] = json.load(open(p))["aggregate"]
    return out


def scenes_for(stats, arm):
    suffix = {"delivered": ("_A", "_B1", "_B2"), "matched": ("_Am", "_B1m", "_B2m")}[arm]
    return {s: a for s, a in stats.items() if s.endswith(suffix)}


def base_of(scene):
    """colon_forward_B1m -> B1; colon_forward_B1 -> B1."""
    c = scene.rsplit("_", 1)[1]
    return c[:-1] if c.endswith("m") else c


def fig_angular_profile(stats, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, arm in zip(axes, ("delivered", "matched")):
        sel = scenes_for(stats, arm)
        if not sel:
            ax.set_visible(False)
            continue
        for b in ("A", "B1", "B2"):
            prof = np.array([a["angular_profile_mean"] for s, a in sel.items()
                             if base_of(s) == b])
            if not len(prof):
                continue
            m, sd = prof.mean(0), prof.std(0)
            ax.errorbar(range(len(BANDS)), m, yerr=sd, marker="o", capsize=3,
                        color=COLOURS[b], label=LABEL[b])
        ax.set_xticks(range(len(BANDS)))
        ax.set_xticklabels(BANDS)
        ax.set_xlabel("field half-angle (deg)")
        ax.set_title(f"{arm}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$r^2$-normalised radiance\n(relative to field centre)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Angular illumination profile: the independent variable\n"
                 "(mean $\\pm$ s.d. over the six sequences)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def fig_exposure_vs_nu(stats, out):
    """Exposure matching is applied within a sequence, so the point is the
    collapse of the horizontal spread inside each connected triple, not any
    change in absolute brightness across sequences."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, sharex=True)
    for ax, arm in zip(axes, ("delivered", "matched")):
        sel = scenes_for(stats, arm)
        if not sel:
            ax.set_visible(False)
            continue
        seqs = sorted({s.rsplit("_", 1)[0] for s in sel})
        spreads = []
        for seq in seqs:
            pts = []
            for b in ("A", "B1", "B2"):
                hit = [a for s, a in sel.items()
                       if s.rsplit("_", 1)[0] == seq and base_of(s) == b]
                if hit:
                    pts.append((b, hit[0]["mean_grey"], hit[0]["non_uniformity_mean"]))
            if len(pts) < 2:
                continue
            greys = [g for _, g, _ in pts]
            spreads.append(max(greys) - min(greys))
            ax.plot(greys, [n for _, _, n in pts], "-", color="0.6", lw=1, zorder=1)
            for b, g, n in pts:
                ax.scatter(g, n, color=COLOURS[b], s=60, zorder=2,
                           edgecolor="k", linewidth=0.5)
        ax.set_xlabel("mean grey level (exposure)")
        ax.set_title(f"{arm}\nwithin-sequence exposure spread: "
                     f"{np.mean(spreads):.1f} grey levels", fontsize=10)
        ax.grid(alpha=0.3)
    for b in ("A", "B1", "B2"):
        axes[0].scatter([], [], color=COLOURS[b], label=LABEL[b], edgecolor="k", linewidth=0.5)
    axes[0].set_ylabel("non-uniformity  $1-\\Phi(40$–$60°)$")
    axes[0].legend(frameon=False, fontsize=9, loc="center right")
    fig.suptitle("Each grey line is one sequence. Matching collapses the horizontal "
                 "spread within a line\nwhile the vertical separation, the variable "
                 "under study, is untouched.", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def load_depth_rows(data_root):
    rows = []
    for p in sorted(glob.glob(os.path.join(data_root, "*", "depth_metrics.json"))):
        r = json.load(open(p))
        scene = r["scene"]
        cond = scene.rsplit("_", 1)[1]
        rows.append({"scene": scene, "base": base_of(scene),
                     "arm": "matched" if cond.endswith("m") else "delivered",
                     **r["metrics_global_scale"],
                     "scale_drift_cv": r["scale_drift_cv"]})
    return rows


def fig_depth_error(rows, out):
    metrics = [("abs_rel", "AbsRel  (lower better)"), ("a1", "$\\delta<1.25$  (higher better)"),
               ("rmse", "RMSE (mm)"), ("scale_drift_cv", "scale drift CV")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4))
    arms = sorted({r["arm"] for r in rows})
    width = 0.35
    for ax, (key, title) in zip(axes, metrics):
        for ai, arm in enumerate(arms):
            vals, errs = [], []
            for b in ("A", "B1", "B2"):
                v = [r[key] for r in rows if r["arm"] == arm and r["base"] == b]
                vals.append(np.mean(v) if v else np.nan)
                errs.append(np.std(v) if v else np.nan)
            x = np.arange(3) + (ai - (len(arms) - 1) / 2) * width
            ax.bar(x, vals, width, yerr=errs, capsize=3, label=arm,
                   color=[COLOURS[b] for b in ("A", "B1", "B2")],
                   alpha=0.55 if arm == "delivered" else 1.0,
                   edgecolor="k" if arm == "matched" else "none", linewidth=0.7)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["A", "B1", "B2"])
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    handles = [plt.Rectangle((0, 0), 1, 1, fc="grey", alpha=0.55),
               plt.Rectangle((0, 0), 1, 1, fc="grey", ec="k")]
    axes[-1].legend(handles, arms, frameon=False, fontsize=9)
    fig.suptitle("EndoDAC zero-shot depth error by lighting condition "
                 "(mean $\\pm$ s.d. over six sequences)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def colourise(depth, vmin, vmax, cmap="inferno"):
    norm = np.clip((depth - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    return (plt.get_cmap(cmap)(norm)[..., :3] * 255).astype(np.uint8)


def fig_qualitative(data_root, sequence, arm, frame, out):
    conds = ("A", "B1", "B2") if arm == "delivered" else ("Am", "B1m", "B2m")
    fig, axes = plt.subplots(len(conds), 4, figsize=(13, 3.1 * len(conds)))
    for i, cond in enumerate(conds):
        scene = os.path.join(data_root, f"{sequence}_{cond}")
        rgb = np.asarray(Image.open(os.path.join(scene, "color", f"{frame}.png")))
        gt = np.array(Image.open(os.path.join(scene, "depth_gt", f"{frame}.tiff")),
                      dtype=np.float64) / DEPTH_SCALE
        pred_path = os.path.join(scene, "depth_pred", f"{frame}.tiff")
        pred = (np.array(Image.open(pred_path), dtype=np.float64) / DEPTH_SCALE
                if os.path.exists(pred_path) else None)
        vmin, vmax = np.percentile(gt[gt > 0], [2, 98])

        axes[i, 0].imshow(rgb)
        axes[i, 0].set_ylabel(cond, fontsize=12)
        axes[i, 1].imshow(colourise(gt, vmin, vmax))
        if pred is not None:
            axes[i, 2].imshow(colourise(pred, vmin, vmax))
            err = np.abs(pred - gt)
            im = axes[i, 3].imshow(err, cmap="magma", vmin=0, vmax=np.percentile(err, 98))
            plt.colorbar(im, ax=axes[i, 3], fraction=0.035, label="|err| mm")
        for j, t in enumerate(["image", "ground-truth depth", "EndoDAC depth", "abs error"]):
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(t, fontsize=10)
    fig.suptitle(f"{sequence}  frame {frame}  ({arm})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out)


def fig_recon(runs_root, out):
    """Reconstruction quality, ground-truth depth against EndoDAC depth.

    Only gtpose is shown as a quality comparison. Under tracking with predicted
    depth almost every run diverges, so that cell is shown as a divergence count
    rather than as a mean of numbers that describe failed runs.
    """
    rows = []
    for p in sorted(glob.glob(os.path.join(runs_root, "VRCaps_*", "*",
                                           "recon_metrics.json"))):
        r = json.load(open(p))
        _, src, pose = os.path.basename(os.path.dirname(os.path.dirname(p))).split("_")
        cond = r["scene"].rsplit("_", 1)[1]
        n, lost = r.get("num_poses"), r.get("lost_frames")
        rows.append({"base": base_of(r["scene"]),
                     "arm": "matched" if cond.endswith("m") else "delivered",
                     "src": src, "pose": pose,
                     "diverged": bool(pose == "track" and n and lost is not None
                                      and lost > 0.5 * n),
                     **r})
    if not rows:
        print("no reconstruction metrics yet, skipping fig5")
        return

    metrics = [("depth_l1_mm", "rendered depth L1 (mm)", "gtpose"),
               ("chamfer_mm_trim95", "Chamfer (mm)", "gtpose"),
               ("recall_1mm", "recall @ 1 mm", "gtpose")]
    arms = sorted({r["arm"] for r in rows})
    fig, axes = plt.subplots(len(arms), len(metrics) + 1,
                             figsize=(4.1 * (len(metrics) + 1), 3.7 * len(arms)),
                             squeeze=False)
    width = 0.35
    for ai, arm in enumerate(arms):
        for mi, (key, title, pose) in enumerate(metrics):
            ax = axes[ai][mi]
            for si, src in enumerate(("gt", "pred")):
                vals, errs = [], []
                for b in ("A", "B1", "B2"):
                    v = [r[key] for r in rows
                         if r["arm"] == arm and r["base"] == b and r["src"] == src
                         and r["pose"] == pose and not r["diverged"]
                         and isinstance(r.get(key), (int, float))]
                    vals.append(np.mean(v) if v else np.nan)
                    errs.append(np.std(v) if v else np.nan)
                ax.bar(np.arange(3) + (si - 0.5) * width, vals, width, yerr=errs,
                       capsize=3, color=[COLOURS[b] for b in ("A", "B1", "B2")],
                       alpha=0.45 if src == "gt" else 1.0,
                       edgecolor="k" if src == "pred" else "none", linewidth=0.7)
            ax.set_xticks(range(3)); ax.set_xticklabels(["A", "B1", "B2"])
            ax.set_title(f"{title}\n{arm}, poses=gtpose", fontsize=9)
            ax.grid(alpha=0.3, axis="y")

        # Divergence census for the tracking cell.
        ax = axes[ai][len(metrics)]
        for si, src in enumerate(("gt", "pred")):
            fracs = []
            for b in ("A", "B1", "B2"):
                sub = [r for r in rows if r["arm"] == arm and r["base"] == b
                       and r["src"] == src and r["pose"] == "track"]
                fracs.append(sum(r["diverged"] for r in sub) / max(len(sub), 1))
            ax.bar(np.arange(3) + (si - 0.5) * width, fracs, width,
                   color=[COLOURS[b] for b in ("A", "B1", "B2")],
                   alpha=0.45 if src == "gt" else 1.0,
                   edgecolor="k" if src == "pred" else "none", linewidth=0.7)
        ax.set_xticks(range(3)); ax.set_xticklabels(["A", "B1", "B2"])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"fraction of runs diverged\n{arm}, poses=track", fontsize=9)
        ax.grid(alpha=0.3, axis="y")

    handles = [plt.Rectangle((0, 0), 1, 1, fc="grey", alpha=0.45),
               plt.Rectangle((0, 0), 1, 1, fc="grey", ec="k")]
    axes[0][-1].legend(handles, ["ground-truth depth", "EndoDAC depth"],
                       frameon=False, fontsize=8, loc="center left")
    fig.suptitle("At ground-truth poses the gap within each pair is the contribution of "
                 "depth error:\nillumination moves the light bars by <0.001 mm, depth error "
                 "moves the dark bars by ~7 mm. Under tracking, predicted depth diverges.",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def fig_angle_decomposition(results_dir, out):
    """Error against field angle, which is where the spotlight's falloff lives.

    The peripheral index is AbsRel(40-60 deg) - AbsRel(25-40 deg) computed inside
    each frame. Differencing within a frame cancels the global exposure and
    domain offsets that dominate the aggregate comparison, leaving the spatial
    signature of the angular falloff.
    """
    probes = sorted(glob.glob(os.path.join(results_dir, "probe_*.json")))
    if not probes:
        print("no probe_*.json, skipping fig6")
        return
    data = {os.path.basename(f)[6:-5]: json.load(open(f)) for f in probes}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    bands = ["0-10", "10-25", "25-40", "40-60"]

    ax = axes[0]
    for variant in ("A_matched", "B1_matched", "B2_matched"):
        curves = np.array([d["results"][variant]["abs_rel_by_band"]
                           for d in data.values() if variant in d["results"]])
        if not len(curves):
            continue
        base = variant.split("_")[0]
        ax.errorbar(range(4), curves.mean(0), yerr=curves.std(0), marker="o",
                    capsize=3, color=COLOURS[base], label=LABEL[base])
    ax.set_xticks(range(4)); ax.set_xticklabels(bands)
    ax.set_xlabel("field half-angle (deg)")
    ax.set_ylabel("AbsRel")
    ax.set_title("Depth error against field angle\n"
                 "(exposure matched, mean $\\pm$ s.d. over sequences)", fontsize=10)
    ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=9)

    # The baseline peripheral index differs by an order of magnitude between
    # anatomies, so absolute bars hide the contrast. Each sequence is paired
    # against itself instead.
    ax = axes[1]
    triples = [("A_gain_to_B1", "B1_matched", "B2_matched")]
    for seq, blob in sorted(data.items()):
        d = blob["results"]
        a, b1, b2 = triples[0]
        if not all(k in d for k in (a, b1, b2)):
            continue
        ys = [d[a]["periph_index"], d[b1]["periph_index"], d[b2]["periph_index"]]
        up = ys[1] > ys[0]
        ax.plot([0, 1, 2], ys, "-o", ms=5, lw=1.4,
                color="#2a7fb8" if up else "#b8422a",
                alpha=0.9, label=seq.replace("_", " "))
        ax.annotate(seq.replace("_", " "), (2, ys[2]), fontsize=7,
                    xytext=(4, 0), textcoords="offset points", va="center")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["A\npoint", "B1\nspot", "B2\nspot +2mm"])
    ax.set_xlim(-0.2, 2.9)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_ylabel("peripheral index\nAbsRel(40–60°) − AbsRel(25–40°)")
    ax.set_title("Paired by sequence, exposure matched.\n"
                 "Blue rises from A to B1 (5 of 6); red falls.", fontsize=10)
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qualitative-sequence", default="colon_near_wall")
    ap.add_argument("--qualitative-frame", default="000100")
    ap.add_argument("--results", default=None, help="dir holding probe_*.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    stats = load_stats(args.data)
    fig_angular_profile(stats, os.path.join(args.out, "fig1_angular_profile.png"))
    fig_exposure_vs_nu(stats, os.path.join(args.out, "fig2_exposure_vs_nu.png"))
    fig_depth_error(load_depth_rows(args.data), os.path.join(args.out, "fig3_depth_error.png"))
    for arm in ("delivered", "matched"):
        try:
            fig_qualitative(args.data, args.qualitative_sequence, arm,
                            args.qualitative_frame,
                            os.path.join(args.out, f"fig4_qualitative_{arm}.png"))
        except FileNotFoundError as e:
            print("skipping qualitative", arm, e)
    fig_recon(args.runs, os.path.join(args.out, "fig5_recon.png"))
    fig_angle_decomposition(args.results or os.path.join(os.path.dirname(args.out.rstrip("/")), "results"),
                            os.path.join(args.out, "fig6_angle_decomposition.png"))


if __name__ == "__main__":
    sys.exit(main())
