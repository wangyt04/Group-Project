"""Collect every depth and reconstruction metric into the final result tables.

Writes CSVs plus a markdown summary under <out>/:

  illumination.csv     per (sequence, condition): NU, lateral asymmetry, exposure
  depth.csv            per (sequence, condition): EndoDAC error, both scalings
  recon.csv            per (sequence, condition, depth source, pose mode)
  summary.md           condition means with the depth-error contribution isolated

A scene name is <sequence>_<condition>, where condition is A/B1/B2 as delivered
or Am/B1m/B2m after exposure matching.
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

CONDS = ["A", "B1", "B2", "Am", "B1m", "B2m"]
ARM = {"A": "delivered", "B1": "delivered", "B2": "delivered",
       "Am": "matched", "B1m": "matched", "B2m": "matched"}
BASE = {"A": "A", "B1": "B1", "B2": "B2", "Am": "A", "B1m": "B1", "B2m": "B2"}


def split_scene(scene):
    for c in sorted(CONDS, key=len, reverse=True):
        if scene.endswith("_" + c):
            return scene[: -len(c) - 1], c
    raise ValueError(f"cannot parse scene name {scene}")


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def collect_illumination(data_root):
    rows = []
    for stats_path in sorted(glob.glob(os.path.join(data_root, "*", "stats.json"))):
        agg = json.load(open(stats_path))["aggregate"]
        seq, cond = split_scene(os.path.basename(os.path.dirname(stats_path)))
        rows.append({
            "sequence": seq, "condition": cond, "arm": ARM[cond], "base": BASE[cond],
            "non_uniformity": agg["non_uniformity_mean"],
            "lateral_asymmetry": agg.get("lateral_asymmetry_rl_mean"),
            "mean_grey": agg["mean_grey"],
            "frac_dark": agg["frac_dark_lt10"],
            "frac_saturated": agg["frac_saturated_ge254"],
        })
    return rows


def collect_depth(data_root):
    rows = []
    for path in sorted(glob.glob(os.path.join(data_root, "*", "depth_metrics.json"))):
        r = json.load(open(path))
        seq, cond = split_scene(r["scene"])
        row = {"sequence": seq, "condition": cond, "arm": ARM[cond], "base": BASE[cond],
               "global_scale": r["global_scale"], "scale_drift_cv": r["scale_drift_cv"],
               "num_frames": r["num_frames"]}
        for proto, key in (("g", "metrics_global_scale"), ("f", "metrics_per_frame_median")):
            for k, v in r[key].items():
                row[f"{proto}_{k}"] = v
        for k, v in r.get("heldout_metrics_global_scale", {}).items():
            row[f"h_{k}"] = v
        rows.append(row)
    return rows


def collect_recon(runs_root):
    rows = []
    for path in sorted(glob.glob(os.path.join(runs_root, "VRCaps_*", "*", "recon_metrics.json"))):
        r = json.load(open(path))
        group = os.path.basename(os.path.dirname(os.path.dirname(path)))
        _, depth_src, pose_mode = group.split("_")
        seq, cond = split_scene(r["scene"])
        row = {
            "sequence": seq, "condition": cond, "arm": ARM[cond], "base": BASE[cond],
            "depth_source": depth_src, "pose_mode": pose_mode,
            **{k: v for k, v in r.items() if not k.endswith("_per_frame")
               and k not in ("scene", "run")},
        }
        # Off-path novel views, written only for the ground-truth-pose runs.
        hpath = os.path.join(os.path.dirname(path), "heldout_metrics.json")
        if os.path.exists(hpath):
            h = json.load(open(hpath))
            for k in ("psnr", "ms_ssim", "lpips", "depth_l1_mm", "depth_rmse_mm",
                      "coverage"):
                if isinstance(h.get(k), (int, float)):
                    row["heldout_" + k] = h[k]
        rows.append(row)
    return rows


def mean_by(rows, keys, field):
    out = {}
    for r in rows:
        v = r.get(field)
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            continue
        out.setdefault(tuple(r[k] for k in keys), []).append(v)
    return {k: float(np.mean(v)) for k, v in out.items()}


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def fmt(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def paired_test(rows, field, arm, ref="A", higher_is_better=False):
    """Per-sequence paired differences against the reference condition.

    Six sequences is too few for a t-test to carry much weight, so this reports
    the raw paired differences, how many sequences favour the reference, and an
    exact two-sided sign-test p-value alongside the mean.
    """
    from math import comb
    by = {}
    for r in rows:
        if r["arm"] != arm:
            continue
        by.setdefault(r["sequence"], {})[r["base"]] = r.get(field)
    out = {}
    for cond in ("B1", "B2"):
        diffs = [v[cond] - v[ref] for v in by.values()
                 if v.get(cond) is not None and v.get(ref) is not None]
        if not diffs:
            continue
        n = len(diffs)
        # "favours ref" means the reference condition scored better
        k = sum(1 for d in diffs if ((d < 0) if higher_is_better else (d > 0)))
        p = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
        from scipy import stats
        t_p = float(stats.ttest_1samp(diffs, 0.0).pvalue) if n > 1 else float("nan")
        w_p = (float(stats.wilcoxon(diffs).pvalue) if n > 5 else float("nan"))
        out[cond] = {"n": n, "mean_diff": float(np.mean(diffs)),
                     "sd_diff": float(np.std(diffs, ddof=1)) if n > 1 else float("nan"),
                     "favour_ref": k, "sign_p_two_sided": float(min(1.0, 2 * p)),
                     "ttest_p": t_p, "wilcoxon_p": w_p}
    return out


def build_summary(illum, depth, recon):
    lines = ["# VR-Caps illumination study — aggregated results", ""]

    for arm in ("delivered", "matched"):
        il = [r for r in illum if r["arm"] == arm]
        if not il:
            continue
        lines += [f"## Arm: {arm}", "", "### Illumination (independent variable)", ""]
        nu = mean_by(il, ["base"], "non_uniformity")
        asym = mean_by(il, ["base"], "lateral_asymmetry")
        grey = mean_by(il, ["base"], "mean_grey")
        dark = mean_by(il, ["base"], "frac_dark")
        lines.append(md_table(
            ["condition", "non-uniformity", "lateral R/L", "mean grey", "dark px %"],
            [[b, fmt(nu.get((b,)), 3), fmt(asym.get((b,)), 3),
              fmt(grey.get((b,)), 1), fmt(100 * dark.get((b,), 0), 3)]
             for b in ("A", "B1", "B2") if (b,) in nu]))
        lines.append("")

        de = [r for r in depth if r["arm"] == arm]
        if de:
            lines += ["### Depth estimation (EndoDAC zero-shot, global scale)", ""]
            cols = [("g_abs_rel", "AbsRel", 4), ("g_sq_rel", "SqRel", 4),
                    ("g_rmse", "RMSE mm", 2), ("g_a1", "d<1.25", 4),
                    ("scale_drift_cv", "scale drift CV", 4)]
            means = {c: mean_by(de, ["base"], c) for c, _, _ in cols}
            lines.append(md_table(
                ["condition"] + [n for _, n, _ in cols],
                [[b] + [fmt(means[c].get((b,)), nd) for c, _, nd in cols]
                 for b in ("A", "B1", "B2") if (b,) in means["g_abs_rel"]]))
            lines.append("")
            lines += ["Paired per-sequence comparison against A "
                      "(n = number of sequences; sign test is exact, two-sided):", ""]
            body = []
            for field, name, hib in (("g_abs_rel", "AbsRel", False),
                                     ("g_a1", "d<1.25", True)):
                t = paired_test(de, field, arm, higher_is_better=hib)
                for cond, st in t.items():
                    body.append([name, f"{cond} - A", str(st["n"]),
                                 f"{st['mean_diff']:+.4f}", f"{st['sd_diff']:.4f}",
                                 f"{st['favour_ref']}/{st['n']}",
                                 f"{st['sign_p_two_sided']:.3f}",
                                 f"{st['ttest_p']:.3f}", f"{st['wilcoxon_p']:.3f}"])
            lines.append(md_table(
                ["metric", "contrast", "n", "mean diff", "s.d.", "favour A",
                 "sign p", "t-test p", "Wilcoxon p"], body))
            lines += ["", "With six sequences the sign test cannot go below p = 0.031 "
                      "even when every sequence agrees, so it is reported alongside the "
                      "paired t-test and Wilcoxon signed-rank test rather than alone.", ""]

        re_ = [r for r in recon if r["arm"] == arm]
        if re_:
            for pose in ("gtpose", "track"):
                sub = [r for r in re_ if r["pose_mode"] == pose]
                if not sub:
                    continue
                lines += [f"### Reconstruction, poses = {pose}", ""]
                cols = [("depth_l1_mm", "depth L1 mm", 3),
                        ("chamfer_mm_trim95", "Chamfer mm", 3),
                        ("completeness_mm", "complete mm", 3),
                        ("recall_1mm", "recall@1mm", 4),
                        ("psnr", "PSNR*", 2)]
                if pose == "gtpose":
                    cols += [("heldout_depth_l1_mm", "off-path depth L1 mm", 3),
                             ("heldout_psnr", "off-path PSNR*", 2)]
                if pose == "track":
                    cols += [("ate_rmse_mm", "ATE mm", 3), ("lost_frames", "lost", 1)]
                means = {c: mean_by(sub, ["base", "depth_source"], c) for c, _, _ in cols}
                body = []
                for b in ("A", "B1", "B2"):
                    for src in ("gt", "pred"):
                        if (b, src) not in means[cols[0][0]]:
                            continue
                        body.append([f"{b} / {src} depth"] +
                                    [fmt(means[c].get((b, src)), nd) for c, _, nd in cols])
                    # The gap between the two rows is the depth error's own contribution.
                    g, p = means["chamfer_mm_trim95"].get((b, "gt")), means["chamfer_mm_trim95"].get((b, "pred"))
                    if g is not None and p is not None:
                        body.append([f"{b} / **depth-error contribution**"] +
                                    ["" for _ in cols[:1]] + [fmt(p - g, 3)] +
                                    ["" for _ in cols[2:]])
                lines.append(md_table(["condition / depth"] + [n for _, n, _ in cols], body))
                lines += ["", "\\* PSNR is measured against each condition's own ground-truth "
                          "images, which differ in brightness and contrast. It is meaningful "
                          "within a condition and **not** comparable across conditions.", ""]

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    illum = collect_illumination(args.data)
    depth = collect_depth(args.data)
    recon = collect_recon(args.runs)

    write_csv(os.path.join(args.out, "illumination.csv"), illum, list(illum[0]) if illum else [])
    if depth:
        write_csv(os.path.join(args.out, "depth.csv"), depth,
                  sorted({k for r in depth for k in r}))
    if recon:
        write_csv(os.path.join(args.out, "recon.csv"), recon,
                  sorted({k for r in recon for k in r}))

    md = build_summary(illum, depth, recon)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md + "\n")
    print(f"wrote {os.path.join(args.out, 'summary.md')}")
    print()
    print(md)


if __name__ == "__main__":
    sys.exit(main())
