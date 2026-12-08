"""Build the reconstruction tables for REPORT.md section 4.

Rules this script enforces, because getting them wrong is how the section would
mislead:

  * gtpose and track are never pooled. Under tracking, the image term (weight
    0.5 against depth's 1.0) carries illumination into the pose estimate, so the
    ground-truth-depth row there is not an appearance-only control.
  * delivered and matched are only ever compared inside the same
    (depth_source, pose_mode) cell.
  * A run whose tracking diverged is counted, not averaged. Averaging a diverged
    run's Chamfer with converged ones produces a number that describes neither.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy import stats

LOST_FRACTION = 0.5  # a run with more than this share of frames lost is diverged
METRICS = [("depth_l1_mm", "rendered depth L1 mm", 3),
           ("chamfer_mm_trim95", "Chamfer mm", 3),
           ("accuracy_mm_trim95", "accuracy mm", 3),
           ("completeness_mm", "completeness mm", 3),
           ("recall_1mm", "recall@1mm", 4),
           ("psnr", "PSNR*", 2)]
HELDOUT = [("heldout_depth_l1_mm", "off-path depth L1 mm", 3),
           ("heldout_psnr", "off-path PSNR*", 2)]


def num(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def load(path):
    rows = []
    for r in csv.DictReader(open(path)):
        row = dict(r)
        for k, v in r.items():
            if k not in ("sequence", "condition", "arm", "base",
                         "depth_source", "pose_mode", "run", "scene"):
                row[k] = num(v)
        n = row.get("num_poses")
        lost = row.get("lost_frames")
        row["diverged"] = bool(
            row["pose_mode"] == "track" and n and lost is not None
            and lost > LOST_FRACTION * n)
        rows.append(row)
    return rows


def cell(rows, arm, src, pose):
    return [r for r in rows if r["arm"] == arm and r["depth_source"] == src
            and r["pose_mode"] == pose]


def md(header, body):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def fmt(v, nd):
    return "n/a" if v is None else f"{v:.{nd}f}"


def summarise_cell(rows, cols, exclude_diverged):
    """Per-condition means, plus how many runs were excluded and why."""
    out, excluded = {}, {}
    for b in ("A", "B1", "B2"):
        sub = [r for r in rows if r["base"] == b]
        keep = [r for r in sub if not (exclude_diverged and r["diverged"])]
        excluded[b] = (len(sub) - len(keep), len(sub))
        out[b] = {}
        for key, _, _ in cols:
            vals = [r[key] for r in keep if r.get(key) is not None]
            out[b][key] = float(np.mean(vals)) if vals else None
            out[b][key + "_n"] = len(vals)
    return out, excluded


def paired(rows, key, ref="A", lower_is_better=True):
    by = {}
    for r in rows:
        by.setdefault(r["sequence"], {})[r["base"]] = r.get(key)
    res = {}
    for cond in ("B1", "B2"):
        d = [v[cond] - v[ref] for v in by.values()
             if v.get(cond) is not None and v.get(ref) is not None]
        if len(d) < 2:
            continue
        d = np.array(d)
        favour_ref = int((d > 0).sum() if lower_is_better else (d < 0).sum())
        res[cond] = {"n": len(d), "mean": float(d.mean()),
                     "sd": float(d.std(ddof=1)), "favour_ref": favour_ref,
                     "t_p": float(stats.ttest_1samp(d, 0.0).pvalue)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = load(args.recon)

    lines = []
    report = {}

    for arm in ("matched", "delivered"):
        lines += [f"### 4.{1 if arm == 'matched' else 2} "
                  f"{'曝光匹配臂（主）' if arm == 'matched' else '按交付原样臂'}", ""]
        for pose in ("gtpose", "track"):
            lines += [f"#### 位姿 = {pose}", ""]
            cols = METRICS + (HELDOUT if pose == "gtpose" else [])

            # Divergence census first: it decides what the means even mean.
            if pose == "track":
                body = []
                for src in ("gt", "pred"):
                    c = cell(rows, arm, src, pose)
                    for b in ("A", "B1", "B2"):
                        sub = [r for r in c if r["base"] == b]
                        div = sum(r["diverged"] for r in sub)
                        lost = [r["lost_frames"] for r in sub
                                if r.get("lost_frames") is not None]
                        ate = [r["ate_rmse_mm"] for r in sub
                               if r.get("ate_rmse_mm") is not None]
                        body.append([f"{b} / {src} depth", f"{div}/{len(sub)}",
                                     fmt(np.mean(lost) if lost else None, 1),
                                     fmt(np.median(ate) if ate else None, 2)])
                lines += [md(["条件 / 深度源", "发散运行", "平均丢失帧", "ATE 中位数 mm"], body),
                          "",
                          f"发散判据：丢失帧 > {int(100*LOST_FRACTION)}% 的帧数"
                          "（丢失 = Horn 对齐后平移误差 > 5 mm）。发散运行不计入下表均值。", ""]

            body = []
            for src in ("gt", "pred"):
                c = cell(rows, arm, src, pose)
                means, excl = summarise_cell(c, cols, exclude_diverged=(pose == "track"))
                for b in ("A", "B1", "B2"):
                    nx, nt = excl[b]
                    tag = f"{b} / {src} depth" + (f" ({nt-nx}/{nt})" if nx else "")
                    body.append([tag] + [fmt(means[b][k], nd) for k, _, nd in cols])
            lines += [md(["条件 / 深度源"] + [n for _, n, _ in cols], body), ""]

            # Paired per-sequence contrast against A, inside this cell only.
            pbody = []
            for src in ("gt", "pred"):
                c = cell(rows, arm, src, pose)
                if pose == "track":
                    c = [r for r in c if not r["diverged"]]
                for key, name, _ in (("chamfer_mm_trim95", "Chamfer", 3),
                                     ("depth_l1_mm", "depth L1", 3)):
                    t = paired(c, key)
                    for cond, st in t.items():
                        pbody.append([f"{src} depth", name, f"{cond} − A",
                                      str(st["n"]), f"{st['mean']:+.4f}",
                                      f"{st['sd']:.4f}",
                                      f"{st['favour_ref']}/{st['n']}",
                                      f"{st['t_p']:.3f}"])
            if pbody:
                lines += ["逐序列配对对比（仅在本单元内）：", "",
                          md(["深度源", "指标", "对比", "n", "平均差", "s.d.",
                              "支持 A", "t 检验 p"], pbody), ""]
            report[f"{arm}|{pose}"] = {"paired": pbody}

    lines += ["\\* PSNR / off-path PSNR 对各条件自身的真值图像评分，图像亮度对比度不同，"
              "**跨条件不可比**；仅作组内参考。主结论只依赖几何指标。", ""]

    text = "\n".join(lines)
    with open(args.out, "w") as f:
        f.write(text + "\n")
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(report, f, indent=1)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
