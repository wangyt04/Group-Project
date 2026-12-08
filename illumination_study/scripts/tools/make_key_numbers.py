"""Regenerate data/key_numbers.json from the result CSVs.

Every number quoted in the write-ups comes from here, so it is generated rather
than typed. Run from illumination_study/ after refreshing tables/.
"""
import csv, json, sys
import numpy as np


def rows(p):
    return list(csv.DictReader(open(p)))


def f(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def mean_by_base(rs, arm, key, flt=lambda r: True):
    out = {}
    for b in ("A", "B1", "B2"):
        v = [f(r[key]) for r in rs if r["arm"] == arm and r["base"] == b
             and flt(r) and f(r[key]) is not None]
        out[b] = round(float(np.mean(v)), 6) if v else None
    return out


def worst_count(rs, arm, key, flt=lambda r: True):
    """How many sequences rank A worst / best. Guards against a mean skewed by one."""
    seqs = {}
    for r in rs:
        if r["arm"] == arm and flt(r) and f(r[key]) is not None:
            seqs.setdefault(r["sequence"], {})[r["base"]] = f(r[key])
    full = [v for v in seqs.values() if len(v) == 3]
    return {"A_worst": sum(1 for v in full if v["A"] == max(v.values())),
            "A_best": sum(1 for v in full if v["A"] == min(v.values())),
            "n": len(full)}


def main():
    ill, dep, rec = (rows("tables/illumination.csv"), rows("tables/depth.csv"),
                     rows("tables/recon.csv"))
    gtpred = lambda r: r["pose_mode"] == "gtpose" and r["depth_source"] == "pred"
    gtgt = lambda r: r["pose_mode"] == "gtpose" and r["depth_source"] == "gt"

    K = {
        "_about": "本实验所有引用数字的唯一来源。每项的 source 指向生成它的文件。"
                  "改数字请改源文件后重跑 scripts/tools/make_key_numbers.py，不要手改这里。",
        "_generated": "2026-12-08",
        "illumination": {
            "source": "tables/illumination.csv (36 行，tools/convert_vrcaps.py + tools/scene_stats.py 生成)",
            "non_uniformity": mean_by_base(ill, "delivered", "non_uniformity"),
            "lateral_asymmetry": mean_by_base(ill, "delivered", "lateral_asymmetry"),
            "mean_grey_delivered": mean_by_base(ill, "delivered", "mean_grey"),
            "mean_grey_matched": mean_by_base(ill, "matched", "mean_grey"),
            "frac_dark_delivered": mean_by_base(ill, "delivered", "frac_dark"),
            "note": "NU = 1 - Phi(40-60deg)，Phi 为 r^2 归一化角向廓线。横向不对称 = 右半场/左半场。",
        },
        "depth": {
            "source": "tables/depth.csv (36 行，EndoDAC/infer_vrcaps.py 生成，全局尺度协议)",
            "abs_rel_delivered": mean_by_base(dep, "delivered", "g_abs_rel"),
            "abs_rel_matched": mean_by_base(dep, "matched", "g_abs_rel"),
            "delta125_delivered": mean_by_base(dep, "delivered", "g_a1"),
            "delta125_matched": mean_by_base(dep, "matched", "g_a1"),
            "A_ranking_delivered": worst_count(dep, "delivered", "g_abs_rel"),
            "A_ranking_matched": worst_count(dep, "matched", "g_abs_rel"),
        },
        "reconstruction_gtpose_predicted_depth": {
            "source": "tables/recon.csv，筛 pose_mode=gtpose & depth_source=pred",
            "chamfer_mm_delivered": mean_by_base(rec, "delivered", "chamfer_mm_trim95", gtpred),
            "chamfer_mm_matched": mean_by_base(rec, "matched", "chamfer_mm_trim95", gtpred),
            "A_ranking_delivered": worst_count(rec, "delivered", "chamfer_mm_trim95", gtpred),
            "A_ranking_matched": worst_count(rec, "matched", "chamfer_mm_trim95", gtpred),
        },
        "reconstruction_gtpose_groundtruth_depth": {
            "source": "同上，depth_source=gt。这是『仅外观效应』对照。",
            "chamfer_mm_delivered": mean_by_base(rec, "delivered", "chamfer_mm_trim95", gtgt),
            "chamfer_mm_matched": mean_by_base(rec, "matched", "chamfer_mm_trim95", gtgt),
            "recall_1mm_matched": mean_by_base(rec, "matched", "recall_1mm", gtgt),
            "depth_l1_mm_matched": mean_by_base(rec, "matched", "depth_l1_mm", gtgt),
        },
    }

    div = {}
    for arm in ("delivered", "matched"):
        for src in ("gt", "pred"):
            sub = [r for r in rec if r["arm"] == arm and r["depth_source"] == src
                   and r["pose_mode"] == "track"]
            d = sum(1 for r in sub if f(r["num_poses"]) and f(r["lost_frames"]) is not None
                    and f(r["lost_frames"]) > 0.5 * f(r["num_poses"]))
            lost = [f(r["lost_frames"]) for r in sub if f(r["lost_frames"]) is not None]
            ate = [f(r["ate_rmse_mm"]) for r in sub if f(r["ate_rmse_mm"]) is not None]
            div[f"{arm}_{src}"] = {
                "diverged": d, "total": len(sub),
                "mean_lost_frames": round(float(np.mean(lost)), 1) if lost else None,
                "median_ate_mm": round(float(np.median(ate)), 2) if ate else None}
    K["tracking_divergence"] = {
        "source": "tables/recon.csv，pose_mode=track。发散判据：丢失帧 > 50% 总帧数。",
        "cells": div}
    K["peripheral_index"] = {
        "source": "data/periph_statistics.json (tools/analyse_periph.py)",
        "note": "PI = AbsRel(40-60deg) - AbsRel(25-40deg)，帧内相减。详见该文件。"}
    K["scale"] = {"sequences": 6, "conditions": 3, "arms": 2, "frames_per_sequence": 200,
                  "heldout_views_per_sequence": 8, "depth_scenes": 36,
                  "reconstruction_runs": 144, "heldout_evaluations": 72,
                  "hardware": "Imperial CX3, NVIDIA L40S, torch 2.1.0+cu121"}

    json.dump(K, open("data/key_numbers.json", "w"), ensure_ascii=False, indent=1)
    print("wrote data/key_numbers.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
