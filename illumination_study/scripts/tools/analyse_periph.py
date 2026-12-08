"""Statistics on the peripheral degradation index from tools/probe_exposure.py.

Two questions, answered separately because they need different units of analysis:

  within a sequence   Do the spotlight frames degrade at the periphery more than
                      the point-light frames of the *same* camera poses? Frames
                      are paired one-to-one, so this is a paired test over frames.
                      It is not evidence about sequences in general: frames in one
                      sequence are heavily correlated.
  across sequences    Does the effect hold sequence to sequence? Six sequences,
                      so the test is weak by construction and is reported with
                      the raw per-sequence numbers next to it.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

BRIGHT = {"A": "A_gain_to_B1", "B1": "B1_matched", "B2": "B2_matched"}
DIM = {"A": "A", "B1": "B1_gain_to_A"}


def paired_frames(d, a_key, b_key, field="periph_index_per_frame"):
    a = np.array(d[a_key][field], dtype=float)
    b = np.array(d[b_key][field], dtype=float)
    n = min(len(a), len(b))
    return b[:n] - a[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.results, "probe_*.json")))
    if not files:
        print("no probe_*.json found")
        return 1
    data = {os.path.basename(f)[6:-5]: json.load(open(f)) for f in files}

    report = {"within_sequence": {}, "across_sequences": {}}

    print("Within-sequence paired frame test on the peripheral index")
    print("(positive difference = the spotlight degrades the periphery more)\n")
    header = f"{'sequence':28s} {'contrast':16s} {'n':>4s} {'mean diff':>10s} {'t p':>9s} {'frames +':>9s}"
    print(header)
    print("-" * len(header))
    for seq, blob in data.items():
        d = blob["results"]
        for level, mapping in (("bright", BRIGHT), ("dim", DIM)):
            for cond in ("B1", "B2"):
                if cond not in mapping or mapping[cond] not in d or mapping["A"] not in d:
                    continue
                diff = paired_frames(d, mapping["A"], mapping[cond])
                t = stats.ttest_1samp(diff, 0.0)
                key = f"{seq}|{cond}-A|{level}"
                report["within_sequence"][key] = {
                    "n_frames": int(len(diff)),
                    "mean_diff": float(diff.mean()),
                    "t_p": float(t.pvalue),
                    "frac_frames_positive": float((diff > 0).mean()),
                }
                print(f"{seq:28s} {cond + ' - A, ' + level:16s} {len(diff):4d} "
                      f"{diff.mean():+10.4f} {t.pvalue:9.2e} "
                      f"{100 * (diff > 0).mean():8.1f}%")

    print("\nAcross-sequence paired test (one value per sequence)\n")
    header = (f"{'contrast':18s} {'n':>3s} {'mean diff':>10s} {'sd':>9s} "
              f"{'favour A':>9s} {'t p':>8s} {'Wilcoxon p':>11s}")
    print(header)
    print("-" * len(header))
    for level, mapping in (("bright", BRIGHT), ("dim", DIM)):
        for cond in ("B1", "B2"):
            if cond not in mapping:
                continue
            vals = []
            for seq, blob in data.items():
                d = blob["results"]
                if mapping[cond] in d and mapping["A"] in d:
                    vals.append(d[mapping[cond]]["periph_index"] - d[mapping["A"]]["periph_index"])
            if len(vals) < 2:
                continue
            vals = np.array(vals)
            t = stats.ttest_1samp(vals, 0.0)
            w = stats.wilcoxon(vals) if len(vals) > 5 else None
            report["across_sequences"][f"{cond}-A|{level}"] = {
                "n": int(len(vals)), "mean_diff": float(vals.mean()),
                "sd": float(vals.std(ddof=1)), "favour_A": int((vals > 0).sum()),
                "t_p": float(t.pvalue),
                "wilcoxon_p": float(w.pvalue) if w is not None else None,
                "per_sequence": {s: float(v) for s, v in zip(data, vals)},
            }
            print(f"{cond + ' - A, ' + level:18s} {len(vals):3d} {vals.mean():+10.4f} "
                  f"{vals.std(ddof=1):9.4f} {int((vals > 0).sum())}/{len(vals):<7d} "
                  f"{t.pvalue:8.3f} {w.pvalue if w is not None else float('nan'):11.3f}")

    out = args.out or os.path.join(args.results, "periph_statistics.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
