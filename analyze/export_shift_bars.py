import argparse
import csv
import glob
import json
import os

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

LABELS = {"mse": "MSE", "spo": "SPO+", "pfyl": "PFYL", "dbb": "DBB",
          "lava": "LAVA", "projection": "PEAR"}
ORDER = ["mse", "spo", "pfyl", "dbb", "lava", "projection"]
SP_PAIR = ("forward", "cross")


def load(results_dir):
    cells = []
    for f in sorted(glob.glob(os.path.join(results_dir, "cprshift_*.json"))):
        d = json.load(open(f))
        for shift, v in d["shifts"].items():
            cells.append({
                "prob": d["prob"], "method": d["base_method"],
                "method_label": LABELS.get(d["base_method"], d["base_method"]),
                "deg": d["deg"], "seed": d["seed"],
                "train_shift": d["train_key"], "eval_shift": shift,
                "n_test": d["n_test"],
                "regret_base_pct": 100 * v["regret_base"],
                "regret_cpr_pct": 100 * v["regret_cpr"],
                "mse_base": v["mse_base"], "mse_cpr": v["mse_cpr"],
                "base_checkpoint_sha256": d["base_checkpoint_sha256"],
                "cpr_checkpoint_sha256": d["cpr_checkpoint_sha256"],
                "cpr_config_id": d["cpr_config_id"],
                "source_json": os.path.basename(f),
            })
    return cells


def bars(cells, prob, deg, train_key, shift_key, shift_label):
    out = []
    for m in ORDER:
        sel = [c for c in cells if c["prob"] == prob and c["method"] == m
               and c["deg"] == deg]
        orig = [c["regret_base_pct"] for c in sel
                if c["eval_shift"] == train_key]
        shift = [c["regret_base_pct"] for c in sel
                 if c["eval_shift"] == shift_key]
        cpr = [c["regret_cpr_pct"] for c in sel if c["eval_shift"] == shift_key]
        if not shift:
            continue
        for bar, vals in (("Original", orig), (shift_label, shift),
                          (f"{shift_label} + CPR", cpr)):
            out.append({
                "prob": prob, "deg": deg, "method": m,
                "method_label": LABELS.get(m, m), "bar": bar,
                "train_shift": train_key, "eval_shift": shift_key,
                "n_seeds": len(vals),
                "regret_pct_mean": np.mean(vals),
                "regret_pct_std": np.std(vals),
            })
    return out


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  wrote {path}  ({len(rows)} rows)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir",
                   default=os.path.join(_ROOT, "results", "constraint_shift"))
    p.add_argument("--deg", type=int, default=8)
    p.add_argument("--ks-ratios", nargs="+", default=["0.3", "0.7", "0.9"],
                   help="shifted knapsack capacities (training is 0.5)")
    p.add_argument("--out-stem",
                   default=os.path.join(_ROOT, "results", "constraint_shift", "shift"))
    args = p.parse_args()

    cells = load(args.results_dir)
    if not cells:
        raise SystemExit(f"no cprshift_*.json under {args.results_dir}")
    print(f"loaded {len(cells)} rows from "
          f"{len({c['source_json'] for c in cells})} json files")
    write_csv(f"{args.out_stem}_cells.csv", cells)

    rows = bars(cells, "sp", args.deg, *SP_PAIR, "Shifted OD")
    for r in args.ks_ratios:
        rows += bars(cells, "ks", args.deg, "0.5", r, f"Capacity {r}")
    write_csv(f"{args.out_stem}_bars.csv", rows)


if __name__ == "__main__":
    main()
