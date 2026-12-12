import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROBLEM_LABELS = {"sp": "Shortest Path", "ks": "Knapsack"}
DEFAULT_GAMMAS = ["0.01", "0.1", "1.0", "10.0"]


def _last_rows(pattern, label):
    files = sorted(glob.glob(str(ROOT / pattern)))
    if not files:
        raise SystemExit(f"No data for {label}; looked for {pattern}")
    for file_name in files:
        path = Path(file_name)
        frame = pd.read_csv(path)
        if frame.empty:
            raise SystemExit(f"Empty result file: {path}")
        row = frame.iloc[-1].copy()
        yield path, row


def _seed_from(path, row):
    if "seed" in row and not pd.isna(row["seed"]):
        return int(row["seed"])
    match = re.search(r"_seed(\d+)", path.name)
    if not match:
        raise SystemExit(f"Cannot infer seed for {path}")
    return int(match.group(1))


def _series_specs(prob, deg, base, gammas, show_unconstrained, show_reference):
    yield {
        "series": "trained_base",
        "series_label": "trained base (gamma=0)",
        "gamma": "0",
        "plot_order": 0,
        "pattern": f"results/lp/{prob}_{base}_d{deg}_seed*.csv",
    }
    for i, gamma in enumerate(gammas, start=1):
        yield {
            "series": "hybrid_objective",
            "series_label": "hybrid objective",
            "gamma": gamma,
            "plot_order": i,
            "pattern": (
                f"results/combined/{base}_a{gamma}/"
                f"{prob}_{base}_d{deg}_seed*.csv"
            ),
        }
    yield {
        "series": "cpr",
        "series_label": "CPR",
        "gamma": "",
        "plot_order": len(gammas) + 1,
        "pattern": f"results/lp/{prob}_cpr_{base}_d{deg}_seed*_cfg*.csv",
    }
    if show_unconstrained:
        yield {
            "series": "unconstrained",
            "series_label": "unconstrained correction",
            "gamma": "",
            "plot_order": len(gammas) + 2,
            "pattern": f"results/lp/{prob}_mseft_{base}_d{deg}_seed*_cfg*.csv",
        }
    if show_reference:
        yield {
            "series": "mse_trained_reference",
            "series_label": "MSE-trained reference",
            "gamma": "",
            "plot_order": len(gammas) + 3,
            "pattern": f"results/lp/{prob}_mse_d{deg}_seed*.csv",
        }


def collect_points(probs, deg, base, gammas, show_unconstrained, show_reference):
    records = []
    for prob in probs:
        for spec in _series_specs(
            prob, deg, base, gammas, show_unconstrained, show_reference
        ):
            for path, row in _last_rows(spec["pattern"], spec["series_label"]):
                regret = float(row["regret"])
                records.append(
                    {
                        "problem": prob,
                        "problem_label": PROBLEM_LABELS[prob],
                        "base_method": base,
                        "degree": deg,
                        "series": spec["series"],
                        "series_label": spec["series_label"],
                        "gamma": spec["gamma"],
                        "plot_order": spec["plot_order"],
                        "seed": _seed_from(path, row),
                        "mse": float(row["mse"]),
                        "regret": regret,
                        "regret_percent": 100.0 * regret,
                        "time_seconds": (
                            float(row["time"]) if "time" in row and not pd.isna(row["time"])
                            else np.nan
                        ),
                        "source_file": str(path.relative_to(ROOT)),
                    }
                )
    columns = [
        "problem",
        "problem_label",
        "base_method",
        "degree",
        "series",
        "series_label",
        "gamma",
        "plot_order",
        "seed",
        "mse",
        "regret",
        "regret_percent",
        "time_seconds",
        "source_file",
    ]
    return pd.DataFrame.from_records(records, columns=columns)


def summarize(points):
    group_cols = [
        "problem",
        "problem_label",
        "base_method",
        "degree",
        "series",
        "series_label",
        "gamma",
        "plot_order",
    ]
    summary = (
        points.groupby(group_cols, dropna=False, sort=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
            regret_mean=("regret", "mean"),
            regret_std=("regret", "std"),
            regret_percent_mean=("regret_percent", "mean"),
            regret_percent_std=("regret_percent", "std"),
            time_seconds_mean=("time_seconds", "mean"),
            time_seconds_std=("time_seconds", "std"),
        )
        .reset_index()
        .sort_values(["problem", "plot_order"], kind="stable")
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probs", nargs="+", default=["sp", "ks"], choices=["sp", "ks"])
    parser.add_argument("--deg", type=int, default=8)
    parser.add_argument("--base", default="spo")
    parser.add_argument("--gammas", nargs="+", default=DEFAULT_GAMMAS)
    parser.add_argument("--out-dir", default="results/alternatives")
    parser.add_argument("--prefix", default="hybrid_loss_visualization")
    parser.add_argument("--show-unconstrained", action="store_true")
    parser.add_argument("--show-reference", action="store_true")
    args = parser.parse_args()

    points = collect_points(
        args.probs,
        args.deg,
        args.base,
        args.gammas,
        args.show_unconstrained,
        args.show_reference,
    )
    points = points.sort_values(["problem", "plot_order", "seed"], kind="stable")
    summary = summarize(points)

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    points_path = out_dir / f"{args.prefix}_points.csv"
    summary_path = out_dir / f"{args.prefix}_summary.csv"
    points.to_csv(points_path, index=False, float_format="%.12g")
    summary.to_csv(summary_path, index=False, float_format="%.12g")

    print(f"wrote {points_path.relative_to(ROOT)} ({len(points)} rows)")
    print(f"wrote {summary_path.relative_to(ROOT)} ({len(summary)} rows)")


if __name__ == "__main__":
    main()
