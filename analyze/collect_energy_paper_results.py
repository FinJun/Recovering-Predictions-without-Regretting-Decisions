
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(5))
DFL_METHODS = ("spo", "dbb", "pfyl", "pear", "lava")
GAMMAS = (0.1, 1.0, 10.0, 100.0)


def _manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _one_manifest(directory, method, load, seed):
    matches = []
    for path in sorted(directory.glob("*_manifest.json")):
        value = _manifest(path)
        if (
            value.get("method") == method
            and value.get("config", {}).get("load") == load
            and value.get("config", {}).get("seed") == seed
        ):
            matches.append((path, value))
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one {method} manifest for load={load}, seed={seed} "
            f"in {directory}; found {len(matches)}")
    return matches[0]


def _sample_summary(frame, group_columns, value_columns):
    rows = []
    for keys, group in frame.groupby(group_columns, sort=True):
        keys = (keys,) if not isinstance(keys, tuple) else keys
        row = dict(zip(group_columns, keys))
        row["n_seeds"] = int(group["seed"].nunique())
        for column in value_columns:
            row[f"{column}_mean"] = float(group[column].mean())
            row[f"{column}_std"] = float(group[column].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def collect_main(result_root):
    rows = []
    for load in (1, 2):
        directory = result_root / f"energy_load{load}_cpr"
        for method in DFL_METHODS:
            for seed in SEEDS:
                _path, value = _one_manifest(
                    directory, method, load, seed)
                summary = value["summary"]
                rows.append({
                    "load": load,
                    "seed": seed,
                    "method": method,
                    "variant": "base",
                    "mse": float(summary["mse_before"]),
                    "regret_pct": 100.0 * float(
                        summary["regret_before"]),
                })
                rows.append({
                    "load": load,
                    "seed": seed,
                    "method": method,
                    "variant": "cpr",
                    "mse": float(summary["mse_after"]),
                    "regret_pct": 100.0 * float(
                        summary["regret_after"]),
                })

    mse_root = result_root / "energy_mse_30ep_lr07_valmse_5seed"
    for load in (1, 2):
        directory = mse_root / f"load{load}"
        for seed in SEEDS:
            _path, value = _one_manifest(directory, "mse", load, seed)
            config = value["config"]
            training = value["training"]
            if not (
                config["training_control"]["learning_rate"] == 0.7
                and training["requested_epochs"] == 30
                and training["selection_metric"] == "validation_mse"
            ):
                raise RuntimeError(
                    f"unexpected MSE protocol for load={load}, seed={seed}")
            summary = value["summary"]
            rows.append({
                "load": load,
                "seed": seed,
                "method": "mse",
                "variant": "base",
                "mse": float(summary["mse_before"]),
                "regret_pct": 100.0 * float(summary["regret_before"]),
            })

    seed = pd.DataFrame(rows).sort_values(
        ["load", "method", "variant", "seed"]).reset_index(drop=True)
    summary = _sample_summary(
        seed, ["load", "method", "variant"], ["mse", "regret_pct"])
    return seed, summary


def collect_alternatives(result_root):
    rows = []
    paper_root = result_root / "energy_paper_alternatives"
    legacy_hybrid_root = result_root / "energy_mtl_hybrid_v5_p3_seed24"
    legacy_cagrad_root = (
        result_root
        / "energy_cagrad_gamma1_lr09_20ep_valregret_every1_5seed_20260729")
    for load in (1, 2):
        for gamma in GAMMAS:
            token = str(gamma).replace(".0", "").replace(".", "p")
            directory = (
                paper_root / f"load{load}" / f"hybrid_gamma{token}")
            if not directory.exists():
                directory = (
                    legacy_hybrid_root / f"load{load}"
                    / f"hybrid_gamma{token}")
            for seed in SEEDS:
                _path, value = _one_manifest(
                    directory, "spo", load, seed)
                training = value["training"]
                if not (
                    training["requested_epochs"] == 20
                    and training["effective_epochs"] == 20
                    and training["selection_metric"] == "validation_regret"
                ):
                    raise RuntimeError(
                        "hybrid run did not complete the fixed 20-epoch "
                        f"protocol: load={load}, gamma={gamma}, seed={seed}")
                summary = value["summary"]
                rows.append({
                    "load": load,
                    "seed": seed,
                    "method": "hybrid",
                    "gamma": gamma,
                    "best_epoch": int(training["best_epoch"]) + 1,
                    "epochs": 20,
                    "validation_interval": int(
                        training["validate_every"]),
                    "selection_metric": "validation_regret",
                    "mse": float(summary["mse_before"]),
                    "regret_pct": 100.0 * float(
                        summary["regret_before"]),
                })

        directory = paper_root / f"load{load}" / "cagrad_gamma1"
        if not directory.exists():
            directory = legacy_cagrad_root / f"load{load}"
        for seed in SEEDS:
            _path, value = _one_manifest(directory, "spo", load, seed)
            training = value["training"]
            combination = training.get("gradient_combination", {})
            if not (
                training["requested_epochs"] == 20
                and training["effective_epochs"] == 20
                and training["validate_every"] == 1
                and training["selection_metric"] == "validation_regret"
                and combination.get("method") == "cagrad"
            ):
                raise RuntimeError(
                    f"unexpected CAGrad protocol for load={load}, seed={seed}")
            summary = value["summary"]
            rows.append({
                "load": load,
                "seed": seed,
                "method": "cagrad",
                "gamma": 1.0,
                "best_epoch": int(training["best_epoch"]) + 1,
                "epochs": 20,
                "validation_interval": 1,
                "selection_metric": "validation_regret",
                "mse": float(summary["mse_before"]),
                "regret_pct": 100.0 * float(
                    summary["regret_before"]),
            })

    seed = pd.DataFrame(rows).sort_values(
        ["load", "method", "gamma", "seed"]).reset_index(drop=True)
    summary = _sample_summary(
        seed, ["load", "method", "gamma"], ["mse", "regret_pct"])
    return seed, summary


def collect_shift(result_root):
    rows = []
    directory = result_root / "energy_allmethod_server_state_shift_rho05"
    for load in (1, 2):
        for seed in SEEDS:
            path = (
                directory / f"load{load}_seed{seed}"
                / "server_state_rho05_results.csv"
            )
            frame = pd.read_csv(path)
            if set(frame["method"]) != set(DFL_METHODS):
                raise RuntimeError(
                    f"shift results must contain only {DFL_METHODS}: {path}")
            if set(frame["train_rho"]) != {0.0}:
                raise RuntimeError(f"unexpected train rho in {path}")
            if set(frame["eval_rho"]) != {0.5}:
                raise RuntimeError(f"unexpected evaluation rho in {path}")
            rows.append(frame)
    seed = pd.concat(rows, ignore_index=True)
    seed["regret_pct"] = 100.0 * seed.pop("regret")
    seed = seed.sort_values(
        ["load", "method", "variant", "seed"]).reset_index(drop=True)
    summary = _sample_summary(
        seed,
        ["load", "train_rho", "eval_rho", "method", "variant"],
        ["mse", "regret_pct"],
    )
    return seed, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "paper_energy")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    collections = {
        "main_comparison": collect_main(args.result_root),
        "alternatives": collect_alternatives(args.result_root),
        "server_state_shift": collect_shift(args.result_root),
    }
    for stem, (seed, summary) in collections.items():
        seed.to_csv(args.output_dir / f"{stem}_seed.csv", index=False)
        summary.to_csv(
            args.output_dir / f"{stem}_summary.csv", index=False)
        print(
            f"{stem}: {len(seed)} seed rows, {len(summary)} summary rows")


if __name__ == "__main__":
    main()
