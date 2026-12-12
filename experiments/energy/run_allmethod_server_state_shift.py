import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


_ROOT = Path(__file__).resolve().parents[2]

from experiments.energy.energy_problem import (
    load_official_energy_split, read_load_config)
from experiments.energy.ltr_methods import (
    PYEPO_REGRET_EPS, PYEPO_REGRET_METRIC, predict)
from experiments.energy.result_artifacts import (
    base_cpr_checkpoints, load_linear)
from experiments.energy.run_ltr_cpr import _set_runtime, _sha256
from experiments.energy.run_server_state_shift import (
    FullICONServerStatePool, _cached_solutions)


METHODS = ("spo", "dbb", "pfyl", "pear", "lava")


def run_seed(args, load, seed):
    _set_runtime(seed, args.threads)
    split = load_official_energy_split(
        args.source_root / "prices2013.dat", seed=seed,
        split_mode="upstream_cumulative")
    params = read_load_config(
        args.source_root / "EnergyCost" / f"load{load}" / "day01.txt")
    scheduler = FullICONServerStatePool(
        params, overhead_scale=args.rho, workers=args.workers,
        threads_per_worker=args.threads)
    scheduler.set_mip_tolerances(1e-9, 1e-8)

    load_dir = args.output_dir / f"load{load}_seed{seed}"
    cache_root = args.cache_root or args.output_dir
    cache_dir = cache_root / f"load{load}_seed{seed}" / "cache"
    token = f"{args.rho:g}".replace(".", "p")
    _, true_profiles, true_switching, _ = _cached_solutions(
        scheduler, split.y_test,
        cache_dir / f"rho{token}_true_test{len(split.y_test)}.npz",
        f"load{load} reduced-to-full rho={args.rho:g} true")
    optimum = (
        np.sum(split.y_test * true_profiles, axis=1) + true_switching)

    rows = []
    checkpoint_records = {}
    for method in args.methods:
        source_manifest, checkpoints = base_cpr_checkpoints(
            method, load, seed)
        checkpoint_records[method] = {
            "source_manifest": str(source_manifest)}
        for variant, checkpoint in checkpoints.items():
            model = load_linear(checkpoint, split.x_test.shape[-1])
            prediction = predict(model, split.x_test)
            checkpoint_token = _sha256(checkpoint)[:12]
            _, profiles, switching, _ = _cached_solutions(
                scheduler, prediction,
                cache_dir / (
                    f"rho{token}_{method}_{variant}_{checkpoint_token}_"
                    f"test{len(split.y_test)}.npz"),
                f"load{load} rho={args.rho:g} {method} {variant}")
            realized = (
                np.sum(split.y_test * profiles, axis=1) + switching)
            gaps = realized - optimum
            regret = float(
                np.sum(gaps)
                / (np.sum(np.abs(optimum)) + PYEPO_REGRET_EPS))
            row = {
                "load": load,
                "seed": seed,
                "train_rho": 0.0,
                "eval_rho": args.rho,
                "method": method,
                "variant": variant,
                "mse": float(np.mean(
                    (prediction - split.y_test) ** 2)),
                "regret": regret,
            }
            rows.append(row)
            checkpoint_records[method][variant] = {
                "path": str(checkpoint),
                "sha256": _sha256(checkpoint),
            }
            print(json.dumps(row), flush=True)

    load_dir.mkdir(parents=True, exist_ok=True)
    result_path = load_dir / "server_state_rho05_results.csv"
    pd.DataFrame(rows).to_csv(result_path, index=False)
    (load_dir / "server_state_rho05_manifest.json").write_text(json.dumps({
        "experiment": "reduced_energy_to_full_icon_server_state_shift",
        "load": load,
        "seed": seed,
        "train_rho": 0.0,
        "eval_rho": args.rho,
        "predictors_retrained": False,
        "cpr_recomputed": False,
        "methods": list(args.methods),
        "cache_root": str(cache_root),
        "spo_skipped": "spo" not in args.methods,
        "regret_metric": PYEPO_REGRET_METRIC,
        "checkpoints": checkpoint_records,
        "results": rows,
        "artifact": str(result_path),
    }, indent=2), encoding="utf-8")
    print(f"saved {result_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loads", nargs="+", type=int, default=[1, 2])
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--rho", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--source-root", type=Path,
        default=_ROOT / "third_party" / "ltr-predopt" / "EnergyExperiment")
    parser.add_argument(
        "--output-dir", type=Path,
        default=(
            _ROOT / "results"
            / "energy_allmethod_server_state_shift_rho05"))
    parser.add_argument(
        "--cache-root", type=Path, default=None,
        help="Optional shared cache root; result CSVs still use --output-dir.")
    args = parser.parse_args()
    for load in args.loads:
        for seed in args.seeds:
            run_seed(args, load, seed)


if __name__ == "__main__":
    main()
