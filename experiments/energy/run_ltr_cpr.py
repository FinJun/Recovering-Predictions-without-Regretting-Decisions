import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

_ROOT = Path(__file__).resolve().parents[2]
for path in (_ROOT / "pkg", _ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.energy.energy_problem import (
    EnergyScheduler, load_official_energy_split, read_load_config)
from experiments.energy.ltr_methods import (
    METHOD_CONFIGS, PYEPO_REGRET_METRIC, evaluate,
    predict, pyepo_regret_from_objectives, train_ltr_method)
from projection.cpr.calibrate import (
    calibrate_affine_mapped_eliminated)
from projection.cpr.working_set import (
    calibrate_affine_mapped_working_set)
from projection.cpr.cone import ConeGeometry
from projection.utils.paths import repo_path


SOURCE = {
    "repository": "https://github.com/JayMan91/ltr-predopt",
    "expected_commit": "688bdb5b3a3471178982a65361854aff6fa3dd4c",
    "license": "Apache-2.0",
}

_THREADPOOL_LIMITER = None


def _set_runtime(seed, threads):
    global _THREADPOOL_LIMITER
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    if _THREADPOOL_LIMITER is not None:
        _THREADPOOL_LIMITER.restore_original_limits()
    _THREADPOOL_LIMITER = threadpool_limits(limits=max(1, int(threads)))
    torch.set_num_threads(max(1, int(threads)))
    torch.use_deterministic_algorithms(True)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _design(x):
    x = np.asarray(x, dtype=np.float64)
    return np.concatenate(
        [x, np.ones((*x.shape[:2], 1), dtype=np.float64)], axis=2)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _config_id(config):
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _load_state_dict(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _git_head(path):
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _head_vector(model):
    return np.concatenate([
        model.weight.detach().cpu().numpy().reshape(-1).astype(np.float64),
        model.bias.detach().cpu().numpy().reshape(-1).astype(np.float64),
    ])


def _model_from_head(theta, feature_dim):
    model = nn.Linear(feature_dim, 1)
    state = {
        "weight": torch.as_tensor(
            np.asarray(theta[:-1]).reshape(1, feature_dim), dtype=torch.float64),
        "bias": torch.as_tensor([theta[-1]], dtype=torch.float64),
    }
    model = model.double()
    model.load_state_dict(state)
    return model


def _predict_head(x, theta):
    return (np.asarray(x, dtype=np.float64) @ np.asarray(theta[:-1])
            + float(theta[-1]))


def _solve(scheduler, prices, label=None):
    decisions, profiles, objectives = [], [], []
    for i, price in enumerate(np.asarray(prices, dtype=np.float64)):
        decision, profile, objective = scheduler.solve_price(price)
        decisions.append(decision)
        profiles.append(profile)
        objectives.append(objective)
        if label and ((i + 1) % 25 == 0 or i + 1 == len(prices)):
            print(f"[{label}] {i + 1}/{len(prices)}", flush=True)
    return (np.asarray(decisions), np.asarray(profiles),
            np.asarray(objectives, dtype=np.float64))


def _cached_true_profiles(scheduler, prices, path, label):
    price_sha256 = _array_sha256(np.asarray(prices, dtype=np.float64))
    scheduler_sha256 = hashlib.sha256(json.dumps(
        scheduler.params, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    if path.exists():
        cached = np.load(path)
        cached_sha256 = str(cached["price_sha256"].item()) \
            if "price_sha256" in cached.files else ""
        cached_scheduler = str(cached["scheduler_sha256"].item()) \
            if "scheduler_sha256" in cached.files else ""
        if (cached["profiles"].shape == (len(prices), 48)
                and cached_sha256 == price_sha256
                and cached_scheduler == scheduler_sha256):
            return cached["profiles"], cached["objectives"]
    _decisions, profiles, objectives = _solve(scheduler, prices, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, profiles=profiles, objectives=objectives,
        price_sha256=np.asarray(price_sha256),
        scheduler_sha256=np.asarray(scheduler_sha256))
    return profiles, objectives


def _metrics_from_profiles(y, true_profiles, predicted_prices,
                           predicted_profiles):
    optimum = np.sum(y * true_profiles, axis=1)
    realized = np.sum(y * predicted_profiles, axis=1)
    regret = pyepo_regret_from_objectives(realized, optimum)
    return {
        "mse": float(np.mean((predicted_prices - y) ** 2)),
        **regret,
        "realized": realized,
        "optimum": optimum,
    }


def _health_diagnostics(predictions, targets, profiles):
    pred_std = float(np.mean(np.std(predictions, axis=1)))
    target_std = float(np.mean(np.std(targets, axis=1)))
    temporal_std_ratio = pred_std / max(target_std, 1e-12)
    unique_profiles = len(np.unique(np.round(profiles, decimals=7), axis=0))
    finite = bool(np.isfinite(predictions).all())
    passed = finite and temporal_std_ratio >= 0.01 and unique_profiles >= 2
    return {
        "passed": bool(passed),
        "finite_predictions": finite,
        "mean_predicted_temporal_std": pred_std,
        "mean_target_temporal_std": target_std,
        "temporal_std_ratio": temporal_std_ratio,
        "unique_binary_profiles": int(unique_profiles),
        "fixed_min_temporal_std_ratio": 0.01,
    }


def _apply_cpr(theta0, x_cal, y_cal, binary, relaxed, args):
    pred0 = _predict_head(x_cal, theta0)
    zbar, relaxed_profile0, _ = _solve(
        relaxed, pred0, "CPR LP cone extraction")
    price_scale = max(1.0, float(np.max(np.abs(y_cal))))
    if args.cpr_formulation == "working-set":
        theta_scaled, solver_info = calibrate_affine_mapped_working_set(
            _design(x_cal), y_cal / price_scale, pred0 / price_scale,
            zbar, theta0 / price_scale, int(relaxed.modelSense),
            relaxed.solve_price,
            objective_map=relaxed.objective_map,
            alpha=args.alpha, lam=args.lam, objective_batch_size=128,
            eps_abs=args.eps, eps_rel=args.eps, max_iter=500000,
            eps_prim_inf=1e-9, eps_dual_inf=1e-9,
            strict_solver=True,
            allow_inaccurate_if_residual_ok=True,
            allow_max_iter_if_residual_ok=True,
            solver=args.cpr_solver, solver_threads=args.threads,
            verbose=True)
    else:
        geometry = ConeGeometry(relaxed, tol=args.active_tol)
        cone_reps = [geometry.eliminated(z) for z in zbar]
        theta_scaled, solver_info = calibrate_affine_mapped_eliminated(
            _design(x_cal), y_cal / price_scale, pred0 / price_scale,
            cone_reps, theta0 / price_scale, geometry.sense,
            objective_map=relaxed.objective_map,
            alpha=args.alpha, lam=args.lam,
            eps_abs=args.eps, eps_rel=args.eps, max_iter=500000,
            eps_prim_inf=1e-9, eps_dual_inf=1e-9,
            strict_solver=True,
            allow_inaccurate_if_residual_ok=True,
            allow_max_iter_if_residual_ok=True,
            solver=args.cpr_solver, solver_threads=args.threads)
    solver_info = dict(solver_info)
    numerical_strategy = {
        "backend": args.cpr_solver,
        "formulation": args.cpr_formulation,
        "attempts": 1,
        "independent_full_lp_certificate_required": True,
    }
    if args.cpr_solver == "osqp":
        numerical_strategy.update({
            "max_iter": 500000,
            "eps_prim_inf": 1e-9,
            "eps_dual_inf": 1e-9,
            "accept_inaccurate_status_only_if_residual_ok": True,
            "accept_max_iter_status_only_if_residual_ok": True,
        })
    else:
        numerical_strategy.update({
            "required_gurobi_status": "optimal",
            "independent_primal_and_kkt_residual_audit": True,
        })
    solver_info["numerical_strategy"] = numerical_strategy
    if not solver_info["solver_ok"]:
        raise RuntimeError(
            f"CPR {args.cpr_solver} audit failed: {solver_info}")
    theta1 = theta_scaled * price_scale
    pred1 = _predict_head(x_cal, theta1)
    prediction_objective_limit = (
        solver_info["base_prediction_objective"]
        + args.verify_tol
        * max(1.0, abs(solver_info["base_prediction_objective"])))
    prediction_objective_nonincrease = bool(
        np.isfinite(solver_info["prediction_objective"])
        and solver_info["prediction_objective"]
        <= prediction_objective_limit)
    if not prediction_objective_nonincrease:
        raise RuntimeError(
            "CPR prediction-objective certificate failed: "
            f"recovered={solver_info['prediction_objective']:.9g}, "
            f"base={solver_info['base_prediction_objective']:.9g}, "
            f"limit={prediction_objective_limit:.9g}")

    _z1, _relaxed_profile1, relaxed_objective1 = _solve(
        relaxed, pred1, "CPR LP verification")
    original_decision_cost = np.sum(pred1 * relaxed_profile0, axis=1)
    absolute_gap = np.abs(original_decision_cost - relaxed_objective1)
    relative_gap = absolute_gap / np.maximum(1.0, np.abs(relaxed_objective1))
    finite_certificate = bool(
        np.isfinite(original_decision_cost).all()
        and np.isfinite(relaxed_objective1).all()
        and np.isfinite(absolute_gap).all())
    allowed_gap = args.verify_tol + args.verify_tol * np.abs(relaxed_objective1)
    lp_preserved = finite_certificate and bool(np.all(absolute_gap <= allowed_gap))
    if not lp_preserved:
        raise RuntimeError(
            "CPR LP certificate failed: "
            f"finite={finite_certificate}, "
            f"max absolute gap={np.nanmax(absolute_gap):.3e}, "
            f"max relative gap={np.nanmax(relative_gap):.3e}")

    _zb0, binary_profile0, _ = _solve(binary, pred0)
    _zb1, binary_profile1, _ = _solve(binary, pred1)
    binary_same = np.all(np.isclose(
        binary_profile0, binary_profile1, atol=args.verify_tol, rtol=0.0), axis=1)
    solver_info = dict(solver_info)
    solver_info.update({
        "price_scale": price_scale,
        "lp_finite_certificate": finite_certificate,
        "lp_max_absolute_optimality_gap": float(np.max(absolute_gap)),
        "lp_max_relative_optimality_gap": float(np.max(relative_gap)),
        "lp_preservation_rate": float(np.mean(absolute_gap <= allowed_gap)),
        "binary_profile_preservation_rate": float(np.mean(binary_same)),
        "prediction_objective_nonincrease": prediction_objective_nonincrease,
        "prediction_objective_limit": prediction_objective_limit,
    })
    return theta1, solver_info, binary_profile0, binary_profile1


def _run_method(method, split, params, args, output_dir):
    config = METHOD_CONFIGS[method]
    n_train = min(args.n_train or len(split.x_train), len(split.x_train))
    n_valid = min(args.n_valid or len(split.x_valid), len(split.x_valid))
    n_test = min(args.n_test or len(split.x_test), len(split.x_test))
    epochs = args.epochs or config.epochs
    batch_size = args.batch_size or config.batch_size
    if args.smoke:
        n_train, n_valid, n_test = min(n_train, 24), min(n_valid, 8), min(n_test, 8)
        epochs, batch_size = min(epochs, 2), min(batch_size, 8)
    n_cal = min(args.n_cal or n_train, n_train)
    if args.smoke:
        n_cal = min(n_cal, 4)

    x_train, y_train = split.x_train[:n_train], split.y_train[:n_train]
    x_valid, y_valid = split.x_valid[:n_valid], split.y_valid[:n_valid]
    x_test, y_test = split.x_test[:n_test], split.y_test[:n_test]
    run_config = {
        "method": method, "load": args.load, "seed": args.seed,
        "source_identity": args.source_identity,
        "upstream_method_config": config.to_dict(),
        "split_mode": "upstream_cumulative",
        "n_train": n_train, "n_valid": n_valid, "n_test": n_test,
        "n_cal": n_cal, "epochs": epochs, "batch_size": batch_size,
        "regret_metric": PYEPO_REGRET_METRIC,
        "alpha": args.alpha, "lambda": args.lam, "eps": args.eps,
        "active_tol": args.active_tol, "verify_tol": args.verify_tol,
        "threads": args.threads, "cpr_solver": args.cpr_solver,
        "cpr_formulation": args.cpr_formulation,
        "skip_cpr": args.skip_cpr,
        "allow_unhealthy": args.allow_unhealthy, "smoke": args.smoke,
    }
    artifact_id = _config_id(run_config)
    stem = f"energy_{method}_load{args.load}_seed{args.seed}_{artifact_id}"
    model_dir = output_dir / "models"
    base_path = model_dir / f"{stem}_base.pt"
    manifest_path = output_dir / f"{stem}_manifest.json"
    if not args.overwrite and (base_path.exists() or manifest_path.exists()):
        raise FileExistsError(
            f"refusing to overwrite energy artifact {stem}; "
            "pass --overwrite to replace the identical configuration")

    binary = EnergyScheduler(params, relax=False, threads=args.threads)
    cache_dir = output_dir / "cache"
    cache_prefix = f"load{args.load}_upstreamcum_seed{args.seed}"
    train_true, _ = _cached_true_profiles(
        binary, y_train,
        cache_dir / f"{cache_prefix}_train{n_train}.npz",
        "train true profiles")
    valid_true, _ = _cached_true_profiles(
        binary, y_valid,
        cache_dir / f"{cache_prefix}_valid{n_valid}.npz",
        "valid true profiles")
    test_true, _ = _cached_true_profiles(
        binary, y_test,
        cache_dir / f"{cache_prefix}_test{n_test}.npz",
        "test true profiles")

    started = time.time()
    model, history, train_info = train_ltr_method(
        method, x_train, y_train, train_true, x_valid, y_valid, valid_true,
        binary, seed=args.seed, epochs=epochs, batch_size=batch_size)
    train_seconds = time.time() - started
    baseline_test = evaluate(model, x_test, y_test, test_true, binary)
    baseline_train = evaluate(model, x_train, y_train, train_true, binary)
    health = _health_diagnostics(
        baseline_train["predictions"], y_train, baseline_train["profiles"])

    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), base_path)
    base_reload = nn.Linear(x_train.shape[-1], 1)
    base_reload.load_state_dict(_load_state_dict(base_path))
    reload_error = float(np.max(np.abs(
        predict(base_reload, x_test) - baseline_test["predictions"])))
    if reload_error != 0.0:
        raise RuntimeError(
            f"base checkpoint round-trip changed predictions by {reload_error:.3e}")
    pd.DataFrame(history).to_csv(output_dir / f"{stem}_history.csv", index=False)
    if not health["passed"] and not args.allow_unhealthy:
        raise RuntimeError(
            f"{method} baseline failed the pre-CPR health gate: {health}. "
            "The checkpoint was saved for diagnosis; CPR was not applied.")

    result = {
        "method": method,
        "artifact_id": artifact_id,
        "load": args.load,
        "seed": args.seed,
        "upstream_default_load": config.upstream_load,
        "train_seconds": train_seconds,
        "mse_before": baseline_test["mse"],
        "regret_before": baseline_test["regret"],
        "mse_after": None,
        "regret_after": None,
        "checkpoint": repo_path(base_path),
    }
    manifest = {
        "source": {**SOURCE, **args.source_identity},
        "method": method,
        "protocol": {
            "load": args.load,
            "seed": args.seed,
            "split": [n_train, n_valid, n_test],
            "correction_days": n_cal,
            "one_shared_linear_head": True,
            "validation_selection": "minimum PyEPO-normalized binary regret",
            "regret_metric": PYEPO_REGRET_METRIC,
            "split_mode": "upstream cumulative in-place permutation",
            "threads": args.threads,
            "upstream_method_config": config.to_dict(),
            "effective_epochs": epochs,
            "effective_batch_size": batch_size,
        },
        "training": train_info,
        "health_gate": health,
        "baseline_test": {
            "mse": baseline_test["mse"],
            "regret": baseline_test["regret"],
        },
        "artifacts": {
            "base_checkpoint": repo_path(base_path),
            "base_sha256": _sha256(base_path),
            "base_reload_max_prediction_error": reload_error,
        },
    }
    if args.skip_cpr:
        manifest["cpr"] = {"skipped": True}
    else:
        relaxed = EnergyScheduler(
            params, relax=True, threads=args.threads, method=1)
        theta0 = _head_vector(model)
        theta1, cpr_info, binary_cal0, binary_cal1 = _apply_cpr(
            theta0, x_train[:n_cal], y_train[:n_cal], binary, relaxed, args)
        pred_test1 = _predict_head(x_test, theta1)
        _ztest1, profile_test1, _ = _solve(
            binary, pred_test1, "test CPR profiles")
        cpr_test = _metrics_from_profiles(
            y_test, test_true, pred_test1, profile_test1)
        pred_cal0 = _predict_head(x_train[:n_cal], theta0)
        pred_cal1 = _predict_head(x_train[:n_cal], theta1)
        cal0 = _metrics_from_profiles(
            y_train[:n_cal], train_true[:n_cal], pred_cal0, binary_cal0)
        cal1 = _metrics_from_profiles(
            y_train[:n_cal], train_true[:n_cal], pred_cal1, binary_cal1)

        cpr_model = _model_from_head(theta1, x_train.shape[-1])
        cpr_path = model_dir / f"{stem}_cpr.pt"
        torch.save(cpr_model.state_dict(), cpr_path)
        cpr_state = _load_state_dict(cpr_path)
        theta1_reload = np.concatenate([
            cpr_state["weight"].numpy().reshape(-1),
            cpr_state["bias"].numpy().reshape(-1),
        ]).astype(np.float64)
        cpr_reload_error = float(np.max(np.abs(
            _predict_head(x_test, theta1_reload) - pred_test1)))
        if cpr_reload_error != 0.0:
            raise RuntimeError(
                "CPR checkpoint round-trip changed predictions by "
                f"{cpr_reload_error:.3e}")
        rows = pd.DataFrame({
            "test_index": np.arange(n_test),
            "mse_before": np.mean(
                (baseline_test["predictions"] - y_test) ** 2, axis=1),
            "mse_after": np.mean((pred_test1 - y_test) ** 2, axis=1),
            "regret_gap_before": baseline_test["regret_gaps"],
            "regret_gap_after": cpr_test["regret_gaps"],
            "realized_objective_before": baseline_test["realized"],
            "realized_objective_after": cpr_test["realized"],
            "optimal_objective": cpr_test["optimum"],
        })
        rows.to_csv(output_dir / f"{stem}_test_rows.csv", index=False)
        result.update({
            "mse_after": cpr_test["mse"],
            "regret_after": cpr_test["regret"],
            "cpr_checkpoint": repo_path(cpr_path),
        })
        manifest["cpr"] = {
            "name": "CPR — Cone-constrained Prediction Recovery",
            "alpha": args.alpha,
            "lambda": args.lam,
            "cone": "LP relaxation",
            "solver": cpr_info,
            "correction_set": {
                "mse_before": cal0["mse"], "mse_after": cal1["mse"],
                "regret_before": cal0["regret"],
                "regret_after": cal1["regret"],
            },
            "test": {"mse": cpr_test["mse"], "regret": cpr_test["regret"]},
        }
        manifest["artifacts"].update({
            "cpr_checkpoint": repo_path(cpr_path),
            "cpr_sha256": _sha256(cpr_path),
            "cpr_reload_max_prediction_error": cpr_reload_error,
            "cpr_checkpoint_dtype": "float64",
        })

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    result["manifest"] = repo_path(manifest_path)
    return result


def build_parser():
    parser = argparse.ArgumentParser(
        description="Official LTR-PredOpt energy baselines + CPR")
    parser.add_argument(
        "--methods", nargs="+", default=list(METHOD_CONFIGS),
        choices=list(METHOD_CONFIGS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="optional seed sweep, e.g. --seeds 0 1 2 3 4")
    parser.add_argument(
        "--load", type=int, default=1, choices=[1, 2],
        help="one common scheduling instance for an apples-to-apples comparison")
    parser.add_argument(
        "--source-root", type=Path,
        default=_ROOT / "third_party" / "ltr-predopt" / "EnergyExperiment")
    parser.add_argument("--output-dir", type=Path, default=_ROOT / "results" / "energy")
    parser.add_argument("--n-train", type=int, default=0)
    parser.add_argument("--n-valid", type=int, default=0)
    parser.add_argument("--n-test", type=int, default=0)
    parser.add_argument("--n-cal", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0,
                        help="0 uses each upstream method's default")
    parser.add_argument("--batch-size", type=int, default=0,
                        help="0 uses the upstream default (128)")
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--lam", type=float, default=1e-3)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--active-tol", type=float, default=1e-7)
    parser.add_argument("--verify-tol", type=float, default=1e-5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--cpr-solver", choices=["osqp", "gurobi"], default="osqp",
        help="convex QP backend for CPR; decision solves remain Gurobi")
    parser.add_argument(
        "--cpr-formulation",
        choices=["working-set", "full-qp"],
        default="working-set",
        help="KKT-pruned exact cut generation (default, faster) or the full "
             "auxiliary-variable QP")
    parser.add_argument("--skip-cpr", action="store_true")
    parser.add_argument("--allow-unhealthy", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if (args.cpr_formulation == "working-set"
            and args.cpr_solver != "osqp"):
        raise ValueError(
            "the KKT working-set formulation requires cpr_solver='osqp'")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prices_path = args.source_root / "prices2013.dat"
    load_path = (
        args.source_root / "EnergyCost" / f"load{args.load}" / "day01.txt")
    args.source_identity = {
        "actual_git_head": _git_head(args.source_root),
        "prices_sha256": _sha256(prices_path),
        "load_config_sha256": _sha256(load_path),
    }
    params = read_load_config(
        load_path)
    results = []
    seeds = args.seeds if args.seeds is not None else [args.seed]
    for seed in seeds:
        args.seed = seed
        _set_runtime(seed, args.threads)
        split = load_official_energy_split(
            prices_path, seed=seed)
        for method in args.methods:
            print(
                f"\n=== {method.upper()} + CPR | "
                f"load={args.load} seed={seed} ===")
            results.append(
                _run_method(method, split, params, args, args.output_dir))
    seed_tag = (f"seed{seeds[0]}" if len(seeds) == 1
                else f"seeds{min(seeds)}-{max(seeds)}")
    summary_config = {
        "methods": args.methods, "seeds": seeds, "load": args.load,
        "n_train": args.n_train, "n_valid": args.n_valid,
        "n_test": args.n_test, "n_cal": args.n_cal,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "alpha": args.alpha, "lambda": args.lam,
        "cpr_solver": args.cpr_solver,
        "cpr_formulation": args.cpr_formulation,
        "skip_cpr": args.skip_cpr, "smoke": args.smoke,
    }
    summary_path = args.output_dir / (
        f"energy_ltr_cpr_load{args.load}_{seed_tag}_"
        f"{_config_id(summary_config)}_summary.csv")
    if summary_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"refusing to overwrite summary {summary_path}; pass --overwrite")
    pd.DataFrame(results).to_csv(summary_path, index=False)
    print(f"saved {summary_path}")
    return results


if __name__ == "__main__":
    main()
