import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

_ROOT = Path(__file__).resolve().parents[2]
for path in (_ROOT / "pkg", _ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.energy.energy_problem import (
    EnergyScheduler, PyEPOEnergyModel, load_official_energy_split,
    read_load_config)
from experiments.energy.energy_lava import (
    lava_adjacency_version, precompute_energy_lava_profiles)
from experiments.energy.loss_methods import (
    LOSS_CONFIG, LTR_PROTOCOL, METHODS, train_loss_method)
from experiments.energy.mapped_pear import objective_rms_scale
from experiments.energy.ltr_methods import (
    PYEPO_REGRET_METRIC, evaluate, predict)
from experiments.energy.run_ltr_cpr import (
    _apply_cpr, _cached_true_profiles, _config_id,
    _health_diagnostics, _load_state_dict, _metrics_from_profiles,
    _predict_head, _set_runtime, _sha256)
from projection.utils.paths import repo_path
COMMON_CONFIG = LTR_PROTOCOL
METHOD_CONFIG = LOSS_CONFIG
EXPECTED_SOURCE_COMMIT = "688bdb5b3a3471178982a65361854aff6fa3dd4c"
EXPECTED_PRICES_SHA256 = (
    "c8086b6b026c1edce01bea265392e42ce46245e9f7f5e88d871232e8c6176faf")
EXPECTED_LOAD_SHA256 = {
    1: "770617778a56cf167d5ef389462e7ede95ac4a456eaa2cc6d3f68b60f62593d8",
    2: "63d4ddf681780fa72ae1bcfd663f9838feefde9abb7dda91d8a4ba3b7410ca2c",
}


def _read_source_git_head(path):
    path = Path(path).resolve()
    repo_root = next(
        (candidate for candidate in (path, *path.parents)
         if (candidate / ".git").exists()), None)
    if repo_root is None:
        return None
    git_entry = repo_root / ".git"
    try:
        if git_entry.is_file():
            marker = git_entry.read_text(encoding="utf-8").strip()
            if not marker.startswith("gitdir:"):
                return None
            git_dir = (repo_root / marker.split(":", 1)[1].strip()).resolve()
        else:
            git_dir = git_entry
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(":", 1)[1].strip()
        loose_ref = git_dir / ref
        if loose_ref.exists():
            return loose_ref.read_text(encoding="utf-8").strip()
        packed_refs = git_dir / "packed-refs"
        if packed_refs.exists():
            for line in packed_refs.read_text(encoding="utf-8").splitlines():
                if line and not line.startswith(("#", "^")):
                    commit, name = line.split(" ", 1)
                    if name == ref:
                        return commit
    except (OSError, ValueError):
        return None
    return None


def _last_linear(model):
    layers = [module for module in model.modules() if isinstance(module, nn.Linear)]
    if not layers:
        raise ValueError("energy predictor has no linear head")
    return layers[-1]


def _head_vector(model):
    head = _last_linear(model)
    return np.concatenate([
        head.weight.detach().cpu().numpy().reshape(-1),
        head.bias.detach().cpu().numpy().reshape(-1),
    ]).astype(np.float64)


def _replace_head(model, theta):
    recovered = copy.deepcopy(model).double()
    head = _last_linear(recovered)
    with torch.no_grad():
        head.weight.copy_(torch.as_tensor(
            theta[:-1].reshape(head.weight.shape), dtype=torch.float64))
        head.bias.copy_(torch.as_tensor(
            theta[-1:].reshape(head.bias.shape), dtype=torch.float64))
    return recovered


def _reusable_base_checkpoint(
        results_dir, method, load, seed, expected_config=None):
    results_dir = Path(results_dir)
    prefix = f"energy_pyepo_{method}_load{load}_seed{seed}_"
    candidates = sorted((results_dir / "models").glob(f"{prefix}*_base.pt"))
    completed = []
    for manifest_path in sorted(results_dir.glob(f"{prefix}*_manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        config = manifest.get("config", {})
        if expected_config is not None:
            fields = (
                "family", "method", "seed", "load", "split_mode",
                "n_train", "n_valid", "n_test", "epochs", "batch_size",
                "method_config", "training_control", "source_identity",
                "smoke",
            )
            if any(config.get(field) != expected_config.get(field)
                   for field in fields):
                continue
        checkpoint = manifest.get("artifacts", {}).get("base_checkpoint")
        if "summary" not in manifest or not checkpoint:
            continue
        checkpoint_name = str(checkpoint).replace("\\", "/").rsplit("/", 1)[-1]
        match = results_dir / "models" / checkpoint_name
        if match.exists():
            completed.append((match, manifest_path))
    completed = sorted(set(completed))
    if len(completed) == 1:
        return completed[0]
    if len(completed) > 1:
        raise RuntimeError(
            f"multiple completed base checkpoints match {prefix}: {completed}")
    if expected_config is not None:
        return None
    if len(candidates) == 1:
        return candidates[0], None
    if candidates:
        raise RuntimeError(
            f"ambiguous reusable base checkpoints for {prefix}: {candidates}")
    return None


def _uniform_recovery_indices(n_train, n_cal, seed):
    if n_cal == n_train:
        return np.arange(n_train, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    return np.sort(
        rng.choice(n_train, size=n_cal, replace=False).astype(np.int64))


def _run_method(method, split, params, args):
    method_started = time.time()
    n_train = min(args.n_train or len(split.x_train), len(split.x_train))
    n_valid = min(args.n_valid or len(split.x_valid), len(split.x_valid))
    n_test = min(args.n_test or len(split.x_test), len(split.x_test))
    n_cal = min(args.n_cal or n_train, n_train)
    if args.smoke:
        n_train, n_valid, n_test, n_cal = (
            min(n_train, 24), min(n_valid, 8), min(n_test, 8), min(n_cal, 4))
        if method == "lava":
            n_train, n_cal = min(n_train, 1), min(n_cal, 1)

    x_train, y_train = split.x_train[:n_train], split.y_train[:n_train]
    x_valid, y_valid = split.x_valid[:n_valid], split.y_valid[:n_valid]
    x_test, y_test = split.x_test[:n_test], split.y_test[:n_test]
    recovery_indices = _uniform_recovery_indices(
        n_train, n_cal, args.seed)
    x_recovery = x_train[recovery_indices]
    y_recovery = y_train[recovery_indices]
    binary = EnergyScheduler(params, relax=False, threads=args.threads)
    cache_dir = (
        args.profile_cache_dir if args.profile_cache_dir is not None
        else args.output_dir / "cache")
    cache_prefix = f"load{args.load}_upstreamcum_seed{args.seed}"
    train_profiles, train_objectives = _cached_true_profiles(
        binary, y_train, cache_dir / f"{cache_prefix}_train{n_train}.npz",
        "train true profiles")
    valid_profiles, valid_objectives = _cached_true_profiles(
        binary, y_valid, cache_dir / f"{cache_prefix}_valid{n_valid}.npz",
        "valid true profiles")
    test_profiles, test_objectives = _cached_true_profiles(
        binary, y_test, cache_dir / f"{cache_prefix}_test{n_test}.npz",
        "test true profiles")

    effective_epochs = min(args.epochs, 2) if args.smoke else args.epochs
    effective_batch_size = min(args.batch_size, 8) if args.smoke \
        else args.batch_size
    method_config = dict(METHOD_CONFIG[method])
    if method == "spo" and args.spo_mse_gamma is not None:
        method_config.update({
            "mse_gamma": args.spo_mse_gamma,
            "normalization": "raw_batch_mean",
        })
        if args.gradient_combiner != "sum":
            method_config["gradient_combiner"] = args.gradient_combiner
            if args.gradient_combiner == "cagrad":
                method_config.update({
                    "cagrad_alpha": args.cagrad_alpha,
                    "cagrad_rescale": args.cagrad_rescale,
                })
    if method == "pear" and args.pear_forward_smoothing is not None:
        method_config["forward_smoothing"] = args.pear_forward_smoothing
    if method == "pear" and args.pear_ni_eta is not None:
        method_config["ni_eta"] = args.pear_ni_eta
    if method == "pear":
        method_config["objective_scale"] = objective_rms_scale(
            y_train, binary.objective_map)
    if method == "lava":
        method_config["adjacency"] = lava_adjacency_version(
            args.lava_basis_cap)
        method_config["basis_cap"] = args.lava_basis_cap
    learning_rate = (
        COMMON_CONFIG["learning_rate"] if args.learning_rate is None
        else args.learning_rate)
    run_config = {
        "family": "PyEPO loss under LTR protocol", "method": method,
        "seed": args.seed, "load": args.load,
        "split_mode": "upstream_cumulative",
        "n_train": n_train, "n_valid": n_valid, "n_test": n_test,
        "n_cal": n_cal, "ltr_protocol": LTR_PROTOCOL,
        "recovery_sampling": {
            "population": "base training split",
            "strategy": "uniform_without_replacement",
            "rng": "numpy.default_rng",
            "rng_seed": args.seed,
            "indices_sorted": True,
        },
        "epochs": effective_epochs, "batch_size": effective_batch_size,
        "regret_metric": PYEPO_REGRET_METRIC,
        "method_config": method_config,
        "training_control": {
            "learning_rate": learning_rate,
            "max_train_seconds": args.max_train_seconds,
            "validate_every": args.validate_every,
            "early_stopping_patience": args.early_stopping_patience,
            "lr_scheduler_steps_per_epoch":
                args.lr_scheduler_steps_per_epoch,
            "checkpoint_metric": (
                args.mse_checkpoint_metric if method == "mse" else "regret"),
        },
        "alpha": args.alpha, "lambda": args.lam, "eps": args.eps,
        "active_tol": args.active_tol, "verify_tol": args.verify_tol,
        "threads": args.threads, "cpr_solver": args.cpr_solver,
        "cpr_formulation": args.cpr_formulation,
        "skip_cpr": args.skip_cpr,
        "enforce_health_gate": args.enforce_health_gate,
        "source_identity": args.source_identity, "smoke": args.smoke,
    }
    reusable_checkpoint = None
    reusable_manifest = None
    if args.reuse_existing_base:
        base_results_dir = (
            args.reuse_base_results_dir
            if args.reuse_base_results_dir is not None else args.output_dir)
        reusable = _reusable_base_checkpoint(
            base_results_dir, method, args.load, args.seed,
            expected_config=run_config)
        if reusable is None:
            raise RuntimeError(
                "no completed base checkpoint matches the requested "
                f"training configuration for {method}, load={args.load}, "
                f"seed={args.seed} in {base_results_dir}")
        reusable_checkpoint, reusable_manifest = reusable
        run_config["base_reuse"] = {
            "manifest": (
                str(reusable_manifest) if reusable_manifest is not None
                else None),
            "manifest_sha256": (
                _sha256(reusable_manifest)
                if reusable_manifest is not None else None),
            "checkpoint": str(reusable_checkpoint),
            "checkpoint_sha256": _sha256(reusable_checkpoint),
        }
    artifact_id = _config_id(run_config)
    stem = f"energy_pyepo_{method}_load{args.load}_seed{args.seed}_{artifact_id}"
    model_dir = args.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    recovery_dir = args.output_dir / "recovery_indices"
    recovery_dir.mkdir(parents=True, exist_ok=True)
    recovery_indices_path = recovery_dir / (
        f"load{args.load}_seed{args.seed}_train{n_train}_rec{n_cal}.npy")
    if recovery_indices_path.exists():
        recorded_indices = np.load(recovery_indices_path)
        if not np.array_equal(recorded_indices, recovery_indices):
            raise RuntimeError(
                f"recovery index artifact mismatch: {recovery_indices_path}")
    else:
        np.save(recovery_indices_path, recovery_indices)
    base_path = model_dir / f"{stem}_base.pt"
    manifest_path = args.output_dir / f"{stem}_manifest.json"
    if manifest_path.exists() and args.resume:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("config") != run_config:
            raise RuntimeError(f"resume config mismatch for {stem}")
        if "summary" in previous:
            print(f"[resume] {stem}", flush=True)
            return previous["summary"]
        print(f"[resume] rerunning incomplete {stem}", flush=True)
    if (not args.overwrite and not args.resume
            and (base_path.exists() or manifest_path.exists())):
        raise FileExistsError(f"refusing to overwrite {stem}")

    lava_preprocessing = None
    checkpoint_states = {}
    if reusable_checkpoint is not None:
        net = nn.Linear(x_train.shape[-1], 1)
        net.load_state_dict(_load_state_dict(reusable_checkpoint))
        history = []
        train_seconds = 0.0
        train_info = {
            "reused_existing_base": True,
            "source_checkpoint": str(reusable_checkpoint),
            "source_checkpoint_sha256": _sha256(reusable_checkpoint),
            "training_skipped": True,
        }
        print(f"[reuse base] {reusable_checkpoint}", flush=True)
    else:
        opt_model = PyEPOEnergyModel(
            params, relax=False, threads=args.threads)
        lava_relaxed_profiles = None
        lava_adjacent_profiles = None
        lava_adjacent_weights = None
        lava_preprocessing = None
        if method == "lava":
            lava_cache_dir = (
                args.lava_cache_dir if args.lava_cache_dir is not None
                else args.output_dir / "cache" / f"lava_load{args.load}")
            (lava_relaxed_profiles, lava_adjacent_profiles,
             lava_adjacent_weights,
             lava_preprocessing) = precompute_energy_lava_profiles(
                params, y_train, lava_cache_dir, threads=args.threads,
                basis_cap=args.lava_basis_cap)
        started = time.time()
        net, history, train_info, checkpoint_states = train_loss_method(
            method, x_train, y_train, train_profiles, train_objectives,
            x_valid, y_valid, valid_profiles, binary, opt_model,
            seed=args.seed, epochs=effective_epochs,
            batch_size=effective_batch_size,
            loss_config=method_config,
            learning_rate=learning_rate,
            max_train_seconds=args.max_train_seconds,
            validate_every=args.validate_every,
            early_stopping_patience=args.early_stopping_patience,
            lr_scheduler_steps_per_epoch=
                args.lr_scheduler_steps_per_epoch,
            checkpoint_metric=(
                args.mse_checkpoint_metric if method == "mse" else None),
            return_checkpoint_states=True,
            lava_relaxed_profiles=lava_relaxed_profiles,
            lava_adjacent_profiles=lava_adjacent_profiles,
            lava_adjacent_weights=lava_adjacent_weights)
        if lava_preprocessing is not None:
            train_info["lava_preprocessing"] = lava_preprocessing
        train_seconds = time.time() - started

    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), base_path)
    base_reload = nn.Linear(x_train.shape[-1], 1)
    base_reload.load_state_dict(_load_state_dict(base_path))
    base_reload_error = float(np.max(np.abs(
        predict(base_reload, x_test) - predict(net, x_test))))
    if base_reload_error != 0.0:
        raise RuntimeError(
            "base checkpoint round-trip changed predictions by "
            f"{base_reload_error:.3e}")
    base_artifacts = {
        "base_checkpoint": repo_path(base_path),
        "base_sha256": _sha256(base_path),
        "base_reload_max_prediction_error": base_reload_error,
    }
    if "hybrid_validation" in checkpoint_states:
        hybrid_path = model_dir / f"{stem}_hybrid_validation.pt"
        torch.save(checkpoint_states["hybrid_validation"], hybrid_path)
        base_artifacts.update({
            "hybrid_validation_checkpoint": str(hybrid_path),
            "hybrid_validation_sha256": _sha256(hybrid_path),
        })
    pd.DataFrame(history).to_csv(
        args.output_dir / f"{stem}_history.csv", index=False)

    baseline_train = evaluate(
        net, x_train, y_train, train_profiles, binary)
    baseline_test = evaluate(net, x_test, y_test, test_profiles, binary)
    health = _health_diagnostics(
        baseline_train["predictions"], y_train, baseline_train["profiles"])
    if not health["passed"] and args.enforce_health_gate:
        failure = {
            "source": args.source_identity, "config": run_config,
            "health_gate": health, "failure": "pre-CPR health gate",
            "artifacts": {"base_checkpoint": repo_path(base_path)},
        }
        manifest_path.write_text(
            json.dumps(failure, indent=2), encoding="utf-8")
        raise RuntimeError(f"{method} failed health gate: {health}")

    if args.skip_cpr:
        total_seconds = time.time() - method_started
        summary = {
            "method": method, "seed": args.seed, "load": args.load,
            "method_label": (
                f"LAVA-TNP{args.lava_basis_cap}"
                if method == "lava" else method.upper()),
            "mse_before": baseline_test["mse"], "mse_after": None,
            "regret_before": baseline_test["regret"], "regret_after": None,
            "train_seconds": train_seconds,
            "preprocessing_seconds": (
                lava_preprocessing["seconds"] if lava_preprocessing else 0.0),
            "total_seconds": total_seconds,
            "manifest": repo_path(manifest_path),
        }
        manifest = {
            "source": args.source_identity, "method": method,
            "family": "PyEPO loss under LTR-PredOpt protocol",
            "config": run_config, "training": train_info,
            "health_gate": health,
            "baseline_test": {
                "mse": baseline_test["mse"],
                "regret": baseline_test["regret"],
            },
            "cpr": {"skipped": True}, "artifacts": base_artifacts,
            "summary": summary,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return summary

    theta0 = _head_vector(net)
    relaxed = EnergyScheduler(
        params, relax=True, threads=args.threads, method=1)
    theta1, cpr_info, binary_cal0, binary_cal1 = _apply_cpr(
        theta0, x_recovery, y_recovery, binary, relaxed, args)
    pred_test1 = _predict_head(x_test, theta1)
    _test_z, test_profile1, _test_obj = [], [], []
    for price in pred_test1:
        decision, profile, objective = binary.solve_price(price)
        _test_z.append(decision)
        test_profile1.append(profile)
        _test_obj.append(objective)
    test_profile1 = np.asarray(test_profile1)
    cpr_test = _metrics_from_profiles(
        y_test, test_profiles, pred_test1, test_profile1)
    pred_cal0 = _predict_head(x_recovery, theta0)
    pred_cal1 = _predict_head(x_recovery, theta1)
    cal0 = _metrics_from_profiles(
        y_recovery, train_profiles[recovery_indices],
        pred_cal0, binary_cal0)
    cal1 = _metrics_from_profiles(
        y_recovery, train_profiles[recovery_indices],
        pred_cal1, binary_cal1)

    cpr_model = _replace_head(net, theta1)
    cpr_path = model_dir / f"{stem}_cpr.pt"
    torch.save(cpr_model.state_dict(), cpr_path)
    reloaded = copy.deepcopy(cpr_model)
    reloaded.load_state_dict(_load_state_dict(cpr_path))
    reload_error = float(np.max(np.abs(
        predict(reloaded, x_test) - pred_test1)))
    if reload_error > 1e-10:
        raise RuntimeError(
            f"CPR checkpoint round-trip error={reload_error:.3e}")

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
    rows_path = args.output_dir / f"{stem}_test_rows.csv"
    rows.to_csv(rows_path, index=False)
    total_seconds = time.time() - method_started
    summary = {
        "method": method, "seed": args.seed, "load": args.load,
        "method_label": (
            f"LAVA-TNP{args.lava_basis_cap}"
            if method == "lava" else method.upper()),
        "mse_before": baseline_test["mse"],
        "mse_after": cpr_test["mse"],
        "regret_before": baseline_test["regret"],
        "regret_after": cpr_test["regret"],
        "train_seconds": train_seconds,
        "preprocessing_seconds": (
            lava_preprocessing["seconds"] if lava_preprocessing else 0.0),
        "total_seconds": total_seconds,
        "manifest": repo_path(manifest_path),
    }
    manifest = {
        "source": args.source_identity,
        "method": method,
        "family": "PyEPO loss under LTR-PredOpt protocol",
        "config": run_config,
        "training": {
            **train_info, "seconds": train_seconds,
        },
        "health_gate": health,
        "baseline_test": {
            "mse": baseline_test["mse"],
            "regret": baseline_test["regret"],
        },
        "cpr": {
            "name": "CPR — Cone-constrained Prediction Recovery",
            "solver": cpr_info,
            "correction_set": {
                "mse_before": cal0["mse"], "mse_after": cal1["mse"],
                "regret_before": cal0["regret"],
                "regret_after": cal1["regret"],
            },
            "test": {"mse": cpr_test["mse"], "regret": cpr_test["regret"]},
        },
        "artifacts": {
            **base_artifacts,
            "recovery_indices": repo_path(recovery_indices_path),
            "recovery_indices_sha256": _sha256(recovery_indices_path),
            "cpr_checkpoint": repo_path(cpr_path),
            "cpr_sha256": _sha256(cpr_path),
            "cpr_reload_max_prediction_error": reload_error,
            "test_rows": repo_path(rows_path),
        },
        "summary": summary,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="PyEPO losses under LTR energy protocol + CPR")
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--load", type=int, choices=[1, 2], default=1)
    parser.add_argument(
        "--source-root", type=Path,
        default=_ROOT / "third_party" / "ltr-predopt" / "EnergyExperiment")
    parser.add_argument(
        "--output-dir", type=Path,
        default=_ROOT / "results" / "energy_pyepo")
    parser.add_argument(
        "--profile-cache-dir", type=Path, default=None,
        help="optional shared cache for exact train/valid/test profiles")
    parser.add_argument("--n-train", type=int, default=0)
    parser.add_argument("--n-valid", type=int, default=0)
    parser.add_argument("--n-test", type=int, default=0)
    parser.add_argument("--n-cal", type=int, default=276)
    parser.add_argument("--epochs", type=int, default=COMMON_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=COMMON_CONFIG["batch_size"])
    parser.add_argument(
        "--learning-rate", type=float, default=None,
        help="override the shared Adam/OneCycle maximum learning rate")
    parser.add_argument(
        "--max-train-seconds", type=float, default=None,
        help="soft training-loop limit checked at epoch boundaries; "
             "method-specific preprocessing is excluded")
    parser.add_argument(
        "--validate-every", type=int, default=1,
        help="evaluate validation regret every N epochs")
    parser.add_argument(
        "--early-stopping-patience", type=int, default=None,
        help="stop after this many validation checks without improvement")
    parser.add_argument(
        "--lr-scheduler-steps-per-epoch", type=int, default=None,
        help="override OneCycleLR's schedule construction; use 1 when the "
             "scheduler is advanced once per epoch")
    parser.add_argument(
        "--mse-checkpoint-metric",
        choices=["mse", "regret"],
        default="mse",
        help="validation metric used to select checkpoints for MSE training")
    parser.add_argument(
        "--pear-forward-smoothing", type=float, default=None,
        help="override PEAR's quadratic forward smoothing; the default "
             "uses the canonical loss configuration")
    parser.add_argument(
        "--pear-ni-eta", type=float, default=None,
        help="override PEAR's relative normal-injection strength; the "
             "default uses the canonical loss configuration")
    parser.add_argument(
        "--spo-mse-gamma", type=float, default=None,
        help="train the SPO anchor with L_SPO + gamma * L_MSE")
    parser.add_argument(
        "--gradient-combiner",
        choices=["sum", "cagrad"],
        default="sum",
        help="combine SPO and weighted-MSE task gradients; CAGrad "
             "requires --spo-mse-gamma")
    parser.add_argument(
        "--cagrad-alpha", type=float, default=0.5,
        help="CAGrad conflict-aversion radius in [0, 1)")
    parser.add_argument(
        "--cagrad-rescale", type=int, choices=[0, 1, 2], default=1,
        help="official CAGrad gradient rescaling convention")
    parser.add_argument(
        "--lava-basis-cap", type=int, choices=[100, 250], default=100,
        help="maximum number of degenerate bases explored per LAVA anchor")
    parser.add_argument(
        "--lava-cache-dir", type=Path, default=None,
        help="optional shared LAVA adjacency cache; defaults below output-dir")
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
    parser.add_argument(
        "--enforce-health-gate", action="store_true",
        help="fail on a collapsed baseline; by default diagnostics are recorded only")
    parser.add_argument("--skip-cpr", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--reuse-existing-base", action="store_true",
        help="reuse the checkpoint matching the requested training config")
    parser.add_argument(
        "--reuse-base-results-dir", type=Path, default=None,
        help="directory containing selected base manifests and checkpoints")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if (args.cpr_formulation == "working-set"
            and args.cpr_solver != "osqp"):
        raise ValueError(
            "the KKT working-set formulation requires cpr_solver='osqp'")
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch-size must be positive")
    if args.learning_rate is not None and args.learning_rate <= 0:
        raise ValueError("learning-rate must be positive")
    if args.max_train_seconds is not None and args.max_train_seconds <= 0:
        raise ValueError("max-train-seconds must be positive")
    if args.validate_every <= 0:
        raise ValueError("validate-every must be positive")
    if (args.early_stopping_patience is not None
            and args.early_stopping_patience <= 0):
        raise ValueError("early-stopping-patience must be positive")
    if (args.lr_scheduler_steps_per_epoch is not None
            and args.lr_scheduler_steps_per_epoch <= 0):
        raise ValueError("lr-scheduler-steps-per-epoch must be positive")
    if (args.pear_forward_smoothing is not None
            and args.pear_forward_smoothing <= 0):
        raise ValueError("pear-forward-smoothing must be positive")
    if args.pear_ni_eta is not None and args.pear_ni_eta < 0:
        raise ValueError("pear-ni-eta must be nonnegative")
    if args.spo_mse_gamma is not None and args.spo_mse_gamma < 0:
        raise ValueError("spo-mse-gamma must be nonnegative")
    if (
        args.gradient_combiner != "sum"
        and args.spo_mse_gamma is None
    ):
        raise ValueError(
            "CAGrad requires --spo-mse-gamma")
    if (
        args.gradient_combiner != "sum"
        and "spo" not in args.methods
    ):
        raise ValueError(
            "CAGrad requires --methods spo")
    if not 0 <= args.cagrad_alpha < 1:
        raise ValueError("cagrad-alpha must lie in [0, 1)")
    if min(args.n_train, args.n_valid, args.n_test, args.n_cal) < 0:
        raise ValueError("sample counts must be nonnegative")
    if (args.reuse_base_results_dir is not None
            and not args.reuse_existing_base):
        raise ValueError(
            "--reuse-base-results-dir requires --reuse-existing-base")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prices_path = args.source_root / "prices2013.dat"
    load_path = args.source_root / "EnergyCost" / f"load{args.load}" / "day01.txt"
    for path, expected in ((prices_path, EXPECTED_PRICES_SHA256),
                           (load_path, EXPECTED_LOAD_SHA256[args.load])):
        if not path.exists():
            raise FileNotFoundError(
                f"LTR-PredOpt data not found at {path}; the pinned files ship "
                f"under third_party/ltr-predopt/ at commit {EXPECTED_SOURCE_COMMIT}")
        digest = _sha256(path)
        if digest != expected:
            raise RuntimeError(
                f"{path} has sha256 {digest}, expected {expected}")
    args.source_identity = {
        "repository": "https://github.com/JayMan91/ltr-predopt",
        "expected_git_head": EXPECTED_SOURCE_COMMIT,
        "actual_git_head": _read_source_git_head(args.source_root),
        "prices_sha256": EXPECTED_PRICES_SHA256,
        "load_config_sha256": EXPECTED_LOAD_SHA256[args.load],
    }
    params = read_load_config(load_path)
    summaries = []
    for seed in args.seeds:
        args.seed = seed
        _set_runtime(seed, args.threads)
        split = load_official_energy_split(
            prices_path, seed=seed, split_mode="upstream_cumulative")
        for method in args.methods:
            print(
                f"\n=== LTR protocol / {method.upper()} loss + CPR | "
                f"load={args.load} seed={seed} ===", flush=True)
            summaries.append(_run_method(method, split, params, args))
    summary_config = {
        "methods": args.methods, "seeds": args.seeds, "load": args.load,
        "ltr_protocol": LTR_PROTOCOL, "epochs": args.epochs,
        "batch_size": args.batch_size, "n_train": args.n_train,
        "n_valid": args.n_valid, "n_test": args.n_test,
        "regret_metric": PYEPO_REGRET_METRIC,
        "learning_rate": args.learning_rate,
        "max_train_seconds": args.max_train_seconds,
        "validate_every": args.validate_every,
        "early_stopping_patience": args.early_stopping_patience,
        "lr_scheduler_steps_per_epoch":
            args.lr_scheduler_steps_per_epoch,
        "pear_forward_smoothing": args.pear_forward_smoothing,
        "pear_ni_eta": args.pear_ni_eta,
        "spo_mse_gamma": args.spo_mse_gamma,
        "gradient_combiner": args.gradient_combiner,
        "cagrad_alpha": args.cagrad_alpha,
        "cagrad_rescale": args.cagrad_rescale,
        "n_cal": args.n_cal, "alpha": args.alpha, "lambda": args.lam,
        "eps": args.eps, "active_tol": args.active_tol,
        "verify_tol": args.verify_tol, "threads": args.threads,
        "cpr_solver": args.cpr_solver,
        "cpr_formulation": args.cpr_formulation,
        "skip_cpr": args.skip_cpr,
        "enforce_health_gate": args.enforce_health_gate,
        "source_identity": args.source_identity, "smoke": args.smoke,
    }
    summary_path = args.output_dir / (
        f"energy_pyepo_{_config_id(summary_config)}_summary.csv")
    if summary_path.exists() and not (args.overwrite or args.resume):
        raise FileExistsError(f"refusing to overwrite {summary_path}")
    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    print(f"saved {summary_path}")
    return summaries


if __name__ == "__main__":
    main()
