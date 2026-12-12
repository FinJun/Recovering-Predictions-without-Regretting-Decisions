import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (_ROOT, os.path.join(_ROOT, "pkg")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pyepo
from projection.cpr.data import load_lp_data
from projection.cpr.cone import ConeGeometry, decisions, recoverability
from projection.cpr.calibrate import (
    calibrate_head, verify_and_backtrack)
from projection.cpr.working_set import calibrate_head_working_set
from projection.cpr.model_utils import (
    load_net, backbone_features, head_params, rebuild_with_head)
from projection.utils.paths import repo_path


def _sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _rejection_reason(info, solver):
    causes = []
    if not info.get("finite_solution", True):
        causes.append("the solver returned a non-finite iterate")
    if not info.get("status_ok", True):
        causes.append(f"{solver} status={info.get('status')!r} is not accepted")
    if not info.get("residual_ok", True):
        causes.append(
            f"residuals exceed tolerance "
            f"(prim={info.get('prim_res', float('nan')):.3e}"
            f"/{info.get('prim_limit', float('nan')):.3e}, "
            f"dual={info.get('dual_res', float('nan')):.3e}"
            f"/{info.get('dual_limit', float('nan')):.3e})")
    if info.get("formulation") == "working_set" \
            and not info.get("full_feasibility_audit", True):
        rounds = info.get("separation_rounds")
        last_violation = (info["max_violation_per_round"][-1]
                          if info.get("max_violation_per_round") else float("nan"))
        cuts = (info["cuts_per_round"][-1]
                if info.get("cuts_per_round") else None)
        detail = (f"separation did not certify feasibility after {rounds} round(s); "
                  f"last max violation {last_violation:.3e}")
        if cuts == 0:
            detail += (" with no new cut available (the violated inequality is "
                       "already in the working set, so this is QP solve "
                       "accuracy, not a missing cut; retry with a smaller --eps)")
        causes.append(detail)

    if not causes:
        causes.append("solver_ok was false but no individual condition failed; "
                      "this indicates an inconsistency in the audit itself")
    reasons = "; ".join(causes)
    return (f"CPR result rejected ({info.get('formulation', '?')} formulation, "
            f"{solver}): {reasons}")


_EPS_FALLBACK_LADDER = (1e-7, 1e-8)


def _retryable_with_tighter_eps(info):
    if not info.get("finite_solution", True):
        return False
    if not info.get("status_ok", True):
        return False
    if not info.get("residual_ok", True):
        return True
    if (info.get("formulation") == "working_set"
            and not info.get("full_feasibility_audit", True)):
        cuts_per_round = info.get("cuts_per_round")
        return bool(cuts_per_round) and cuts_per_round[-1] == 0
    return False


def _predict(net, X):
    with torch.no_grad():
        return net(torch.as_tensor(X, dtype=torch.float32)).detach().cpu().numpy()


def _artifact_config(args, checkpoint_sha256, data_cache_path, data_cache_sha256):
    return {
        "prob": args.prob, "base_method": args.base_method,
        "deg": args.deg, "noise": args.noise, "seed": args.seed,
        "feat_dim": args.feat_dim, "grid": list(args.grid),
        "num_item": args.num_item,
        "n_train": args.n_train, "n_val": args.n_val, "n_test": args.n_test,
        "n_cal": args.n_cal, "cal_split": args.cal_split,
        "alpha": args.alpha, "lam": args.lam,
        "eps": args.eps, "no_backtrack": args.no_backtrack,
        "no_polish": args.no_polish, "unconstrained": args.unconstrained,
        "pres_samples": args.pres_samples, "threads": args.threads,
        "cpr_solver": args.cpr_solver,
        "cpr_formulation": args.cpr_formulation,
        "binary_separation": args.binary_separation,
        "strict_solver_check": args.strict_solver_check,
        "deployment_dtype": args.deployment_dtype,
        "skip_recoverability": args.skip_recoverability,
        "recompute_before_metrics": args.recompute_before_metrics,
        "checkpoint_sha256": checkpoint_sha256,
        "data_cache_filename": os.path.basename(data_cache_path),
        "data_cache_sha256": data_cache_sha256,
    }


def _config_id(config):
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:12]


class _EvalDS(Dataset):
    def __init__(self, x, c, w, z):
        self.x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        self.c = torch.as_tensor(np.asarray(c), dtype=torch.float32)
        self.w = torch.as_tensor(np.asarray(w), dtype=torch.float32)
        self.z = torch.as_tensor(np.asarray(z), dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.c[i], self.w[i], self.z[i]


def _set_solver_params(opt_model, threads=0):
    try:
        m = opt_model._model
        m.setParam("OutputFlag", 0)
        if threads > 0:
            m.setParam("Threads", threads)
    except Exception:
        pass
    return opt_model


def _models_for(prob, data, threads=0, binary_separation=False):
    opt_model = _set_solver_params(data["opt_model"], threads)
    if prob == "ks":
        rel = _set_solver_params(opt_model.relax(), threads)
        if binary_separation:
            return rel, opt_model, opt_model
        return rel, rel, opt_model
    return opt_model, opt_model, opt_model


def _baseline_before_metrics(args):
    base_dir = os.path.dirname(args.model_dir.rstrip("/"))
    nz = f"_noise{args.noise}" if args.noise > 0 else ""
    path = f"{base_dir}/{args.prob}_{args.base_method}_d{args.deg}{nz}_seed{args.seed}.csv"
    if not os.path.exists(path):
        sweep_path = (
            f"{base_dir}/{args.prob}_{args.base_method}_d{args.deg}{nz}.csv")
        if os.path.exists(sweep_path):
            path = sweep_path
    if not os.path.exists(path):
        return None, None, None
    try:
        df = pd.read_csv(path)
        if "seed" in df.columns:
            seed_rows = df[df["seed"] == args.seed]
            if len(seed_rows) != 1:
                return None, None, None
            df = seed_rows
        return float(df["regret"].iloc[-1]), float(df["mse"].iloc[-1]), path
    except Exception:
        return None, None, None


def _decision_agreement(X, net, opt_model, zbars, atol=1e-5):
    pred = _predict(net, X)
    ok = 0
    for i in range(len(zbars)):
        opt_model.setObj(pred[i])
        z, _ = opt_model.solve()
        ok += int(np.allclose(np.asarray(z), zbars[i], atol=atol))
    return ok / max(len(zbars), 1)


def run(args):
    if (args.cpr_formulation == "working-set"
            and args.cpr_solver != "osqp"):
        raise ValueError(
            "the KKT working-set formulation requires cpr_solver='osqp'")
    t_start = time.time()
    data = load_lp_data(
        args.prob, args.seed, args.deg, noise=args.noise, feat_dim=args.feat_dim,
        grid=tuple(args.grid), num_item=args.num_item,
        n_train=args.n_train, n_val=args.n_val, n_test=args.n_test,
        data_cache_dir=args.data_cache_dir)
    cone_model, decision_model, eval_model = _models_for(
        args.prob, data, args.threads, args.binary_separation)

    xtr, ctr = data["x_train"], data["c_train"]
    if args.cal_split != "train":
        half = len(xtr) // 2
        xtr, ctr = {
            "train_front": (xtr[:half], ctr[:half]),
            "train_back": (xtr[half:], ctr[half:]),
            "val": (data["x_val"], data["c_val"]),
        }[args.cal_split]
    xte, cte = data["x_test"], data["c_test"]
    te_sols, te_objs = data["test_sols"], data["test_objs"]

    ckpt = f"{args.model_dir}/{args.prob}_{args.base_method}_d{args.deg}"
    ckpt += f"_noise{args.noise}" if args.noise > 0 else ""
    ckpt += f"_seed{args.seed}.pt"
    checkpoint_sha256 = _sha256_file(ckpt)
    data_cache_sha256 = _sha256_file(data["cache_path"])
    artifact_config = _artifact_config(
        args, checkpoint_sha256, data["cache_path"], data_cache_sha256)
    config_id = _config_id(artifact_config)

    method = ("mseft_" if args.unconstrained else "cpr_") + args.base_method
    noise_str = f"_noise{args.noise}" if args.noise > 0 else ""
    compat_stem = f"{args.prob}_{method}_d{args.deg}{noise_str}_seed{args.seed}"
    stem = compat_stem
    if args.artifact_mode == "versioned":
        stem += f"_cfg{config_id}"
    fname = os.path.join(args.save_dir, stem + ".csv")
    manifest_path = os.path.join(args.save_dir, stem + "_manifest.json")
    mpath = os.path.join(args.save_dir, "models", stem + ".pt")
    compat_path = os.path.join(args.save_dir, compat_stem + ".csv")

    targets = [fname]
    if args.save_model:
        targets.append(mpath)
    if args.artifact_mode == "versioned":
        targets.append(manifest_path)
    if args.artifact_mode == "versioned" and not args.overwrite:
        existing = [p for p in targets if os.path.exists(p)]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing CPR artifact(s): "
                + ", ".join(existing))

    state = torch.load(ckpt, map_location="cpu")
    net0 = load_net(state)
    deploy_torch_dtype = (torch.float64 if args.deployment_dtype == "float64"
                          else torch.float32)

    test_loader = DataLoader(_EvalDS(xte, cte, te_sols, te_objs), batch_size=64)
    if args.recompute_before_metrics:
        regret_before = mse_before = before_metrics_csv = None
    else:
        regret_before, mse_before, before_metrics_csv = _baseline_before_metrics(args)
    if regret_before is None:
        regret_before = pyepo.metric.regret(net0, eval_model, test_loader)
        mse_before = pyepo.metric.MSE(net0, test_loader)
        before_metrics_source = "recomputed"
    else:
        before_metrics_source = repo_path(before_metrics_csv)

    h_tr = backbone_features(
        net0, xtr,
        input_dtype=(torch.float32 if args.deployment_dtype == "float64" else None))
    W0, b0 = head_params(net0)
    chat_tr = _predict(net0, xtr).astype(np.float64)
    geo = ConeGeometry(cone_model)
    zbars_tr = decisions(decision_model, chat_tr)
    pres_ns = min(args.pres_samples, len(xtr)) if args.pres_samples > 0 else len(xtr)
    if eval_model is decision_model:
        zbars_eval_tr = zbars_tr
    elif args.unconstrained or args.no_backtrack:
        zbars_eval_tr = None
    else:
        zbars_eval_tr = decisions(eval_model, chat_tr)

    n_cal = min(args.n_cal, len(xtr)) if args.n_cal > 0 else len(xtr)
    sl = slice(0, n_cal)
    cones = None
    if args.cpr_formulation == "full-qp" or not args.skip_recoverability:
        cones = [geo.generators(z) for z in zbars_tr[:n_cal]]

    if args.skip_recoverability:
        rho_rec = np.nan
        m_irr = np.nan
    else:
        dist2 = []
        for i in range(n_cal):
            _, d2 = geo.project_cost(
                zbars_tr[i], ctr[i], G=cones[i][0], nonneg=cones[i][1])
            dist2.append(d2)
        rho_rec = recoverability(chat_tr[sl], ctr[sl], dist2)
        m_irr = 0.5 * float(np.mean(dist2))

    active = np.zeros(n_cal, dtype=bool) if args.unconstrained else None

    def _calibrate(eps):
        if args.cpr_formulation == "working-set":
            def separation_oracle(cost):
                decision_model.setObj(cost)
                decision, _objective = decision_model.solve()
                return np.asarray(decision, dtype=np.float64)

            return calibrate_head_working_set(
                h_tr[sl], ctr[sl], chat_tr[sl],
                np.asarray(zbars_tr[:n_cal], dtype=np.float64),
                W0, b0, geo.sense, separation_oracle,
                alpha=args.alpha, lam=args.lam, active=active,
                objective_batch_size=128, eps_abs=eps, eps_rel=eps,
                max_iter=500000, polish=not args.no_polish,
                strict_solver=args.strict_solver_check,
                allow_inaccurate_if_residual_ok=True,
                allow_max_iter_if_residual_ok=True,
                solver=args.cpr_solver, solver_threads=args.threads,
                verbose=True)
        return calibrate_head(
            h_tr[sl], ctr[sl], chat_tr[sl], cones, W0, b0, geo.sense,
            alpha=args.alpha, lam=args.lam, active=active,
            eps_abs=eps, eps_rel=eps, polish=not args.no_polish,
            strict_solver=args.strict_solver_check,
            solver=args.cpr_solver, solver_threads=args.threads,
            aux_ridge=args.full_qp_aux_ridge)

    ladder = tuple(e for e in _EPS_FALLBACK_LADDER if e < args.eps)
    for attempt, eps_try in enumerate((args.eps,) + ladder):
        W, b, info = _calibrate(eps_try)
        if not args.strict_solver_check or info["solver_ok"]:
            break
        if not _retryable_with_tighter_eps(info):
            break
        if attempt < len(ladder):
            print(f"[CPR eps-fallback] eps={eps_try:g} rejected, retrying at "
                  f"eps={ladder[attempt]:g} -- "
                  f"{_rejection_reason(info, args.cpr_solver)}", flush=True)

    if args.unconstrained:
        beta = 1.0
        pres_train_at1 = np.nan
    else:
        if args.strict_solver_check and not info["solver_ok"]:
            raise RuntimeError(_rejection_reason(info, args.cpr_solver))
        if args.no_backtrack:
            ns = min(pres_ns, n_cal)
            zb_sub = (zbars_eval_tr[:ns] if zbars_eval_tr is not None
                      else decisions(eval_model, chat_tr[:ns]))
            pres_train_at1 = _decision_agreement(
                xtr[:ns], rebuild_with_head(net0, W, b, dtype=deploy_torch_dtype),
                                                 eval_model, zb_sub)
            beta = 1.0
        else:
            W, b, beta, pres_train_at1 = verify_and_backtrack(
                h_tr[sl], W, b, W0, b0, eval_model, zbars_eval_tr[:n_cal])

    if args.unconstrained and args.strict_solver_check and not info["solver_ok"]:
        raise RuntimeError(_rejection_reason(info, args.cpr_solver))

    net1 = rebuild_with_head(net0, W, b, dtype=deploy_torch_dtype)

    regret_after = pyepo.metric.regret(net1, eval_model, test_loader)
    mse_after = pyepo.metric.MSE(net1, test_loader)

    pred_tr = _predict(net1, xtr)
    mse_train_before = float(((chat_tr - ctr) ** 2).mean())
    mse_train_after = float(((pred_tr - ctr) ** 2).mean())

    nte = min(pres_ns, len(xte))
    chat_te_sub = _predict(net0, xte[:nte])
    zbars_eval_te = decisions(eval_model, chat_te_sub)
    if args.unconstrained:
        ns = min(pres_ns, len(xtr))
        zb_sub = (zbars_eval_tr[:ns] if zbars_eval_tr is not None
                  else decisions(eval_model, chat_tr[:ns]))
        pres_train = _decision_agreement(xtr[:ns], net1, eval_model, zb_sub)
    elif args.no_backtrack:
        pres_train = pres_train_at1
    else:
        pres_train = 1.0
    pres_test = _decision_agreement(xte[:nte], net1, eval_model, zbars_eval_te)

    elapsed = time.time() - t_start
    row = {
        "method": method, "deg": args.deg, "noise": args.noise,
        "regret": regret_after, "mse": mse_after, "time": elapsed, "seed": args.seed,
        "regret_before": regret_before, "mse_before": mse_before,
        "mse_train_before": mse_train_before, "mse_train_after": mse_train_after,
        "preservation_train": pres_train, "preservation_test": pres_test,
        "preservation_train_at1": pres_train_at1,
        "rho_rec_train": rho_rec, "m_irr_train": m_irr,
        "alpha": args.alpha, "lam": args.lam, "backtrack_beta": beta,
        "base_method": args.base_method,
        "cpr_solver": args.cpr_solver,
        "cpr_formulation": args.cpr_formulation,
        "cpr_objective": info.get("obj", np.nan),
        "cpr_qp_seconds": info.get("qp_seconds", info.get("runtime", np.nan)),
        "cpr_separation_seconds": info.get("separation_seconds", np.nan),
        "cpr_working_set_seconds": info.get("working_set_seconds", np.nan),
        "cpr_constraint_generation_seconds": info.get(
            "constraint_generation_seconds", np.nan),
        "cpr_n_qp_variables": info.get("n_qp_variables", np.nan),
        "cpr_n_qp_constraints": info.get("n_qp_constraints", np.nan),
        "cpr_n_cuts": info.get("n_cuts", np.nan),
        "cpr_max_working_set_size": info.get(
            "max_working_set_size", np.nan),
        "cpr_kkt_multiplier_tolerance": info.get(
            "kkt_multiplier_tolerance", np.nan),
        "cpr_separation_rounds": info.get("separation_rounds", np.nan),
        "cpr_oracle_calls": info.get("oracle_calls", np.nan),
        "cpr_full_feasibility_audit": info.get(
            "full_feasibility_audit", np.nan),
        "cpr_final_max_violation": (
            info["max_violation_per_round"][-1]
            if info.get("max_violation_per_round") else np.nan),
        "solver_status": info["status"],
        "solver_prim_res": info.get("prim_res", np.nan),
        "solver_dual_res": info.get("dual_res", np.nan),
        "solver_prim_limit": info.get("prim_limit", np.nan),
        "solver_dual_limit": info.get("dual_limit", np.nan),
        "solver_audit_source": info.get("audit_source", None),
        "osqp_status": (
            info["status"] if args.cpr_solver == "osqp" else None),
        "solver_ok": info.get("solver_ok", True),
        "osqp_prim_res": (
            info.get("prim_res", np.nan)
            if args.cpr_solver == "osqp" else np.nan),
        "osqp_dual_res": (
            info.get("dual_res", np.nan)
            if args.cpr_solver == "osqp" else np.nan),
        "osqp_prim_limit": (
            info.get("prim_limit", np.nan)
            if args.cpr_solver == "osqp" else np.nan),
        "osqp_dual_limit": (
            info.get("dual_limit", np.nan)
            if args.cpr_solver == "osqp" else np.nan),
        "strict_solver_check": args.strict_solver_check,
        "deployment_dtype": args.deployment_dtype,
        "recoverability_computed": not args.skip_recoverability,
        "config_id": config_id,
        "checkpoint_sha256": checkpoint_sha256,
        "data_cache_sha256": data_cache_sha256,
        "before_metrics_source": before_metrics_source,
    }
    print(f"\n[{method} {args.prob} d{args.deg} s{args.seed}] "
          f"regret {regret_before*100:.3f}%->{regret_after*100:.3f}% "
          f"({(regret_after-regret_before)*100:+.3f}pp) | "
          f"test MSE {mse_before:.3f}->{mse_after:.3f} "
          f"({100*(1-mse_after/max(mse_before,1e-12)):+.1f}%) | "
          f"train MSE {mse_train_before:.3f}->{mse_train_after:.3f} | "
          f"pres tr={pres_train:.3f} te={pres_test:.3f} beta={beta} "
          f"rho_rec={rho_rec:.3f} | {elapsed:.0f}s")

    os.makedirs(args.save_dir, exist_ok=True)
    if args.save_model:
        os.makedirs(os.path.dirname(mpath), exist_ok=True)
        pred_before_save = _predict(net1, xtr)
        torch.save(net1.state_dict(), mpath)
        reloaded_state = torch.load(mpath, map_location="cpu")
        reloaded_net = load_net(reloaded_state)
        pred_after_reload = _predict(reloaded_net, xtr)
        reload_delta = float(np.max(np.abs(pred_before_save - pred_after_reload)))
        reloaded_W, _ = head_params(reloaded_net)
        row["saved_model"] = repo_path(mpath)
        row["saved_head_dtype"] = str(reloaded_W.dtype)
        row["reload_prediction_max_abs_delta"] = reload_delta
        row["saved_model_sha256"] = _sha256_file(mpath)
        if args.deployment_dtype == "float64" and reloaded_W.dtype != np.float64:
            raise RuntimeError(
                f"Serialized corrected head lost float64 dtype: {reloaded_W.dtype}")
        if reload_delta != 0.0:
            raise RuntimeError(
                "Serialized model changed predictions after reload: "
                f"max_abs_delta={reload_delta:.3e}")
    else:
        row["saved_model"] = None
        row["saved_head_dtype"] = str(head_params(net1)[0].dtype)
        row["reload_prediction_max_abs_delta"] = np.nan
        row["saved_model_sha256"] = None

    result_frame = pd.DataFrame([row])
    result_frame.to_csv(fname, index=False)
    print(f"Saved {fname}")

    if args.artifact_mode == "versioned":
        result_frame.to_csv(compat_path, index=False)
        print(f"Saved {compat_path} (compatibility summary)")
        manifest = {
            "schema_version": 1,
            "config_id": config_id,
            "config": artifact_config,
            "source_checkpoint": repo_path(ckpt),
            "data_cache": repo_path(data["cache_path"]),
            "artifacts": {
                "result_csv": repo_path(fname),
                "compatibility_csv": repo_path(compat_path),
                "corrected_checkpoint": (repo_path(mpath)
                                         if args.save_model else None),
            },
            "result": _json_safe(row),
        }
        with open(manifest_path, "x" if not args.overwrite else "w") as f:
            json.dump(_json_safe(manifest), f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"Saved {manifest_path}")
    return row


def build_parser():
    ap = argparse.ArgumentParser(description="CPR post-hoc calibration (LP)")
    ap.add_argument("--prob", type=str, default="sp", choices=["sp", "ks"])
    ap.add_argument("--grid", type=int, nargs=2, default=[5, 5])
    ap.add_argument("--num_item", type=int, default=100)
    ap.add_argument("--n_train", type=int, default=1000)
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--feat_dim", type=int, default=5)
    ap.add_argument("--deg", type=int, default=8)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base_method", type=str, default="projection",
                    choices=["mse", "spo", "dbb", "pfyl", "projection", "lava"])
    ap.add_argument("--alpha", type=float, default=0.9,
                    help="base-anchored cone fraction (1=pure cone)")
    ap.add_argument("--lam", type=float, default=1e-3, help="ridge anchor weight")
    ap.add_argument("--n_cal", type=int, default=0,
                    help="calibration-set size (0 = full calibration split)")
    ap.add_argument("--cal_split", default="train",
                    choices=["train", "train_front", "train_back", "val"],
                    help="which instances the correction is fitted on. "
                         "'train' is the paper's setting; front/back are "
                         "disjoint halves of it and 'val' is a same-sized "
                         "split the training loss never used, for testing "
                         "whether reuse costs anything")
    ap.add_argument(
        "--eps", type=float, default=1e-6,
        help="CPR solver feasibility/optimality audit tolerance")
    ap.add_argument("--pres_samples", type=int, default=200,
                    help="samples for the preservation diagnostic (0=full; core "
                         "regret/MSE always use the full test set)")
    ap.add_argument("--threads", type=int, default=0,
                    help="Gurobi threads per solve (0 = auto/all cores)")
    ap.add_argument(
        "--full-qp-aux-ridge", type=float, default=1e-9,
        help="curvature placed on the full QP's multiplier block. The default "
             "keeps its Hessian nonsingular there; 0 solves Problem "
             "(cpr-program) literally, which is what a like-for-like "
             "comparison against the working set needs")
    ap.add_argument(
        "--cpr-solver", choices=["osqp", "gurobi"], default="osqp",
        help="convex QP backend for CPR; decision solves remain Gurobi")
    ap.add_argument(
        "--cpr-formulation",
        choices=["working-set", "full-qp"],
        default="working-set",
        help="KKT-pruned exact cut generation (default, faster) or the full "
             "auxiliary-variable QP")
    ap.add_argument(
        "--binary-separation", action="store_true",
        help="binary problems only: anchor and separate on the binary model "
             "rather than its LP relaxation, so the cuts describe the "
             "binary normal cone (weaker). Requires the working-set "
             "formulation; costs one MIP per sample per round.")
    ap.add_argument("--unconstrained", action="store_true",
                    help="ablation: ridge fine-tune without cone constraints (mseft)")
    ap.add_argument("--no_backtrack", action="store_true",
                    help="report the raw calibrated head (no decision-preservation backtrack)")
    ap.add_argument(
        "--no_polish", action="store_true",
        help="disable OSQP polish (ignored by the Gurobi CPR backend)")
    ap.add_argument("--strict_solver_check", dest="strict_solver_check",
                    action="store_true",
                    help="require successful status plus bounded residuals (default)")
    ap.add_argument("--no_strict_solver_check", dest="strict_solver_check",
                    action="store_false",
                    help="relax residual checks (legacy compatibility)")
    ap.add_argument("--deployment_dtype", choices=["float32", "float64"],
                    default="float64",
                    help="dtype of the corrected final head (backbone stays float32)")
    ap.add_argument("--skip_recoverability", dest="skip_recoverability",
                    action="store_true",
                    help="skip analysis-only recoverability diagnostics (default)")
    ap.add_argument("--compute_recoverability", dest="skip_recoverability",
                    action="store_false",
                    help="compute analysis-only per-sample SVD+NNLS diagnostics")
    ap.add_argument("--recompute_before_metrics", action="store_true",
                    help="ignore filename-matched baseline CSV and recompute test metrics")
    ap.add_argument("--model_dir", type=str, default="results/lp/models")
    ap.add_argument("--save_dir", type=str, default="results/lp")
    ap.add_argument(
        "--data-cache-dir", type=str, default=None,
        help="optional baseline LP cache directory (default: results/lp_data_cache)")
    ap.add_argument("--save_model", dest="save_model", action="store_true",
                    help="save and verify the corrected checkpoint (default)")
    ap.add_argument("--no_save_model", dest="save_model", action="store_false",
                    help="do not save the corrected checkpoint")
    ap.add_argument("--artifact_mode", choices=["legacy", "versioned"],
                    default="versioned",
                    help="legacy filenames or config-hashed CSV/model/manifest artifacts")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacement of an identical versioned artifact")
    ap.set_defaults(
        strict_solver_check=True,
        skip_recoverability=True,
        save_model=True,
    )
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
