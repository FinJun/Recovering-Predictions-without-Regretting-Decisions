import time

import numpy as np
import scipy.sparse as sp

from .calibrate import (
    _flatten_theta, _solve_sparse_qp, _unflatten_theta,
    _validate_hyperparameters)


def _as_decision(oracle_result, expected_dim):
    decision = oracle_result[0] if isinstance(oracle_result, tuple) \
        else oracle_result
    decision = np.asarray(decision, dtype=np.float64).reshape(-1)
    if decision.shape != (expected_dim,):
        raise ValueError(
            "separation oracle returned decision with shape "
            f"{decision.shape}, expected ({expected_dim},)")
    if not np.isfinite(decision).all():
        raise ValueError("separation oracle returned a non-finite decision")
    return decision


def _solve_working_set_master(
        P_theta, q_theta, theta0, chat0, base_decisions, sense,
        separation_oracle, predict, map_output, make_cut, *, active,
        alpha, eps_abs, eps_rel, max_iter, max_rounds, polish, verbose,
        strict_solver, eps_prim_inf, eps_dual_inf,
        allow_inaccurate_if_residual_ok,
        allow_max_iter_if_residual_ok, solver, solver_threads):
    started = time.perf_counter()
    theta0 = np.asarray(theta0, dtype=np.float64).reshape(-1)
    chat0 = np.asarray(chat0, dtype=np.float64)
    base_decisions = np.asarray(base_decisions, dtype=np.float64)
    n, _m = chat0.shape
    r = base_decisions.shape[1]
    p = len(theta0)
    P = sp.csc_matrix(P_theta, dtype=np.float64)
    q_theta = np.asarray(q_theta, dtype=np.float64).reshape(-1)
    if P.shape != (p, p) or q_theta.shape != (p,):
        raise ValueError("working-set objective dimensions disagree")
    if int(max_rounds) <= 0:
        raise ValueError("max_rounds must be positive")

    cut_rows = []
    cut_lower = []
    cut_key_list = []
    cut_keys = set()
    theta = theta0.copy()
    last_audit = {
        "backend": str(solver).lower(),
        "status": "not solved",
        "status_ok": False,
        "solver_ok": False,
    }
    last_objective = float("nan")
    cuts_per_round = []
    violations_per_round = []
    max_violation_per_round = []
    oracle_calls = 0
    qp_seconds = 0.0
    separation_seconds = 0.0
    converged = False
    stalled = False
    working_set_before_prune = []
    working_set_after_prune = []
    max_working_set_size = 0
    multiplier_tolerance = max(
        1e-10, 0.1 * max(float(eps_abs), float(eps_rel)))
    if str(solver).lower() != "osqp":
        raise ValueError("KKT working-set pruning currently requires OSQP")

    for round_index in range(int(max_rounds)):
        if cut_rows:
            A = sp.csc_matrix(np.vstack(cut_rows))
            lo = np.asarray(cut_lower, dtype=np.float64)
            up = np.full(len(cut_lower), np.inf, dtype=np.float64)
        else:
            A = sp.csc_matrix((1, p))
            lo = np.array([-np.inf])
            up = np.array([np.inf])

        qp_started = time.perf_counter()
        theta, last_audit, last_objective, master_dual = _solve_sparse_qp(
            P, q_theta, A, lo, up, p, theta0, solver=solver,
            strict=False, eps_abs=eps_abs, eps_rel=eps_rel,
            max_iter=max_iter, polish=polish, verbose=False,
            solver_threads=solver_threads, eps_prim_inf=eps_prim_inf,
            eps_dual_inf=eps_dual_inf,
            allow_inaccurate_if_residual_ok=allow_inaccurate_if_residual_ok,
            allow_max_iter_if_residual_ok=allow_max_iter_if_residual_ok,
            warm_start=theta, return_dual=True)
        qp_seconds += time.perf_counter() - qp_started
        if not (last_audit["finite_solution"] and last_audit["status_ok"]):
            break

        before_prune = len(cut_rows)
        if cut_rows:
            multiplier = np.maximum(-master_dual, 0.0)
            keep = multiplier > multiplier_tolerance
            cut_rows = [
                row for row, flag in zip(cut_rows, keep) if flag]
            cut_lower = [
                rhs for rhs, flag in zip(cut_lower, keep) if flag]
            cut_key_list = [
                key for key, flag in zip(cut_key_list, keep) if flag]
            cut_keys = set(cut_key_list)
        working_set_before_prune.append(int(before_prune))
        working_set_after_prune.append(int(len(cut_rows)))

        prediction = np.asarray(predict(theta), dtype=np.float64)
        if prediction.shape != chat0.shape:
            raise ValueError("working-set predictor returned incompatible shape")
        anchored_output = prediction - (1.0 - alpha) * chat0
        new_rows = []
        new_lower = []
        violations = 0
        max_violation = 0.0
        sep_started = time.perf_counter()
        for i in np.flatnonzero(active):
            z_candidate = _as_decision(
                separation_oracle(anchored_output[i]), r)
            oracle_calls += 1
            difference = z_candidate - base_decisions[i]
            internal_cost = np.asarray(
                map_output(anchored_output[i]), dtype=np.float64).reshape(-1)
            if internal_cost.shape != (r,):
                raise ValueError("objective map returned incompatible shape")
            signed_difference = sense * float(internal_cost @ difference)
            violation = max(0.0, -signed_difference)
            base_value = sense * float(
                internal_cost @ base_decisions[i])
            candidate_value = sense * float(internal_cost @ z_candidate)
            allowed = float(eps_abs) + float(eps_rel) * max(
                1.0, abs(base_value), abs(candidate_value))
            if violation <= allowed:
                continue

            violations += 1
            max_violation = max(max_violation, violation)
            key = (int(i), np.round(difference, decimals=12).tobytes())
            if key in cut_keys:
                continue
            raw_row, raw_rhs = make_cut(i, difference)
            raw_row = np.asarray(raw_row, dtype=np.float64).reshape(-1)
            raw_rhs = float(raw_rhs)
            if raw_row.shape != (p,):
                raise ValueError("generated cut has incompatible shape")
            row_scale = max(
                1.0, float(np.max(np.abs(raw_row))), abs(raw_rhs))
            new_rows.append(raw_row / row_scale)
            new_lower.append(raw_rhs / row_scale)
            cut_key_list.append(key)
            cut_keys.add(key)
        separation_seconds += time.perf_counter() - sep_started

        violations_per_round.append(int(violations))
        max_violation_per_round.append(float(max_violation))
        cuts_per_round.append(len(new_rows))
        if verbose:
            print(
                f"[CPR working-set] round={round_index + 1} "
                f"cuts={len(cut_rows)} violations={violations} "
                f"new={len(new_rows)} max={max_violation:.3e}",
                flush=True)
        if violations == 0:
            converged = True
            break
        if not new_rows:
            stalled = True
            break
        cut_rows.extend(new_rows)
        cut_lower.extend(new_lower)
        max_working_set_size = max(max_working_set_size, len(cut_rows))

    solver_ok = bool(
        last_audit.get("finite_solution", False)
        and last_audit.get("status_ok", False)
        and (not strict_solver or last_audit.get("residual_ok", False))
        and converged)
    last_audit["solver_ok"] = solver_ok
    last_audit["strict_solver_check"] = bool(strict_solver)
    if not solver_ok:
        theta = theta0.copy()
    info = dict(last_audit)
    implementation_seconds = float(time.perf_counter() - started)
    info.update({
        "solver_ok": solver_ok,
        "formulation": "working_set",
        "obj": float(last_objective),
        "n_aux": 0,
        "n_active": int(active.sum()),
        "n_parameters": int(p),
        "n_qp_variables": int(p),
        "n_qp_constraints": int(len(cut_rows)),
        "qp_hessian_nnz": int(P.nnz),
        "qp_constraint_nnz": int(sum(
            np.count_nonzero(row) for row in cut_rows)),
        "n_cuts": int(len(cut_rows)),
        "max_working_set_size": int(max_working_set_size),
        "working_set_before_prune": working_set_before_prune,
        "working_set_after_prune": working_set_after_prune,
        "kkt_multiplier_tolerance": float(multiplier_tolerance),
        "separation_rounds": int(len(violations_per_round)),
        "oracle_calls": int(oracle_calls),
        "cuts_per_round": cuts_per_round,
        "violations_per_round": violations_per_round,
        "max_violation_per_round": max_violation_per_round,
        "full_feasibility_audit": bool(converged),
        "constraint_generation_stalled": bool(stalled),
        "max_rounds": int(max_rounds),
        "qp_seconds": float(qp_seconds),
        "separation_seconds": float(separation_seconds),
        "constraint_generation_seconds": implementation_seconds,
    })
    return theta, info


def _batched_mapped_objective(
        design, true_cost, theta0, lam, batch_size):
    n, _m, p = design.shape
    gram = np.zeros((p, p), dtype=np.float64)
    linear = np.zeros(p, dtype=np.float64)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        block_design = design[start:stop]
        block_cost = true_cost[start:stop]
        gram += np.einsum(
            "nmp,nmq->pq", block_design, block_design, optimize=True)
        linear += np.einsum(
            "nmp,nm->p", block_design, block_cost, optimize=True)
    return gram / n + lam * np.eye(p), -linear / n - lam * theta0


def calibrate_affine_mapped_working_set(
        design, C_true, chat0, base_decisions, theta0, sense,
        separation_oracle, *, objective_map=None, alpha=0.9, lam=1e-3,
        active=None, objective_batch_size=128, eps_abs=1e-6,
        eps_rel=1e-6, max_iter=20000, max_rounds=500, polish=True,
        verbose=False, strict_solver=True, eps_prim_inf=None,
        eps_dual_inf=None, allow_inaccurate_if_residual_ok=False,
        allow_max_iter_if_residual_ok=False, solver="osqp",
        solver_threads=0):
    started = time.perf_counter()
    design = np.asarray(design, dtype=np.float64)
    C_true = np.asarray(C_true, dtype=np.float64)
    chat0 = np.asarray(chat0, dtype=np.float64)
    base_decisions = np.asarray(base_decisions, dtype=np.float64)
    theta0 = np.asarray(theta0, dtype=np.float64).reshape(-1)
    _validate_hyperparameters(alpha, lam)
    if design.ndim != 3:
        raise ValueError("design must have shape (n, m, p)")
    n, m, p = design.shape
    if n <= 0:
        raise ValueError("working-set calibration requires at least one sample")
    if C_true.shape != (n, m) or chat0.shape != (n, m):
        raise ValueError("C_true and chat0 must both have shape (n, m)")
    if theta0.shape != (p,):
        raise ValueError("theta0 must have shape (p,)")
    if objective_map is None:
        objective_map = np.eye(m, dtype=np.float64)
    objective_map = np.asarray(objective_map, dtype=np.float64)
    if objective_map.ndim != 2 or objective_map.shape[1] != m:
        raise ValueError("objective_map must have shape (r, m)")
    r = objective_map.shape[0]
    if base_decisions.shape != (n, r):
        raise ValueError("base_decisions must have shape (n, r)")
    if int(sense) not in (-1, 1):
        raise ValueError("sense must be +1 (minimize) or -1 (maximize)")
    sense = int(sense)
    if active is None:
        active = np.ones(n, dtype=bool)
    else:
        active = np.asarray(active, dtype=bool)
        if active.shape != (n,):
            raise ValueError("active must have shape (n,)")
    objective_batch_size = max(1, int(objective_batch_size))
    P_theta, q_theta = _batched_mapped_objective(
        design, C_true, theta0, lam, objective_batch_size)

    def predict(theta):
        return np.einsum("nmp,p->nm", design, theta, optimize=True)

    def map_output(output):
        return objective_map @ output

    def make_cut(i, difference):
        row = sense * (difference @ objective_map @ design[i])
        rhs = (1.0 - alpha) * sense * float(
            difference @ objective_map @ chat0[i])
        return row, rhs

    theta, info = _solve_working_set_master(
        P_theta, q_theta, theta0, chat0, base_decisions, sense,
        separation_oracle, predict, map_output, make_cut, active=active,
        alpha=alpha, eps_abs=eps_abs, eps_rel=eps_rel,
        max_iter=max_iter, max_rounds=max_rounds, polish=polish,
        verbose=verbose, strict_solver=strict_solver,
        eps_prim_inf=eps_prim_inf, eps_dual_inf=eps_dual_inf,
        allow_inaccurate_if_residual_ok=allow_inaccurate_if_residual_ok,
        allow_max_iter_if_residual_ok=allow_max_iter_if_residual_ok,
        solver=solver, solver_threads=solver_threads)
    prediction = predict(theta)
    base_prediction = predict(theta0)
    implementation_seconds = float(time.perf_counter() - started)
    info.update({
        "prediction_dim": int(m),
        "objective_dim": int(r),
        "prediction_objective": float(
            0.5 * np.sum((prediction - C_true) ** 2) / n
            + 0.5 * lam * np.sum((theta - theta0) ** 2)),
        "base_prediction_objective": float(
            0.5 * np.sum((base_prediction - C_true) ** 2) / n),
        "objective_batch_size": objective_batch_size,
        "objective_batches": int(
            (n + objective_batch_size - 1) // objective_batch_size),
        "working_set_seconds": implementation_seconds,
    })
    return theta, info


def calibrate_head_working_set(
        X, C_true, chat0, base_decisions, W0, b0, sense,
        separation_oracle, *, alpha=0.9, lam=1e-3, active=None,
        objective_batch_size=128, eps_abs=1e-6, eps_rel=1e-6,
        max_iter=20000, max_rounds=500, polish=True, verbose=False,
        strict_solver=True, eps_prim_inf=None, eps_dual_inf=None,
        allow_inaccurate_if_residual_ok=False,
        allow_max_iter_if_residual_ok=False, solver="osqp",
        solver_threads=0):
    started = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    C_true = np.asarray(C_true, dtype=np.float64)
    chat0 = np.asarray(chat0, dtype=np.float64)
    base_decisions = np.asarray(base_decisions, dtype=np.float64)
    W0 = np.asarray(W0, dtype=np.float64)
    b0 = np.asarray(b0, dtype=np.float64)
    _validate_hyperparameters(alpha, lam)
    if X.ndim != 2:
        raise ValueError("X must have shape (n, d)")
    n, d = X.shape
    if n <= 0:
        raise ValueError("working-set calibration requires at least one sample")
    if C_true.ndim != 2:
        raise ValueError("C_true must have shape (n, m)")
    m = C_true.shape[1]
    if C_true.shape != (n, m) or chat0.shape != (n, m):
        raise ValueError("C_true and chat0 must both have shape (n, m)")
    if W0.shape != (m, d) or b0.shape != (m,):
        raise ValueError("W0 and b0 dimensions disagree with X/C_true")
    if base_decisions.shape != (n, m):
        raise ValueError("base_decisions must have shape (n, m)")
    if int(sense) not in (-1, 1):
        raise ValueError("sense must be +1 (minimize) or -1 (maximize)")
    sense = int(sense)
    if active is None:
        active = np.ones(n, dtype=bool)
    else:
        active = np.asarray(active, dtype=bool)
        if active.shape != (n,):
            raise ValueError("active must have shape (n,)")
    objective_batch_size = max(1, int(objective_batch_size))

    H = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    head_width = d + 1
    theta0 = _flatten_theta(W0, b0)
    gram = np.zeros((head_width, head_width), dtype=np.float64)
    cross = np.zeros((m, head_width), dtype=np.float64)
    for start in range(0, n, objective_batch_size):
        stop = min(start + objective_batch_size, n)
        gram += H[start:stop].T @ H[start:stop]
        cross += C_true[start:stop].T @ H[start:stop]
    block = gram / n + lam * np.eye(head_width)
    P_theta = sp.block_diag([block] * m, format="csc")
    q_theta = (-cross / n - lam * theta0.reshape(
        m, head_width)).reshape(-1)

    def predict(theta):
        return H @ theta.reshape(m, head_width).T

    def map_output(output):
        return output

    def make_cut(i, difference):
        row = sense * np.kron(difference, H[i])
        rhs = (1.0 - alpha) * sense * float(
            difference @ chat0[i])
        return row, rhs

    theta, info = _solve_working_set_master(
        P_theta, q_theta, theta0, chat0, base_decisions, sense,
        separation_oracle, predict, map_output, make_cut, active=active,
        alpha=alpha, eps_abs=eps_abs, eps_rel=eps_rel,
        max_iter=max_iter, max_rounds=max_rounds, polish=polish,
        verbose=verbose, strict_solver=strict_solver,
        eps_prim_inf=eps_prim_inf, eps_dual_inf=eps_dual_inf,
        allow_inaccurate_if_residual_ok=allow_inaccurate_if_residual_ok,
        allow_max_iter_if_residual_ok=allow_max_iter_if_residual_ok,
        solver=solver, solver_threads=solver_threads)
    prediction = predict(theta)
    base_prediction = predict(theta0)
    implementation_seconds = float(time.perf_counter() - started)
    info.update({
        "prediction_dim": int(m),
        "objective_dim": int(m),
        "prediction_objective": float(
            0.5 * np.sum((prediction - C_true) ** 2) / n
            + 0.5 * lam * np.sum((theta - theta0) ** 2)),
        "base_prediction_objective": float(
            0.5 * np.sum((base_prediction - C_true) ** 2) / n),
        "objective_batch_size": objective_batch_size,
        "objective_batches": int(
            (n + objective_batch_size - 1) // objective_batch_size),
        "working_set_seconds": implementation_seconds,
    })
    W, b = _unflatten_theta(theta, m, d)
    return W, b, info
