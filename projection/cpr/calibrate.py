import numpy as np
import osqp
import scipy.sparse as sp


def _validate_hyperparameters(alpha, lam):
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if lam < 0.0:
        raise ValueError("lam must be nonnegative")


def _flatten_theta(W, b):
    m, d = W.shape
    th = np.empty(m * (d + 1))
    for r in range(m):
        th[r * (d + 1):r * (d + 1) + d] = W[r]
        th[r * (d + 1) + d] = b[r]
    return th


def _unflatten_theta(th, m, d):
    W = np.empty((m, d)); b = np.empty(m)
    p = d + 1
    for r in range(m):
        W[r] = th[r * p:r * p + d]
        b[r] = th[r * p + d]
    return W, b


def _kkt_audit(P, q, A, lo, up, x, y, eps_abs, eps_rel):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    lo = np.asarray(lo, dtype=np.float64).reshape(-1)
    up = np.asarray(up, dtype=np.float64).reshape(-1)

    ax = np.asarray(A @ x, dtype=np.float64).reshape(-1)
    z = np.clip(ax, lo, up)
    prim_res = _primal_residual(A, lo, up, x)
    prim_limit = float(eps_abs) + float(eps_rel) * max(
        _inf_norm(ax), _inf_norm(z))

    px = np.asarray(P @ x, dtype=np.float64).reshape(-1)
    if y is None:
        return dict(prim_res=prim_res, dual_res=np.nan,
                    prim_limit=prim_limit, dual_limit=np.nan,
                    residual_ok=False, audit_source="incomplete")
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    aty = np.asarray(A.T @ y, dtype=np.float64).reshape(-1)
    dual_res = _inf_norm(px + q + aty)
    dual_limit = float(eps_abs) + float(eps_rel) * max(
        _inf_norm(px), _inf_norm(aty), _inf_norm(q))

    residual_ok = bool(
        np.isfinite(prim_res) and np.isfinite(dual_res)
        and prim_res <= prim_limit and dual_res <= dual_limit)
    return dict(prim_res=prim_res, dual_res=dual_res,
                prim_limit=prim_limit, dual_limit=dual_limit,
                residual_ok=residual_ok, audit_source="recomputed")


def _inf_norm(v):
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    return float(np.max(np.abs(v))) if v.size else 0.0


def _osqp_solution(
        res, n_theta, th0, *, strict, eps_abs, eps_rel,
        allow_inaccurate_if_residual_ok=False,
        allow_max_iter_if_residual_ok=False, problem=None):
    status = str(getattr(res.info, "status", "unknown"))
    normalized_status = status.lower()
    solved = normalized_status == "solved"
    degraded_allowed = (
        (normalized_status == "solved inaccurate"
            and allow_inaccurate_if_residual_ok)
        or (normalized_status == "maximum iterations reached"
            and allow_max_iter_if_residual_ok)
    )
    status_ok = solved or degraded_allowed
    x = getattr(res, "x", None)
    finite_x = x is not None and len(x) >= n_theta \
        and bool(np.all(np.isfinite(np.asarray(x[:n_theta]))))

    reported_prim = getattr(res.info, "prim_res", getattr(res.info, "pri_res", np.nan))
    reported_dual = getattr(res.info, "dual_res", getattr(res.info, "dua_res", np.nan))
    reported_prim = float(reported_prim) if reported_prim is not None else np.nan
    reported_dual = float(reported_dual) if reported_dual is not None else np.nan
    legacy_limit = 10.0 * max(float(eps_abs), float(eps_rel), 1e-12)

    if problem is not None and finite_x:
        P, q, A, lo, up, y = problem
        kkt = _kkt_audit(P, q, A, lo, up, np.asarray(x).reshape(-1), y,
                         eps_abs, eps_rel)
        prim_res, dual_res = kkt["prim_res"], kkt["dual_res"]
        prim_limit, dual_limit = kkt["prim_limit"], kkt["dual_limit"]
        residual_ok = kkt["residual_ok"]
        audit_source = kkt["audit_source"]
    else:
        prim_res, dual_res = reported_prim, reported_dual
        prim_limit = dual_limit = legacy_limit
        residual_ok = bool(
            np.isfinite(prim_res) and np.isfinite(dual_res)
            and prim_res <= legacy_limit and dual_res <= legacy_limit)
        audit_source = "solver_reported"

    solver_ok = bool(finite_x and status_ok and (not strict or residual_ok))
    theta = np.asarray(x[:n_theta]).copy() if solver_ok else th0.copy()
    return theta, dict(
        status=status, status_ok=bool(status_ok), solver_ok=solver_ok,
        finite_solution=bool(finite_x), prim_res=prim_res, dual_res=dual_res,
        prim_limit=prim_limit, dual_limit=dual_limit,
        residual_ok=residual_ok, audit_source=audit_source,
        reported_prim_res=reported_prim, reported_dual_res=reported_dual,
        legacy_residual_limit=legacy_limit,
        strict_solver_check=bool(strict),
        inaccurate_status_allowed=bool(allow_inaccurate_if_residual_ok),
        max_iter_status_allowed=bool(allow_max_iter_if_residual_ok),
        accepted_inaccurate_status=bool(
            solver_ok and normalized_status == "solved inaccurate"),
        accepted_max_iter_status=bool(
            solver_ok and normalized_status == "maximum iterations reached"))


def _primal_residual(A, lo, up, x):
    ax = np.asarray(A @ x, dtype=np.float64).reshape(-1)
    finite_lo = np.isfinite(lo)
    finite_up = np.isfinite(up)
    lo_violation = (
        float(np.max(np.maximum(np.asarray(lo)[finite_lo] - ax[finite_lo], 0.0)))
        if finite_lo.any() else 0.0)
    up_violation = (
        float(np.max(np.maximum(ax[finite_up] - np.asarray(up)[finite_up], 0.0)))
        if finite_up.any() else 0.0)
    return max(lo_violation, up_violation)


def _gurobi_qp_solution(
        P, q, A, lo, up, n_theta, th0, *, strict, eps_abs, eps_rel,
        verbose=False, threads=0, warm_start=None):
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise RuntimeError(
            "cpr_solver='gurobi' requires the optional gurobipy package") from exc

    P = sp.csc_matrix(P, dtype=np.float64)
    A = sp.csr_matrix(A, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    lo = np.asarray(lo, dtype=np.float64).reshape(-1)
    up = np.asarray(up, dtype=np.float64).reshape(-1)
    if P.shape != (len(q), len(q)) or A.shape != (len(lo), len(q)) \
            or up.shape != lo.shape:
        raise ValueError("incompatible sparse QP dimensions")

    model = gp.Model("cpr_qp")
    model.Params.OutputFlag = int(bool(verbose))
    if int(threads) > 0:
        model.Params.Threads = int(threads)
    model.Params.FeasibilityTol = 1e-9
    model.Params.OptimalityTol = 1e-9
    model.Params.BarConvTol = 1e-10
    model.Params.NumericFocus = 2

    xvar = model.addMVar(len(q), lb=-GRB.INFINITY, name="cpr")
    if warm_start is not None:
        warm_start = np.asarray(warm_start, dtype=np.float64).reshape(-1)
        if warm_start.shape == (len(q),) and np.isfinite(warm_start).all():
            xvar.Start = warm_start
    model.setMObjective(
        0.5 * P, q, 0.0, xvar, xvar, xvar, GRB.MINIMIZE)

    finite_lo = np.isfinite(lo)
    finite_up = np.isfinite(up)
    equality = finite_lo & finite_up & (lo == up)
    lower = finite_lo & ~equality
    upper = finite_up & ~equality
    dual_blocks = []
    if equality.any():
        block = A[equality]
        constr = model.addMConstr(block, xvar, "=", lo[equality], name="eq")
        dual_blocks.append((block, constr))
    if lower.any():
        block = A[lower]
        constr = model.addMConstr(block, xvar, ">", lo[lower], name="lower")
        dual_blocks.append((block, constr))
    if upper.any():
        block = A[upper]
        constr = model.addMConstr(block, xvar, "<", up[upper], name="upper")
        dual_blocks.append((block, constr))

    try:
        model.optimize()
    except gp.GurobiError as exc:
        model.dispose()
        raise RuntimeError(f"Gurobi failed while solving the CPR QP: {exc}") from exc

    status_names = {}
    for attr, label in (
            ("LOADED", "loaded"),
            ("OPTIMAL", "optimal"),
            ("INFEASIBLE", "infeasible"),
            ("INF_OR_UNBD", "infeasible or unbounded"),
            ("UNBOUNDED", "unbounded"),
            ("CUTOFF", "cutoff"),
            ("ITERATION_LIMIT", "iteration limit"),
            ("NODE_LIMIT", "node limit"),
            ("TIME_LIMIT", "time limit"),
            ("SOLUTION_LIMIT", "solution limit"),
            ("INTERRUPTED", "interrupted"),
            ("NUMERIC", "numeric"),
            ("SUBOPTIMAL", "suboptimal"),
            ("USER_OBJ_LIMIT", "user objective limit"),
            ("WORK_LIMIT", "work limit"),
            ("MEM_LIMIT", "memory limit")):
        code = getattr(GRB, attr, None)
        if code is not None:
            status_names[int(code)] = label
    status_code = int(model.Status)
    status = status_names.get(status_code, f"status {status_code}")
    status_ok = status_code == GRB.OPTIMAL

    candidate = None
    if model.SolCount > 0:
        candidate = np.asarray(xvar.X, dtype=np.float64).reshape(-1)
    finite_x = candidate is not None and len(candidate) >= n_theta \
        and bool(np.all(np.isfinite(candidate)))
    residual_limit = 10.0 * max(float(eps_abs), float(eps_rel), 1e-12)
    prim_res = _primal_residual(A, lo, up, candidate) if finite_x else np.nan

    dual_res = np.nan
    if finite_x and status_ok:
        dual_term = np.zeros(len(q), dtype=np.float64)
        try:
            for block, constr in dual_blocks:
                dual_term += np.asarray(
                    block.T @ np.asarray(constr.Pi, dtype=np.float64)
                ).reshape(-1)
            dual_res = float(np.max(np.abs(P @ candidate + q - dual_term)))
        except (AttributeError, gp.GurobiError):
            dual_res = np.nan
    residual_ok = bool(
        np.isfinite(prim_res) and np.isfinite(dual_res)
        and prim_res <= residual_limit and dual_res <= residual_limit)
    solver_ok = bool(finite_x and status_ok)
    theta = candidate[:n_theta].copy() if solver_ok else th0.copy()
    objective = (
        float(model.ObjVal) if model.SolCount > 0 else float("nan"))
    audit = {
        "backend": "gurobi",
        "status": status,
        "status_code": status_code,
        "status_ok": bool(status_ok),
        "solver_ok": solver_ok,
        "finite_solution": bool(finite_x),
        "prim_res": float(prim_res),
        "dual_res": float(dual_res),
        "prim_limit": residual_limit,
        "dual_limit": residual_limit,
        "residual_ok": residual_ok,
        "audit_source": "recomputed",
        "strict_solver_check": bool(strict),
        "runtime": float(model.Runtime),
        "iterations": float(model.IterCount),
        "threads": int(threads),
        "inaccurate_status_allowed": False,
        "max_iter_status_allowed": False,
        "accepted_inaccurate_status": False,
        "accepted_max_iter_status": False,
    }
    model.dispose()
    return theta, audit, objective


def _solve_sparse_qp(
        P, q, A, lo, up, n_theta, th0, *, solver, strict,
        eps_abs, eps_rel, max_iter, polish, verbose, solver_threads=0,
        eps_prim_inf=None, eps_dual_inf=None,
        allow_inaccurate_if_residual_ok=False,
        allow_max_iter_if_residual_ok=False, warm_start=None,
        return_dual=False):
    solver = str(solver).lower()
    if solver == "gurobi":
        if return_dual:
            raise ValueError(
                "dual-vector return is currently supported only for OSQP")
        return _gurobi_qp_solution(
            P, q, A, lo, up, n_theta, th0, strict=strict,
            eps_abs=eps_abs, eps_rel=eps_rel, verbose=verbose,
            threads=solver_threads, warm_start=warm_start)
    if solver != "osqp":
        raise ValueError("solver must be 'osqp' or 'gurobi'")

    prob = osqp.OSQP()
    setup_kw = dict(P=P, q=q, A=A, l=lo, u=up, verbose=verbose,
                    eps_abs=eps_abs, eps_rel=eps_rel, max_iter=max_iter)
    if eps_prim_inf is not None:
        setup_kw["eps_prim_inf"] = float(eps_prim_inf)
    if eps_dual_inf is not None:
        setup_kw["eps_dual_inf"] = float(eps_dual_inf)
    try:
        prob.setup(polishing=polish, **setup_kw)
    except TypeError:
        prob.setup(polish=polish, **setup_kw)
    if warm_start is not None:
        warm_start = np.asarray(warm_start, dtype=np.float64).reshape(-1)
        if warm_start.shape == (len(q),) and np.isfinite(warm_start).all():
            prob.warm_start(x=warm_start)
    res = prob.solve()
    theta, audit = _osqp_solution(
        res, n_theta, th0, strict=strict,
        eps_abs=eps_abs, eps_rel=eps_rel,
        allow_inaccurate_if_residual_ok=allow_inaccurate_if_residual_ok,
        allow_max_iter_if_residual_ok=allow_max_iter_if_residual_ok,
        problem=(P, q, A, lo, up, getattr(res, "y", None)))
    audit["backend"] = "osqp"
    audit["runtime"] = float(getattr(res.info, "run_time", np.nan))
    audit["iterations"] = int(getattr(res.info, "iter", 0))
    output = (theta, audit, float(res.info.obj_val))
    if return_dual:
        return (*output, np.asarray(res.y, dtype=np.float64))
    return output


def calibrate_head(X, C_true, chat0, cones, W0, b0, sense, *,
                   alpha=0.9, lam=1e-3, active=None,
                   eps_abs=1e-6, eps_rel=1e-6, max_iter=20000, polish=True,
                   verbose=False, strict_solver=True, solver="osqp",
                   solver_threads=0, aux_ridge=1e-9):
    X = np.asarray(X, dtype=np.float64)
    _validate_hyperparameters(alpha, lam)
    C_true = np.asarray(C_true, dtype=np.float64)
    chat0 = np.asarray(chat0, dtype=np.float64)
    n, d = X.shape
    m = C_true.shape[1]
    p = d + 1
    n_theta = m * p
    if active is None:
        active = np.ones(n, dtype=bool)

    th0 = _flatten_theta(np.asarray(W0), np.asarray(b0))
    H = np.hstack([X, np.ones((n, 1))])

    HtH = H.T @ H
    theta_blocks = [(1.0 / n) * HtH + lam * np.eye(p) for _ in range(m)]

    ks = [cones[i][0].shape[1] if active[i] else 0 for i in range(n)]
    tot_aux = int(sum(ks))
    offs = np.cumsum([0] + ks)

    if tot_aux > 0 and aux_ridge > 0:
        P = sp.block_diag(theta_blocks + [aux_ridge * sp.eye(tot_aux)],
                          format='csc')
    elif tot_aux > 0:
        P = sp.block_diag(theta_blocks + [sp.csc_matrix((tot_aux, tot_aux))],
                          format='csc')
    else:
        P = sp.block_diag(theta_blocks, format='csc')
    q = np.zeros(n_theta + tot_aux)
    for r in range(m):
        q[r * p:(r + 1) * p] = -(1.0 / n) * (H.T @ C_true[:, r]) - lam * th0[r * p:(r + 1) * p]

    eq_phi_rows, eq_negG_blocks, rhs_rows = [], [], []
    nonneg_global = []
    for i in range(n):
        if not active[i]:
            continue
        Phi_i = sp.kron(sp.eye(m), H[i][None, :])
        eq_phi_rows.append(sense * Phi_i)
        G_i, nn_i = cones[i]
        eq_negG_blocks.append(sp.csr_matrix(-G_i))
        rhs_rows.append((1 - alpha) * sense * chat0[i])
        nonneg_global.append(np.where(nn_i)[0])

    if eq_phi_rows:
        Phi = sp.vstack(eq_phi_rows, format='csr')
        NegG = sp.block_diag(eq_negG_blocks, format='csr')
        A_eq = sp.hstack([Phi, NegG], format='csr')
        rhs = np.concatenate(rhs_rows)

        active_idx = np.where(active)[0]
        nn_global = np.concatenate(
            [nonneg_global[j] + offs[active_idx[j]] for j in range(len(active_idx))]
        ).astype(int) if nonneg_global else np.zeros(0, dtype=int)
        n_nn = len(nn_global)
        A_ineq = sp.csr_matrix(
            (np.ones(n_nn), (np.arange(n_nn), n_theta + nn_global)),
            shape=(n_nn, n_theta + tot_aux))
        A = sp.vstack([A_eq, A_ineq], format='csc')
        lo = np.concatenate([rhs, np.zeros(n_nn)])
        up = np.concatenate([rhs, np.full(n_nn, np.inf)])
    else:
        A = sp.csc_matrix((1, n_theta + tot_aux))
        lo = np.array([-np.inf]); up = np.array([np.inf])

    th, audit, objective = _solve_sparse_qp(
        P, q, A, lo, up, n_theta, th0, solver=solver,
        strict=strict_solver, eps_abs=eps_abs, eps_rel=eps_rel,
        max_iter=max_iter, polish=polish, verbose=verbose,
        solver_threads=solver_threads)
    W, b = _unflatten_theta(th, m, d)
    info = dict(**audit, obj=objective, n_aux=tot_aux,
                n_active=int(active.sum()),
                n_qp_variables=int(P.shape[0]),
                n_qp_constraints=int(A.shape[0]),
                qp_hessian_nnz=int(P.nnz),
                qp_constraint_nnz=int(A.nnz))
    return W, b, info


def calibrate_head_eliminated(X, C_true, chat0, cone_reps, W0, b0, sense, *,
                              alpha=0.9, lam=1e-3, active=None,
                              eps_abs=1e-6, eps_rel=1e-6, max_iter=20000,
                              polish=True, verbose=False, strict_solver=True,
                              solver="osqp", solver_threads=0):
    X = np.asarray(X, dtype=np.float64)
    _validate_hyperparameters(alpha, lam)
    C_true = np.asarray(C_true, dtype=np.float64)
    chat0 = np.asarray(chat0, dtype=np.float64)
    n, d = X.shape
    m = C_true.shape[1]
    p = d + 1
    n_theta = m * p
    if active is None:
        active = np.ones(n, dtype=bool)

    th0 = _flatten_theta(np.asarray(W0), np.asarray(b0))
    H = np.hstack([X, np.ones((n, 1))])

    gs = [cone_reps[i][0].shape[1] if active[i] else 0 for i in range(n)]
    tot_eta = int(sum(gs))
    offs = np.cumsum([0] + gs)

    HtH = H.T @ H
    theta_blocks = [(1.0 / n) * HtH + lam * np.eye(p) for _ in range(m)]
    P = sp.block_diag(theta_blocks + ([1e-9 * sp.eye(tot_eta)] if tot_eta else []),
                      format='csc')
    q = np.zeros(n_theta + tot_eta)
    for r in range(m):
        q[r * p:(r + 1) * p] = -(1.0 / n) * (H.T @ C_true[:, r]) - lam * th0[r * p:(r + 1) * p]

    rows_A, lo_list, up_list = [], [], []
    eta_nn_rows = []
    for i in range(n):
        if not active[i]:
            continue
        E, e_nn, bsign = cone_reps[i]
        rhs_i = (1 - alpha) * sense * chat0[i]
        Phi_i = sense * sp.kron(sp.eye(m), H[i][None, :])
        negE = sp.csr_matrix(-E) if E.shape[1] else sp.csr_matrix((m, 0))
        keep = bsign != 2
        if keep.any():
            block_theta = Phi_i.tocsr()[keep]
            block_eta = negE.tocsr()[keep] if E.shape[1] else sp.csr_matrix((int(keep.sum()), 0))
            left = sp.csr_matrix((int(keep.sum()), offs[i]))
            right = sp.csr_matrix((int(keep.sum()), tot_eta - offs[i] - gs[i]))
            eta_full = sp.hstack([left, block_eta, right], format='csr') if tot_eta \
                else sp.csr_matrix((int(keep.sum()), 0))
            rows_A.append(sp.hstack([block_theta, eta_full], format='csr'))
            bs = bsign[keep]; r_k = rhs_i[keep]
            lo = np.where(bs == +1, r_k, np.where(bs == -1, -np.inf, r_k))
            up = np.where(bs == -1, r_k, np.where(bs == +1, np.inf, r_k))
            lo_list.append(lo); up_list.append(up)
        nn_idx = np.where(e_nn)[0]
        for k in nn_idx:
            eta_nn_rows.append(offs[i] + k)

    if rows_A:
        A_res = sp.vstack(rows_A, format='csr')
        lo = np.concatenate(lo_list); up = np.concatenate(up_list)
        if eta_nn_rows:
            r_nn = np.arange(len(eta_nn_rows))
            A_nn = sp.csr_matrix((np.ones(len(eta_nn_rows)),
                                  (r_nn, n_theta + np.asarray(eta_nn_rows))),
                                 shape=(len(eta_nn_rows), n_theta + tot_eta))
            A = sp.vstack([A_res, A_nn], format='csc')
            lo = np.concatenate([lo, np.zeros(len(eta_nn_rows))])
            up = np.concatenate([up, np.full(len(eta_nn_rows), np.inf)])
        else:
            A = A_res.tocsc()
    else:
        A = sp.csc_matrix((1, n_theta + tot_eta)); lo = np.array([-np.inf]); up = np.array([np.inf])

    th, audit, objective = _solve_sparse_qp(
        P, q, A, lo, up, n_theta, th0, solver=solver,
        strict=strict_solver, eps_abs=eps_abs, eps_rel=eps_rel,
        max_iter=max_iter, polish=polish, verbose=verbose,
        solver_threads=solver_threads)
    W, b = _unflatten_theta(th, m, d)
    info = dict(**audit, obj=objective, n_aux=tot_eta,
                n_active=int(active.sum()),
                n_qp_variables=int(P.shape[0]),
                n_qp_constraints=int(A.shape[0]),
                qp_hessian_nnz=int(P.nnz),
                qp_constraint_nnz=int(A.nnz))
    return W, b, info


def calibrate_affine_mapped_eliminated(
        design, C_true, chat0, cone_reps, theta0, sense, *, objective_map=None,
        alpha=0.9, lam=1e-3, active=None, eps_abs=1e-6, eps_rel=1e-6,
        max_iter=20000, polish=True, verbose=False, strict_solver=True,
        eps_prim_inf=None, eps_dual_inf=None,
        allow_inaccurate_if_residual_ok=False,
        allow_max_iter_if_residual_ok=False, solver="osqp",
        solver_threads=0):
    design = np.asarray(design, dtype=np.float64)
    _validate_hyperparameters(alpha, lam)
    C_true = np.asarray(C_true, dtype=np.float64)
    chat0 = np.asarray(chat0, dtype=np.float64)
    theta0 = np.asarray(theta0, dtype=np.float64).reshape(-1)
    if design.ndim != 3:
        raise ValueError("design must have shape (n, m, p)")
    n, m, p = design.shape
    if C_true.shape != (n, m) or chat0.shape != (n, m):
        raise ValueError("C_true and chat0 must both have shape (n, m)")
    if theta0.shape != (p,):
        raise ValueError("theta0 must have shape (p,)")
    if len(cone_reps) != n:
        raise ValueError("cone_reps must contain one representation per sample")

    if objective_map is None:
        objective_map = np.eye(m, dtype=np.float64)
    objective_map = np.asarray(objective_map, dtype=np.float64)
    if objective_map.ndim != 2 or objective_map.shape[1] != m:
        raise ValueError("objective_map must have shape (r, m)")
    r = objective_map.shape[0]

    if active is None:
        active = np.ones(n, dtype=bool)
    else:
        active = np.asarray(active, dtype=bool)
        if active.shape != (n,):
            raise ValueError("active must have shape (n,)")

    gs = [cone_reps[i][0].shape[1] if active[i] else 0 for i in range(n)]
    tot_eta = int(sum(gs))
    offs = np.cumsum([0] + gs)

    P_theta = sum(Phi.T @ Phi for Phi in design) / n + lam * np.eye(p)
    P_blocks = [sp.csc_matrix(P_theta)]
    if tot_eta:
        P_blocks.append(1e-9 * sp.eye(tot_eta, format="csc"))
    P = sp.block_diag(P_blocks, format="csc")
    q = np.zeros(p + tot_eta)
    q[:p] = -sum(design[i].T @ C_true[i] for i in range(n)) / n \
            - lam * theta0

    rows_A, lo_list, up_list = [], [], []
    eta_nn_rows = []
    for i in range(n):
        if not active[i]:
            continue
        E, e_nn, bsign = cone_reps[i]
        E = np.asarray(E, dtype=np.float64)
        e_nn = np.asarray(e_nn, dtype=bool)
        bsign = np.asarray(bsign, dtype=int)
        if E.shape != (r, gs[i]) or e_nn.shape != (gs[i],) \
                or bsign.shape != (r,):
            raise ValueError("cone representation and objective_map dimensions disagree")

        mapped_design = objective_map @ design[i]
        rhs_i = (1 - alpha) * sense * (objective_map @ chat0[i])
        keep = bsign != 2
        if keep.any():
            theta_rows = sense * mapped_design[keep]
            eta_rows = -E[keep]
            rhs = rhs_i[keep]
            theta_scale = np.max(np.abs(theta_rows), axis=1)
            eta_scale = (np.max(np.abs(eta_rows), axis=1)
                         if gs[i] else np.zeros(int(keep.sum())))
            row_scale = np.maximum.reduce([
                np.ones(int(keep.sum())), theta_scale, eta_scale, np.abs(rhs)])
            theta_rows = theta_rows / row_scale[:, None]
            eta_rows = eta_rows / row_scale[:, None] if gs[i] else eta_rows
            rhs = rhs / row_scale

            block_theta = sp.csr_matrix(theta_rows)
            block_eta = sp.csr_matrix(eta_rows) if gs[i] \
                else sp.csr_matrix((int(keep.sum()), 0))
            left = sp.csr_matrix((int(keep.sum()), offs[i]))
            right = sp.csr_matrix((int(keep.sum()), tot_eta - offs[i] - gs[i]))
            eta_full = sp.hstack([left, block_eta, right], format="csr") \
                if tot_eta else sp.csr_matrix((int(keep.sum()), 0))
            rows_A.append(sp.hstack([block_theta, eta_full], format="csr"))
            bs = bsign[keep]
            lo_list.append(np.where(bs == +1, rhs,
                                    np.where(bs == -1, -np.inf, rhs)))
            up_list.append(np.where(bs == -1, rhs,
                                    np.where(bs == +1, np.inf, rhs)))
        eta_nn_rows.extend(offs[i] + np.where(e_nn)[0])

    constraint_blocks = []
    if rows_A:
        constraint_blocks.append(sp.vstack(rows_A, format="csr"))
        lo = np.concatenate(lo_list)
        up = np.concatenate(up_list)
    else:
        lo = np.zeros(0)
        up = np.zeros(0)
    if eta_nn_rows:
        eta_nn_rows = np.asarray(eta_nn_rows, dtype=int)
        A_nn = sp.csr_matrix(
            (np.ones(len(eta_nn_rows)),
             (np.arange(len(eta_nn_rows)), p + eta_nn_rows)),
            shape=(len(eta_nn_rows), p + tot_eta))
        constraint_blocks.append(A_nn)
        lo = np.concatenate([lo, np.zeros(len(eta_nn_rows))])
        up = np.concatenate([up, np.full(len(eta_nn_rows), np.inf)])

    if constraint_blocks:
        A = sp.vstack(constraint_blocks, format="csc")
    else:
        A = sp.csc_matrix((1, p + tot_eta))
        lo = np.array([-np.inf])
        up = np.array([np.inf])

    theta, audit, objective = _solve_sparse_qp(
        P, q, A, lo, up, p, theta0, solver=solver,
        strict=strict_solver, eps_abs=eps_abs, eps_rel=eps_rel,
        max_iter=max_iter, polish=polish, verbose=verbose,
        solver_threads=solver_threads,
        eps_prim_inf=eps_prim_inf, eps_dual_inf=eps_dual_inf,
        allow_inaccurate_if_residual_ok=allow_inaccurate_if_residual_ok,
        allow_max_iter_if_residual_ok=allow_max_iter_if_residual_ok)
    prediction = np.einsum("nmp,p->nm", design, theta)
    prediction_objective = (
        0.5 * float(np.sum((prediction - C_true) ** 2)) / n
        + 0.5 * lam * float(np.sum((theta - theta0) ** 2)))
    base_prediction = np.einsum("nmp,p->nm", design, theta0)
    base_prediction_objective = (
        0.5 * float(np.sum((base_prediction - C_true) ** 2)) / n)
    info = dict(**audit, obj=objective, n_aux=tot_eta,
                n_active=int(active.sum()), prediction_dim=m,
                objective_dim=r, n_parameters=p,
                n_qp_variables=int(P.shape[0]),
                n_qp_constraints=int(A.shape[0]),
                qp_hessian_nnz=int(P.nnz),
                qp_constraint_nnz=int(A.nnz),
                prediction_objective=prediction_objective,
                base_prediction_objective=base_prediction_objective)
    return theta, info


def verify_and_backtrack(X, W, b, W0, b0, decision_model, zbars, *,
                         atol=1e-5, betas=(1.0, 0.9, 0.7, 0.5, 0.3, 0.1, 0.0),
                         indices=None):
    X = np.asarray(X, dtype=np.float64)
    W0 = np.asarray(W0); b0 = np.asarray(b0)
    idx = range(len(zbars)) if indices is None else indices

    def preservation(Wc, bc):
        pred = X @ Wc.T + bc
        ok = 0; tot = 0
        for i in idx:
            decision_model.setObj(pred[i])
            z, _ = decision_model.solve()
            ok += int(np.allclose(np.asarray(z), zbars[i], atol=atol))
            tot += 1
        return ok / max(tot, 1)

    pr1 = preservation(W, b)
    if pr1 >= 1.0:
        return W, b, 1.0, pr1
    for beta in betas:
        Wc = (1 - beta) * W0 + beta * W
        bc = (1 - beta) * b0 + beta * b
        if preservation(Wc, bc) >= 1.0:
            return Wc, bc, beta, pr1
    return W0.copy(), b0.copy(), 0.0, pr1
