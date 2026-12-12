import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (_ROOT, os.path.join(_ROOT, "pkg")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pyepo
from projection.cpr.cone import ConeGeometry, decisions, recoverability
from projection.cpr.calibrate import (
    _osqp_solution, calibrate_affine_mapped_eliminated,
    calibrate_head, calibrate_head_eliminated,
    verify_and_backtrack)
from projection.cpr.working_set import (
    calibrate_affine_mapped_working_set, calibrate_head_working_set)
from projection.cpr.model_utils import (
    backbone_features, head_params, load_net, rebuild_with_head)
from projection.models import MLP
from experiments.lp.run_cpr import build_parser


def _sp_small():
    grid = (3, 3)
    model = pyepo.model.grb.shortestPathModel(grid)
    x, c = pyepo.data.shortestpath.genData(30, 5, grid, deg=4, noise_width=0, seed=1)
    return model, np.asarray(x, float), np.asarray(c, float)


def _ks_small():
    x0, x, c = pyepo.data.knapsack.genData(30, 5, 8, dim=2, deg=4, noise_width=0, seed=1)
    weights = x0
    caps = (0.5 * weights.sum(axis=1)).tolist()
    binmodel = pyepo.model.grb.knapsackModel(weights, caps)
    rel = binmodel.relax()
    return rel, binmodel, np.asarray(x, float), np.asarray(c, float)


def test_membership_sp():
    model, x, c = _sp_small()
    geo = ConeGeometry(model)
    zbars = decisions(model, c)
    for i in range(10):
        _, dist2 = geo.project_cost(zbars[i], c[i])
        assert dist2 < 1e-8, f"chat not in its own cone (dist2={dist2})"


def test_membership_ks_relax():
    rel, _bin, x, c = _ks_small()
    geo = ConeGeometry(rel)
    assert geo.sense == -1
    zbars = decisions(rel, c)
    for i in range(10):
        _, dist2 = geo.project_cost(zbars[i], c[i])
        assert dist2 < 1e-8


@pytest.mark.parametrize("alpha", [0.9, 0.7])
def test_projection_preserves_decision_sp(alpha):
    model, x, c = _sp_small()
    geo = ConeGeometry(model)
    rng = np.random.RandomState(0)
    zbars = decisions(model, c)
    preserved = 0
    for i in range(15):
        G, nn = geo.generators(zbars[i])
        c_true = c[i] + rng.randn(geo.n_var) * abs(c[i]).mean()
        c_rec, _ = geo.project_cost(zbars[i], c_true, G=G, nonneg=nn)
        c_int = (1 - alpha) * c[i] + alpha * c_rec
        model.setObj(c_int)
        z, _ = model.solve()
        preserved += np.allclose(np.asarray(z), zbars[i], atol=1e-5)
    assert preserved == 15


def test_projection_preserves_decision_ks(alpha=0.9):
    rel, _bin, x, c = _ks_small()
    geo = ConeGeometry(rel)
    rng = np.random.RandomState(2)
    zbars = decisions(rel, c)
    preserved = 0
    for i in range(15):
        G, nn = geo.generators(zbars[i])
        c_true = c[i] + rng.randn(geo.n_var) * abs(c[i]).mean()
        c_rec, _ = geo.project_cost(zbars[i], c_true, G=G, nonneg=nn)
        c_int = (1 - alpha) * c[i] + alpha * c_rec
        rel.setObj(c_int)
        z, _ = rel.solve()
        preserved += np.allclose(np.asarray(z), zbars[i], atol=1e-5)
    assert preserved == 15


def test_pythagorean_sp():
    model, x, c = _sp_small()
    geo = ConeGeometry(model)
    rng = np.random.RandomState(3)
    zbars = decisions(model, c)
    for i in range(10):
        chat = c[i]
        c_true = chat + rng.randn(geo.n_var) * abs(chat).mean()
        c_rec, _ = geo.project_cost(zbars[i], c_true)
        lhs = np.sum((chat - c_true) ** 2)
        rhs = np.sum((chat - c_rec) ** 2) + np.sum((c_rec - c_true) ** 2)
        assert lhs >= rhs - 1e-6


def test_calibration_sp():
    model, x, c = _sp_small()
    geo = ConeGeometry(model)
    n, d, m = x.shape[0], x.shape[1], c.shape[1]
    rng = np.random.RandomState(4)
    W0 = rng.randn(m, d) * 0.3
    b0 = rng.randn(m) * 0.1
    chat0 = x @ W0.T + b0
    zbars = decisions(model, chat0)
    cones = [geo.generators(z) for z in zbars]
    W, b, info = calibrate_head(x, c, chat0, cones, W0, b0, geo.sense,
                                alpha=0.9, lam=1e-3)
    assert info["solver_ok"]
    pred = x @ W.T + b
    mse0 = ((chat0 - c) ** 2).mean()
    mse1 = ((pred - c) ** 2).mean()
    assert mse1 <= mse0 + 1e-6, "train MSE increased"
    W, b, beta, pr1 = verify_and_backtrack(x, W, b, W0, b0, model, zbars)
    assert pr1 >= 0.99, f"train preservation before backtrack too low ({pr1})"


def test_calibration_strict_osqp_audit_sp():
    model, x, c = _sp_small()
    x, c = x[:12], c[:12]
    geo = ConeGeometry(model)
    rng = np.random.RandomState(41)
    m, d = c.shape[1], x.shape[1]
    W0 = rng.randn(m, d) * 0.2; b0 = rng.randn(m) * 0.05
    chat0 = x @ W0.T + b0
    zbars = decisions(model, chat0)
    cones = [geo.generators(z) for z in zbars]
    _W, _b, info = calibrate_head(
        x, c, chat0, cones, W0, b0, geo.sense,
        alpha=0.9, lam=1e-3, strict_solver=True)
    assert info["status_ok"]
    assert info["residual_ok"]
    assert info["solver_ok"]
    assert np.isfinite(info["prim_res"])
    assert np.isfinite(info["dual_res"])


def test_strict_osqp_rejects_missing_solution_without_crashing():
    res = SimpleNamespace(
        x=None,
        info=SimpleNamespace(
            status="primal infeasible", prim_res=np.nan, dual_res=np.nan))
    th0 = np.arange(6, dtype=float)
    th, info = _osqp_solution(
        res, len(th0), th0, strict=True, eps_abs=1e-6, eps_rel=1e-6)
    assert not info["solver_ok"]
    assert not info["finite_solution"]
    assert np.array_equal(th, th0)


def test_strict_osqp_only_accepts_inaccurate_with_explicit_residual_gate():
    th0 = np.arange(3, dtype=float)
    candidate = th0 + 1.0
    res = SimpleNamespace(
        x=candidate,
        info=SimpleNamespace(
            status="solved inaccurate", prim_res=2e-6, dual_res=8e-6))

    rejected, rejected_info = _osqp_solution(
        res, len(th0), th0, strict=True, eps_abs=1e-6, eps_rel=1e-6)
    assert not rejected_info["solver_ok"]
    assert np.array_equal(rejected, th0)

    accepted, accepted_info = _osqp_solution(
        res, len(th0), th0, strict=True, eps_abs=1e-6, eps_rel=1e-6,
        allow_inaccurate_if_residual_ok=True)
    assert accepted_info["solver_ok"]
    assert accepted_info["residual_ok"]
    assert accepted_info["accepted_inaccurate_status"]
    assert np.array_equal(accepted, candidate)


def test_strict_osqp_only_accepts_max_iter_with_explicit_residual_gate():
    th0 = np.arange(3, dtype=float)
    candidate = th0 + 1.0
    res = SimpleNamespace(
        x=candidate,
        info=SimpleNamespace(
            status="maximum iterations reached",
            prim_res=2e-6, dual_res=8e-6))

    rejected, rejected_info = _osqp_solution(
        res, len(th0), th0, strict=True, eps_abs=1e-6, eps_rel=1e-6)
    assert not rejected_info["solver_ok"]
    assert np.array_equal(rejected, th0)

    accepted, accepted_info = _osqp_solution(
        res, len(th0), th0, strict=True, eps_abs=1e-6, eps_rel=1e-6,
        allow_max_iter_if_residual_ok=True)
    assert accepted_info["solver_ok"]
    assert accepted_info["residual_ok"]
    assert accepted_info["accepted_max_iter_status"]
    assert np.array_equal(accepted, candidate)


def test_float64_head_survives_state_dict_roundtrip(tmp_path):
    rng = np.random.RandomState(42)
    net0 = MLP([5, 4])
    W = rng.randn(4, 5)
    b = rng.randn(4)
    net1 = rebuild_with_head(net0, W, b, dtype=torch.float64)
    X = rng.randn(9, 5)
    pred1 = net1(torch.as_tensor(X, dtype=torch.float32)).detach().numpy()
    assert head_params(net1)[0].dtype == np.float64
    assert pred1.dtype == np.float64
    assert np.array_equal(
        backbone_features(net0, X, input_dtype=torch.float32),
        torch.as_tensor(X, dtype=torch.float32).numpy().astype(np.float64))

    path = tmp_path / "float64_head.pt"
    torch.save(net1.state_dict(), path)
    net2 = load_net(torch.load(path, map_location="cpu"))
    pred2 = net2(torch.as_tensor(X, dtype=torch.float32)).detach().numpy()
    assert head_params(net2)[0].dtype == np.float64
    assert np.array_equal(pred1, pred2)


def test_runner_uses_safe_mainline_defaults():
    args = build_parser().parse_args([])
    assert args.cpr_solver == "osqp"
    assert args.cpr_formulation == "working-set"
    assert args.strict_solver_check
    assert args.deployment_dtype == "float64"
    assert args.skip_recoverability
    assert args.save_model
    assert args.artifact_mode == "versioned"


def test_W0_is_feasible_sp():
    model, x, c = _sp_small()
    geo = ConeGeometry(model)
    rng = np.random.RandomState(5)
    m, d = c.shape[1], x.shape[1]
    W0 = rng.randn(m, d) * 0.3; b0 = rng.randn(m) * 0.1
    chat0 = x @ W0.T + b0
    zbars = decisions(model, chat0)
    alpha = 0.9
    for i in range(10):
        G, nn = geo.generators(zbars[i])
        c_rec, dist2 = geo.project_cost(zbars[i], alpha * chat0[i], G=G, nonneg=nn)
        assert dist2 < 1e-8


def _cvxpy_calibrate(x, c, chat0, cones, W0, b0, sense, alpha, lam):
    import cvxpy as cp
    n, d = x.shape
    m = c.shape[1]
    W = cp.Variable((m, d)); b = cp.Variable(m)
    pred = x @ W.T + cp.reshape(b, (1, m), order="C")
    obj = (0.5 / n) * cp.sum_squares(pred - c) \
        + (lam / 2) * (cp.sum_squares(W - W0) + cp.sum_squares(b - b0))
    cons = []
    for i in range(n):
        G, nn = cones[i]
        mu = cp.Variable(G.shape[1])
        cons.append(sense * (W @ x[i] + b) - (1 - alpha) * sense * chat0[i] == G @ mu)
        if nn.any():
            cons.append(mu[nn] >= 0)
    cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.OSQP, eps_abs=1e-8, eps_rel=1e-8, max_iter=40000)
    return W.value, b.value


def test_osqp_matches_cvxpy_sp():
    model, x, c = _sp_small()
    x, c = x[:15], c[:15]
    geo = ConeGeometry(model)
    rng = np.random.RandomState(6)
    m, d = c.shape[1], x.shape[1]
    W0 = rng.randn(m, d) * 0.3; b0 = rng.randn(m) * 0.1
    chat0 = x @ W0.T + b0
    zbars = decisions(model, chat0)
    cones = [geo.generators(z) for z in zbars]
    W_o, b_o, _ = calibrate_head(x, c, chat0, cones, W0, b0, geo.sense,
                                 alpha=0.9, lam=1e-2, eps_abs=1e-8, eps_rel=1e-8)
    W_c, b_c = _cvxpy_calibrate(x, c, chat0, cones, W0, b0, geo.sense, 0.9, 1e-2)
    pred_o = x @ W_o.T + b_o
    pred_c = x @ W_c.T + b_c
    assert np.allclose(pred_o, pred_c, atol=1e-3), \
        f"OSQP vs cvxpy prediction mismatch (max {np.abs(pred_o-pred_c).max():.2e})"


def _setup_calib(kind):
    if kind == "sp":
        model, x, c = _sp_small()
        cone_model, dec_model = model, model
    else:
        cone_model, _bin, x, c = _ks_small()
        dec_model = cone_model
    x, c = x[:15], c[:15]
    geo = ConeGeometry(cone_model)
    rng = np.random.RandomState(11)
    m, d = c.shape[1], x.shape[1]
    W0 = rng.randn(m, d) * 0.3
    b0 = rng.randn(m) * 0.1
    chat0 = x @ W0.T + b0
    zbars = decisions(dec_model, chat0)
    return geo, x, c, chat0, W0, b0, zbars


@pytest.mark.parametrize("kind", ["sp", "ks"])
def test_eliminated_matches_generator(kind):
    geo, x, c, chat0, W0, b0, zbars = _setup_calib(kind)
    cones = [geo.generators(z) for z in zbars]
    reps = [geo.eliminated(z) for z in zbars]
    Wg, bg, _ = calibrate_head(x, c, chat0, cones, W0, b0, geo.sense,
                               alpha=0.9, lam=1e-2, eps_abs=1e-9, eps_rel=1e-9)
    We, be, ie = calibrate_head_eliminated(x, c, chat0, reps, W0, b0, geo.sense,
                                           alpha=0.9, lam=1e-2, eps_abs=1e-9, eps_rel=1e-9)
    pg = x @ Wg.T + bg
    pe = x @ We.T + be
    assert np.allclose(pg, pe, atol=1e-4), \
        f"{kind}: eliminated vs generator mismatch (max {np.abs(pg-pe).max():.2e})"
    assert ie["n_aux"] <= sum(G.shape[1] for G, _ in cones)


def test_shared_affine_calibration_with_objective_map():
    rng = np.random.RandomState(21)
    n, m, p, r = 8, 4, 3, 6
    features = rng.uniform(0.2, 1.0, size=(n, m, p - 1))
    design = np.concatenate([features, np.ones((n, m, 1))], axis=2)
    theta0 = np.array([2.0, 1.5, 1.0])
    theta_true = np.array([0.7, 0.4, 0.2])
    chat0 = np.einsum("nmp,p->nm", design, theta0)
    c_true = np.einsum("nmp,p->nm", design, theta_true)

    objective_map = rng.uniform(0.1, 1.0, size=(r, m))
    reps = [(np.zeros((r, 0)), np.zeros(0, dtype=bool),
             np.ones(r, dtype=int)) for _ in range(n)]
    theta, info = calibrate_affine_mapped_eliminated(
        design, c_true, chat0, reps, theta0, sense=1,
        objective_map=objective_map, alpha=0.9, lam=1e-4,
        eps_abs=1e-8, eps_rel=1e-8,
        eps_prim_inf=1e-9, eps_dual_inf=1e-9)

    pred = np.einsum("nmp,p->nm", design, theta)
    assert info["solver_ok"]
    assert info["n_parameters"] == p
    assert info["objective_dim"] == r
    assert np.mean((pred - c_true) ** 2) < np.mean((chat0 - c_true) ** 2)
    for i in range(n):
        residual = objective_map @ (
            pred[i] - (1 - 0.9) * chat0[i])
        assert np.all(residual >= -1e-6)
    with pytest.raises(ValueError, match="alpha"):
        calibrate_affine_mapped_eliminated(
            design, c_true, chat0, reps, theta0, sense=1,
            objective_map=objective_map, alpha=1.01)
    with pytest.raises(ValueError, match="lam"):
        calibrate_affine_mapped_eliminated(
            design, c_true, chat0, reps, theta0, sense=1,
            objective_map=objective_map, lam=-1e-3)


def test_gurobi_backend_matches_osqp_for_shared_affine_calibration():
    pytest.importorskip("gurobipy")
    rng = np.random.RandomState(22)
    n, m, p, r = 7, 5, 4, 8
    features = rng.uniform(0.1, 1.0, size=(n, m, p - 1))
    design = np.concatenate([features, np.ones((n, m, 1))], axis=2)
    theta0 = np.array([1.8, 1.2, 0.9, 0.7])
    theta_true = np.array([0.6, 0.5, 0.3, 0.2])
    chat0 = np.einsum("nmp,p->nm", design, theta0)
    c_true = np.einsum("nmp,p->nm", design, theta_true)
    objective_map = rng.uniform(0.1, 1.0, size=(r, m))
    reps = [(np.zeros((r, 0)), np.zeros(0, dtype=bool),
             np.ones(r, dtype=int)) for _ in range(n)]

    theta_osqp, info_osqp = calibrate_affine_mapped_eliminated(
        design, c_true, chat0, reps, theta0, sense=1,
        objective_map=objective_map, alpha=0.9, lam=1e-4,
        eps_abs=1e-7, eps_rel=1e-7, solver="osqp")
    theta_gurobi, info_gurobi = calibrate_affine_mapped_eliminated(
        design, c_true, chat0, reps, theta0, sense=1,
        objective_map=objective_map, alpha=0.9, lam=1e-4,
        eps_abs=1e-7, eps_rel=1e-7, solver="gurobi",
        solver_threads=1)

    assert info_osqp["backend"] == "osqp"
    assert info_gurobi["backend"] == "gurobi"
    assert info_osqp["solver_ok"] and info_gurobi["solver_ok"]
    pred_osqp = np.einsum("nmp,p->nm", design, theta_osqp)
    pred_gurobi = np.einsum("nmp,p->nm", design, theta_gurobi)
    assert np.allclose(pred_osqp, pred_gurobi, atol=1e-5)


@pytest.mark.parametrize("kind", ["sp", "ks"])
def test_working_set_matches_full_qp_calibration(kind):
    if kind == "sp":
        model, _x, _c = _sp_small()
    else:
        model, _binary, _x, _c = _ks_small()
    geometry = ConeGeometry(model, tol=1e-7)
    rng = np.random.RandomState(23 if kind == "sp" else 24)
    n, m, p = 10, geometry.n_var, 3
    design = rng.normal(size=(n, m, p))
    theta0 = np.array([0.8, -0.3, 0.5])
    theta_true = np.array([-0.2, 0.6, 0.1])
    chat0 = np.einsum("nmp,p->nm", design, theta0)
    c_true = np.einsum("nmp,p->nm", design, theta_true)
    zbars = np.asarray(decisions(model, chat0))
    cone_reps = [geometry.eliminated(z) for z in zbars]

    theta_explicit, info_explicit = calibrate_affine_mapped_eliminated(
        design, c_true, chat0, cone_reps, theta0, geometry.sense,
        alpha=0.9, lam=1e-2, eps_abs=1e-8, eps_rel=1e-8)

    def oracle(cost):
        model.setObj(cost)
        z, _objective = model.solve()
        return np.asarray(z, dtype=np.float64)

    theta_working, info_working = calibrate_affine_mapped_working_set(
        design, c_true, chat0, zbars, theta0, geometry.sense, oracle,
        alpha=0.9, lam=1e-2, objective_batch_size=4,
        eps_abs=1e-8, eps_rel=1e-8)

    pred_explicit = np.einsum("nmp,p->nm", design, theta_explicit)
    pred_working = np.einsum("nmp,p->nm", design, theta_working)
    assert info_explicit["solver_ok"] and info_working["solver_ok"]
    assert info_working["full_feasibility_audit"]
    assert info_working["formulation"] == "working_set"
    assert info_working["n_cuts"] <= info_working["max_working_set_size"]
    assert info_working["n_aux"] == 0
    assert np.allclose(pred_explicit, pred_working, atol=2e-5)


@pytest.mark.parametrize("kind", ["sp", "ks"])
def test_head_working_set_matches_full_qp_calibration(kind):
    geometry, x, c_true, chat0, W0, b0, zbars = _setup_calib(kind)
    cones = [geometry.generators(z) for z in zbars]
    W_explicit, b_explicit, info_explicit = calibrate_head(
        x, c_true, chat0, cones, W0, b0, geometry.sense,
        alpha=0.9, lam=1e-2, eps_abs=1e-8, eps_rel=1e-8)
    model = _sp_small()[0] if kind == "sp" else _ks_small()[0]

    def oracle(cost):
        model.setObj(cost)
        z, _objective = model.solve()
        return np.asarray(z, dtype=np.float64)

    W_working, b_working, info_working = calibrate_head_working_set(
        x, c_true, chat0, np.asarray(zbars), W0, b0, geometry.sense,
        oracle, alpha=0.9, lam=1e-2, objective_batch_size=4,
        eps_abs=1e-8, eps_rel=1e-8)
    pred_explicit = x @ W_explicit.T + b_explicit
    pred_working = x @ W_working.T + b_working
    assert info_explicit["solver_ok"] and info_working["solver_ok"]
    assert info_working["full_feasibility_audit"]
    assert info_working["formulation"] == "working_set"
    assert np.allclose(pred_explicit, pred_working, atol=2e-5)


@pytest.mark.parametrize("kind", ["sp", "ks"])
def test_mapped_working_set_matches_full_qp(kind):
    if kind == "sp":
        model, _x, _c = _sp_small()
    else:
        model, _binary, _x, _c = _ks_small()
    geometry = ConeGeometry(model, tol=1e-7)
    rng = np.random.RandomState(31 if kind == "sp" else 32)
    n, output_dim, p = 8, 4, 3
    design = rng.uniform(0.1, 1.0, size=(n, output_dim, p))
    theta0 = np.array([1.2, 0.8, 0.5])
    theta_true = np.array([0.4, 1.0, 0.2])
    objective_map = rng.uniform(
        0.1, 1.0, size=(geometry.n_var, output_dim))
    chat0 = np.einsum("nmp,p->nm", design, theta0)
    c_true = np.einsum("nmp,p->nm", design, theta_true)
    internal_chat0 = chat0 @ objective_map.T
    zbars = np.asarray(decisions(model, internal_chat0))
    cone_reps = [geometry.eliminated(z) for z in zbars]

    theta_full, info_full = calibrate_affine_mapped_eliminated(
        design, c_true, chat0, cone_reps, theta0, geometry.sense,
        objective_map=objective_map, alpha=0.9, lam=1e-2,
        eps_abs=1e-8, eps_rel=1e-8)

    def oracle(output):
        model.setObj(objective_map @ output)
        z, _objective = model.solve()
        return np.asarray(z, dtype=np.float64)

    theta_working, info_working = calibrate_affine_mapped_working_set(
        design, c_true, chat0, zbars, theta0, geometry.sense, oracle,
        objective_map=objective_map, alpha=0.9, lam=1e-2,
        objective_batch_size=4, eps_abs=1e-8, eps_rel=1e-8)
    pred_full = np.einsum("nmp,p->nm", design, theta_full)
    pred_working = np.einsum("nmp,p->nm", design, theta_working)
    assert info_full["solver_ok"] and info_working["solver_ok"]
    assert info_working["full_feasibility_audit"]
    assert np.allclose(pred_full, pred_working, atol=2e-5)


def test_recoverability_bounds():
    model, x, c = _sp_small()
    geo = ConeGeometry(model)
    rng = np.random.RandomState(7)
    zbars = decisions(model, c)
    dist2 = []
    C_true = c + rng.randn(*c.shape) * 0.5
    for i in range(len(zbars)):
        _, d2 = geo.project_cost(zbars[i], C_true[i])
        dist2.append(d2)
    rho = recoverability(c, C_true, dist2)
    assert -1e-9 <= rho <= 1.0 + 1e-9


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
