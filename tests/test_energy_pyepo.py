import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for path in (os.path.join(_ROOT, "pkg"), _ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from pyepo.data.dataset import optDataset
from pyepo.func.spoplus import SPOPlus
from pyepo.func.normal_injection import NormalInjectionProjection
from pyepo.func.utils import require_solved_projection
from experiments.energy.energy_problem import PyEPOEnergyModel
from experiments.energy.energy_lava import (
    build_energy_lava_relaxation, precompute_energy_lava_profiles)
from experiments.energy.loss_methods import EnergyLoss
from experiments.energy.loss_methods import LOSS_CONFIG
from experiments.energy.loss_methods import train_loss_method
from experiments.energy.mapped_pear import (
    EnergyObjectivePEAR, objective_rms_scale)
from experiments.energy.run_pyepo_cpr import (
    COMMON_CONFIG, METHODS, build_parser)


def _small_params():
    return {
        "nbMachines": 1, "nbTasks": 2, "nbResources": 1,
        "MC": [[2]], "U": [[1], [1]], "D": [2, 3],
        "E": [0, 4], "L": [10, 16], "P": [1.5, 2.0],
        "idle": [0], "up": [0.0], "down": [0.0], "q": 30,
    }


def test_energy_pyepo_spoplus_gradient_is_48_dimensional():
    model = PyEPOEnergyModel(_small_params(), threads=1)
    rng = np.random.RandomState(0)
    costs = rng.uniform(20, 100, size=(3, 48))
    feats = rng.normal(size=(3, 48, 4))
    dataset = optDataset(model, feats, costs)
    assert model.num_cost == 48
    assert dataset.sols.shape == (3, 48)

    pred = torch.tensor(costs * 0.8 + 3.0, dtype=torch.float32,
                        requires_grad=True)
    true_cost = torch.tensor(costs, dtype=torch.float32)
    true_sol = torch.tensor(dataset.sols, dtype=torch.float32)
    true_obj = torch.tensor(dataset.objs, dtype=torch.float32)
    loss = SPOPlus(model, processes=1)(pred, true_cost, true_sol, true_obj)
    loss.mean().backward()
    assert pred.grad.shape == (3, 48)
    assert torch.all(torch.isfinite(pred.grad))


def test_energy_loss_configuration_uses_ltr_spo_and_pure_pyepo_losses():
    assert LOSS_CONFIG["mse"] == {}
    assert LOSS_CONFIG["spo"] == {"implementation": "ltr_spograd"}
    assert "epsilon" not in LOSS_CONFIG["pfyl"]
    assert LOSS_CONFIG["dbb"] == {
        "implementation": "pyepo", "smoothing": 10.0}
    assert LOSS_CONFIG["pear"]["epsilon"] == 0.0


def test_energy_spo_mse_summation_uses_mse_gamma():
    model = PyEPOEnergyModel(_small_params(), threads=1)
    rng = np.random.RandomState(17)
    prediction = torch.tensor(
        rng.uniform(20, 100, size=(2, 48)), dtype=torch.float32)
    truth = torch.tensor(
        rng.uniform(20, 100, size=(2, 48)), dtype=torch.float32)
    true_profile = torch.tensor(
        rng.uniform(0, 10, size=(2, 48)), dtype=torch.float32)
    true_objective = torch.zeros((2, 1), dtype=torch.float32)
    spo = EnergyLoss(
        "spo", model, config={"implementation": "ltr_spograd"})
    hybrid = EnergyLoss(
        "spo", model,
        config={
            "implementation": "ltr_spograd", "mse_gamma": 0.5,
            "spo_scale": 4.0, "mse_scale": 8.0,
        })
    spo_loss = spo(
        prediction, truth, true_profile, true_objective)
    hybrid_loss = hybrid(
        prediction, truth, true_profile, true_objective)
    assert torch.allclose(
        hybrid_loss,
        spo_loss / len(prediction) / 4.0
        + 0.5 / 8.0
        * 0.5 * ((prediction - truth) ** 2).sum(dim=1).mean())


def test_energy_spo_mse_raw_batch_mean_matches_reported_objective():
    model = PyEPOEnergyModel(_small_params(), threads=1)
    rng = np.random.RandomState(18)
    prediction = torch.tensor(
        rng.uniform(20, 100, size=(2, 48)), dtype=torch.float32)
    truth = torch.tensor(
        rng.uniform(20, 100, size=(2, 48)), dtype=torch.float32)
    true_profile = torch.tensor(
        rng.uniform(0, 10, size=(2, 48)), dtype=torch.float32)
    true_objective = torch.zeros((2, 1), dtype=torch.float32)
    spo = EnergyLoss(
        "spo", model, config={"implementation": "ltr_spograd"})
    hybrid = EnergyLoss(
        "spo", model,
        config={
            "implementation": "ltr_spograd", "mse_gamma": 100.0,
            "normalization": "raw_batch_mean",
        })
    spo_loss = spo(
        prediction, truth, true_profile, true_objective)
    hybrid_loss = hybrid(
        prediction, truth, true_profile, true_objective)
    expected_mse = 0.5 * (
        (prediction - truth) ** 2).sum(dim=1).mean()
    assert torch.allclose(
        hybrid_loss,
        spo_loss / prediction.shape[0] + 100.0 * expected_mse)


def test_energy_mse_baseline_solves_linear_least_squares_exactly():
    rng = np.random.RandomState(23)
    x_train = rng.normal(size=(7, 48, 3))
    coefficient = np.array([1.5, -2.0, 0.25])
    intercept = 4.0
    y_train = x_train @ coefficient + intercept
    x_valid = rng.normal(size=(2, 48, 3))
    y_valid = x_valid @ coefficient + intercept

    class _ValidationScheduler:
        def solve_price(self, price):
            profile = np.zeros(48, dtype=np.float64)
            return profile.copy(), profile, 0.0

    scheduler = _ValidationScheduler()
    profile_train = np.zeros((len(x_train), 48), dtype=np.float64)
    profile_valid = np.zeros((len(x_valid), 48), dtype=np.float64)
    objective_train = np.zeros((len(x_train), 1), dtype=np.float64)
    opt_model = SimpleNamespace(scheduler=scheduler)
    model, history, info = train_loss_method(
        "mse", x_train, y_train, profile_train, objective_train,
        x_valid, y_valid, profile_valid, scheduler, opt_model,
        seed=0, progress=False, loss_config={"fit": "least_squares"})
    prediction = model(torch.as_tensor(
        x_valid, dtype=torch.float32)).detach().numpy().squeeze(-1)
    assert np.allclose(prediction, y_valid, atol=1e-5)
    assert history[0]["val_mse"] < 1e-10
    assert info["selection_metric"] == "validation_mse"
    assert info["stop_reason"] == "closed_form_optimum"


def test_energy_standard_pear_adapter_gradient_is_48_dimensional():
    model = PyEPOEnergyModel(_small_params(), threads=1)
    rng = np.random.RandomState(2)
    predicted = torch.tensor(
        rng.uniform(20, 100, size=(2, 48)), dtype=torch.float32,
        requires_grad=True)
    truth = torch.tensor(
        rng.uniform(20, 100, size=(2, 48)), dtype=torch.float32)
    scale = objective_rms_scale(
        truth.numpy(), model.scheduler.objective_map)
    loss = EnergyObjectivePEAR(
        model, model.scheduler.objective_map,
        objective_scale=scale,
        epsilon=0.01, forward_smoothing=0.1,
        ni_eta=0.1, ni_reg=1e-8, ni_delta=1e-6)(predicted, truth)
    loss.backward()
    assert predicted.grad.shape == (2, 48)
    assert torch.all(torch.isfinite(predicted.grad))


def test_energy_pear_adapter_is_standard_pear_after_linear_map():
    from pyepo.model.grb.shortestpath import shortestPathModel

    standard_model = shortestPathModel((3, 3))
    adapted_model = shortestPathModel((3, 3))
    n_costs = len(standard_model._model.getVars())
    rng = np.random.RandomState(4)
    predicted_np = rng.uniform(1, 4, size=(2, n_costs))
    truth_np = rng.uniform(1, 4, size=(2, n_costs))
    predicted_standard = torch.tensor(
        predicted_np, dtype=torch.float32, requires_grad=True)
    predicted_adapted = torch.tensor(
        predicted_np, dtype=torch.float32, requires_grad=True)
    truth = torch.tensor(truth_np, dtype=torch.float32)
    kwargs = dict(
        epsilon=0.01, forward_smoothing=0.1,
        ni_eta=0.1, ni_reg=1e-8, ni_delta=1e-6)
    NormalInjectionProjection(standard_model, **kwargs)(
        predicted_standard, truth).backward()
    EnergyObjectivePEAR(
        adapted_model, np.eye(n_costs), objective_scale=1.0, **kwargs)(
            predicted_adapted, truth).backward()
    assert torch.allclose(
        predicted_standard.grad, predicted_adapted.grad,
        rtol=1e-5, atol=1e-5)


def test_pear_rejects_nonconverged_osqp_iterates():
    result = SimpleNamespace(
        info=SimpleNamespace(
            status="maximum iterations reached", iter=1000,
            prim_res=1e-2, dual_res=3.0),
        x=np.zeros(2), y=np.zeros(3))
    with np.testing.assert_raises_regex(
            RuntimeError, "did not converge"):
        require_solved_projection(result)


def test_energy_lava_redundant_bound_reduction_preserves_lp():
    params = _small_params()
    regular = PyEPOEnergyModel(params, relax=True, threads=1).scheduler
    reduced = build_energy_lava_relaxation(params, threads=1)
    rng = np.random.RandomState(8)
    for price in rng.uniform(20, 100, size=(3, 48)):
        _z0, profile0, objective0 = regular.solve_price(price)
        _z1, profile1, objective1 = reduced.solve_price(price)
        assert np.isclose(objective0, objective1, rtol=1e-9, atol=1e-8)
        assert np.isclose(price @ profile0, price @ profile1,
                          rtol=1e-9, atol=1e-8)


def test_energy_lava_profiles_are_cached_and_differentiable(tmp_path):
    params = _small_params()
    prices = np.full((1, 48), 50.0)
    relaxed, adjacent, weights, first = precompute_energy_lava_profiles(
        params, prices, tmp_path, threads=1, progress=False)
    relaxed2, adjacent2, weights2, second = precompute_energy_lava_profiles(
        params, prices, tmp_path, threads=1, progress=False)
    assert first["enumerated_vertices"] == 1
    assert second["cache_hits"] == 1
    assert np.allclose(relaxed, relaxed2)
    assert np.allclose(adjacent[0], adjacent2[0])
    assert np.allclose(weights[0], weights2[0])

    prediction = torch.full((1, 48), 45.0, requires_grad=True)
    adjacent_tensor = torch.tensor(adjacent[0][None], dtype=torch.float32)
    relaxed_tensor = torch.tensor(relaxed, dtype=torch.float32)
    loss = EnergyLoss("lava", PyEPOEnergyModel(params, threads=1))(
        prediction, torch.tensor(prices, dtype=torch.float32),
        relaxed_tensor, torch.zeros((1, 1)),
        adjacent_profiles=adjacent_tensor,
        adjacent_weights=torch.tensor(weights[0][None], dtype=torch.float32),
        relaxed_profile=relaxed_tensor)
    loss.backward()
    assert prediction.grad.shape == (1, 48)
    assert torch.all(torch.isfinite(prediction.grad))


def test_energy_lava_profile_weights_preserve_internal_multiplicity():
    params = _small_params()
    loss_fn = EnergyLoss("lava", PyEPOEnergyModel(params, threads=1))
    relaxed = torch.ones((1, 48))
    a = torch.full((48,), 2.0)
    b = torch.full((48,), 3.0)
    prediction_full = torch.full((1, 48), -0.5, requires_grad=True)
    prediction_compressed = prediction_full.detach().clone().requires_grad_(True)
    full = torch.stack([a, a, b])[None]
    compressed = torch.stack([a, b])[None]
    weights = torch.tensor([[2.0, 1.0]])
    placeholders = (torch.zeros((1, 48)), relaxed, torch.zeros((1, 1)))
    full_loss = loss_fn(
        prediction_full, *placeholders,
        adjacent_profiles=full, relaxed_profile=relaxed)
    compressed_loss = loss_fn(
        prediction_compressed, *placeholders,
        adjacent_profiles=compressed, adjacent_weights=weights,
        relaxed_profile=relaxed)
    full_loss.backward()
    compressed_loss.backward()
    assert torch.allclose(full_loss, compressed_loss)
    assert torch.allclose(
        prediction_full.grad, prediction_compressed.grad)


def test_energy_lava_preprocessing_is_order_independent(tmp_path):
    params = _small_params()
    rng = np.random.RandomState(12)
    prices = rng.uniform(20, 100, size=(2, 48))
    forward = precompute_energy_lava_profiles(
        params, prices, tmp_path / "forward", threads=1, progress=False)
    reverse = precompute_energy_lava_profiles(
        params, prices[::-1], tmp_path / "reverse", threads=1, progress=False)
    for left, right in ((0, 1), (1, 0)):
        assert np.array_equal(forward[0][left], reverse[0][right])
        assert np.array_equal(forward[1][left], reverse[1][right])
        assert np.array_equal(forward[2][left], reverse[2][right])


def test_energy_loss_runner_holds_ltr_protocol_fixed():
    args = build_parser().parse_args([])
    assert tuple(args.methods) == METHODS
    assert args.cpr_solver == "osqp"
    assert args.cpr_formulation == "working-set"
    assert args.epochs == COMMON_CONFIG["epochs"]
    assert args.batch_size == COMMON_CONFIG["batch_size"]
    assert COMMON_CONFIG["predictor"] == "torch.nn.Linear(8, 1)"
    assert COMMON_CONFIG["shuffle_train"] is False
    assert args.pear_forward_smoothing is None
    assert args.pear_ni_eta is None
    assert args.spo_mse_gamma is None
    assert args.gradient_combiner == "sum"
    assert args.cagrad_alpha == 0.5
    assert args.cagrad_rescale == 1
    assert args.lava_basis_cap == 100
    assert args.lava_cache_dir is None
    assert args.profile_cache_dir is None
    assert args.reuse_base_results_dir is None
    assert args.learning_rate is None
    assert args.max_train_seconds is None
    assert args.validate_every == 1
    assert args.early_stopping_patience is None
    assert args.lr_scheduler_steps_per_epoch is None


def test_energy_loss_runner_accepts_pear_smoothing_override():
    args = build_parser().parse_args(
        ["--methods", "pear", "--pear-forward-smoothing", "0.5",
         "--pear-ni-eta", "0.3",
         "--learning-rate", "0.1", "--max-train-seconds", "600",
         "--validate-every", "5", "--early-stopping-patience", "3",
         "--lr-scheduler-steps-per-epoch", "1"])
    assert args.pear_forward_smoothing == 0.5
    assert args.pear_ni_eta == 0.3
    assert args.learning_rate == 0.1
    assert args.max_train_seconds == 600
    assert args.validate_every == 5
    assert args.early_stopping_patience == 3
    assert args.lr_scheduler_steps_per_epoch == 1


def test_energy_loss_runner_accepts_spo_mse_gamma():
    args = build_parser().parse_args(
        ["--methods", "spo", "--spo-mse-gamma", "0.5"])
    assert args.spo_mse_gamma == 0.5


def test_energy_loss_runner_accepts_gradient_combiners():
    args = build_parser().parse_args([
        "--methods", "spo",
        "--spo-mse-gamma", "10",
        "--gradient-combiner", "cagrad",
        "--cagrad-alpha", "0.4",
        "--cagrad-rescale", "1",
    ])
    assert args.gradient_combiner == "cagrad"
    assert args.spo_mse_gamma == 10
    assert args.cagrad_alpha == 0.4
    assert args.cagrad_rescale == 1
