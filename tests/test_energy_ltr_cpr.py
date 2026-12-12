import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for path in (ROOT, os.path.join(ROOT, "pkg")):
    if path not in sys.path:
        sys.path.insert(0, path)

from experiments.energy.ltr_methods import (
    METHOD_CONFIGS, PYEPO_REGRET_METRIC, _cache_loss,
    pyepo_regret_from_objectives)
from experiments.energy.energy_problem import (
    upstream_cumulative_permutation)
from experiments.energy.run_ltr_cpr import build_parser


def test_upstream_method_defaults_are_recorded_exactly():
    assert set(METHOD_CONFIGS) == {"spo", "bb", "map", "nce", "listnet"}
    assert (METHOD_CONFIGS["spo"].lr, METHOD_CONFIGS["spo"].epochs) == (0.9, 20)
    assert (METHOD_CONFIGS["bb"].lr, METHOD_CONFIGS["bb"].mu) == (0.1, 0.1)
    assert (METHOD_CONFIGS["map"].lr, METHOD_CONFIGS["map"].growth) == (0.5, 0.1)
    assert (METHOD_CONFIGS["nce"].lr, METHOD_CONFIGS["nce"].growth) == (0.5, 0.1)
    assert (METHOD_CONFIGS["listnet"].lr,
            METHOD_CONFIGS["listnet"].growth,
            METHOD_CONFIGS["listnet"].tau) == (0.1, 1.0, 1.0)


def test_map_and_nce_match_the_upstream_loop_formulas():
    y_hat = torch.tensor([[2.0, 1.0], [0.5, 3.0]])
    y_true = torch.tensor([[1.0, 2.0], [1.5, 1.0]])
    sol = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    cache = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    residual = y_hat - y_true
    gaps = torch.stack([
        ((sol[i] - cache) * residual[i]).sum(1) for i in range(2)])
    assert torch.allclose(
        _cache_loss("map", y_hat, y_true, sol, cache, 0.0),
        gaps.max(1).values.sum())
    assert torch.allclose(
        _cache_loss("nce", y_hat, y_true, sol, cache, 0.0),
        gaps.mean(1).sum())


def test_listnet_matches_the_upstream_mean_convention():
    y_hat = torch.tensor([[2.0, 1.0]])
    y_true = torch.tensor([[1.0, 2.0]])
    sol = torch.tensor([[1.0, 0.0]])
    cache = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    loss = _cache_loss("listnet", y_hat, y_true, sol, cache, 1.0)
    pred_scores = -(y_hat[0] * cache).sum(1)
    true_scores = -(y_true[0] * cache).sum(1)
    expected = -(torch.log_softmax(pred_scores, 0)
                 * torch.softmax(true_scores, 0)).mean()
    assert torch.allclose(loss, expected)


def test_runner_defaults_to_all_original_methods_and_one_thread():
    args = build_parser().parse_args([])
    assert args.methods == list(METHOD_CONFIGS)
    assert args.cpr_solver == "osqp"
    assert args.cpr_formulation == "working-set"
    assert args.threads == 1
    assert args.load == 1
    assert np.isclose(args.alpha, 0.9)


def test_seed_split_reproduces_upstream_cumulative_in_place_shuffle():
    base = np.arange(20)
    step0 = np.arange(20)
    np.random.RandomState(0).shuffle(step0)
    step1 = np.arange(20)
    np.random.RandomState(1).shuffle(step1)
    assert np.array_equal(
        upstream_cumulative_permutation(20, 0), base[step0])
    assert np.array_equal(
        upstream_cumulative_permutation(20, 1), base[step0][step1])


def test_energy_regret_uses_pyepo_aggregate_normalization():
    optimum = np.array([1.0, 100.0])
    realized = np.array([2.0, 110.0])
    metrics = pyepo_regret_from_objectives(realized, optimum)
    expected = 11.0 / (101.0 + 1e-7)
    upstream_ltr_value = np.mean([1.0 / 1.0, 10.0 / 100.0])
    assert np.isclose(metrics["regret"], expected)
    assert not np.isclose(metrics["regret"], upstream_ltr_value)
    assert np.array_equal(metrics["regret_gaps"], [1.0, 10.0])
    assert metrics["regret_metric"] == PYEPO_REGRET_METRIC
