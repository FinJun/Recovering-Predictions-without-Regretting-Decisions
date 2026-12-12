import os
import sys

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(_ROOT, "pkg") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "pkg"))

import pyepo


def build_opt_model(prob, grid=None, weights=None, caps=None, num_item=None):
    if prob == "sp":
        return pyepo.model.grb.shortestPathModel(grid)
    elif prob == "ks":
        return pyepo.model.grb.knapsackModel(weights, caps)
    raise ValueError(f"Unsupported prob for CPR: {prob}")


def _cache_key(prob, seed, n_total, feat_dim, deg, noise, grid, num_item):
    parts = [prob, f"seed{seed}", f"n{n_total}", f"feat{feat_dim}",
             f"deg{deg}", f"noise{noise}"]
    if prob == "sp":
        parts.append(f"grid{grid[0]}x{grid[1]}")
    elif prob == "ks":
        parts.append(f"items{num_item}")
    return "_".join(parts)


def load_lp_data(prob, seed, deg, *, noise=0.0, feat_dim=5, grid=(5, 5),
                 num_item=100, n_train=1000, n_val=500, n_test=500,
                 data_cache_dir=None):
    if data_cache_dir is None:
        data_cache_dir = os.path.join(_ROOT, "results", "lp_data_cache")
    n_total = n_train + n_val + n_test
    key = _cache_key(prob, seed, n_total, feat_dim, deg, noise, grid, num_item)
    cache_path = os.path.join(data_cache_dir, f"{key}.npz")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"Data cache not found: {cache_path}\n"
            "CPR requires the baseline's cached split. Generate it first via "
            "experiments/lp/run.py with matching args.")

    d = np.load(cache_path, allow_pickle=True)
    x, c = d["x"], d["c"]

    if prob == "ks":
        weights, caps = d["weights"], d["caps"]
        opt_model = build_opt_model("ks", weights=weights, caps=caps)
    else:
        weights = caps = None
        opt_model = build_opt_model("sp", grid=tuple(grid))

    if {"train_sols", "val_sols", "test_sols"}.issubset(d.files):
        sols = {k: d[k] for k in ("train_sols", "train_objs", "val_sols",
                                  "val_objs", "test_sols", "test_objs")}
    elif "sols" in d.files:
        s, o = d["sols"], d["objs"]
        sols = dict(train_sols=s[:n_train], train_objs=o[:n_train],
                    val_sols=s[n_train:n_train + n_val],
                    val_objs=o[n_train:n_train + n_val],
                    test_sols=s[-n_test:], test_objs=o[-n_test:])
    else:
        raise KeyError(f"Cache {cache_path} lacks precomputed sols/objs.")

    return dict(
        opt_model=opt_model,
        cache_path=cache_path,
        weights=weights, caps=caps,
        x_train=x[:n_train], c_train=c[:n_train],
        x_val=x[n_train:n_train + n_val], c_val=c[n_train:n_train + n_val],
        x_test=x[-n_test:], c_test=c[-n_test:],
        **sols,
    )
