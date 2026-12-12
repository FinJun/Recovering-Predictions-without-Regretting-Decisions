import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (_ROOT, os.path.join(_ROOT, "pkg")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pyepo
from pyepo.data.dataset import optDataset
from projection.utils.paths import repo_path
from projection.cpr.data import load_lp_data
from projection.cpr.model_utils import load_net


def _quiet(m):
    try:
        m._model.setParam("OutputFlag", 0)
    except Exception:
        pass
    return m


def _sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_corrected_checkpoint(cpr_dir, prob, base, deg, seed):
    stem = f"{prob}_cpr_{base}_d{deg}_seed{seed}"
    csv_path = os.path.join(cpr_dir, f"{stem}.csv")
    if os.path.exists(csv_path):
        row = pd.read_csv(csv_path, dtype={"config_id": str}).iloc[-1]
        saved = row.get("saved_model")
        if isinstance(saved, str) and saved and os.path.exists(saved):
            return saved, row.get("config_id"), csv_path

    matches = sorted(glob.glob(
        os.path.join(cpr_dir, "models", f"{stem}_cfg*.pt")))
    if len(matches) == 1:
        return matches[0], None, None
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous corrected checkpoints for {stem}: {matches}. "
            "Keep one configuration per cell or pass --cpr_dir explicitly.")

    legacy = os.path.join(cpr_dir, "models", f"{stem}.pt")
    if os.path.exists(legacy):
        return legacy, None, None

    raise FileNotFoundError(
        f"No corrected checkpoint for {stem} under {cpr_dir}.\n"
        "Run the in-distribution CPR sweep first:\n"
        f"  BASES=\"{base}\" PROBS=\"{prob}\" DEGREES=\"{deg}\" "
        f"bash scripts/run_cpr.sh \"{seed}\"")


def _regret_mse(net, opt_model, x_test, c_test, n_test):
    x, c = x_test[:n_test], c_test[:n_test]
    ds = optDataset(_quiet(opt_model), x, c)
    loader = DataLoader(ds, batch_size=64)
    return (float(pyepo.metric.regret(net, opt_model, loader)),
            float(pyepo.metric.MSE(net, loader)))


def _ks_shift_models(weights, ratios):
    return [(f"{r}", pyepo.model.grb.knapsackModel(weights, r * weights.sum(axis=1)))
            for r in ratios]


def _sp_shift_models(grid, shifts):
    out = [("forward", pyepo.model.grb.shortestPathModel(grid, reverse=False))]
    for s in shifts:
        if s == "cross":
            out.append(("cross", pyepo.model.grb.shortestPathModel(grid, cross=True)))
        else:
            raise ValueError(f"unsupported SP shift: {s!r}")
    return out


def main():
    ap = argparse.ArgumentParser(description="CPR constraint-shift robustness")
    ap.add_argument("--prob", choices=["sp", "ks"], required=True)
    ap.add_argument("--deg", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base_method", default="projection")
    ap.add_argument("--grid", type=int, nargs=2, default=[5, 5])
    ap.add_argument("--num_item", type=int, default=100)
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--sp_shifts", nargs="+", default=["cross"], choices=["cross"])
    ap.add_argument("--n_test", type=int, default=250, help="shift-eval test subsample")
    ap.add_argument("--model_dir", default="results/lp/models",
                    help="base (uncorrected) checkpoints")
    ap.add_argument("--cpr_dir", default="results/lp",
                    help="in-distribution CPR run directory holding the "
                         "corrected checkpoints and their CSVs")
    ap.add_argument("--save_dir", default="results/constraint_shift")
    args = ap.parse_args()

    data = load_lp_data(args.prob, args.seed, args.deg, feat_dim=5,
                        grid=tuple(args.grid), num_item=args.num_item)
    xte, cte = data["x_test"], data["c_test"]

    opt_model = _quiet(data["opt_model"])
    if args.prob == "ks":
        shift_models = _ks_shift_models(data["weights"], args.ratios)
        train_key = "0.5"
    else:
        shift_models = _sp_shift_models(tuple(args.grid), args.sp_shifts)
        train_key = "forward"

    base_ckpt = (f"{args.model_dir}/{args.prob}_{args.base_method}"
                 f"_d{args.deg}_seed{args.seed}.pt")
    net0 = load_net(torch.load(base_ckpt, map_location="cpu"))

    cpr_ckpt, config_id, source_csv = _find_corrected_checkpoint(
        args.cpr_dir, args.prob, args.base_method, args.deg, args.seed)
    net1 = load_net(torch.load(cpr_ckpt, map_location="cpu"))
    print(f"  base : {base_ckpt}")
    print(f"  cpr  : {cpr_ckpt}  (config_id={config_id})", flush=True)

    rows = {}
    for name, m in shift_models:
        r0, mse0 = _regret_mse(net0, _quiet(m), xte, cte, args.n_test)
        r1, mse1 = _regret_mse(net1, m, xte, cte, args.n_test)
        rows[name] = dict(regret_base=r0, regret_cpr=r1, mse_base=mse0, mse_cpr=mse1)
        tag = " (train)" if name == train_key else ""
        print(f"  shift={name}{tag}: regret base={r0*100:.3f}% cpr={r1*100:.3f}% "
              f"({(r1-r0)*100:+.3f}pp) | MSE {mse0:.3f}->{mse1:.3f}", flush=True)

    result = dict(exp_type="cpr_constraint_shift", prob=args.prob,
                  base_method=args.base_method, deg=args.deg, seed=args.seed,
                  train_key=train_key, n_test=args.n_test,
                  source="corrected checkpoint from the in-distribution CPR run",
                  base_checkpoint=repo_path(base_ckpt),
                  base_checkpoint_sha256=_sha256_file(base_ckpt),
                  cpr_checkpoint=repo_path(cpr_ckpt),
                  cpr_checkpoint_sha256=_sha256_file(cpr_ckpt),
                  cpr_config_id=config_id,
                  cpr_source_csv=(repo_path(source_csv)
                                  if source_csv else None),
                  shifts=rows)
    os.makedirs(args.save_dir, exist_ok=True)
    out = (f"{args.save_dir}/cprshift_{args.prob}_{args.base_method}"
           f"_d{args.deg}_seed{args.seed}.json")
    payload = json.dumps(result, indent=2)
    tmp = f"{out}.tmp"
    with open(tmp, "w") as f:
        f.write(payload)
    os.replace(tmp, out)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
