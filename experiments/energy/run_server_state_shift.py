import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB


_ROOT = Path(__file__).resolve().parents[2]
for path in (_ROOT / "pkg", _ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.energy.energy_problem import (
    load_official_energy_split, read_load_config)
from experiments.energy.ltr_methods import (
    PYEPO_REGRET_EPS, PYEPO_REGRET_METRIC, predict,
    pyepo_regret_from_objectives)
from experiments.energy.result_artifacts import (
    array_sha256, load_linear, spo_base_cpr_checkpoints)
from experiments.energy.run_ltr_cpr import _set_runtime, _sha256
from experiments.energy.run_pyepo_cpr import (
    EXPECTED_SOURCE_COMMIT, _read_source_git_head)


class FullICONServerStateScheduler:
    modelSense = 1

    def __init__(
            self, params, overhead_scale=1.0, threads=1, *,
            relax=False, reset_between_solves=True):
        self.params = params
        self.overhead_scale = float(overhead_scale)
        self.threads = int(threads)
        self.relax = bool(relax)
        self.reset_between_solves = bool(reset_between_solves)
        if self.overhead_scale < 0 or not np.isfinite(self.overhead_scale):
            raise ValueError("overhead scale must be finite and nonnegative")
        self.n_slots = 1440 // params["q"]
        self._build()

    def _build(self):
        p = self.params
        tasks = range(p["nbTasks"])
        machines = range(p["nbMachines"])
        resources = range(p["nbResources"])
        slots = range(self.n_slots)
        keys = [
            (task, machine, start)
            for task in tasks for machine in machines
            for start in range(
                p["E"][task], p["L"][task] - p["D"][task] + 1)
        ]
        model = gp.Model("full_icon_server_state")
        model.Params.OutputFlag = 0
        model.Params.Seed = 0
        model.Params.Threads = self.threads
        self.mip_gap = float(model.Params.MIPGap)
        self.mip_gap_abs = float(model.Params.MIPGapAbs)
        vtype = GRB.CONTINUOUS if self.relax else GRB.BINARY
        x = model.addVars(
            keys, lb=0.0, ub=1.0, vtype=vtype, name="x")
        v = model.addVars(
            machines, slots, lb=0.0, ub=1.0, vtype=vtype, name="v")
        y = model.addVars(
            machines, slots, lb=0.0, ub=1.0, vtype=vtype, name="y")
        z = model.addVars(
            machines, slots, lb=0.0, ub=1.0, vtype=vtype, name="z")

        model.addConstrs(
            gp.quicksum(
                x[task, machine, start]
                for machine in machines
                for start in range(
                    p["E"][task], p["L"][task] - p["D"][task] + 1)
            ) == 1
            for task in tasks)
        for resource in resources:
            for machine in machines:
                for slot in slots:
                    model.addConstr(gp.quicksum(
                        x[task, machine, start] * p["U"][task][resource]
                        for task in tasks
                        for start in range(
                            max(p["E"][task], slot - p["D"][task] + 1),
                            min(slot, p["L"][task] - p["D"][task]) + 1)
                    ) <= p["MC"][machine][resource] * v[machine, slot])

        for machine in machines:
            model.addConstr(v[machine, 0] == y[machine, 0])
            for slot in range(1, self.n_slots):
                model.addConstr(
                    v[machine, slot] - v[machine, slot - 1]
                    == y[machine, slot] - z[machine, slot - 1])
                model.addConstr(
                    y[machine, slot] + z[machine, slot - 1] <= 1)
            model.addConstr(z[machine, self.n_slots - 1]
                            == v[machine, self.n_slots - 1])

        model.ModelSense = GRB.MINIMIZE
        model.update()
        self._model = model
        self._keys = keys
        self._x = x
        self._v = v
        self._y = y
        self._z = z
        self._vars = (
            [x[key] for key in keys]
            + [v[machine, slot] for machine in machines for slot in slots]
            + [y[machine, slot] for machine in machines for slot in slots]
            + [z[machine, slot] for machine in machines for slot in slots]
        )
        n_x = len(keys)
        n_state = p["nbMachines"] * self.n_slots
        self.x_slice = slice(0, n_x)
        self.v_slice = slice(n_x, n_x + n_state)
        self.y_slice = slice(n_x + n_state, n_x + 2 * n_state)
        self.z_slice = slice(n_x + 2 * n_state, n_x + 3 * n_state)
        objective_map = np.zeros(
            (len(self._vars), self.n_slots), dtype=np.float64)
        objective_offset = np.zeros(len(self._vars), dtype=np.float64)
        slot_hours = p["q"] / 60.0
        energy_scale = slot_hours / 1000.0
        row = 0
        for task, _machine, start in keys:
            objective_map[
                row, start:start + p["D"][task]
            ] = p["P"][task] * energy_scale
            row += 1
        for machine in machines:
            for slot in slots:
                objective_map[row, slot] = (
                    self.overhead_scale
                    * p["idle"][machine] * energy_scale)
                row += 1
        for machine in machines:
            for _slot in slots:
                objective_offset[row] = p["up"][machine]
                row += 1
        for machine in machines:
            for _slot in slots:
                objective_offset[row] = p["down"][machine]
                row += 1
        if row != len(self._vars):
            raise AssertionError("full ICON objective assembly is incomplete")
        self.objective_map = objective_map
        self.objective_offset = objective_offset

    @property
    def n_variables(self):
        return len(self._vars)

    def objective_coefficients(self, price, switching_scale=1.0):
        price = np.asarray(price, dtype=np.float64).reshape(-1)
        if price.shape != (self.n_slots,):
            raise ValueError("price must have one value per time slot")
        return (
            self.objective_map @ price
            + float(switching_scale) * self.objective_offset)

    def set_objective(self, price, switching_scale=1.0):
        coefficients = self.objective_coefficients(
            price, switching_scale=switching_scale)
        self._model.setObjective(
            gp.LinExpr(coefficients, self._vars), GRB.MINIMIZE)

    def solve_price(self, price, switching_scale=1.0):
        self.set_objective(price, switching_scale=switching_scale)
        if self.reset_between_solves:
            self._model.reset(0)
        self._model.optimize()
        if self._model.Status != GRB.OPTIMAL:
            raise RuntimeError(
                f"full ICON solve failed with status {self._model.Status}")
        signature = np.fromiter(
            (variable.X for variable in self._vars),
            dtype=np.float64, count=len(self._vars))
        profile = self.objective_map.T @ signature
        switching_cost = (
            float(switching_scale)
            * float(self.objective_offset @ signature))
        objective = float(np.asarray(price) @ profile) + switching_cost
        if not np.isclose(
                objective, self._model.ObjVal, atol=1e-7, rtol=1e-10):
            raise RuntimeError("full ICON objective reconstruction failed")
        return (
            signature,
            profile,
            float(switching_cost),
            objective,
        )

    def solve_training(self, price):
        decision, profile, _switching, objective = self.solve_price(price)
        return decision, profile, objective

    def set_mip_tolerances(self, relative_gap, absolute_gap):
        self.mip_gap = float(relative_gap)
        self.mip_gap_abs = float(absolute_gap)
        self._model.Params.MIPGap = self.mip_gap
        self._model.Params.MIPGapAbs = self.mip_gap_abs


class FullICONServerStatePool:
    modelSense = 1

    def __init__(
            self, params, overhead_scale=1.0, workers=1,
            threads_per_worker=1):
        self.params = params
        self.overhead_scale = float(overhead_scale)
        self.workers = max(1, int(workers))
        self.threads = max(1, int(threads_per_worker))
        self.relax = False
        self.schedulers = [
            FullICONServerStateScheduler(
                params, overhead_scale=overhead_scale,
                threads=self.threads, reset_between_solves=False)
            for _ in range(self.workers)
        ]
        self.mip_gap = self.schedulers[0].mip_gap
        self.mip_gap_abs = self.schedulers[0].mip_gap_abs
        first = self.schedulers[0]
        self.n_slots = first.n_slots
        self.objective_map = first.objective_map
        self.objective_offset = first.objective_offset
        self.x_slice = first.x_slice
        self.v_slice = first.v_slice
        self.y_slice = first.y_slice
        self.z_slice = first.z_slice
        self._executor = ThreadPoolExecutor(max_workers=self.workers)

    def objective_coefficients(self, price, switching_scale=1.0):
        return self.schedulers[0].objective_coefficients(
            price, switching_scale=switching_scale)

    def solve_price(self, price, switching_scale=1.0):
        return self.schedulers[0].solve_price(
            price, switching_scale=switching_scale)

    def set_mip_tolerances(self, relative_gap, absolute_gap):
        self.mip_gap = float(relative_gap)
        self.mip_gap_abs = float(absolute_gap)
        for scheduler in self.schedulers:
            scheduler.set_mip_tolerances(
                self.mip_gap, self.mip_gap_abs)

    def solve_many(self, prices, switching_scale=1.0):
        prices = np.asarray(prices, dtype=np.float64)
        if len(prices) == 0:
            return []
        index_chunks = [
            chunk for chunk in np.array_split(
                np.arange(len(prices)), min(self.workers, len(prices)))
            if len(chunk)
        ]

        def solve_chunk(worker_index, indices):
            scheduler = self.schedulers[worker_index]
            return [
                (int(index), scheduler.solve_price(
                    prices[index], switching_scale=switching_scale))
                for index in indices
            ]

        futures = [
            self._executor.submit(solve_chunk, worker, indices)
            for worker, indices in enumerate(index_chunks)
        ]
        ordered = [None] * len(prices)
        for future in futures:
            for index, result in future.result():
                ordered[index] = result
        return ordered


def _scheduler_hash(scheduler):
    payload = {
        "params": scheduler.params,
        "overhead_scale": scheduler.overhead_scale,
        "threads": scheduler.threads,
        "parallel_workers": int(getattr(scheduler, "workers", 1)),
        "mip_gap": float(getattr(scheduler, "mip_gap", 1e-4)),
        "mip_gap_abs": float(getattr(scheduler, "mip_gap_abs", 1e-10)),
        "relax": scheduler.relax,
        "formulation": "official_full_icon_server_state_eur_mwh_v3",
    }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def _cached_solutions(scheduler, prices, path, label):
    price_hash = array_sha256(prices)
    scheduler_hash = _scheduler_hash(scheduler)
    if path.exists():
        cached = np.load(path)
        if (
            str(cached["price_sha256"].item()) == price_hash
            and str(cached["scheduler_sha256"].item()) == scheduler_hash
        ):
            return (
                cached["signatures"], cached["profiles"],
                cached["switching_costs"], cached["objectives"])

    partial_path = path.with_suffix(".partial.npz")
    signatures, profiles, switching_costs, objectives = [], [], [], []
    if partial_path.exists():
        cached = np.load(partial_path)
        if (
            str(cached["price_sha256"].item()) == price_hash
            and str(cached["scheduler_sha256"].item()) == scheduler_hash
        ):
            signatures = list(cached["signatures"])
            profiles = list(cached["profiles"])
            switching_costs = list(cached["switching_costs"])
            objectives = list(cached["objectives"])
            print(
                f"[{label}] resumed {len(signatures)}/{len(prices)}",
                flush=True)

    prices = np.asarray(prices, dtype=np.float64)
    index = len(signatures)
    while index < len(prices):
        stop = min(index + 25, len(prices))
        if hasattr(scheduler, "solve_many"):
            batch = scheduler.solve_many(prices[index:stop])
        else:
            batch = [
                scheduler.solve_price(price)
                for price in prices[index:stop]
            ]
        for signature, profile, switching, objective in batch:
            signatures.append(signature)
            profiles.append(profile)
            switching_costs.append(switching)
            objectives.append(objective)
        index = stop
        if index % 25 == 0 or index == len(prices):
            print(f"[{label}] {index}/{len(prices)}", flush=True)
            partial_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                partial_path,
                signatures=np.asarray(signatures),
                profiles=np.asarray(profiles),
                switching_costs=np.asarray(switching_costs),
                objectives=np.asarray(objectives),
                price_sha256=np.asarray(price_hash),
                scheduler_sha256=np.asarray(scheduler_hash))
    arrays = (
        np.asarray(signatures), np.asarray(profiles),
        np.asarray(switching_costs), np.asarray(objectives))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        signatures=arrays[0], profiles=arrays[1],
        switching_costs=arrays[2], objectives=arrays[3],
        price_sha256=np.asarray(price_hash),
        scheduler_sha256=np.asarray(scheduler_hash))
    partial_path.unlink(missing_ok=True)
    return arrays


def _conditional_regret(realized, optimum, mask):
    if not np.any(mask):
        return float("nan")
    gaps = np.asarray(realized)[mask] - np.asarray(optimum)[mask]
    denominator = (
        float(np.sum(np.abs(np.asarray(optimum)[mask]))) + PYEPO_REGRET_EPS)
    return float(np.sum(gaps) / denominator)


def _run_seed(args, params, prices_path, load, seed):
    split = load_official_energy_split(
        prices_path, seed=seed, split_mode="upstream_cumulative")
    n_test = min(args.n_test or len(split.x_test), len(split.x_test))
    x_test, y_test = split.x_test[:n_test], split.y_test[:n_test]
    results_dir = (
        args.cpr_results_dir if args.cpr_results_dir is not None
        else _ROOT / "results" / f"energy_load{load}_cpr")
    source_manifest_path, _manifest, checkpoints = spo_base_cpr_checkpoints(
        results_dir, load, seed)
    predictions = {
        name: predict(load_linear(path, x_test.shape[-1]), x_test)
        for name, path in checkpoints.items()
    }
    mse = {
        name: float(np.mean((value - y_test) ** 2))
        for name, value in predictions.items()
    }

    rows = []
    cache_dir = args.output_dir / "cache"
    for overhead_scale in sorted(set(args.overhead_scales)):
        scheduler = FullICONServerStateScheduler(
            params, overhead_scale=overhead_scale, threads=args.threads)
        token = f"{overhead_scale:g}".replace(".", "p")
        true_signature, true_profile, true_switch, true_objective = (
            _cached_solutions(
                scheduler, y_test,
                cache_dir / (
                    f"load{load}_seed{seed}_overhead{token}_true_"
                    f"test{n_test}.npz"),
                f"load{load} seed{seed} overhead={overhead_scale:g} true"))
        optimum = (
            np.sum(y_test * true_profile, axis=1) + true_switch)
        if not np.allclose(
                optimum, true_objective, atol=1e-6, rtol=1e-10):
            raise AssertionError("true objective reconstruction failed")

        outputs = {}
        for method in ("base", "cpr"):
            checkpoint_token = _sha256(checkpoints[method])[:12]
            signature, profile, switching, _ = _cached_solutions(
                scheduler, predictions[method],
                cache_dir / (
                    f"load{load}_seed{seed}_overhead{token}_{method}_"
                    f"{checkpoint_token}_test{n_test}.npz"),
                f"load{load} seed{seed} overhead={overhead_scale:g} "
                f"{method}")
            realized = np.sum(y_test * profile, axis=1) + switching
            outputs[method] = {
                "signature": signature,
                "profile": profile,
                "switching": switching,
                "realized": realized,
                **pyepo_regret_from_objectives(realized, optimum),
            }

        disagreement = ~np.all(np.isclose(
            outputs["base"]["profile"], outputs["cpr"]["profile"],
            atol=1e-7, rtol=0.0), axis=1)
        for method in ("base", "cpr"):
            rows.append({
                "load": load,
                "seed": seed,
                "overhead_scale": overhead_scale,
                "method": method,
                "mse": mse[method],
                "regret": outputs[method]["regret"],
                "base_cpr_disagreement": float(np.mean(disagreement)),
                "conditional_regret": _conditional_regret(
                    outputs[method]["realized"], optimum, disagreement),
                "mean_realized_cost":
                    float(np.mean(outputs[method]["realized"])),
                "mean_optimal_cost": float(np.mean(optimum)),
                "mean_switching_cost":
                    float(np.mean(outputs[method]["switching"])),
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"energy_server_state_shift_load{load}_seed{seed}"
    result_path = args.output_dir / f"{stem}.csv"
    manifest_path = args.output_dir / f"{stem}_manifest.json"
    pd.DataFrame(rows).to_csv(result_path, index=False)
    manifest_path.write_text(json.dumps({
        "experiment": "energy_server_state_formulation_shift",
        "config": {
            "load": load,
            "seed": seed,
            "overhead_scales": sorted(set(args.overhead_scales)),
            "n_test": n_test,
            "threads": args.threads,
            "regret_metric": PYEPO_REGRET_METRIC,
            "predictors_retrained": False,
            "cpr_recomputed": False,
            "scale_zero": "reduced LTR task-energy formulation",
            "scale_one": "official ICON idle/startup/shutdown formulation",
        },
        "source_manifest": str(source_manifest_path),
        "checkpoints": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in checkpoints.items()
        },
        "all_solves_optimal": True,
        "results": rows,
        "artifact": str(result_path),
    }, indent=2), encoding="utf-8")
    print(f"saved {result_path}", flush=True)
    return rows


def build_parser():
    parser = argparse.ArgumentParser(
        description="Fixed Base/CPR under full ICON server-state costs")
    parser.add_argument(
        "--loads", nargs="+", type=int, choices=[1, 2], default=[1, 2])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--overhead-scales", nargs="+", type=float,
        default=[0.0, 0.25, 0.5, 1.0])
    parser.add_argument(
        "--source-root", type=Path,
        default=_ROOT / "third_party" / "ltr-predopt" / "EnergyExperiment")
    parser.add_argument("--cpr-results-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir", type=Path,
        default=_ROOT / "results" / "energy_server_state_shift")
    parser.add_argument("--n-test", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if any(
            not np.isfinite(value) or value < 0
            for value in args.overhead_scales):
        raise ValueError("overhead scales must be finite and nonnegative")
    if _read_source_git_head(args.source_root) != EXPECTED_SOURCE_COMMIT:
        raise RuntimeError("LTR-PredOpt source commit mismatch")
    prices_path = args.source_root / "prices2013.dat"
    all_rows = []
    for load in args.loads:
        params = read_load_config(
            args.source_root / "EnergyCost" / f"load{load}" / "day01.txt")
        for seed in args.seeds:
            _set_runtime(seed, args.threads)
            all_rows.extend(
                _run_seed(args, params, prices_path, load, seed))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "energy_server_state_shift_summary.csv"
    pd.DataFrame(all_rows).to_csv(summary_path, index=False)
    print(f"saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
