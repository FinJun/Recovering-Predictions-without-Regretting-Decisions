from dataclasses import dataclass
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB
from sklearn.preprocessing import StandardScaler

from pyepo import EPO
from pyepo.model.opt import optModel


@dataclass(frozen=True)
class EnergySplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_valid: np.ndarray
    y_valid: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    permutation: np.ndarray
    feature_names: tuple


def upstream_cumulative_permutation(n_days, seed):
    permutation = np.arange(int(n_days))
    for loop_seed in range(int(seed) + 1):
        step = np.arange(int(n_days))
        np.random.RandomState(loop_seed).shuffle(step)
        permutation = permutation[step]
    return permutation


def read_load_config(path):
    lines = Path(path).read_text().splitlines()
    q = int(lines[0])
    n_resources = int(lines[1])
    n_machines = int(lines[2])
    idle, up, down, capacities = [], [], [], []
    for machine in range(n_machines):
        machine_row = lines[2 * machine + 3].split()
        idle.append(int(machine_row[1]))
        up.append(float(machine_row[2]))
        down.append(float(machine_row[3]))
        capacities.append(list(map(int, lines[2 * (machine + 2)].split())))

    lines_read = 2 * n_machines + 2
    n_tasks = int(lines[lines_read + 1])
    usages, durations, earliest, latest, powers = [], [], [], [], []
    for task in range(n_tasks):
        task_row = lines[2 * task + lines_read + 2].split()
        durations.append(int(task_row[1]))
        earliest.append(int(task_row[2]))
        latest.append(int(task_row[3]))
        powers.append(float(task_row[4]))
        usages.append(list(map(int, lines[2 * task + lines_read + 3].split())))

    return {
        "nbMachines": n_machines,
        "nbTasks": n_tasks,
        "nbResources": n_resources,
        "MC": capacities,
        "U": usages,
        "D": durations,
        "E": earliest,
        "L": latest,
        "P": powers,
        "idle": idle,
        "up": up,
        "down": down,
        "q": q,
    }


def load_official_energy_split(
        prices_path, seed=0, split_mode="upstream_cumulative"):
    frame = pd.read_csv(prices_path, sep=r"\s+", quotechar='"')
    frame = frame.drop(columns=[
        "#DateTime", "Holiday", "ActualWindProduction", "SystemLoadEP2",
        "ORKTemperature", "ORKWindspeed",
    ])
    frame.loc[frame["CO2Intensity"] == 0, "CO2Intensity"] = np.nan
    frame["CO2Intensity"] = frame["CO2Intensity"].interpolate()

    n_raw_days = len(frame) // 48
    keep_days = []
    for day in range(n_raw_days):
        block = frame.iloc[day * 48:(day + 1) * 48]
        if not block.isna().any(axis=None):
            keep_days.append(block)
    frame = pd.concat(keep_days, axis=0)
    frame = frame.drop(columns=["Day", "Year", "PeriodOfDay"])

    target = frame.pop("SMPEP2").to_numpy(dtype=np.float64)
    feature_names = tuple(frame.columns)
    features = frame.to_numpy(dtype=np.float64)
    if len(frame) % 48:
        raise ValueError("SEMO rows are not divisible into 48-slot days")
    n_days = len(frame) // 48

    chronological_train_days = int(0.70 * n_days)
    scaler = StandardScaler()
    split_row = chronological_train_days * 48
    features[:split_row] = scaler.fit_transform(features[:split_row])
    features[split_row:] = scaler.transform(features[split_row:])
    features = features.reshape(n_days, 48, -1)
    target = target.reshape(n_days, 48)

    if split_mode == "upstream_cumulative":
        permutation = upstream_cumulative_permutation(n_days, seed)
    elif split_mode == "independent":
        permutation = np.random.RandomState(seed).permutation(n_days)
    else:
        raise ValueError(
            "split_mode must be 'upstream_cumulative' or 'independent'")
    features = features[permutation]
    target = target[permutation]
    return EnergySplit(
        x_train=features[:552], y_train=target[:552],
        x_valid=features[552:652], y_valid=target[552:652],
        x_test=features[652:], y_test=target[652:],
        permutation=permutation, feature_names=feature_names,
    )


class EnergyScheduler:
    modelSense = 1

    def __init__(self, params, *, relax=False, threads=1, method=None):
        self.params = params
        self.relax = bool(relax)
        self.threads = int(threads)
        self.n_slots = 1440 // params["q"]
        self._build_model(method=method)

    def _build_model(self, method=None):
        p = self.params
        tasks = range(p["nbTasks"])
        machines = range(p["nbMachines"])
        resources = range(p["nbResources"])
        slots = range(self.n_slots)
        capacity_by_slot = p.get("MC_time")
        if capacity_by_slot is not None:
            expected_shape = (
                p["nbMachines"], p["nbResources"], self.n_slots)
            if np.asarray(capacity_by_slot).shape != expected_shape:
                raise ValueError(
                    "MC_time must have shape "
                    f"{expected_shape}, got "
                    f"{np.asarray(capacity_by_slot).shape}")
        keys = [
            (task, machine, start)
            for task in tasks for machine in machines
            for start in range(p["E"][task],
                               p["L"][task] - p["D"][task] + 1)
        ]

        model = gp.Model("semo_icon_cpr")
        model.Params.OutputFlag = 0
        model.Params.Seed = 0
        if self.threads > 0:
            model.Params.Threads = self.threads
        if method is not None:
            model.Params.Method = int(method)
        vtype = GRB.CONTINUOUS if self.relax else GRB.BINARY
        x = model.addVars(keys, lb=0.0, ub=1.0, vtype=vtype, name="x")

        model.addConstrs(
            gp.quicksum(x[task, machine, start]
                        for machine in machines
                        for start in range(
                            p["E"][task],
                            p["L"][task] - p["D"][task] + 1)) == 1
            for task in tasks)
        for resource in resources:
            for machine in machines:
                for slot in slots:
                    capacity = (
                        p["MC"][machine][resource]
                        if capacity_by_slot is None
                        else capacity_by_slot[machine][resource][slot]
                    )
                    model.addConstr(gp.quicksum(
                        x[task, machine, start] * p["U"][task][resource]
                        for task in tasks
                        for start in range(
                            max(p["E"][task], slot - p["D"][task] + 1),
                            min(slot, p["L"][task] - p["D"][task]) + 1)
                    ) <= capacity)
        model.ModelSense = GRB.MINIMIZE
        model.update()

        self._model = model
        self._x = x
        self._keys = keys
        self._vars = [x[key] for key in keys]
        n_vars = len(self._vars)
        objective_map = np.zeros((n_vars, self.n_slots), dtype=np.float64)
        scale = p["q"] / 60.0
        for idx, (task, _machine, start) in enumerate(keys):
            duration = p["D"][task]
            objective_map[idx, start:start + duration] = p["P"][task] * scale
        self.objective_map = objective_map

    @property
    def n_variables(self):
        return len(self._vars)

    def setObj(self, price):
        coefficients = self.objective_map @ np.asarray(price, dtype=np.float64)
        self._model.setObjective(gp.LinExpr(coefficients, self._vars), GRB.MINIMIZE)

    def solve(self):
        self._model.reset(0)
        self._model.optimize()
        if self._model.Status != GRB.OPTIMAL:
            raise RuntimeError(f"energy scheduling failed with status {self._model.Status}")
        decision = np.fromiter((var.X for var in self._vars), dtype=np.float64,
                               count=len(self._vars))
        return decision, float(self._model.ObjVal)

    def solve_price(self, price):
        self.setObj(price)
        decision, objective = self.solve()
        return decision, self.energy_profile(decision), objective

    def energy_profile(self, decision):
        return self.objective_map.T @ np.asarray(decision, dtype=np.float64)

    def true_cost(self, price, decision):
        return float(np.asarray(price, dtype=np.float64)
                     @ self.energy_profile(decision))


class PyEPOEnergyModel(optModel):
    def __init__(self, params, relax=False, threads=1, method=None):
        self.params = params
        self.relax = bool(relax)
        self.threads = int(threads)
        self.method = method
        self.modelSense = EPO.MINIMIZE
        self._cost = np.zeros(48, dtype=np.float64)
        super().__init__()

    def _getModel(self):
        self.scheduler = EnergyScheduler(
            self.params, relax=self.relax, threads=self.threads,
            method=self.method)
        variables = {i: var for i, var in enumerate(self.scheduler._vars)}
        return self.scheduler._model, variables

    @property
    def num_cost(self):
        return self.scheduler.n_slots

    def setObj(self, cost):
        cost = np.asarray(cost, dtype=np.float64).reshape(-1)
        if cost.shape != (self.num_cost,):
            raise ValueError(
                f"energy price must have shape ({self.num_cost},), "
                f"got {cost.shape}")
        self._cost = cost.copy()
        self.scheduler.setObj(cost)

    def solve(self):
        decision, solver_objective = self.scheduler.solve()
        profile = self.scheduler.energy_profile(decision)
        profile_objective = float(self._cost @ profile)
        if not np.isclose(profile_objective, solver_objective,
                          rtol=1e-8, atol=1e-5):
            raise RuntimeError(
                "price/profile objective disagrees with internal Gurobi model")
        return profile, profile_objective

    def copy(self):
        return type(self)(
            self.params, relax=self.relax, threads=self.threads,
            method=self.method)

    def relax_model(self):
        return type(self)(
            self.params, relax=True, threads=self.threads, method=self.method)
