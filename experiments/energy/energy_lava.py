import hashlib
import json
import time
from pathlib import Path

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from experiments.energy.energy_problem import EnergyScheduler
from projection.training.lava import (
    convert_to_slack_form, get_adjacent_vertices, get_constraints_matrix)


DEFAULT_ENERGY_LAVA_BASIS_CAP = 100


def lava_adjacency_version(basis_cap):
    basis_cap = int(basis_cap)
    if basis_cap == 100:
        return "energy-profile-tnp100-v8"
    if basis_cap == 250:
        return "energy-profile-tnp250-v7"
    raise ValueError("energy LAVA basis_cap must be either 100 or 250")


def build_energy_lava_relaxation(params, threads=1):
    scheduler = EnergyScheduler(
        params, relax=True, threads=threads, method=1)
    for variable in scheduler._vars:
        variable.UB = GRB.INFINITY
    scheduler._model.update()
    return scheduler


def _scheduler_fingerprint(
        scheduler, basis_cap=DEFAULT_ENERGY_LAVA_BASIS_CAP):
    basis_cap = int(basis_cap)
    version = lava_adjacency_version(basis_cap)
    payload = {
        "version": version,
        "params": scheduler.params,
        "objective_map_shape": scheduler.objective_map.shape,
        "objective_map_sha256": hashlib.sha256(
            np.ascontiguousarray(scheduler.objective_map).view(np.uint8)
        ).hexdigest(),
        "gurobi_version": gp.gurobi.version(),
        "solver_method": 1,
        "solver_seed": 0,
        "threads": scheduler.threads,
    }
    if basis_cap != 250:
        payload["basis_cap"] = basis_cap
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def _decision_key(decision, fingerprint):
    digest = hashlib.sha256(fingerprint.encode("ascii"))
    digest.update(np.ascontiguousarray(
        np.round(decision, decimals=10), dtype=np.float64).view(np.uint8))
    return digest.hexdigest()[:24]


def _compressed_profiles(profiles, original_profile):
    profiles = np.asarray(profiles, dtype=np.float64)
    if profiles.size == 0:
        return (np.zeros((1, len(original_profile)), dtype=np.float64),
                np.zeros(1, dtype=np.float64))
    rounded = np.round(profiles, decimals=9)
    _unique, indices, inverse = np.unique(
        rounded, axis=0, return_index=True, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    order = np.argsort(indices)
    profiles = profiles[np.sort(indices)]
    counts = counts[order]
    keep = ~np.all(np.isclose(
        profiles, np.asarray(original_profile), atol=1e-9, rtol=0.0), axis=1)
    profiles = profiles[keep]
    counts = counts[keep]
    if len(profiles):
        return profiles, counts
    return (np.zeros((1, len(original_profile)), dtype=np.float64),
            np.zeros(1, dtype=np.float64))


def precompute_energy_lava_profiles(
        params, prices, cache_dir, *, threads=1, progress=True,
        basis_cap=DEFAULT_ENERGY_LAVA_BASIS_CAP):
    prices = np.asarray(prices, dtype=np.float64)
    basis_cap = int(basis_cap)
    version = lava_adjacency_version(basis_cap)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    scheduler = build_energy_lava_relaxation(params, threads=threads)
    fingerprint = _scheduler_fingerprint(scheduler, basis_cap)

    started = time.time()
    slack_model = convert_to_slack_form(scheduler._model)
    slack_model.Params.Threads = max(1, int(threads))
    slack_model.Params.Method = 1
    slack_model.Params.Seed = 0
    matrix, _rhs = get_constraints_matrix(slack_model)
    slack_model.optimize()
    slack_variables = slack_model.getVars()
    slack_constraints = slack_model.getConstrs()
    zero_vbasis = slack_model.getAttr(GRB.Attr.VBasis, slack_variables)
    zero_cbasis = slack_model.getAttr(GRB.Attr.CBasis, slack_constraints)

    relaxed_profiles = []
    adjacent_profiles = []
    adjacent_weights = []
    cache_hits = 0
    enumerated = 0
    seen_keys = set()
    cap_hits = 0
    max_queue_remaining = 0
    for index, price in enumerate(prices):
        internal_cost = scheduler.objective_map @ price
        slack_model.reset(0)
        slack_model.setAttr(GRB.Attr.VBasis, slack_variables, zero_vbasis)
        slack_model.setAttr(GRB.Attr.CBasis, slack_constraints, zero_cbasis)
        slack_model.setObjective(gp.quicksum(
            internal_cost[k] * slack_variables[k]
            for k in range(scheduler.n_variables)), GRB.MINIMIZE)
        slack_model.optimize()
        if slack_model.Status != GRB.OPTIMAL:
            raise RuntimeError(
                f"LAVA slack solve failed with status {slack_model.Status}")
        decision = np.fromiter(
            (variable.X for variable in
             slack_variables[:scheduler.n_variables]),
            dtype=np.float64, count=scheduler.n_variables)
        profile = scheduler.energy_profile(decision)
        key = _decision_key(decision, fingerprint)
        seen_keys.add(key)
        path = cache_dir / f"{key}.npz"
        if path.exists():
            cached = np.load(path)
            if (str(cached["fingerprint"].item()) != fingerprint
                    or cached["profiles"].ndim != 2
                    or cached["profiles"].shape[1] != scheduler.n_slots
                    or cached["weights"].shape != (len(cached["profiles"]),)
                    or _decision_key(cached["decision"], fingerprint) != key):
                raise RuntimeError(f"invalid LAVA adjacency cache: {path}")
            neighbors = np.asarray(cached["profiles"], dtype=np.float64)
            weights = np.asarray(cached["weights"], dtype=np.float64)
            diagnostics = json.loads(str(cached["diagnostics"].item()))
            cache_hits += 1
        else:
            rng_state = np.random.get_state()
            np.random.seed(int(key[:8], 16))
            try:
                internal_neighbors, diagnostics = get_adjacent_vertices(
                    slack_model, matrix, return_diagnostics=True,
                    basis_cap=basis_cap)
            finally:
                np.random.set_state(rng_state)
            internal_neighbors = [
                np.asarray(vertex, dtype=np.float64)[:scheduler.n_variables]
                for vertex in internal_neighbors]
            if not internal_neighbors:
                raise RuntimeError(
                    "LAVA adjacency enumeration returned no neighbors")
            neighbors, weights = _compressed_profiles(
                [scheduler.energy_profile(vertex)
                 for vertex in internal_neighbors], profile)
            diagnostics = dict(diagnostics)
            diagnostics["internal_neighbor_count"] = len(internal_neighbors)
            diagnostics["projected_neighbor_count"] = (
                int(np.count_nonzero(weights)))
            diagnostics["projected_neighbor_multiplicity"] = int(weights.sum())
            np.savez_compressed(
                path, profiles=neighbors, weights=weights,
                fingerprint=np.asarray(fingerprint),
                decision=np.asarray(decision, dtype=np.float64),
                diagnostics=np.asarray(json.dumps(diagnostics, sort_keys=True)))
            enumerated += 1
        cap_hits += int(diagnostics.get("cap_hit", False))
        max_queue_remaining = max(
            max_queue_remaining, int(diagnostics.get("queue_remaining", 0)))
        relaxed_profiles.append(profile)
        adjacent_profiles.append(neighbors)
        adjacent_weights.append(weights)
        if progress:
            print(
                f"[LAVA adjacency] {index + 1}/{len(prices)} "
                f"profiles={np.count_nonzero(weights)} "
                f"multiplicity={int(weights.sum())} cache_hits={cache_hits}",
                flush=True)

    return (
        np.asarray(relaxed_profiles, dtype=np.float64),
        adjacent_profiles,
        adjacent_weights,
        {
            "version": version,
            "basis_cap": basis_cap,
            "seconds": time.time() - started,
            "cache_hits": cache_hits,
            "enumerated_vertices": enumerated,
            "unique_vertices": len(seen_keys),
            "cap_hit_instances": cap_hits,
            "max_queue_remaining": max_queue_remaining,
            "complete_for_observed_vertices": bool(cap_hits == 0),
            "adjacency_semantics": (
                f"LAVA-TNP{basis_cap} mapped and multiplicity-preserving; "
                "complete "
                "for a vertex only when its cap_hit flag is false"),
            "slack_variables": int(slack_model.NumVars),
            "slack_equalities": int(slack_model.NumConstrs),
            "solver": {
                "name": "Gurobi dual simplex",
                "version": list(gp.gurobi.version()),
                "method": 1,
                "seed": 0,
                "threads": max(1, int(threads)),
            },
        },
    )
