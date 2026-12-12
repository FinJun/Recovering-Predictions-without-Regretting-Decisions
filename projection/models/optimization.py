
import pyepo


def build_model(problem, grid=None, weights=None, caps=None):
    if problem == "sp":
        return pyepo.model.grb.shortestPathModel(grid)
    elif problem == "ks":
        return pyepo.model.grb.knapsackModel(weights, caps)
    else:
        raise ValueError(f"Unknown problem: {problem}")
