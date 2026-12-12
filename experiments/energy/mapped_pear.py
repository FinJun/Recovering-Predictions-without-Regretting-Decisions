import numpy as np
import torch
import torch.nn as nn

from pyepo.func.normal_injection import NormalInjectionProjection
from pyepo.model.opt import optModel


def objective_rms_scale(prices, objective_map, objective_offset=None):
    prices = np.asarray(prices, dtype=np.float64)
    objective_map = np.asarray(objective_map, dtype=np.float64)
    internal_costs = prices @ objective_map.T
    if objective_offset is not None:
        internal_costs = internal_costs + np.asarray(
            objective_offset, dtype=np.float64).reshape(1, -1)
    scale = float(np.sqrt(np.mean(internal_costs ** 2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Energy PEAR objective scale must be positive")
    return scale


class EnergyObjectivePEAR(nn.Module):
    def __init__(self, optmodel, objective_map, objective_scale,
                 objective_offset=None,
                 epsilon=0.0,
                 forward_smoothing=0.1, ni_eta=0.1, ni_reg=1e-8,
                 ni_delta=1e-6):
        super().__init__()
        if not isinstance(optmodel, optModel):
            raise TypeError("optmodel must be a PyEPO optModel")
        objective_map = np.asarray(objective_map, dtype=np.float64)
        objective_scale = float(objective_scale)
        n_variables = len(optmodel._model.getVars())
        if (objective_map.ndim != 2
                or objective_map.shape[0] != n_variables):
            raise ValueError(
                "objective_map must have shape "
                f"({n_variables}, prediction_dim)")
        if not np.isfinite(objective_scale) or objective_scale <= 0:
            raise ValueError("objective_scale must be positive")
        self.prediction_dim = objective_map.shape[1]
        self.objective_scale = objective_scale
        self.register_buffer(
            "scaled_objective_map",
            torch.as_tensor(
                objective_map / objective_scale, dtype=torch.float32))
        if objective_offset is None:
            objective_offset = np.zeros(n_variables, dtype=np.float64)
        objective_offset = np.asarray(
            objective_offset, dtype=np.float64).reshape(-1)
        if objective_offset.shape != (n_variables,):
            raise ValueError(
                f"objective_offset must have shape ({n_variables},)")
        self.register_buffer(
            "scaled_objective_offset",
            torch.as_tensor(
                objective_offset / objective_scale, dtype=torch.float32))
        self.pear = NormalInjectionProjection(
            optmodel, epsilon=epsilon,
            forward_smoothing=forward_smoothing, ni_eta=ni_eta,
            ni_reg=ni_reg, ni_delta=ni_delta)

    def forward(self, predicted_cost, true_cost):
        if (predicted_cost.shape[-1] != self.prediction_dim
                or true_cost.shape[-1] != self.prediction_dim):
            raise ValueError(
                f"expected prediction dimension {self.prediction_dim}, "
                f"got {predicted_cost.shape[-1]}")
        objective_map = self.scaled_objective_map.to(
            dtype=predicted_cost.dtype, device=predicted_cost.device)
        objective_offset = self.scaled_objective_offset.to(
            dtype=predicted_cost.dtype, device=predicted_cost.device)
        predicted_objective = (
            predicted_cost @ objective_map.T + objective_offset)
        true_objective = true_cost @ objective_map.T + objective_offset
        return self.pear(predicted_objective, true_objective)
