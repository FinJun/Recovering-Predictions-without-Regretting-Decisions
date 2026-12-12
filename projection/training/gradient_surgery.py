
from math import sqrt

import torch


GRADIENT_SURGERY_METHODS = ("none", "pcgrad", "cagrad")


def _gradient_diagnostics(grads):
    g1, g2 = grads
    g11 = torch.dot(g1, g1).item()
    g12 = torch.dot(g1, g2).item()
    g22 = torch.dot(g2, g2).item()
    denom = sqrt(max(g11 * g22, 0.0))
    cosine = g12 / denom if denom > 0 else float("nan")
    return g11, g12, g22, cosine


def combine_two_gradients(grads, method, cagrad_c=0.4):
    if grads.ndim != 2 or grads.shape[0] != 2:
        raise ValueError(
            f"expected gradients with shape (2, n_parameters), got {tuple(grads.shape)}")
    if method not in GRADIENT_SURGERY_METHODS[1:]:
        raise ValueError(f"unknown gradient surgery method: {method!r}")

    g1, g2 = grads
    g11, g12, g22, cosine = _gradient_diagnostics(grads)
    diagnostics = {
        "conflict": float(g12 < 0),
        "cosine": cosine,
        "cagrad_weight": float("nan"),
    }

    if method == "pcgrad":
        if g12 >= 0:
            return g1 + g2, diagnostics

        projected_g1 = g1 - (g12 / max(g22, 1e-12)) * g2
        projected_g2 = g2 - (g12 / max(g11, 1e-12)) * g1
        return projected_g1 + projected_g2, diagnostics

    if not 0 <= cagrad_c < 1:
        raise ValueError(f"cagrad_c must be in [0, 1), got {cagrad_c}")

    from scipy.optimize import minimize_scalar

    smoothing = 1e-4
    g0 = (g1 + g2) / 2
    g0_norm = 0.5 * sqrt(max(g11 + g22 + 2 * g12 + smoothing, 0.0))
    coefficient = cagrad_c * g0_norm

    def objective(weight):
        gw_norm_sq = (
            weight * weight * g11
            + (1 - weight) * (1 - weight) * g22
            + 2 * weight * (1 - weight) * g12
        )
        gw_dot_g0 = 0.5 * (
            weight * (g11 + g12)
            + (1 - weight) * (g12 + g22)
        )
        return gw_dot_g0 + coefficient * sqrt(max(gw_norm_sq + smoothing, 0.0))

    result = minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded")
    if not result.success:
        raise RuntimeError(f"CAGrad scalar optimization failed: {result.message}")

    weight = float(result.x)
    gw = weight * g1 + (1 - weight) * g2
    gw_norm = sqrt(max(
        weight * weight * g11
        + (1 - weight) * (1 - weight) * g22
        + 2 * weight * (1 - weight) * g12
        + smoothing,
        0.0,
    ))
    lagrange = coefficient / (gw_norm + smoothing)

    combined = 2 * (g0 + lagrange * gw) / (1 + cagrad_c)
    diagnostics["cagrad_weight"] = weight
    return combined, diagnostics


def apply_gradient_surgery(losses, parameters, method, cagrad_c=0.4):
    if len(losses) != 2:
        raise ValueError(f"gradient surgery requires exactly two losses, got {len(losses)}")

    parameters = [parameter for parameter in parameters if parameter.requires_grad]
    if not parameters:
        raise ValueError("gradient surgery received no trainable parameters")

    task_gradients = []
    task_masks = []
    for index, loss in enumerate(losses):
        gradients = torch.autograd.grad(
            loss,
            parameters,
            retain_graph=index == 0,
            allow_unused=True,
        )
        task_masks.append([gradient is not None for gradient in gradients])
        task_gradients.append(torch.cat([
            (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
            for parameter, gradient in zip(parameters, gradients)
        ]))

    combined, diagnostics = combine_two_gradients(
        torch.stack(task_gradients), method=method, cagrad_c=cagrad_c)

    offset = 0
    for parameter_index, parameter in enumerate(parameters):
        next_offset = offset + parameter.numel()
        if task_masks[0][parameter_index] or task_masks[1][parameter_index]:
            parameter.grad = combined[offset:next_offset].view_as(parameter).detach().clone()
        else:
            parameter.grad = None
        offset = next_offset

    return diagnostics
