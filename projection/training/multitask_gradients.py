
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize


CAGRAD_SOURCE = {
    "repository": "https://github.com/Cranial-XIX/CAGrad",
    "commit": "dc3d48152b6196945cfd56144879b9d42353b095",
    "reference_file": "nyuv2/utils.py",
}
GRADIENT_COMBINERS = ("sum", "cagrad")


def flatten_loss_gradients(losses, parameters):
    losses = tuple(losses)
    parameters = tuple(parameters)
    if not losses:
        raise ValueError("at least one task loss is required")
    if not parameters:
        raise ValueError("at least one trainable parameter is required")

    task_gradients = []
    for task, loss in enumerate(losses):
        gradients = torch.autograd.grad(
            loss,
            parameters,
            retain_graph=task < len(losses) - 1,
            allow_unused=True,
        )
        task_gradients.append(torch.cat([
            (
                torch.zeros_like(parameter).reshape(-1)
                if gradient is None else gradient.reshape(-1)
            )
            for parameter, gradient in zip(parameters, gradients)
        ]))
    return torch.stack(task_gradients)


def assign_flat_gradient(parameters, gradient):
    parameters = tuple(parameters)
    if gradient.ndim != 1:
        raise ValueError("combined gradient must be one-dimensional")
    expected = sum(parameter.numel() for parameter in parameters)
    if gradient.numel() != expected:
        raise ValueError(
            f"gradient has {gradient.numel()} entries; expected {expected}")
    offset = 0
    for parameter in parameters:
        stop = offset + parameter.numel()
        parameter.grad = gradient[offset:stop].view_as(parameter).clone()
        offset = stop


def _gradient_diagnostics(task_gradients, combined):
    norms = task_gradients.norm(dim=1)
    pairwise_cosines = []
    conflicts = 0
    pairs = 0
    for left in range(len(task_gradients)):
        for right in range(left + 1, len(task_gradients)):
            dot = torch.dot(task_gradients[left], task_gradients[right])
            denominator = norms[left] * norms[right]
            cosine = (
                dot / denominator
                if float(denominator) > 0 else dot.new_zeros(())
            )
            pairwise_cosines.append(float(cosine.detach()))
            conflicts += int(float(dot.detach()) < 0)
            pairs += 1
    return {
        "task_gradient_norms": [
            float(value) for value in norms.detach().cpu()],
        "mean_pairwise_cosine": (
            float(np.mean(pairwise_cosines))
            if pairwise_cosines else 1.0),
        "conflict_fraction": conflicts / max(pairs, 1),
        "combined_gradient_norm": float(combined.detach().norm()),
    }


def _cagrad(task_gradients, alpha, rescale, eps):
    gradients = task_gradients.transpose(0, 1)
    gram = gradients.transpose(0, 1).matmul(gradients)
    num_tasks = task_gradients.shape[0]
    average_weights = np.ones(num_tasks, dtype=np.float64) / num_tasks
    gram_scale = torch.sqrt(
        torch.clamp(torch.diag(gram), min=0.0) + 1e-4).mean()
    scaled_gram = gram / torch.clamp(gram_scale.square(), min=eps)
    gram_numpy = scaled_gram.detach().double().cpu().numpy()
    average_norm = torch.sqrt(torch.clamp(gram.mean(), min=0.0) + eps)
    scaled_average_norm = torch.sqrt(
        torch.clamp(scaled_gram.mean(), min=0.0) + eps)
    scaled_coefficient = float(alpha * scaled_average_norm + eps)
    coefficient = float(alpha * average_norm + eps)

    def objective(weights):
        weights = np.asarray(weights, dtype=np.float64)
        linear = weights @ gram_numpy @ average_weights
        quadratic = max(float(weights @ gram_numpy @ weights), 0.0)
        return float(
            linear + scaled_coefficient * np.sqrt(quadratic + eps))

    result = minimize(
        objective,
        average_weights,
        bounds=tuple((0.0, 1.0) for _ in range(num_tasks)),
        constraints=({
            "type": "eq",
            "fun": lambda weights: 1.0 - float(np.sum(weights)),
        },),
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(
            "CAGrad simplex optimization failed: "
            f"{result.message}")
    weights = torch.as_tensor(
        result.x, dtype=gradients.dtype, device=gradients.device)
    weighted = gradients.matmul(weights)
    multiplier = coefficient / float(weighted.detach().norm() + eps)
    combined = gradients.mean(dim=1) + multiplier * weighted
    if rescale == 1:
        combined = combined / (1.0 + alpha ** 2)
    elif rescale == 2:
        combined = combined / (1.0 + alpha)
    elif rescale != 0:
        raise ValueError("CAGrad rescale must be 0, 1, or 2")

    combined = combined * num_tasks
    return combined, {
        "cagrad_weights": [float(value) for value in result.x],
        "cagrad_multiplier": float(multiplier),
        "cagrad_gram_scale": float(gram_scale),
        "cagrad_solver_success": bool(result.success),
        "cagrad_solver_iterations": int(getattr(result, "nit", 0)),
    }


def combine_task_gradients(
        task_gradients,
        method,
        *,
        cagrad_alpha=0.5,
        cagrad_rescale=1,
        eps=1e-8,
):
    if method not in GRADIENT_COMBINERS:
        raise ValueError(f"unknown gradient combiner: {method}")
    if task_gradients.ndim != 2 or task_gradients.shape[0] < 1:
        raise ValueError(
            "task_gradients must have shape [num_tasks, num_parameters]")
    if not torch.all(torch.isfinite(task_gradients)):
        raise ValueError("task gradients must be finite")
    if method == "sum":
        combined, details = task_gradients.sum(dim=0), {}
    else:
        if not 0 <= cagrad_alpha < 1:
            raise ValueError("CAGrad alpha must lie in [0, 1)")
        combined, details = _cagrad(
            task_gradients, cagrad_alpha, cagrad_rescale, eps)
    return combined, {
        "method": method,
        **_gradient_diagnostics(task_gradients, combined),
        **details,
    }


def gradient_combiner_provenance(method, *, cagrad_alpha, cagrad_rescale):
    if method == "sum":
        return {"method": "sum"}
    if method == "cagrad":
        return {
            "method": "cagrad",
            "alpha": float(cagrad_alpha),
            "rescale": int(cagrad_rescale),
            "source": dict(CAGRAD_SOURCE),
        }
    raise ValueError(f"unknown gradient combiner: {method}")
