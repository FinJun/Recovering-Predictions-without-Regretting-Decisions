import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import pyepo

from experiments.energy.ltr_methods import (
    PYEPO_REGRET_METRIC, evaluate, ltr_spo_loss)
from experiments.energy.mapped_pear import (
    EnergyObjectivePEAR, objective_rms_scale)
from projection.training.lava import LAVALoss
from projection.training.multitask_gradients import (
    GRADIENT_COMBINERS,
    assign_flat_gradient,
    combine_task_gradients,
    flatten_loss_gradients,
    gradient_combiner_provenance,
)


LTR_PROTOCOL = {
    "source": "EnergyExperiment/test_energy_twostage.py",
    "learning_rate": 0.01,
    "epochs": 20,
    "batch_size": 128,
    "predictor": "torch.nn.Linear(8, 1)",
    "optimizer": "Adam",
    "lr_scheduler": "OneCycleLR stepped once per epoch (upstream behavior)",
    "shuffle_train": False,
    "validation_selection": (
        "validation MSE for the two-stage baseline; minimum "
        "PyEPO-normalized binary regret otherwise"),
    "regret_metric": PYEPO_REGRET_METRIC,
}

LOSS_CONFIG = {
    "mse": {},
    "spo": {"implementation": "ltr_spograd"},
    "pfyl": {
        "n_samples": 1, "sigma": 1.0,
        "perturbation_seed": 135,
    },
    "dbb": {"implementation": "pyepo", "smoothing": 10.0},
    "pear": {
        "epsilon": 0.0, "forward_smoothing": 0.1,
        "ni_eta": 0.1, "ni_reg": 1e-8, "ni_delta": 1e-6,
    },
    "lava": {
        "threshold": -0.1,
        "adjacency": "energy-profile-tnp100-v8",
        "reduction": "paper adjacent-sum then batch-mean",
    },
}
METHODS = tuple(LOSS_CONFIG)


class _StandardizedOutputLinear(nn.Module):
    def __init__(self, n_features, center, scale):
        super().__init__()
        center = float(center)
        scale = float(scale)
        if not np.isfinite(center) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("output center and scale must be finite and valid")
        self.linear = nn.Linear(n_features, 1)
        self.register_buffer(
            "output_center", torch.tensor(center, dtype=torch.float32))
        self.register_buffer(
            "output_scale", torch.tensor(scale, dtype=torch.float32))

    def forward(self, features):
        return self.output_center + self.output_scale * self.linear(features)

    def folded_linear(self):
        folded = nn.Linear(self.linear.in_features, 1)
        with torch.no_grad():
            folded.weight.copy_(self.output_scale * self.linear.weight)
            folded.bias.copy_(
                self.output_center + self.output_scale * self.linear.bias)
        return folded


class EnergyLoss:
    def __init__(self, method, opt_model, config=None):
        if method not in LOSS_CONFIG:
            raise ValueError(f"unknown energy loss: {method}")
        self.method = method
        self.config = dict(
            LOSS_CONFIG[method] if config is None else config)
        if method == "spo":
            implementation = self.config["implementation"]
            if implementation == "ltr_spograd":
                self.module = None
                self.scheduler = opt_model.scheduler
            elif implementation == "pyepo":
                self.module = pyepo.func.SPOPlus(opt_model, processes=1)
                self.scheduler = None
            else:
                raise ValueError(
                    "energy SPO implementation must be ltr_spograd or pyepo")
        elif method == "pfyl":
            self.module = pyepo.func.perturbedFenchelYoung(
                opt_model, n_samples=self.config["n_samples"],
                sigma=self.config["sigma"], processes=1,
                seed=self.config["perturbation_seed"])
        elif method == "dbb":
            self.module = pyepo.func.blackboxOpt(
                opt_model, lambd=self.config["smoothing"], processes=1)
        elif method == "pear":
            if "objective_scale" not in self.config:
                raise ValueError(
                    "Energy PEAR requires a training-only objective_scale")
            self.module = EnergyObjectivePEAR(
                opt_model, opt_model.scheduler.objective_map,
                objective_scale=self.config["objective_scale"],
                epsilon=self.config["epsilon"],
                forward_smoothing=self.config["forward_smoothing"],
                ni_eta=self.config["ni_eta"],
                ni_reg=self.config["ni_reg"],
                ni_delta=self.config["ni_delta"])
        elif method == "lava":
            self.module = LAVALoss(
                threshold=self.config["threshold"], paper_reduction=True)
        else:
            self.module = nn.MSELoss()

    def _mean_spo(
            self, predicted, truth, true_profile, true_objective):
        if self.config["implementation"] == "ltr_spograd":
            return (
                ltr_spo_loss(
                    predicted, truth, true_profile, self.scheduler)
                / predicted.shape[0]
            )
        return self.module(
            predicted, truth, true_profile, true_objective).mean()

    def _hybrid_components(
            self, predicted, truth, true_profile, true_objective):
        spo = self._mean_spo(
            predicted, truth, true_profile, true_objective)
        mse = 0.5 * ((predicted - truth) ** 2).sum(dim=1).mean()
        if self.config.get("normalization") == "raw_batch_mean":
            return spo, mse
        required = ("spo_scale", "mse_scale")
        missing = [name for name in required if name not in self.config]
        if missing:
            raise ValueError(
                "normalized SPO+MSE requires " + ", ".join(missing))
        spo_scale = float(self.config["spo_scale"])
        mse_scale = float(self.config["mse_scale"])
        if spo_scale <= 0 or mse_scale <= 0:
            raise ValueError("hybrid normalization scales must be positive")
        return spo / spo_scale, mse / mse_scale

    def __call__(self, predicted, truth, true_profile, true_objective,
                 *, adjacent_profiles=None, adjacent_weights=None,
                 relaxed_profile=None):
        if self.method == "mse":
            return self.module(predicted, truth)
        if self.method == "spo":
            if "mse_gamma" in self.config:
                spo, mse = self._hybrid_components(
                    predicted, truth, true_profile, true_objective)
                return spo + float(self.config["mse_gamma"]) * mse
            if self.config["implementation"] == "ltr_spograd":
                return ltr_spo_loss(
                    predicted, truth, true_profile, self.scheduler)
            return self._mean_spo(
                predicted, truth, true_profile, true_objective)
        if self.method == "pfyl":
            return self.module(predicted, true_profile).mean()
        if self.method == "dbb":
            predicted_profile = self.module(predicted)
            realized = (predicted_profile * truth).sum(dim=1, keepdim=True)
            return F.l1_loss(realized, true_objective)
        if self.method == "lava":
            if adjacent_profiles is None or relaxed_profile is None:
                raise ValueError("LAVA requires adjacent and relaxed profiles")
            return self.module(
                predicted, adjacent_profiles, relaxed_profile, mm=-1,
                neighbor_weights=adjacent_weights)
        return self.module(predicted, truth)


def train_loss_method(method, x_train, y_train, profile_train,
                      objective_train, x_valid, y_valid, profile_valid,
                      scheduler, opt_model, *, seed, epochs=None,
                      batch_size=None, progress=True, loss_config=None,
                      learning_rate=None, max_train_seconds=None,
                      validate_every=1, early_stopping_patience=None,
                      lr_scheduler_steps_per_epoch=None,
                      checkpoint_metric=None,
                      return_checkpoint_states=False,
                      lava_relaxed_profiles=None,
                      lava_adjacent_profiles=None,
                      lava_adjacent_weights=None):
    if method not in METHODS:
        raise ValueError(f"unknown energy loss: {method}")
    epochs = LTR_PROTOCOL["epochs"] if epochs is None else int(epochs)
    batch_size = (LTR_PROTOCOL["batch_size"] if batch_size is None
                  else int(batch_size))
    learning_rate = (
        LTR_PROTOCOL["learning_rate"] if learning_rate is None
        else float(learning_rate))
    max_train_seconds = (
        None if max_train_seconds is None else float(max_train_seconds))
    validate_every = int(validate_every)
    early_stopping_patience = (
        None if early_stopping_patience is None
        else int(early_stopping_patience))
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if max_train_seconds is not None and max_train_seconds <= 0:
        raise ValueError("max_train_seconds must be positive")
    if validate_every <= 0:
        raise ValueError("validate_every must be positive")
    if (early_stopping_patience is not None
            and early_stopping_patience <= 0):
        raise ValueError("early_stopping_patience must be positive")
    if checkpoint_metric is None:
        checkpoint_metric = "mse" if method == "mse" else "regret"
    if checkpoint_metric not in {"mse", "regret"}:
        raise ValueError("checkpoint_metric must be 'mse' or 'regret'")
    torch.manual_seed(seed)
    np.random.seed(seed)
    training_started = time.monotonic()
    effective_loss_config = (
        dict(LOSS_CONFIG[method]) if loss_config is None
        else dict(loss_config))
    gradient_combiner = effective_loss_config.get(
        "gradient_combiner", "sum")
    if gradient_combiner not in GRADIENT_COMBINERS:
        raise ValueError(
            f"unknown gradient combiner: {gradient_combiner}")
    if (
        gradient_combiner != "sum"
        and not (
            method == "spo"
            and "mse_gamma" in effective_loss_config
        )
    ):
        raise ValueError(
            "CAGrad requires the SPO+MSE hybrid objective")
    cagrad_alpha = float(
        effective_loss_config.get("cagrad_alpha", 0.5))
    cagrad_rescale = int(
        effective_loss_config.get("cagrad_rescale", 1))
    if not 0 <= cagrad_alpha < 1:
        raise ValueError("CAGrad alpha must lie in [0, 1)")
    if cagrad_rescale not in (0, 1, 2):
        raise ValueError("CAGrad rescale must be 0, 1, or 2")
    if method == "pear" and "objective_scale" not in effective_loss_config:
        effective_loss_config["objective_scale"] = objective_rms_scale(
            y_train, opt_model.scheduler.objective_map)
    loss_fn = EnergyLoss(
        method, opt_model, config=effective_loss_config)
    if (
        effective_loss_config.get("output_parameterization")
        == "training_target_standardized"
    ):
        model = _StandardizedOutputLinear(
            x_train.shape[-1],
            effective_loss_config["target_center"],
            effective_loss_config["target_scale"],
        )
    else:
        model = nn.Linear(x_train.shape[-1], 1)

    if method == "mse" and effective_loss_config.get("fit") == "least_squares":
        flat_x = np.asarray(x_train, dtype=np.float64).reshape(
            -1, x_train.shape[-1])
        flat_y = np.asarray(y_train, dtype=np.float64).reshape(-1)
        design = np.column_stack([
            flat_x, np.ones(len(flat_x), dtype=np.float64)])
        solution, _residuals, rank, singular_values = np.linalg.lstsq(
            design, flat_y, rcond=None)
        with torch.no_grad():
            model.weight.copy_(torch.as_tensor(
                solution[:-1][None, :], dtype=model.weight.dtype))
            model.bias.copy_(torch.as_tensor(
                solution[-1:], dtype=model.bias.dtype))
        train_prediction = (
            design @ solution).reshape(np.asarray(y_train).shape)
        train_mse = float(np.mean(
            (train_prediction - np.asarray(y_train)) ** 2))
        validation = evaluate(
            model, x_valid, y_valid, profile_valid, scheduler)
        history = [{
            "epoch": 0,
            "train_loss": train_mse,
            "val_regret": validation["regret"],
            "val_mse": validation["mse"],
            "learning_rate": np.nan,
        }]
        return model, history, {
            "best_epoch": 0,
            "best_val_regret": float(validation["regret"]),
            "best_val_mse": float(validation["mse"]),
            "selection_metric": f"validation_{checkpoint_metric}",
            "protocol": dict(LTR_PROTOCOL),
            "loss_config": dict(loss_fn.config),
            "requested_epochs": epochs,
            "effective_epochs": 0,
            "effective_batch_size": batch_size,
            "learning_rate": None,
            "lr_scheduler_steps_per_epoch": None,
            "validate_every": None,
            "validation_checks": 1,
            "early_stopping_patience": None,
            "max_train_seconds": max_train_seconds,
            "training_loop_seconds": time.monotonic() - training_started,
            "stop_reason": "closed_form_optimum",
            "least_squares_rank": int(rank),
            "least_squares_n_parameters": int(design.shape[1]),
            "least_squares_min_singular_value": float(
                np.min(singular_values)),
        }

    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate)
    steps_per_epoch = max(1, int(np.ceil(len(x_train) / batch_size)))
    scheduler_steps_per_epoch = (
        steps_per_epoch if lr_scheduler_steps_per_epoch is None
        else int(lr_scheduler_steps_per_epoch))
    if scheduler_steps_per_epoch <= 0:
        raise ValueError("lr_scheduler_steps_per_epoch must be positive")
    lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate, epochs=epochs,
        steps_per_epoch=scheduler_steps_per_epoch)
    x_tensor = torch.as_tensor(x_train, dtype=torch.float32)
    y_tensor = torch.as_tensor(y_train, dtype=torch.float32)
    profile_tensor = torch.as_tensor(profile_train, dtype=torch.float32)
    objective_tensor = torch.as_tensor(
        np.asarray(objective_train).reshape(-1, 1), dtype=torch.float32)
    valid_objective_tensor = torch.as_tensor(
        np.sum(
            np.asarray(y_valid, dtype=np.float64)
            * np.asarray(profile_valid, dtype=np.float64),
            axis=1,
        ).reshape(-1, 1),
        dtype=torch.float32,
    )
    if method == "lava":
        if (lava_relaxed_profiles is None or lava_adjacent_profiles is None
                or lava_adjacent_weights is None
                or len(lava_relaxed_profiles) != len(x_tensor)
                or len(lava_adjacent_profiles) != len(x_tensor)
                or len(lava_adjacent_weights) != len(x_tensor)):
            raise ValueError("LAVA preprocessing must match the training set")
        lava_relaxed_tensor = torch.as_tensor(
            lava_relaxed_profiles, dtype=torch.float32)
        lava_adjacent_tensors = [
            torch.as_tensor(profiles, dtype=torch.float32)
            for profiles in lava_adjacent_profiles]
        lava_weight_tensors = [
            torch.as_tensor(weights, dtype=torch.float32)
            for weights in lava_adjacent_weights]

    best_score = float("inf")
    best_validation = None
    best_epoch = -1
    best_state = None
    best_hybrid_score = float("inf")
    best_hybrid_epoch = -1
    best_hybrid_state = None
    history = []
    validation_checks = 0
    checks_without_improvement = 0
    completed_epochs = 0
    stop_reason = "epoch_limit"
    initial_gradient_norms = None
    if method == "spo" and "mse_gamma" in effective_loss_config:
        diagnostic_stop = min(batch_size, len(x_tensor))
        diagnostic_prediction = model(
            x_tensor[:diagnostic_stop]).squeeze(-1)
        diagnostic_spo, _ = loss_fn._hybrid_components(
            diagnostic_prediction, y_tensor[:diagnostic_stop],
            profile_tensor[:diagnostic_stop],
            objective_tensor[:diagnostic_stop])
        spo_gradients = torch.autograd.grad(
            diagnostic_spo, tuple(model.parameters()))
        spo_gradient_norm = float(torch.sqrt(sum(
            gradient.detach().square().sum()
            for gradient in spo_gradients)))

        diagnostic_prediction = model(
            x_tensor[:diagnostic_stop]).squeeze(-1)
        _, diagnostic_mse = loss_fn._hybrid_components(
            diagnostic_prediction, y_tensor[:diagnostic_stop],
            profile_tensor[:diagnostic_stop],
            objective_tensor[:diagnostic_stop])
        mse_gradients = torch.autograd.grad(
            diagnostic_mse, tuple(model.parameters()))
        mse_gradient_norm = float(torch.sqrt(sum(
            gradient.detach().square().sum()
            for gradient in mse_gradients)))
        gamma = float(effective_loss_config["mse_gamma"])
        initial_gradient_norms = {
            "normalized_spo": spo_gradient_norm,
            "normalized_mse": mse_gradient_norm,
            "weighted_mse": gamma * mse_gradient_norm,
            "weighted_mse_to_spo_ratio": (
                gamma * mse_gradient_norm
                / max(spo_gradient_norm, np.finfo(float).tiny)),
            "diagnostic_batch_size": diagnostic_stop,
        }
    for epoch in range(epochs):
        if (max_train_seconds is not None and epoch > 0
                and time.monotonic() - training_started
                >= max_train_seconds):
            stop_reason = "time_limit"
            break
        model.train()
        losses = []
        gradient_diagnostics = []
        for start in range(0, len(x_tensor), batch_size):
            stop = min(start + batch_size, len(x_tensor))
            predicted = model(x_tensor[start:stop]).squeeze(-1)
            if method == "lava":
                batch_adjacent = torch.nn.utils.rnn.pad_sequence(
                    lava_adjacent_tensors[start:stop], batch_first=True,
                    padding_value=0.0)
                batch_weights = torch.nn.utils.rnn.pad_sequence(
                    lava_weight_tensors[start:stop], batch_first=True,
                    padding_value=0.0)
                loss = loss_fn(
                    predicted, y_tensor[start:stop],
                    profile_tensor[start:stop], objective_tensor[start:stop],
                    adjacent_profiles=batch_adjacent,
                    adjacent_weights=batch_weights,
                    relaxed_profile=lava_relaxed_tensor[start:stop])
            elif gradient_combiner != "sum":
                spo_task, mse_task = loss_fn._hybrid_components(
                    predicted, y_tensor[start:stop],
                    profile_tensor[start:stop],
                    objective_tensor[start:stop])
                task_losses = (
                    spo_task,
                    float(effective_loss_config["mse_gamma"]) * mse_task,
                )
                loss = task_losses[0] + task_losses[1]
            else:
                loss = loss_fn(
                    predicted, y_tensor[start:stop],
                    profile_tensor[start:stop], objective_tensor[start:stop])
            optimizer.zero_grad(set_to_none=True)
            if gradient_combiner == "sum":
                loss.backward()
            else:
                parameters = tuple(
                    parameter for parameter in model.parameters()
                    if parameter.requires_grad)
                task_gradients = flatten_loss_gradients(
                    task_losses, parameters)
                combined_gradient, diagnostics = combine_task_gradients(
                    task_gradients,
                    gradient_combiner,
                    cagrad_alpha=cagrad_alpha,
                    cagrad_rescale=cagrad_rescale,
                )
                assign_flat_gradient(parameters, combined_gradient)
                gradient_diagnostics.append(diagnostics)
            optimizer.step()
            losses.append(float(loss.detach()))

        lr_scheduler.step()
        completed_epochs = epoch + 1
        time_limit_reached = (
            max_train_seconds is not None
            and time.monotonic() - training_started >= max_train_seconds)
        should_validate = (
            completed_epochs % validate_every == 0
            or completed_epochs == epochs
            or time_limit_reached)
        validation = None
        validation_hybrid_loss = np.nan
        if should_validate:
            validation = evaluate(
                model, x_valid, y_valid, profile_valid, scheduler)
            selection_score = validation[checkpoint_metric]
            if method == "spo" and "mse_gamma" in effective_loss_config:
                model.eval()
                with torch.no_grad():
                    valid_prediction = model(torch.as_tensor(
                        x_valid, dtype=torch.float32)).squeeze(-1)
                    valid_loss = loss_fn(
                        valid_prediction,
                        torch.as_tensor(y_valid, dtype=torch.float32),
                        torch.as_tensor(
                            profile_valid, dtype=torch.float32),
                        valid_objective_tensor,
                    )
                validation_hybrid_loss = float(valid_loss)
                if validation_hybrid_loss < best_hybrid_score:
                    best_hybrid_score = validation_hybrid_loss
                    best_hybrid_epoch = epoch
                    best_hybrid_state = copy.deepcopy(model.state_dict())
            validation_checks += 1
            if selection_score < best_score:
                best_score = selection_score
                best_validation = dict(validation)
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                checks_without_improvement = 0
            else:
                checks_without_improvement += 1
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_regret": (
                validation["regret"] if validation is not None else np.nan),
            "val_mse": (
                validation["mse"] if validation is not None else np.nan),
            "val_hybrid_loss": validation_hybrid_loss,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        if gradient_diagnostics:
            row.update({
                "gradient_cosine": float(np.mean([
                    item["mean_pairwise_cosine"]
                    for item in gradient_diagnostics])),
                "gradient_conflict_fraction": float(np.mean([
                    item["conflict_fraction"]
                    for item in gradient_diagnostics])),
                "combined_gradient_norm": float(np.mean([
                    item["combined_gradient_norm"]
                    for item in gradient_diagnostics])),
            })
            if gradient_combiner == "cagrad":
                weights = np.asarray([
                    item["cagrad_weights"]
                    for item in gradient_diagnostics])
                row.update({
                    "cagrad_spo_weight": float(weights[:, 0].mean()),
                    "cagrad_mse_weight": float(weights[:, 1].mean()),
                })
        history.append(row)
        if progress:
            message = (
                f"[{method}] epoch {epoch + 1}/{epochs} "
                f"loss={row['train_loss']:.6g}")
            if validation is not None:
                message += (
                    f" val_regret={100 * row['val_regret']:.3f}% "
                    f"val_mse={row['val_mse']:.3f}")
            print(message, flush=True)
        if time_limit_reached:
            stop_reason = "time_limit"
            break
        if (validation is not None
                and early_stopping_patience is not None
                and checks_without_improvement >= early_stopping_patience):
            stop_reason = "early_stopping"
            break

    if best_state is None:
        raise RuntimeError("training produced no validation checkpoint")
    model.load_state_dict(best_state)
    if isinstance(model, _StandardizedOutputLinear):
        model = model.folded_linear()
    selection_metric = f"validation_{checkpoint_metric}"
    training_info = {
        "best_epoch": int(best_epoch),
        "best_val_regret": float(best_validation["regret"]),
        "best_val_mse": float(best_validation["mse"]),
        "best_selection_score": float(best_score),
        "selection_metric": selection_metric,
        "protocol": dict(LTR_PROTOCOL),
        "loss_config": dict(loss_fn.config),
        "requested_epochs": epochs,
        "effective_epochs": completed_epochs,
        "effective_batch_size": batch_size,
        "learning_rate": learning_rate,
        "lr_scheduler_steps_per_epoch": scheduler_steps_per_epoch,
        "validate_every": validate_every,
        "validation_checks": validation_checks,
        "early_stopping_patience": early_stopping_patience,
        "max_train_seconds": max_train_seconds,
        "training_loop_seconds": time.monotonic() - training_started,
        "stop_reason": stop_reason,
    }
    if gradient_combiner != "sum":
        training_info["gradient_combination"] = (
            gradient_combiner_provenance(
                gradient_combiner,
                cagrad_alpha=cagrad_alpha,
                cagrad_rescale=cagrad_rescale,
            ))
    if initial_gradient_norms is not None:
        training_info["initial_gradient_norms"] = initial_gradient_norms
    checkpoint_states = {}
    if best_hybrid_state is not None:
        training_info.update({
            "best_hybrid_validation_epoch": int(best_hybrid_epoch),
            "best_hybrid_validation_score": float(best_hybrid_score),
        })
        checkpoint_states["hybrid_validation"] = best_hybrid_state
    result = (model, history, training_info)
    if return_checkpoint_states:
        return (*result, checkpoint_states)
    return result
