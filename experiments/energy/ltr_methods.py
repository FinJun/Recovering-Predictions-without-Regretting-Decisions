from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


PYEPO_REGRET_EPS = 1e-7
PYEPO_REGRET_METRIC = (
    "sum(realized_objective-optimal_objective)"
    "/(sum(abs(optimal_objective))+1e-7)"
)


def pyepo_regret_from_objectives(realized, optimum):
    realized = np.asarray(realized, dtype=np.float64).reshape(-1)
    optimum = np.asarray(optimum, dtype=np.float64).reshape(-1)
    if realized.shape != optimum.shape:
        raise ValueError("realized and optimal objectives must have equal shape")
    regret_gaps = realized - optimum
    denominator = float(np.sum(np.abs(optimum)) + PYEPO_REGRET_EPS)
    return {
        "regret": float(np.sum(regret_gaps) / denominator),
        "regret_gaps": regret_gaps,
        "regret_denominator": denominator,
        "regret_metric": PYEPO_REGRET_METRIC,
    }


@dataclass(frozen=True)
class LTRMethodConfig:
    name: str
    lr: float
    epochs: int
    upstream_load: int
    batch_size: int = 128
    growth: float = 0.0
    tau: float = 0.0
    mu: float = 0.0

    def to_dict(self):
        return asdict(self)


METHOD_CONFIGS = {
    "spo": LTRMethodConfig("spo", lr=0.9, epochs=20, upstream_load=2),
    "bb": LTRMethodConfig(
        "bb", lr=0.1, epochs=20, upstream_load=2, mu=1e-1),
    "map": LTRMethodConfig(
        "map", lr=0.5, epochs=30, upstream_load=2, growth=0.1),
    "nce": LTRMethodConfig(
        "nce", lr=0.5, epochs=30, upstream_load=2, growth=0.1),
    "listnet": LTRMethodConfig(
        "listnet", lr=0.1, epochs=30, upstream_load=1,
        growth=1.0, tau=1.0),
}


def _solve_profiles(scheduler, prices):
    if hasattr(scheduler, "solve_profiles"):
        return np.asarray(
            scheduler.solve_profiles(prices), dtype=np.float64)
    profiles = []
    for price in np.asarray(prices, dtype=np.float64):
        _decision, profile, _objective = scheduler.solve_price(price)
        profiles.append(profile)
    return np.asarray(profiles, dtype=np.float64)


class _SPOGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_hat, y_true, sol_true, scheduler):
        ctx.scheduler = scheduler
        ctx.save_for_backward(y_hat, y_true, sol_true)
        return ((y_hat - y_true) * sol_true).sum()

    @staticmethod
    def backward(ctx, grad_output):
        y_hat, y_true, sol_true = ctx.saved_tensors
        price_spo = 2 * y_hat - y_true
        sol_spo = torch.from_numpy(_solve_profiles(
            ctx.scheduler, price_spo.detach().cpu().numpy())).to(y_hat.dtype)
        return grad_output * (sol_true - sol_spo), None, None, None


def ltr_spo_loss(predicted, truth, true_profile, scheduler):
    return _SPOGradient.apply(predicted, truth, true_profile, scheduler)


class _BlackboxGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_hat, y_true, sol_true, scheduler, mu):
        ctx.scheduler = scheduler
        ctx.mu = float(mu)
        ctx.save_for_backward(y_hat, y_true)
        return ((y_hat - y_true) * sol_true).sum()

    @staticmethod
    def backward(ctx, grad_output):
        y_hat, y_true = ctx.saved_tensors
        sol_hat = torch.from_numpy(_solve_profiles(
            ctx.scheduler, y_hat.detach().cpu().numpy())).to(y_hat.dtype)
        sol_perturbed = torch.from_numpy(_solve_profiles(
            ctx.scheduler,
            (y_hat + ctx.mu * y_true).detach().cpu().numpy())).to(y_hat.dtype)
        gradient = -(sol_hat - sol_perturbed) / ctx.mu
        return grad_output * gradient, None, None, None, None


def _cache_loss(method, y_hat, y_true, sol_true, cache, tau):
    loss = y_hat.new_zeros(())
    if method == "listnet":
        for i in range(len(y_true)):
            pred_scores = (-(y_hat[i] * cache / tau).sum(dim=1))
            true_scores = (-(y_true[i] * cache / tau).sum(dim=1))
            loss = loss - (
                F.log_softmax(pred_scores, dim=0)
                * F.softmax(true_scores, dim=0)
            ).mean()
        return loss

    residual = y_hat - y_true
    for i in range(len(y_true)):
        candidate_gaps = ((sol_true[i] - cache) * residual[i]).sum(dim=1)
        if method == "map":
            loss = loss + candidate_gaps.max()
        elif method == "nce":
            loss = loss + candidate_gaps.mean()
        else:
            raise ValueError(f"unsupported cache method: {method}")
    return loss


def _grow_cache(cache, y_hat, scheduler):
    new_profiles = _solve_profiles(
        scheduler, y_hat.detach().cpu().numpy())
    combined = np.concatenate([cache.cpu().numpy(), new_profiles], axis=0)
    return torch.from_numpy(np.unique(combined, axis=0)).float()


def predict(model, x):
    model.eval()
    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        return model(torch.as_tensor(x, dtype=dtype)).squeeze(-1) \
            .cpu().numpy().astype(np.float64)


def evaluate(model, x, y, sol_true, scheduler):
    pred = predict(model, x)
    sol_pred = _solve_profiles(scheduler, pred).astype(np.float64)
    optimum = np.sum(np.asarray(y) * np.asarray(sol_true), axis=1)
    realized = np.sum(np.asarray(y) * sol_pred, axis=1)
    regret = pyepo_regret_from_objectives(realized, optimum)
    return {
        "predictions": pred,
        "profiles": sol_pred,
        **regret,
        "realized": realized,
        "optimum": optimum,
        "mse": float(np.mean((pred - np.asarray(y)) ** 2)),
    }


def train_ltr_method(method, x_train, y_train, sol_train, x_valid, y_valid,
                     sol_valid, scheduler, *, seed, epochs=None,
                     batch_size=None, progress=True):
    if method not in METHOD_CONFIGS:
        raise ValueError(f"unknown LTR-PredOpt method: {method}")
    config = METHOD_CONFIGS[method]
    epochs = config.epochs if epochs is None else int(epochs)
    batch_size = config.batch_size if batch_size is None else int(batch_size)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    model = nn.Linear(x_train.shape[-1], 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    steps_per_epoch = max(1, int(np.ceil(len(x_train) / batch_size)))
    lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.lr, epochs=epochs,
        steps_per_epoch=steps_per_epoch)

    x_tensor = torch.as_tensor(x_train, dtype=torch.float32)
    y_tensor = torch.as_tensor(y_train, dtype=torch.float32)
    sol_tensor = torch.as_tensor(sol_train, dtype=torch.float32)
    cache = torch.from_numpy(np.unique(
        np.asarray(sol_train, dtype=np.float32), axis=0)).float()

    best_regret = float("inf")
    best_epoch = -1
    best_state = None
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.arange(len(x_tensor))
        epoch_losses = []
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            y_hat = model(x_tensor[idx]).squeeze(-1)
            y_batch = y_tensor[idx]
            sol_batch = sol_tensor[idx]
            if method == "spo":
                loss = _SPOGradient.apply(
                    y_hat, y_batch, sol_batch, scheduler)
            elif method == "bb":
                loss = _BlackboxGradient.apply(
                    y_hat, y_batch, sol_batch, scheduler, config.mu)
            else:
                if rng.random_sample() < config.growth or len(cache) == 0:
                    cache = _grow_cache(cache, y_hat, scheduler)
                loss = _cache_loss(
                    method, y_hat, y_batch, sol_batch, cache, config.tau)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))

        lr_scheduler.step()

        validation = evaluate(
            model, x_valid, y_valid, sol_valid, scheduler)
        if validation["regret"] < best_regret:
            best_regret = validation["regret"]
            best_epoch = epoch
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)),
            "val_regret": validation["regret"],
            "val_mse": validation["mse"],
            "cache_size": int(len(cache)),
        }
        history.append(row)
        if progress:
            print(
                f"[{method}] epoch {epoch + 1}/{epochs} "
                f"loss={row['train_loss']:.6g} "
                f"val_regret={100 * row['val_regret']:.3f}% "
                f"val_mse={row['val_mse']:.3f} cache={len(cache)}",
                flush=True)

    if best_state is None:
        raise RuntimeError("training produced no validation checkpoint")
    model.load_state_dict(best_state)
    return model, history, {
        "best_epoch": int(best_epoch),
        "best_val_regret": float(best_regret),
        "cache_size": int(len(cache)),
        "config": config.to_dict(),
        "effective_epochs": epochs,
        "effective_batch_size": batch_size,
    }
