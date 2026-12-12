import os
import time
from abc import ABC, abstractmethod

import torch
from tqdm import tqdm

import pyepo

from .gradient_surgery import (
    GRADIENT_SURGERY_METHODS,
    apply_gradient_surgery,
)


class EarlyStopping:
    def __init__(self, patience=3, min_improvement=0.01):
        self.patience = patience
        self.min_improvement = min_improvement
        self.best_val = float("inf")
        self.best_epoch = 0
        self.best_state = None
        self.best_val_for_stopping = None
        self.counter = 0

    def step(self, val, epoch, model):
        if val < self.best_val:
            self.best_val = val
            self.best_epoch = epoch
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if self.best_val_for_stopping is None:
            self.best_val_for_stopping = val
            self.counter = 0
        else:
            improvement = (self.best_val_for_stopping - val) / (self.best_val_for_stopping + 1e-7)
            if improvement > self.min_improvement:
                self.counter = 0
                self.best_val_for_stopping = val
            else:
                self.counter += 1

        return self.counter >= self.patience

    def restore(self, model):
        if self.best_state:
            model.load_state_dict(self.best_state)


class BaseTrainer(ABC):
    SELECT_ON = ("regret", "val_loss", "train_loss")

    def __init__(self, net, opt_model, optimizer, epochs=100,
                 patience=3, max_time=600, device=None, save_path=None,
                 mse_coef=0.0, select_on="regret",
                 gradient_surgery="none", cagrad_c=0.4):
        self.net = net
        self.opt_model = opt_model
        self.optimizer = optimizer
        self.epochs = epochs
        self.max_time = max_time
        self.save_path = save_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device)
        self.mse_coef = mse_coef
        if select_on not in self.SELECT_ON:
            raise ValueError(
                f"select_on must be one of {self.SELECT_ON}, got {select_on!r}")
        self.select_on = select_on
        if gradient_surgery not in GRADIENT_SURGERY_METHODS:
            raise ValueError(
                f"gradient_surgery must be one of {GRADIENT_SURGERY_METHODS}, "
                f"got {gradient_surgery!r}")
        if gradient_surgery == "cagrad" and not 0 <= cagrad_c < 1:
            raise ValueError(f"cagrad_c must be in [0, 1), got {cagrad_c}")
        self.gradient_surgery = gradient_surgery
        self.cagrad_c = cagrad_c
        self._gradient_steps = 0
        self._gradient_conflicts = 0.0
        self._gradient_cosine_sum = 0.0
        self._gradient_cosine_count = 0
        self._cagrad_weight_sum = 0.0
        self._cagrad_weight_count = 0

        self.early_stop = EarlyStopping(patience)
        self.loss_fn = self._init_loss()

    def _mse_term(self, c_hat, c):
        if self.mse_coef <= 0:
            return c_hat.new_zeros(())
        return self.mse_coef * 0.5 * ((c_hat - c.to(self.device)) ** 2).sum(dim=1).mean()

    @abstractmethod
    def _init_loss(self):
        pass

    @abstractmethod
    def _compute_loss_components(self, batch):
        pass

    def _compute_loss(self, batch):
        return sum(self._compute_loss_components(batch))

    def _backward(self, loss_components):
        if self.gradient_surgery == "none":
            sum(loss_components).backward()
            return

        diagnostics = apply_gradient_surgery(
            loss_components,
            self.net.parameters(),
            method=self.gradient_surgery,
            cagrad_c=self.cagrad_c,
        )
        self._gradient_steps += 1
        self._gradient_conflicts += diagnostics["conflict"]
        cosine = diagnostics["cosine"]
        if cosine == cosine:
            self._gradient_cosine_sum += cosine
            self._gradient_cosine_count += 1
        weight = diagnostics["cagrad_weight"]
        if weight == weight:
            self._cagrad_weight_sum += weight
            self._cagrad_weight_count += 1

    def gradient_surgery_summary(self):
        return {
            "gradient_surgery": self.gradient_surgery,
            "cagrad_c": self.cagrad_c if self.gradient_surgery == "cagrad" else float("nan"),
            "gradient_steps": self._gradient_steps,
            "gradient_conflict_rate": (
                self._gradient_conflicts / self._gradient_steps
                if self._gradient_steps else float("nan")),
            "gradient_cosine_mean": (
                self._gradient_cosine_sum / self._gradient_cosine_count
                if self._gradient_cosine_count else float("nan")),
            "cagrad_weight_mean": (
                self._cagrad_weight_sum / self._cagrad_weight_count
                if self._cagrad_weight_count else float("nan")),
        }

    def _selection_score(self, valloader, train_loss):
        if self.select_on == "regret":
            return pyepo.metric.regret(self.net, self.opt_model, valloader)
        if self.select_on == "train_loss":
            return train_loss
        self.net.eval()
        total, batches = 0.0, 0
        with torch.no_grad():
            for batch in valloader:
                total += float(self._compute_loss(batch))
                batches += 1
        self.net.train()
        return total / max(batches, 1)

    def train(self, trainloader, valloader=None):
        valloader = valloader or trainloader
        t0 = time.time()

        pbar = tqdm(range(self.epochs), desc="Training")
        for epoch in pbar:
            self.net.train()
            running, batches = 0.0, 0
            for batch in trainloader:
                loss_components = self._compute_loss_components(batch)
                loss = sum(loss_components)
                self.optimizer.zero_grad()
                self._backward(loss_components)
                self.optimizer.step()
                running += float(loss.detach())
                batches += 1

            if epoch % 10 == 0:
                score = self._selection_score(valloader,
                                              running / max(batches, 1))
                pbar.set_postfix({self.select_on: f"{score:.4g}",
                                  "best": f"{self.early_stop.best_val:.4g}"})

                if self.early_stop.step(score, epoch, self.net):
                    print(f"\nEarly stop @ epoch {epoch}")
                    break

            if time.time() - t0 > self.max_time:
                print(f"\nTime limit @ epoch {epoch}")
                break

        self.early_stop.restore(self.net)

        if self.save_path:
            os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
            torch.save(self.net.state_dict(), self.save_path)

        return self.net
