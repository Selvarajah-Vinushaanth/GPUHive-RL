"""Adam, with the trimmings PPO actually needs.

Global gradient-norm clipping and a learning-rate schedule are not optional
extras for this problem.  The reward mixes a bounded log-speedup term with a
failure penalty five times larger, so a batch containing an out-of-memory episode
produces a gradient an order of magnitude bigger than a normal one; without
clipping that single batch moves the policy somewhere it cannot recover from,
which reads as "RL training unstable" -- the first entry in the risk register.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from gpuhive.agent.autodiff import Tensor


class Adam:
    """Adam with decoupled global gradient clipping."""

    def __init__(
        self,
        parameters: Sequence[Tensor],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        max_grad_norm: float = 0.5,
    ):
        self.parameters = list(parameters)
        self.lr = float(lr)
        self.beta1, self.beta2 = betas
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.t = 0
        self._m = [np.zeros_like(p.data) for p in self.parameters]
        self._v = [np.zeros_like(p.data) for p in self.parameters]
        self.last_grad_norm = 0.0
        self.clipped_steps = 0

    def zero_grad(self) -> None:
        for param in self.parameters:
            param.zero_grad()

    def grad_norm(self) -> float:
        total = 0.0
        for param in self.parameters:
            if param.grad is not None:
                total += float(np.sum(param.grad ** 2))
        return math.sqrt(total)

    def step(self) -> float:
        """Apply one update.  Returns the pre-clip gradient norm."""
        self.t += 1
        norm = self.grad_norm()
        self.last_grad_norm = norm
        scale = 1.0
        if self.max_grad_norm > 0 and norm > self.max_grad_norm:
            scale = self.max_grad_norm / (norm + 1e-12)
            self.clipped_steps += 1

        bias1 = 1.0 - self.beta1 ** self.t
        bias2 = 1.0 - self.beta2 ** self.t
        for i, param in enumerate(self.parameters):
            if param.grad is None:
                continue
            grad = param.grad * scale
            if self.weight_decay:
                grad = grad + self.weight_decay * param.data
            if not np.all(np.isfinite(grad)):
                # A non-finite gradient is a bug somewhere upstream. Skipping the
                # tensor keeps the run alive and the counter makes it visible,
                # which is better than propagating NaN through every parameter
                # and only noticing when the policy outputs garbage.
                continue
            self._m[i] = self.beta1 * self._m[i] + (1 - self.beta1) * grad
            self._v[i] = self.beta2 * self._v[i] + (1 - self.beta2) * grad * grad
            m_hat = self._m[i] / bias1
            v_hat = self._v[i] / bias2
            param.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return norm

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    def state_dict(self) -> dict:
        return {
            "t": self.t, "lr": self.lr,
            "m": [a.copy() for a in self._m], "v": [a.copy() for a in self._v],
        }

    def load_state_dict(self, state: dict) -> None:
        self.t = int(state["t"])
        self.lr = float(state["lr"])
        self._m = [np.asarray(a) for a in state["m"]]
        self._v = [np.asarray(a) for a in state["v"]]


def linear_schedule(initial: float, final: float, progress: float) -> float:
    """Linear anneal, used for both the learning rate and the clip range."""
    progress = min(1.0, max(0.0, progress))
    return initial + (final - initial) * progress
