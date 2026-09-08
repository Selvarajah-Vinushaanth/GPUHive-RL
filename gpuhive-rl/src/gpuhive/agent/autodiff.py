"""A minimal reverse-mode autodiff over NumPy arrays.

Why this exists rather than a PyTorch dependency: the framework has to run on the
group's own laptops, which have no GPU, and on a departmental server whose
software stack is not ours to change.  A ~700 MB CPU wheel to train a two-layer
MLP with six output heads is a poor trade, and a project whose *decision plane*
cannot be installed without a large dependency is harder to hand over than one
that needs only NumPy.

A PyTorch backend is provided alongside this one
(:mod:`gpuhive.agent.torch_backend`) and is used automatically when torch is
installed, because on the server it will be, and Stable-Baselines3 comparisons
need it.  The two backends implement the same policy interface and are checked
against each other in the test suite, so a result does not depend on which one
produced it.

Scope: enough operations for an MLP with Dirichlet, Bernoulli and masked
categorical heads.  Deliberately not a general framework -- no broadcasting
subtleties beyond what the nets need, no GPU, no graph optimisation.  What it
does have is gradient checking (:func:`check_gradients`), which is the only
honest way to ship hand-written backward passes.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Sequence

import numpy as np


class Tensor:
    """A NumPy array with a gradient and a backward closure."""

    __slots__ = ("data", "grad", "_backward", "_parents", "requires_grad", "name")

    def __init__(
        self,
        data: Any,
        *,
        requires_grad: bool = False,
        parents: tuple["Tensor", ...] = (),
        backward: Callable[[np.ndarray], None] | None = None,
        name: str = "",
    ):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = bool(requires_grad) or any(p.requires_grad for p in parents)
        self.grad: np.ndarray | None = None
        self._parents = parents
        self._backward = backward
        self.name = name

    # ------------------------------------------------------------ plumbing
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def zero_grad(self) -> None:
        self.grad = None

    def _accumulate(self, grad: np.ndarray) -> None:
        if not self.requires_grad:
            return
        grad = np.asarray(grad, dtype=np.float64)
        if grad.shape != self.data.shape:
            grad = _unbroadcast(grad, self.data.shape)
        self.grad = grad if self.grad is None else self.grad + grad

    def backward(self, seed: np.ndarray | float = 1.0) -> None:
        """Propagate gradients from this tensor back to every leaf.

        Topological order is computed once per call.  For nets of this size the
        overhead is irrelevant next to the matmuls.
        """
        order: list[Tensor] = []
        visited: set[int] = set()

        def visit(node: "Tensor") -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for parent in node._parents:
                visit(parent)
            order.append(node)

        visit(self)
        self._accumulate(np.broadcast_to(np.asarray(seed, dtype=np.float64), self.data.shape))
        for node in reversed(order):
            if node._backward is not None and node.grad is not None:
                node._backward(node.grad)

    # ---------------------------------------------------------- arithmetic
    def __add__(self, other):
        other = _as_tensor(other)
        out = Tensor(self.data + other.data, parents=(self, other))

        def backward(g):
            self._accumulate(g)
            other._accumulate(g)

        out._backward = backward
        return out

    __radd__ = __add__

    def __neg__(self):
        out = Tensor(-self.data, parents=(self,))
        out._backward = lambda g: self._accumulate(-g)
        return out

    def __sub__(self, other):
        return self + (-_as_tensor(other))

    def __rsub__(self, other):
        return _as_tensor(other) + (-self)

    def __mul__(self, other):
        other = _as_tensor(other)
        out = Tensor(self.data * other.data, parents=(self, other))

        def backward(g):
            self._accumulate(g * other.data)
            other._accumulate(g * self.data)

        out._backward = backward
        return out

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _as_tensor(other)
        out = Tensor(self.data / other.data, parents=(self, other))

        def backward(g):
            self._accumulate(g / other.data)
            other._accumulate(-g * self.data / (other.data ** 2))

        out._backward = backward
        return out

    def __rtruediv__(self, other):
        return _as_tensor(other) / self

    def __pow__(self, power: float):
        out = Tensor(self.data ** power, parents=(self,))
        out._backward = lambda g: self._accumulate(g * power * self.data ** (power - 1))
        return out

    def __matmul__(self, other):
        other = _as_tensor(other)
        out = Tensor(self.data @ other.data, parents=(self, other))

        def backward(g):
            self._accumulate(g @ other.data.T)
            other._accumulate(self.data.T @ g)

        out._backward = backward
        return out

    # ---------------------------------------------------------- reductions
    def sum(self, axis: int | None = None, keepdims: bool = False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), parents=(self,))

        def backward(g):
            grad = g
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)
            self._accumulate(np.broadcast_to(grad, self.data.shape))

        out._backward = backward
        return out

    def mean(self, axis: int | None = None, keepdims: bool = False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def max(self, axis: int | None = None, keepdims: bool = False):
        values = self.data.max(axis=axis, keepdims=True)
        mask = (self.data == values).astype(np.float64)
        mask /= mask.sum(axis=axis, keepdims=True)
        out = Tensor(
            values if keepdims else values.squeeze(axis) if axis is not None else values.reshape(()),
            parents=(self,),
        )

        def backward(g):
            grad = g
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)
            self._accumulate(mask * grad)

        out._backward = backward
        return out

    # -------------------------------------------------------------- shapes
    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        original = self.data.shape
        out = Tensor(self.data.reshape(shape), parents=(self,))
        out._backward = lambda g: self._accumulate(g.reshape(original))
        return out

    def transpose(self):
        out = Tensor(self.data.T, parents=(self,))
        out._backward = lambda g: self._accumulate(g.T)
        return out

    T = property(transpose)

    def __getitem__(self, index):
        out = Tensor(self.data[index], parents=(self,))

        def backward(g):
            grad = np.zeros_like(self.data)
            np.add.at(grad, index, g)
            self._accumulate(grad)

        out._backward = backward
        return out

    # -------------------------------------------------------- element-wise
    def tanh(self):
        value = np.tanh(self.data)
        out = Tensor(value, parents=(self,))
        out._backward = lambda g: self._accumulate(g * (1.0 - value ** 2))
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0.0), parents=(self,))
        out._backward = lambda g: self._accumulate(g * (self.data > 0))
        return out

    def sigmoid(self):
        value = _sigmoid(self.data)
        out = Tensor(value, parents=(self,))
        out._backward = lambda g: self._accumulate(g * value * (1.0 - value))
        return out

    def softplus(self):
        """``log(1 + exp(x))``, computed stably.

        Used to map an unconstrained head output to the positive Dirichlet
        concentrations.  The naive form overflows for x > ~700 and underflows to
        exactly zero for x < -40, and a zero concentration makes the Dirichlet
        log-probability infinite -- a silent NaN in the policy loss.
        """
        value = np.logaddexp(0.0, self.data)
        out = Tensor(value, parents=(self,))
        out._backward = lambda g: self._accumulate(g * _sigmoid(self.data))
        return out

    def exp(self):
        value = np.exp(np.clip(self.data, -60.0, 60.0))
        out = Tensor(value, parents=(self,))
        out._backward = lambda g: self._accumulate(g * value)
        return out

    def log(self):
        safe = np.maximum(self.data, 1e-300)
        out = Tensor(np.log(safe), parents=(self,))
        out._backward = lambda g: self._accumulate(g / safe)
        return out

    def clip(self, low: float, high: float):
        out = Tensor(np.clip(self.data, low, high), parents=(self,))
        inside = (self.data >= low) & (self.data <= high)
        out._backward = lambda g: self._accumulate(g * inside)
        return out

    def log_softmax(self, mask: np.ndarray | None = None, axis: int = -1):
        """Masked log-softmax.

        Masked entries are driven to ``-inf`` in the *value* and receive exactly
        zero gradient.  Doing it by subtracting a large constant instead would
        leave a small but non-zero probability on an infeasible action, which is
        precisely what Sec. 3.5.3 says must be unreachable.
        """
        data = self.data
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            data = np.where(mask, data, -np.inf)
        shifted = data - np.max(np.where(np.isfinite(data), data, -np.inf),
                                axis=axis, keepdims=True)
        exp = np.where(np.isfinite(shifted), np.exp(shifted), 0.0)
        total = exp.sum(axis=axis, keepdims=True)
        value = np.where(np.isfinite(shifted), shifted - np.log(total), -np.inf)
        probs = np.where(np.isfinite(value), np.exp(value), 0.0)
        out = Tensor(np.where(np.isfinite(value), value, -1e30), parents=(self,))

        def backward(g):
            grad = g - probs * g.sum(axis=axis, keepdims=True)
            if mask is not None:
                grad = np.where(mask, grad, 0.0)
            self._accumulate(grad)

        out._backward = backward
        return out

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"


# ---------------------------------------------------------------- helpers

def _as_tensor(value) -> Tensor:
    return value if isinstance(value, Tensor) else Tensor(value)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Stable logistic: exp overflows for x < -745 in the naive form."""
    out = np.empty_like(x, dtype=np.float64)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum a gradient back down to *shape* after NumPy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


def stack(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    tensors = [_as_tensor(t) for t in tensors]
    out = Tensor(np.stack([t.data for t in tensors], axis=axis), parents=tuple(tensors))

    def backward(g):
        for i, tensor in enumerate(tensors):
            tensor._accumulate(np.take(g, i, axis=axis))

    out._backward = backward
    return out


def concat(tensors: Sequence[Tensor], axis: int = -1) -> Tensor:
    tensors = [_as_tensor(t) for t in tensors]
    sizes = [t.data.shape[axis] for t in tensors]
    out = Tensor(np.concatenate([t.data for t in tensors], axis=axis), parents=tuple(tensors))

    def backward(g):
        offset = 0
        for tensor, size in zip(tensors, sizes):
            index = [slice(None)] * g.ndim
            index[axis] = slice(offset, offset + size)
            tensor._accumulate(g[tuple(index)])
            offset += size

    out._backward = backward
    return out


def where(condition: np.ndarray, a: Tensor, b: Tensor) -> Tensor:
    a, b = _as_tensor(a), _as_tensor(b)
    condition = np.asarray(condition, dtype=bool)
    out = Tensor(np.where(condition, a.data, b.data), parents=(a, b))

    def backward(g):
        a._accumulate(np.where(condition, g, 0.0))
        b._accumulate(np.where(condition, 0.0, g))

    out._backward = backward
    return out


# ------------------------------------------------------- special functions
# gammaln and digamma are needed for the Dirichlet head and have no NumPy
# equivalent.  Implemented here rather than pulled from SciPy so the decision
# plane keeps its single dependency.

_LANCZOS_G = 7.0
_LANCZOS_COEF = np.array([
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
])


def gammaln(x: np.ndarray) -> np.ndarray:
    """Log of the absolute value of the gamma function, Lanczos approximation.

    Accurate to ~15 significant digits for x > 0, which is all this needs: the
    Dirichlet concentrations are strictly positive by construction.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    small = x < 0.5
    # Reflection for x < 0.5 keeps the series in its accurate range.
    xs = np.where(small, 1.0 - x, x) - 1.0
    series = np.full_like(xs, _LANCZOS_COEF[0])
    for i in range(1, len(_LANCZOS_COEF)):
        series = series + _LANCZOS_COEF[i] / (xs + i)
    t = xs + _LANCZOS_G + 0.5
    log_gamma = 0.5 * math.log(2 * math.pi) + (xs + 0.5) * np.log(t) - t + np.log(series)
    out = np.where(
        small,
        math.log(math.pi) - np.log(np.abs(np.sin(math.pi * x))) - log_gamma,
        log_gamma,
    )
    return out


def digamma(x: np.ndarray) -> np.ndarray:
    """Derivative of ``gammaln``.

    Recurrence up to x >= 6 then the asymptotic expansion, which is the standard
    construction and is accurate to ~1e-12 over the range the Dirichlet head
    produces.
    """
    x = np.asarray(x, dtype=np.float64).copy()
    result = np.zeros_like(x)
    # Reflection for non-positive arguments; not reached in normal use, but a
    # NaN here would surface as a silent zero gradient rather than an error.
    negative = x <= 0
    if negative.any():
        x = np.where(negative, 1.0 - x, x)
    while np.any(x < 6.0):
        small = x < 6.0
        result = np.where(small, result - 1.0 / x, result)
        x = np.where(small, x + 1.0, x)
    inv = 1.0 / x
    inv2 = inv * inv
    result = result + np.log(x) - 0.5 * inv - inv2 * (
        1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 / 240.0))
    )
    if negative.any():
        original = np.asarray(np.where(negative, 1.0 - x, x), dtype=np.float64)
        result = np.where(negative, result - math.pi / np.tan(math.pi * original), result)
    return result


# ------------------------------------------------------------------ testing

def check_gradients(
    fn: Callable[[Sequence[Tensor]], Tensor],
    inputs: Sequence[Tensor],
    *,
    epsilon: float = 1e-6,
    tolerance: float = 1e-5,
) -> tuple[bool, float, str]:
    """Compare analytic gradients against central finite differences.

    Hand-written backward passes are exactly the kind of code that is wrong in a
    way tests do not notice -- the loss still goes down, just to the wrong place.
    This is run over every operation and every distribution in the test suite.
    """
    for tensor in inputs:
        tensor.requires_grad = True
        tensor.zero_grad()
    output = fn(inputs)
    output.backward()

    worst = 0.0
    detail = ""
    for index, tensor in enumerate(inputs):
        analytic = tensor.grad if tensor.grad is not None else np.zeros_like(tensor.data)
        numeric = np.zeros_like(tensor.data)
        flat = tensor.data.reshape(-1)
        for position in range(flat.size):
            original = flat[position]
            flat[position] = original + epsilon
            plus = float(np.asarray(fn(inputs).data).sum())
            flat[position] = original - epsilon
            minus = float(np.asarray(fn(inputs).data).sum())
            flat[position] = original
            numeric.reshape(-1)[position] = (plus - minus) / (2 * epsilon)
        scale = np.maximum(np.abs(analytic) + np.abs(numeric), 1.0)
        error = float(np.max(np.abs(analytic - numeric) / scale))
        if error > worst:
            worst = error
            detail = (
                f"input {index} ({tensor.name or tensor.shape}): "
                f"max relative error {error:.2e}"
            )
    return worst <= tolerance, worst, detail
