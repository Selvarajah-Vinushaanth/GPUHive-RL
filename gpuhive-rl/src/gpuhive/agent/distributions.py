"""The action distributions of Sec. 3.5.3.

    "Since an allocation vector lies on a probability simplex, a Dirichlet
    distributed head is a natural choice, with the participation, chunk size,
    execution mode and communication path components as masked discrete heads
    alongside it." (Sec. 2.6)

Four distributions, each with ``log_prob``, ``entropy`` and ``sample``, all
differentiable through :mod:`gpuhive.agent.autodiff`:

``MaskedCategorical``
    Chunk, block, mode and communication path.  Masked entries carry exactly zero
    probability and exactly zero gradient -- an infeasible action is unreachable,
    not merely improbable (Sec. 3.5.3).

``MaskedBernoulli``
    Device participation, one independent decision per device.  Masked devices
    are forced off.  Independence per device is what makes "use GPUs 0 and 2,
    skipping GPU 1" -- the decision in Figure 7 -- directly expressible rather
    than something the policy has to reach through a subset index.

``Dirichlet``
    The allocation vector.  Defined over the participating subset only, so its
    dimension varies between steps; the batch implementation pads and masks.

``JointAction``
    The compound action ``(z, w, k, e, c)``.  Its log-probability is the sum of
    the components' -- they are conditionally independent given the state, which
    is the modelling assumption implied by emitting them as one compound action
    from one network (Sec. 3.1: "the configuration is emitted as one compound
    action rather than in stages", gap G3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from gpuhive.agent.autodiff import Tensor, digamma, gammaln, where

#: Floor on Dirichlet concentrations.
#:
#: A small concentration concentrates the distribution on the simplex corners,
#: which is exactly the sparse allocation a good policy wants -- but it also
#: makes the log-density near the boundary enormous and, worse, enormously
#: *sensitive*: the term ``(alpha - 1) log w`` moves by ``d(alpha) * |log w|``,
#: so a share of 1e-8 turns a routine concentration update into a change of tens
#: of nats and an importance ratio of e^50.  PPO then computes a meaningless
#: gradient from that sample.  0.25 keeps sparse allocations reachable (the
#: distribution is still corner-seeking) while bounding ``alpha - 1`` below at
#: -0.75.
MIN_CONCENTRATION = 0.25
#: Ceiling: a very large concentration makes the distribution a point mass, which
#: kills exploration and makes the entropy bonus meaningless.
MAX_CONCENTRATION = 200.0
#: Floor on a sampled share before its log is taken.
#:
#: Matched to the contract's own ``MIN_SHARE`` of 1e-3: a device given less than
#: a tenth of a percent of the work is pruned from the decision anyway, so
#: sampling shares below that resolution buys nothing and costs the log-density
#: blow-up described above.  Set an order of magnitude finer than the prune
#: threshold so the difference between "tiny" and "pruned" is still learnable.
MIN_SHARE = 1e-4


class MaskedCategorical:
    """Categorical over a masked set of choices.

    Parameters
    ----------
    logits:
        ``(batch, k)`` tensor.
    mask:
        ``(batch, k)`` boolean.  At least one entry per row must be true; a row
        with no feasible choice is a bug in the mask builder, and this raises
        rather than sampling a masked action.
    """

    def __init__(self, logits: Tensor, mask: np.ndarray | None = None):
        self.logits = logits
        self.mask = (
            np.ones(logits.shape, dtype=bool) if mask is None
            else np.asarray(mask, dtype=bool)
        )
        if not self.mask.any(axis=-1).all():
            raise ValueError("categorical mask leaves a row with no feasible choice")
        self.log_probs = logits.log_softmax(self.mask)
        self._probs = np.exp(np.where(self.log_probs.data > -1e29, self.log_probs.data, -np.inf))

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        probs = self._probs / np.maximum(self._probs.sum(axis=-1, keepdims=True), 1e-30)
        cumulative = np.cumsum(probs, axis=-1)
        draws = rng.random((probs.shape[0], 1))
        return np.argmax(cumulative >= draws, axis=-1)

    def mode(self) -> np.ndarray:
        return np.argmax(np.where(np.isfinite(self._probs), self._probs, -np.inf), axis=-1)

    def log_prob(self, actions: np.ndarray) -> Tensor:
        actions = np.asarray(actions, dtype=int).reshape(-1)
        rows = np.arange(actions.size)
        return self.log_probs[(rows, actions)]

    def entropy(self) -> Tensor:
        """``-sum p log p`` over the feasible choices.

        The probabilities must come *through the graph* rather than from a
        detached copy of the forward values, or the entropy bonus contributes no
        gradient at all -- the loss would still decrease and the policy would
        simply stop exploring, which is the kind of bug that never surfaces as a
        crash.  The log is floored before exponentiating so a masked entry's
        ``-inf`` cannot become a NaN; ``where`` then discards those terms and
        their gradients entirely.
        """
        log_p = self.log_probs.clip(-50.0, 0.0)
        plogp = log_p.exp() * log_p
        return -where(self.mask, plogp, Tensor(np.zeros_like(self._probs))).sum(axis=-1)


class MaskedBernoulli:
    """Independent per-device participation decisions.

    ``at_least_one`` is not enforced inside the distribution: forcing it would
    make the log-probability wrong, since the sample would no longer come from
    the distribution being differentiated.  The environment handles an empty
    selection by falling back to a single device, which is a legitimate decision
    and costs nothing in correctness.
    """

    def __init__(self, logits: Tensor, mask: np.ndarray | None = None):
        self.logits = logits
        self.mask = (
            np.ones(logits.shape, dtype=bool) if mask is None
            else np.asarray(mask, dtype=bool)
        )
        # Masked devices are pushed to probability ~0 in the value and get zero
        # gradient through the mask multiply below.
        self.probs_tensor = logits.sigmoid()
        self.probs = np.where(self.mask, self.probs_tensor.data, 0.0)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return (rng.random(self.probs.shape) < self.probs).astype(np.int8)

    def mode(self) -> np.ndarray:
        return (self.probs > 0.5).astype(np.int8)

    def log_prob(self, actions: np.ndarray) -> Tensor:
        actions = np.asarray(actions, dtype=np.float64).reshape(self.probs.shape)
        p = self.probs_tensor.clip(1e-7, 1.0 - 1e-7)
        terms = Tensor(actions) * p.log() + Tensor(1.0 - actions) * (1.0 - p).log()
        return (terms * Tensor(self.mask.astype(np.float64))).sum(axis=-1)

    def entropy(self) -> Tensor:
        p = self.probs_tensor.clip(1e-7, 1.0 - 1e-7)
        terms = -(p * p.log() + (1.0 - p) * (1.0 - p).log())
        return (terms * Tensor(self.mask.astype(np.float64))).sum(axis=-1)


class Dirichlet:
    """Distribution over the allocation simplex (gap G3).

    Only the entries where ``mask`` is true participate.  Padded entries are held
    at concentration 1 and contribute nothing to the log-probability or to the
    gradient, so one fixed-width head serves any device count -- which is what
    the transfer experiments of Sec. 3.9.3 ("train with three devices and
    evaluate with two and four") require.
    """

    def __init__(self, concentration: Tensor, mask: np.ndarray | None = None):
        self.mask = (
            np.ones(concentration.shape, dtype=bool) if mask is None
            else np.asarray(mask, dtype=bool)
        )
        # Clip in the *tensor* so the gradient is zeroed outside the range rather
        # than merely the value being clamped.
        clipped = concentration.clip(MIN_CONCENTRATION, MAX_CONCENTRATION)
        self.alpha = where(self.mask, clipped, Tensor(np.ones_like(self.mask, dtype=float)))
        self.alpha_data = self.alpha.data

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        out = np.zeros_like(self.alpha_data)
        for row in range(self.alpha_data.shape[0]):
            active = self.mask[row]
            if not active.any():
                continue
            draw = rng.dirichlet(np.maximum(self.alpha_data[row, active], MIN_CONCENTRATION))
            out[row, active] = np.maximum(draw, MIN_SHARE)
            out[row] /= out[row].sum()
            # Renormalising after the floor can push a value back below it by a
            # hair; one more clamp keeps every stored share inside the range its
            # log-probability was computed for.
            out[row, active] = np.maximum(out[row, active], MIN_SHARE)
        return out

    def mode(self) -> np.ndarray:
        """Mean of the distribution, not the mode.

        The Dirichlet mode is undefined when any concentration is below 1, which
        happens often here because a sparse allocation is exactly what a good
        policy wants.  The mean is always defined, always on the simplex, and is
        the sensible deterministic action for the inference path.
        """
        out = np.zeros_like(self.alpha_data)
        masked = np.where(self.mask, self.alpha_data, 0.0)
        totals = masked.sum(axis=-1, keepdims=True)
        np.divide(masked, np.maximum(totals, 1e-12), out=out)
        return out

    def log_prob(self, shares: np.ndarray) -> Tensor:
        shares = np.asarray(shares, dtype=np.float64).reshape(self.alpha_data.shape)
        safe = np.where(self.mask, np.maximum(shares, MIN_SHARE), 1.0)
        mask_f = self.mask.astype(np.float64)

        alpha_sum = (self.alpha * Tensor(mask_f)).sum(axis=-1)
        term_total = _lgamma(alpha_sum)
        term_individual = (_lgamma(self.alpha) * Tensor(mask_f)).sum(axis=-1)
        term_shares = (
            (self.alpha - Tensor(np.ones_like(safe))) * Tensor(np.log(safe)) * Tensor(mask_f)
        ).sum(axis=-1)
        return term_total - term_individual + term_shares

    def entropy(self) -> Tensor:
        mask_f = self.mask.astype(np.float64)
        k = mask_f.sum(axis=-1)
        alpha_sum = (self.alpha * Tensor(mask_f)).sum(axis=-1)
        log_beta = (_lgamma(self.alpha) * Tensor(mask_f)).sum(axis=-1) - _lgamma(alpha_sum)
        term = (alpha_sum - Tensor(k)) * _digamma(alpha_sum)
        per_dim = (
            (self.alpha - Tensor(np.ones_like(mask_f))) * _digamma(self.alpha) * Tensor(mask_f)
        ).sum(axis=-1)
        return log_beta + term - per_dim


def _lgamma(x: Tensor) -> Tensor:
    """``gammaln`` as a differentiable op; its derivative is ``digamma``."""
    out = Tensor(gammaln(x.data), parents=(x,))
    out._backward = lambda g: x._accumulate(g * digamma(x.data))
    return out


def _digamma(x: Tensor) -> Tensor:
    """``digamma`` as a differentiable op; its derivative is the trigamma function."""
    out = Tensor(digamma(x.data), parents=(x,))
    out._backward = lambda g: x._accumulate(g * _trigamma(x.data))
    return out


def _trigamma(x: np.ndarray) -> np.ndarray:
    """Derivative of digamma, by recurrence plus asymptotic expansion."""
    x = np.asarray(x, dtype=np.float64).copy()
    result = np.zeros_like(x)
    while np.any(x < 6.0):
        small = x < 6.0
        result = np.where(small, result + 1.0 / (x * x), result)
        x = np.where(small, x + 1.0, x)
    inv = 1.0 / x
    inv2 = inv * inv
    return result + inv * (
        1.0 + 0.5 * inv + inv2 * (1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 / 42.0))
    )


@dataclass
class JointAction:
    """A sampled compound action ``(z, w, k, e, c)`` and its log-probability."""

    participation: np.ndarray
    shares: np.ndarray
    chunk: np.ndarray
    block: np.ndarray
    mode: np.ndarray
    comm: np.ndarray
    log_prob: np.ndarray
    entropy: np.ndarray
    value: np.ndarray

    def __len__(self) -> int:
        return len(self.log_prob)

    def at(self, index: int) -> dict:
        """The action for one batch element, in the environment's dict format."""
        return {
            "participation": self.participation[index],
            "alpha": self.shares[index],
            "chunk": int(self.chunk[index]),
            "block": int(self.block[index]),
            "mode": int(self.mode[index]),
            "comm": int(self.comm[index]),
        }

    def to_batch(self) -> dict[str, np.ndarray]:
        return {
            "participation": self.participation, "shares": self.shares,
            "chunk": self.chunk, "block": self.block,
            "mode": self.mode, "comm": self.comm,
        }
