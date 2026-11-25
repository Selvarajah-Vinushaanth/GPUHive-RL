"""The policy and value networks.

Sec. 3.4.2 budgets the inference-phase decision at "under 1 ms ... a single
forward pass through a small network".  That budget is a design constraint, not
an aspiration: it sets the architecture.  Two hidden layers of 128 units over a
298-dimensional observation is roughly 60 K multiply-accumulates, which is tens
of microseconds in NumPy -- comfortably inside the budget with room for the
telemetry read and the validator.

The heads correspond one-to-one with the components of the compound action of
Sec. 3.5.3, and the trunk is shared so that the participation choice and the
allocation vector are decided *jointly* rather than in stages (gap G3: "a subset
choice and a constrained share vector decided jointly, because the merge and
transfer terms of Equation (1) couple them").
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from gpuhive.agent.autodiff import Tensor, concat
from gpuhive.agent.distributions import (
    Dirichlet,
    JointAction,
    MaskedBernoulli,
    MaskedCategorical,
)
from gpuhive.core import (
    BLOCK_CHOICES,
    CHUNK_CHOICES,
    CommPath,
    ExecutionMode,
    MAX_DEVICES,
    OBS_DIM,
)


class Linear:
    """A dense layer with orthogonal initialisation.

    Orthogonal init with a gain matched to the activation is the standard choice
    for PPO and it matters more here than usual: the observation mixes log-scaled
    task features with [0,1] telemetry, so a poorly-scaled first layer saturates
    the tanh on the telemetry dimensions and the policy becomes blind to exactly
    the live state that gap G4 is about.
    """

    def __init__(self, n_in: int, n_out: int, *, gain: float = math.sqrt(2), rng=None, name=""):
        rng = rng or np.random.default_rng(0)
        weight = rng.standard_normal((n_in, n_out))
        # Orthogonal via QR of a Gaussian matrix.
        q, r = np.linalg.qr(weight if n_in >= n_out else weight.T)
        q = q * np.sign(np.diag(r))
        weight = (q if n_in >= n_out else q.T)[:n_in, :n_out] * gain
        self.W = Tensor(weight, requires_grad=True, name=f"{name}.W")
        self.b = Tensor(np.zeros(n_out), requires_grad=True, name=f"{name}.b")

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.W + self.b

    def parameters(self) -> list[Tensor]:
        return [self.W, self.b]


@dataclass
class PolicyConfig:
    """Network shape and the entropy weights per head.

    Per-head entropy coefficients rather than one scalar because the heads have
    very different natural entropies: a 5-way categorical tops out at log 5 ~
    1.6 nats while an 8-dimensional Dirichlet's can be large and negative.  One
    shared coefficient would let whichever head has the biggest entropy dominate
    the bonus and effectively turn off exploration in the others.
    """

    hidden: tuple[int, ...] = (128, 128)
    activation: str = "tanh"
    obs_dim: int = OBS_DIM
    max_devices: int = MAX_DEVICES
    entropy_participation: float = 0.010
    entropy_allocation: float = 0.003
    entropy_discrete: float = 0.008
    #: Initial bias on the participation logits.  Slightly positive so the agent
    #: starts out willing to try multiple devices; a policy initialised toward
    #: single-device execution finds a local optimum there and never leaves,
    #: because single-device is a reasonable answer often enough to look fine.
    participation_bias: float = 0.5
    #: Initial bias on the Dirichlet head, chosen so softplus(bias) ~ 1, the
    #: uniform Dirichlet -- the maximum-entropy starting point on the simplex.
    allocation_bias: float = 0.5413

    def to_dict(self) -> dict:
        return {
            "hidden": list(self.hidden), "activation": self.activation,
            "obs_dim": self.obs_dim, "max_devices": self.max_devices,
            "entropy_participation": self.entropy_participation,
            "entropy_allocation": self.entropy_allocation,
            "entropy_discrete": self.entropy_discrete,
            "participation_bias": self.participation_bias,
            "allocation_bias": self.allocation_bias,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "PolicyConfig":
        payload = dict(payload)
        if "hidden" in payload:
            payload["hidden"] = tuple(payload["hidden"])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


class ActorCritic:
    """Shared trunk, six action heads and a value head."""

    def __init__(self, config: PolicyConfig | None = None, seed: int = 0):
        self.config = config or PolicyConfig()
        cfg = self.config
        rng = np.random.default_rng(seed)

        sizes = [cfg.obs_dim, *cfg.hidden]
        self.trunk = [
            Linear(sizes[i], sizes[i + 1], gain=math.sqrt(2), rng=rng, name=f"trunk{i}")
            for i in range(len(sizes) - 1)
        ]
        h = sizes[-1]
        # Small gain on the policy heads: a large-gain head at initialisation
        # produces near-deterministic actions, and PPO's first updates then have
        # almost no entropy to work with.
        self.head_participation = Linear(h, cfg.max_devices, gain=0.01, rng=rng, name="part")
        self.head_allocation = Linear(h, cfg.max_devices, gain=0.01, rng=rng, name="alloc")
        self.head_chunk = Linear(h, len(CHUNK_CHOICES), gain=0.01, rng=rng, name="chunk")
        self.head_block = Linear(h, len(BLOCK_CHOICES), gain=0.01, rng=rng, name="block")
        self.head_mode = Linear(h, len(ExecutionMode), gain=0.01, rng=rng, name="mode")
        self.head_comm = Linear(h, len(CommPath), gain=0.01, rng=rng, name="comm")
        self.head_value = Linear(h, 1, gain=1.0, rng=rng, name="value")

        self.head_participation.b.data[:] = cfg.participation_bias
        self.head_allocation.b.data[:] = cfg.allocation_bias

    # ------------------------------------------------------------- forward
    def _activate(self, x: Tensor) -> Tensor:
        return x.relu() if self.config.activation == "relu" else x.tanh()

    def features(self, obs: np.ndarray) -> Tensor:
        x = Tensor(np.atleast_2d(np.asarray(obs, dtype=np.float64)))
        for layer in self.trunk:
            x = self._activate(layer(x))
        return x

    def forward(self, obs: np.ndarray, masks: dict[str, np.ndarray]):
        """Return the six distributions and the value estimate."""
        h = self.features(obs)
        batch = h.shape[0]

        device_mask = _pad_mask(masks.get("device_mask"), batch, self.config.max_devices, True)
        solo_mask = _pad_mask(masks.get("solo_mask"), batch, self.config.max_devices, False)
        # A device is selectable if it can take a share, or if it could run the
        # whole task alone.  Without the second clause a machine where no device
        # can hold a *share* but one can hold the whole task -- which happens for
        # a reduction merge, where every participant needs a full-size output --
        # would have an empty mask and no legal action at all.
        selectable = device_mask | solo_mask
        alloc_conc = self.head_allocation(h).softplus()

        participation = MaskedBernoulli(self.head_participation(h), selectable)
        allocation = Dirichlet(alloc_conc, selectable)
        chunk = MaskedCategorical(
            self.head_chunk(h),
            _pad_mask(masks.get("chunk_mask"), batch, len(CHUNK_CHOICES), True),
        )
        block = MaskedCategorical(
            self.head_block(h),
            _pad_mask(masks.get("block_mask"), batch, len(BLOCK_CHOICES), True),
        )
        # Exclude SINGLE_DEVICE (index 0) and CommPath.NONE (index 0) from the
        # multi-device categorical heads whenever a multi-device choice exists,
        # because single- vs multi-device is decided by ``participation``.
        raw_mode_mask = _pad_mask(masks.get("mode_mask"), batch, len(ExecutionMode), True)
        mode_mask = _exclude_index0_when_multi(raw_mode_mask)
        mode = MaskedCategorical(self.head_mode(h), mode_mask)

        raw_comm_mask = _pad_mask(masks.get("comm_mask"), batch, len(CommPath), True)
        comm_mask = _exclude_index0_when_multi(raw_comm_mask)
        comm = MaskedCategorical(self.head_comm(h), comm_mask)

        value = self.head_value(h).reshape(batch)
        return {
            "participation": participation, "allocation": allocation,
            "alloc_conc": alloc_conc, "selectable": selectable,
            "chunk": chunk, "block": block, "mode": mode, "comm": comm,
            "value": value,
        }

    # -------------------------------------------------------------- acting
    def act(
        self,
        obs: np.ndarray,
        masks: dict[str, np.ndarray],
        rng: np.random.Generator,
        *,
        deterministic: bool = False,
        with_stats: bool | None = None,
    ) -> JointAction:
        """Sample (or take the mode of) the compound action.

        ``deterministic=True`` is the inference path: Sec. 3.4.2 is explicit that
        "no learning, exploration or profiling happens on this path, which
        matters because an exploring policy in production would occasionally
        choose a deliberately bad configuration".

        On that path the log-probability and entropy are never used -- nothing
        downstream of a deployed decision consumes them -- and computing them
        anyway costs roughly half the decision budget, because the Dirichlet's
        entropy needs ``gammaln`` and ``digamma`` over the whole head.  They are
        therefore skipped unless asked for, which is what keeps the measured
        inference latency comfortably inside the sub-millisecond target rather
        than sitting on top of it.  Training always asks for them.
        """
        if with_stats is None:
            with_stats = not deterministic
        dists = self.forward(obs, masks)
        selectable = dists["selectable"]
        if deterministic:
            participation = dists["participation"].mode()
            part_bool = (participation > 0.5) & selectable
            multi_rows = part_bool.sum(axis=-1) >= 2
            dir_mask = np.where(multi_rows[:, None], part_bool, selectable)
            cond_dir = Dirichlet(dists["alloc_conc"], dir_mask)
            shares = cond_dir.mode()
            chunk = dists["chunk"].mode()
            block = dists["block"].mode()
            mode = dists["mode"].mode()
            comm = dists["comm"].mode()
        else:
            participation = dists["participation"].sample(rng)
            part_bool = (participation > 0.5) & selectable
            multi_rows = part_bool.sum(axis=-1) >= 2
            dir_mask = np.where(multi_rows[:, None], part_bool, selectable)
            cond_dir = Dirichlet(dists["alloc_conc"], dir_mask)
            sampled_shares = cond_dir.sample(rng)
            fallback_shares = dists["allocation"].mode()
            shares = np.where(multi_rows[:, None], sampled_shares, fallback_shares)
            chunk = dists["chunk"].sample(rng)
            block = dists["block"].sample(rng)
            mode = dists["mode"].sample(rng)
            comm = dists["comm"].sample(rng)

        if with_stats:
            log_prob = self.log_prob(
                dists, participation, shares, chunk, block, mode, comm
            ).data
            entropy = self.entropy(dists).data
        else:
            zeros = np.zeros(np.atleast_2d(obs).shape[0])
            log_prob, entropy = zeros, zeros
        return JointAction(
            participation=participation, shares=shares, chunk=chunk, block=block,
            mode=mode, comm=comm,
            log_prob=log_prob, entropy=entropy, value=dists["value"].data,
        )

    @staticmethod
    def log_prob(dists, participation, shares, chunk, block, mode, comm) -> Tensor:
        """Autoregressive joint log-probability ``log pi(z|s) + I(|z|>=2) log pi(w_z, k, m, c | s, z) + log pi(b|s)``."""
        selectable = dists["selectable"]
        part_arr = np.asarray(participation)
        if part_arr.ndim == 1:
            part_arr = part_arr[None, :]
        part_bool = (part_arr > 0.5) & selectable
        multi_rows = part_bool.sum(axis=-1) >= 2
        multi_f = Tensor(multi_rows.astype(np.float64))

        dir_mask = np.where(multi_rows[:, None], part_bool, selectable)
        sh_arr = np.asarray(shares, dtype=np.float64).reshape(selectable.shape)
        masked_sh = np.where(dir_mask, np.maximum(sh_arr, 1e-4), 0.0)
        norm_sh = masked_sh / np.maximum(masked_sh.sum(axis=-1, keepdims=True), 1e-12)
        cond_dir = Dirichlet(dists["alloc_conc"], dir_mask)

        # Guard mode/comm indices if single-device targets carry index 0 when index 0 is masked
        safe_mode = np.where(multi_rows, np.asarray(mode, dtype=int).reshape(-1), np.argmax(dists["mode"].mask, axis=-1))
        safe_comm = np.where(multi_rows, np.asarray(comm, dtype=int).reshape(-1), np.argmax(dists["comm"].mask, axis=-1))
        safe_chunk = np.where(multi_rows, np.asarray(chunk, dtype=int).reshape(-1), np.argmax(dists["chunk"].mask, axis=-1))

        multi_terms = (
            cond_dir.log_prob(norm_sh)
            + dists["chunk"].log_prob(safe_chunk)
            + dists["mode"].log_prob(safe_mode)
            + dists["comm"].log_prob(safe_comm)
        ) * multi_f

        return (
            dists["participation"].log_prob(participation)
            + dists["block"].log_prob(block)
            + multi_terms
        )

    def entropy(self, dists) -> Tensor:
        cfg = self.config
        return (
            dists["participation"].entropy() * cfg.entropy_participation
            + dists["allocation"].entropy() * cfg.entropy_allocation
            + (
                dists["chunk"].entropy() + dists["block"].entropy()
                + dists["mode"].entropy() + dists["comm"].entropy()
            ) * cfg.entropy_discrete
        )

    @staticmethod
    def raw_entropy(dists) -> Tensor:
        """Unweighted sum of the heads' entropies.

        :meth:`entropy` applies the small per-head coefficients that balance the
        PPO exploration bonus; those make it a poor regulariser anywhere else,
        because the weighted value is two orders of magnitude smaller than any
        likelihood term it would be added to.  Callers that want entropy as a
        quantity rather than as a pre-scaled bonus want this one.
        """
        return (
            dists["participation"].entropy()
            + dists["allocation"].entropy()
            + dists["chunk"].entropy()
            + dists["block"].entropy()
            + dists["mode"].entropy()
            + dists["comm"].entropy()
        )

    def value(self, obs: np.ndarray) -> np.ndarray:
        return self.head_value(self.features(obs)).data.reshape(-1)

    # ---------------------------------------------------------- parameters
    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for layer in self.trunk:
            params.extend(layer.parameters())
        for head in (
            self.head_participation, self.head_allocation, self.head_chunk,
            self.head_block, self.head_mode, self.head_comm, self.head_value,
        ):
            params.extend(head.parameters())
        return params

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.zero_grad()

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            f"{i}:{p.name or i}": p.data.copy()
            for i, p in enumerate(self.parameters())
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        params = self.parameters()
        if len(state) != len(params):
            raise ValueError(
                f"policy artefact has {len(state)} tensors, network has {len(params)}"
            )
        for param, (_, value) in zip(params, sorted(state.items(), key=_state_order)):
            value = np.asarray(value, dtype=np.float64)
            if value.shape != param.data.shape:
                raise ValueError(
                    f"shape mismatch loading {param.name}: artefact {value.shape}, "
                    f"network {param.data.shape}"
                )
            param.data[...] = value

    @property
    def n_parameters(self) -> int:
        return int(sum(p.data.size for p in self.parameters()))


def _state_order(item):
    key = item[0]
    return int(key.split(":", 1)[0])


def _pad_mask(mask, batch: int, width: int, default: bool) -> np.ndarray:
    """Pad a per-device or per-choice mask to the network's fixed width.

    Padding with ``False`` for the device heads is what lets one policy serve
    machines with different device counts: absent devices are simply never
    selectable.
    """
    if mask is None:
        return np.full((batch, width), default, dtype=bool)
    arr = np.asarray(mask)
    if arr.ndim == 1:
        arr = arr[None, :]
    arr = arr.astype(bool)
    out = np.zeros((batch, width), dtype=bool)
    n = min(width, arr.shape[1])
    out[: arr.shape[0], :n] = arr[:, :n]
    if arr.shape[0] < batch:
        out[arr.shape[0]:] = out[0]
    return out


def _exclude_index0_when_multi(mask: np.ndarray) -> np.ndarray:
    """Disable index 0 (SINGLE_DEVICE / CommPath.NONE) whenever any multi-device choice is legal."""
    out = np.array(mask, dtype=bool, copy=True)
    if out.shape[1] > 1:
        has_multi = out[:, 1:].any(axis=-1)
        out[has_multi, 0] = False
    return out
