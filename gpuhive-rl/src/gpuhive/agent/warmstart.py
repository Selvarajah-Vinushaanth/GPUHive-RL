"""Stage one of training: behaviour cloning on capability-proportional splitting.

    "First a behaviour cloning warm start on capability proportional splitting,
    so the agent begins from a reasonable rather than random policy."
    (Sec. 3.4.1)

The risk register lists this under the mitigation for "RL training unstable, or
the learned policy fails to beat proportional splitting", and the reasoning is
worth being explicit about.  A randomly initialised policy on this problem spends
its first thousands of episodes discovering things that are not in dispute --
that a device with no free memory should not be given work, that splitting a
1 KB reduction across four GPUs is bad.  Cloning a teacher that already knows
those skips straight to the part that is actually uncertain, and it means the
learned policy starts from a point it must *improve on* rather than merely reach:
if PPO ends up no better than its own warm start, that is a clean negative result
about learning rather than an ambiguous one about optimisation.

## Choosing the teacher

The proposal names "capability proportional splitting", and that was the first
choice here.  It turned out to be the wrong one, for a reason worth recording:
:class:`ProportionalPolicy` *never declines to parallelise*.  It spreads every
divisible task across every usable device, so a student cloned from it starts
from a policy that has been trained, with 99% confidence, to switch every
participation head on -- and the single-device behaviour of gap G4 is then not a
small perturbation away, it is on the other side of the participation head's
saturation.  Measured: after 300 K pretraining steps the resulting policy chose
one device for 5% of tasks where the exhaustive optimum chose one for 100%.

So the default teacher is :class:`HeuristicPolicy`, which does the same
proportional split *and* declines when the estimated cost of splitting exceeds
the saving.  The warm start's job is to demonstrate the space of behaviours the
policy needs to reach, not merely to be a policy worth reproducing.

Note what this does and does not concede.  The heuristic uses measured
throughput and a cost model, so cloning it does hand the student more than a
specification sheet would.  What it does not do is settle the comparison: the
heuristic is itself in the baseline set, so a learned policy that merely matches
its teacher shows up in the results table as exactly that, and the interesting
question -- whether learning improves on a good hand-written rule -- is still
asked and still answerable.  ``teacher=ProportionalPolicy(metric="spec")``
restores the original choice for anyone who wants to measure the difference.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from gpuhive.agent.autodiff import Tensor, where
from gpuhive.agent.nets import ActorCritic, PolicyConfig
from gpuhive.agent.optim import Adam
from gpuhive.core import (
    BLOCK_CHOICES,
    CHUNK_CHOICES,
    CommPath,
    DecisionParams,
    ExecutionMode,
    FeasibilityMask,
    MAX_DEVICES,
    SystemState,
    get_logger,
)

log = get_logger("gpuhive.agent.warmstart")


@dataclass
class CloningStats:
    epoch: int = 0
    loss: float = 0.0
    participation_accuracy: float = 0.0
    share_mae: float = 0.0
    discrete_accuracy: float = 0.0
    n_samples: int = 0

    def line(self) -> str:
        return (
            f"bc epoch {self.epoch:>3} loss {self.loss:8.4f} "
            f"participation {self.participation_accuracy:5.1%} "
            f"share MAE {self.share_mae:6.4f} "
            f"discrete {self.discrete_accuracy:5.1%}"
        )


class NearOptimalTeacher:
    """Offline Stage-1 teacher that searches subsets, chunked overlap, and finish-time-equalised shares.

    Used strictly during Stage-1 warm-start dataset generation (never at runtime inference).
    """

    name = "near-optimal-teacher"
    version = "subset-overlap-dlt-v2"

    def __init__(self, cost_model=None, min_speedup: float = 1.015):
        if cost_model is None:
            from gpuhive.costmodel import CostModel

            cost_model = CostModel()
        self.cost_model = cost_model
        self.min_speedup = float(min_speedup)

    def __call__(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        return self.decide(state, mask)

    def decide(self, state: SystemState, mask: FeasibilityMask) -> DecisionParams:
        import itertools
        import math
        from gpuhive.baselines.simple import BestSingleGPUPolicy, _best_comm, _block
        from gpuhive.costmodel.optimum import analytic_divisible_load_shares

        block = _block(mask)
        solo_pool = mask.allowed_solo or mask.allowed_devices or state.device_ids
        best_single = None
        best_single_ms = float("inf")
        for g in solo_pool:
            cand = DecisionParams.single_device(int(g), block_size=block, source=self.name)
            bd = self.cost_model.predict(state, cand, noise=False, cache_hit=True)
            if not bd.oom and bd.total_ms < best_single_ms:
                best_single_ms = bd.total_ms
                best_single = cand

        if best_single is None:
            best_single = BestSingleGPUPolicy().decide(state, mask)
            best_single_ms = self.cost_model.predict(state, best_single, noise=False, cache_hit=True).total_ms

        devices = list(mask.allowed_devices)
        max_k = min(len(devices), int(mask.max_participants))
        if max_k < 2 or not state.task.divisible:
            return best_single

        best, best_ms = best_single, best_single_ms
        allowed_chunks = [c for c in (1, 2, 4, 8, 16) if c in mask.allowed_chunks()] or [1]
        allowed_modes = set(mask.allowed_modes())
        allowed_comms = set(mask.allowed_comms())

        # Candidate subsets: full enumeration up to 4 devices; ranked subsets for >4
        subsets: list[list[int]] = []
        if len(devices) <= 4:
            for k in range(2, max_k + 1):
                for sub in itertools.combinations(devices, k):
                    subsets.append(list(sub))
        else:
            order_thr = sorted(
                devices,
                key=lambda g: state.snapshot.device(g).effective_throughput(state.task.kernel_class),
                reverse=True,
            )
            order_bw = sorted(
                devices,
                key=lambda g: state.snapshot.device(g).h2d_gbps * state.snapshot.device(g).effective_throughput(state.task.kernel_class),
                reverse=True,
            )
            seen = set()
            for order in (order_thr, order_bw):
                for k in range(2, max_k + 1):
                    t_sub = tuple(sorted(order[:k]))
                    if t_sub not in seen:
                        seen.add(t_sub)
                        subsets.append(list(t_sub))

        for subset in subsets:
            same_node = state.snapshot.same_node(subset)
            supp_paths = [
                p for p in state.interconnect.supported_paths(subset, same_node)
                if p is not CommPath.NONE and p in allowed_comms
            ]
            if not supp_paths:
                supp_paths = [CommPath.HOST_STAGED]
            # Evaluate primary best comm path and HOST_STAGED if distinct
            cand_paths = [supp_paths[0]]
            if CommPath.HOST_STAGED in supp_paths and CommPath.HOST_STAGED not in cand_paths:
                cand_paths.append(CommPath.HOST_STAGED)

            init_shares = analytic_divisible_load_shares(state, subset, include_transfer=True)
            # Clamp shares against each device's VRAM slack so fast low-VRAM GPUs
            # (e.g., local GPU 0 sharing with remote workers) still contribute a
            # feasible slice instead of overflowing on iteration 0.
            caps = np.ones(len(subset), dtype=float)
            task = state.task
            div_in = max(0.0, float(task.data_bytes - task.replicated_bytes))
            out_scale = 0.0 if task.merge.is_reduction else float(task.output_bytes)
            out_fixed = float(task.output_bytes) if task.merge.is_reduction else 0.0
            halo_b = (
                2.0 * task.halo * (task.data_bytes / max(1, task.split_extent))
                if task.halo > 0 and task.split_extent > 0
                else 0.0
            )
            reserve = self.cost_model.params.oom_reserve
            per_unit = div_in + out_scale
            if per_unit > 0:
                for idx_s, g in enumerate(subset):
                    avail = state.snapshot.device(g).free_mem_bytes * (1.0 - reserve)
                    rem = avail - float(task.replicated_bytes) - out_fixed - halo_b
                    caps[idx_s] = max(0.0, min(1.0, rem / per_unit))
            if caps.sum() >= 1.0 - 1e-6 and np.any(init_shares > caps + 1e-6):
                # Water-fill shares within per-device VRAM caps (with Gate-1 margin).
                capped = np.minimum(init_shares, caps * 0.92)
                rem_share = 1.0 - float(capped.sum())
                slack = np.maximum(0.0, caps * 0.92 - capped)
                if rem_share > 1e-6 and slack.sum() > 0:
                    capped += rem_share * (slack / slack.sum())
                if capped.sum() > 0:
                    init_shares = capped / capped.sum()
            for comm in cand_paths:
                for chunk in allowed_chunks:
                    mode = ExecutionMode.DATA_PARALLEL if chunk == 1 else ExecutionMode.HYBRID_CHUNKED
                    if mode not in allowed_modes:
                        continue
                    shares = init_shares.copy()
                    # Two fast finish-time equalisation steps on the exact cost model
                    for _ in range(3):
                        try:
                            cand = DecisionParams.from_arrays(
                                subset, shares, chunk_size=chunk, block_size=block,
                                execution_mode=mode, comm_path=comm,
                                policy_version=self.version, source=self.name, prune=False,
                            )
                        except Exception:
                            break
                        bd = self.cost_model.predict(state, cand, noise=False, cache_hit=True)
                        if bd.oom:
                            break
                        if bd.total_ms < best_ms:
                            best_ms = bd.total_ms
                            best = cand
                        if len(bd.per_device_ms) == len(subset) and max(bd.per_device_ms) > 1e-6:
                            dev_t = np.maximum(np.asarray(bd.per_device_ms, dtype=float), 1e-6)
                            if not state.task.merge.is_reduction and comm is CommPath.HOST_STAGED and state.task.output_bytes > 0:
                                cp = self.cost_model.params
                                d2h_vec = np.array([
                                    1000.0 * float(sh) * state.task.output_bytes / (max(0.1, state.snapshot.device(g).d2h_gbps) * cp.h2d_efficiency * 1e9)
                                    for g, sh in zip(subset, shares)
                                ])
                                dev_t = dev_t + d2h_vec
                            inv = shares * (float(np.mean(dev_t)) / dev_t)
                            inv = np.clip(inv, 0.05, 1.0)
                            shares = inv / inv.sum()
                        else:
                            break

        if best.n_devices > 1 and math.isfinite(best_single_ms) and (best_single_ms / max(1e-9, best_ms)) < self.min_speedup:
            return best_single
        return best


class BehaviourCloner:
    """Fits an :class:`ActorCritic` to a teacher policy's decisions."""

    def __init__(
        self,
        policy: ActorCritic | None = None,
        teacher=None,
        *,
        lr: float = 1.5e-3,
        seed: int = 0,
        entropy_coef: float = 0.008,
    ):
        self.entropy_coef = float(entropy_coef)
        self.policy = policy or ActorCritic(PolicyConfig(), seed=seed)
        if teacher is None:
            teacher = NearOptimalTeacher()
        self.teacher = teacher
        self.optimizer = Adam(self.policy.parameters(), lr=lr, max_grad_norm=1.0)
        self.rng = np.random.default_rng(seed)
        self.history: list[CloningStats] = []

    # ---------------------------------------------------------- data collection
    def collect(self, env, n_samples: int = 4096, *, progress=None) -> dict:
        """Roll the teacher through the environment and record its decisions.

        The environment is stepped with the teacher's own action, so the *state
        distribution* the student sees is the one the teacher induces.  Cloning
        against states from a random policy instead would teach the student to
        imitate the teacher in situations the teacher never visits, which is the
        classic distribution-mismatch failure of behaviour cloning.
        """
        observations, masks, targets = [], [], []
        obs, _ = env.reset()
        n_envs = getattr(env, "n_envs", 1)
        vectorised = hasattr(env, "envs")

        while len(observations) < n_samples:
            states = env.states() if vectorised else [env.state]
            mask_list = env.masks() if vectorised else [env.mask]
            decisions = [
                self.teacher(state, mask) for state, mask in zip(states, mask_list)
            ]
            for i, (state, mask, decision) in enumerate(zip(states, mask_list, decisions)):
                observations.append(np.asarray(obs["obs"][i] if vectorised else obs["obs"]))
                masks.append({
                    key: np.asarray(obs[key][i] if vectorised else obs[key])
                    for key in ("device_mask", "solo_mask", "chunk_mask",
                                "block_mask", "mode_mask", "comm_mask")
                })
                targets.append(_encode_target(decision, mask))
            if vectorised:
                obs, _, _, _, _ = env.step(decisions)
            else:
                obs, _, term, trunc, _ = env.step(decisions[0])
                if term or trunc:
                    obs, _ = env.reset()
            if progress and len(observations) % 512 < n_envs:
                progress(f"cloning: {len(observations)}/{n_samples} samples")

        return {
            "obs": np.stack(observations[:n_samples]),
            "masks": {
                key: np.stack([m[key] for m in masks[:n_samples]])
                for key in masks[0]
            },
            "targets": {
                key: np.stack([t[key] for t in targets[:n_samples]])
                for key in targets[0]
            },
        }

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        dataset: dict,
        *,
        epochs: int = 20,
        batch_size: int = 128,
        log_every: int = 5,
    ) -> list[CloningStats]:
        """Maximise the log-likelihood of the teacher's decisions.

        A *likelihood* objective with an entropy bonus, not a regression onto
        the teacher's numbers.  The student learns a distribution whose mode is
        the teacher's action while staying spread enough for PPO to explore from
        -- maximising likelihood alone against a deterministic teacher produces
        a point mass that PPO then cannot move away from.
        """
        n = dataset["obs"].shape[0]
        for epoch in range(int(epochs)):
            order = self.rng.permutation(n)
            losses, part_acc, share_err, disc_acc = [], [], [], []

            for start in range(0, n, batch_size):
                index = order[start:start + batch_size]
                obs = dataset["obs"][index]
                masks = {k: v[index] for k, v in dataset["masks"].items()}
                targets = {k: v[index] for k, v in dataset["targets"].items()}

                dists = self.policy.forward(obs, masks)
                log_prob = self.policy.log_prob(
                    dists, targets["participation"], targets["shares"],
                    targets["chunk"], targets["block"], targets["mode"], targets["comm"],
                )
                # Raw entropy, not the PPO-weighted bonus: the weighted value
                # is ~1e-2 against a likelihood of ~1e0 and would be a knob that
                # does nothing.
                entropy = self.policy.raw_entropy(dists)
                loss = -log_prob.mean() - entropy.mean() * self.entropy_coef

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                losses.append(float(loss.data))
                predicted = dists["participation"].mode()
                # The environment's device mask is as wide as the machine has
                # devices; the network's heads are MAX_DEVICES wide with the
                # absent slots masked off.  Pad before indexing, or the
                # accuracy metric raises on any machine with fewer than
                # MAX_DEVICES GPUs -- which is every machine this project runs on.
                valid = _pad_mask(masks["device_mask"], predicted.shape) | _pad_mask(masks["solo_mask"], predicted.shape)
                if valid.any():
                    part_acc.append(float(
                        (predicted[valid] == targets["participation"][valid]).mean()
                    ))
                t_part_bool = (targets["participation"] > 0.5) & valid
                multi_r = t_part_bool.sum(axis=-1) >= 2
                if multi_r.any():
                    from gpuhive.agent.distributions import Dirichlet as _Dir
                    pred_sh = _Dir(dists["alloc_conc"], np.where(multi_r[:, None], t_part_bool, valid)).mode()
                    share_err.append(float(np.mean(
                        np.abs(pred_sh[multi_r] - targets["shares"][multi_r])
                    )))
                else:
                    share_err.append(0.0)
                disc_acc.append(float(np.mean([
                    (dists["chunk"].mode() == targets["chunk"]).mean(),
                    (dists["block"].mode() == targets["block"]).mean(),
                    (dists["mode"].mode() == targets["mode"]).mean(),
                    (dists["comm"].mode() == targets["comm"]).mean(),
                ])))

            stats = CloningStats(
                epoch=epoch + 1,
                loss=float(np.mean(losses)),
                participation_accuracy=float(np.mean(part_acc)) if part_acc else 0.0,
                share_mae=float(np.mean(share_err)),
                discrete_accuracy=float(np.mean(disc_acc)),
                n_samples=n,
            )
            self.history.append(stats)
            if log_every and (epoch + 1) % log_every == 0:
                log.info("%s", stats.line())
        return self.history


def _pad_mask(mask, shape: tuple[int, ...]) -> np.ndarray:
    """Widen a per-device mask to the network's fixed head width."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim == 1:
        arr = arr[None, :]
    out = np.zeros(shape, dtype=bool)
    rows = min(shape[0], arr.shape[0])
    cols = min(shape[1], arr.shape[1])
    out[:rows, :cols] = arr[:rows, :cols]
    return out


def _encode_target(decision: DecisionParams, mask: FeasibilityMask) -> dict:
    """Turn a teacher's decision into the network's action encoding."""
    ids = list(mask.device_ids)
    participation = np.zeros(MAX_DEVICES, dtype=np.int8)
    shares = np.zeros(MAX_DEVICES, dtype=np.float64)
    for gpu in decision.selected_gpus:
        if gpu in ids:
            slot = ids.index(gpu)
            participation[slot] = 1
            shares[slot] = decision.share_of(gpu)
    if shares.sum() <= 0:
        # A decision naming devices this mask does not know about cannot be
        # cloned; spread uniformly over the allowed set so the sample is at
        # least well-formed rather than dropped silently.
        allowed = np.zeros(MAX_DEVICES, dtype=bool)
        allowed[: len(ids)] = mask.device_allowed
        if allowed.any():
            shares[allowed] = 1.0 / allowed.sum()
            participation[allowed] = 1
        else:
            shares[0] = 1.0
            participation[0] = 1
    shares = shares / shares.sum()
    return {
        "participation": participation,
        "shares": shares,
        "chunk": np.int64(CHUNK_CHOICES.index(decision.chunk_size)),
        "block": np.int64(BLOCK_CHOICES.index(decision.block_size)),
        "mode": np.int64(list(ExecutionMode).index(decision.execution_mode)),
        "comm": np.int64(list(CommPath).index(decision.comm_path)),
    }


def clone_policy(
    env,
    teacher=None,
    *,
    n_samples: int = 4096,
    epochs: int = 20,
    seed: int = 0,
    policy: ActorCritic | None = None,
    progress=None,
    entropy_coef: float = 0.25,
) -> tuple[ActorCritic, list[CloningStats]]:
    """Collect and fit in one call -- stage one of the training pipeline."""
    cloner = BehaviourCloner(
        policy=policy, teacher=teacher, seed=seed, entropy_coef=entropy_coef
    )
    started = time.perf_counter()
    dataset = cloner.collect(env, n_samples, progress=progress)
    history = cloner.fit(dataset, epochs=epochs)
    log.info(
        "behaviour cloning: %d samples, %d epochs, %.1f s, final loss %.4f",
        n_samples, epochs, time.perf_counter() - started,
        history[-1].loss if history else float("nan"),
    )
    return cloner.policy, history
