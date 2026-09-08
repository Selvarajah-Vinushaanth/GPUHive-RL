"""Assembly and encoding of the MDP state ``s_t = (q_t, D_t, B_t)`` (Sec. 3.5.2).

Two things happen here.  :class:`SystemState` bundles the task descriptor with a
device snapshot -- that is what a policy, a baseline, the validator and the cost
model all read.  :func:`encode_observation` flattens it into the fixed-length
float vector the neural network consumes.

The encoding is padded to :data:`gpuhive.core.enums.MAX_DEVICES` and every entry
is accompanied by a presence bit, so a policy trained on three devices can be
evaluated on two or four without retraining.  That is a requirement of the
transfer experiments in Sec. 3.9.3 ("train with three devices and evaluate with
two and four"), not a convenience.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from gpuhive.core.device import DeviceState, InterconnectMatrix, SystemSnapshot
from gpuhive.core.enums import DeviceClass, KernelClass, MAX_DEVICES, Merge
from gpuhive.core.task import TaskDescriptor, TaskSpec

#: Reference scales that turn raw telemetry into O(1) features.  These are
#: normalisation constants, not modelling assumptions: they only need to be
#: stable across a training run, and they are recorded with the policy artefact.
_REF_TFLOPS = 50.0
_REF_MEM_GB = 24.0
_REF_BW_GBPS = 64.0
_REF_H2D_GBPS = 16.0

_N_TASK_FEATURES = 8 + len(KernelClass) + len(Merge)
_N_DEVICE_FEATURES = 12 + len(DeviceClass)
_N_GLOBAL_FEATURES = 6

#: Length of the flattened observation vector.
OBS_DIM = (
    _N_TASK_FEATURES
    + MAX_DEVICES * _N_DEVICE_FEATURES
    + MAX_DEVICES * MAX_DEVICES          # interconnect bandwidth, normalised
    + MAX_DEVICES * MAX_DEVICES          # peer-access capability bits
    + _N_GLOBAL_FEATURES
)


def _one_hot(index: int, size: int) -> np.ndarray:
    vec = np.zeros(size, dtype=np.float32)
    if 0 <= index < size:
        vec[index] = 1.0
    return vec


@dataclass
class SystemState:
    """One environment observation: a task plus the machine it will run on.

    ``ablate`` is not decoration -- Sec. 3.9.3 requires ablations that remove
    live occupancy, the interconnect matrix and throughput history from the state
    in turn.  Implementing them as a state-level switch rather than as separate
    encoders means the ablated policies are provably identical everywhere else.
    """

    task: TaskDescriptor
    snapshot: SystemSnapshot
    #: Set of feature groups to zero out: ``{"occupancy", "interconnect",
    #: "history", "topology"}``.
    ablate: frozenset[str] = frozenset()

    @classmethod
    def build(
        cls,
        spec: TaskSpec | TaskDescriptor,
        snapshot: SystemSnapshot,
        *,
        history_conf: float = 0.0,
        ablate: Sequence[str] = (),
    ) -> "SystemState":
        descriptor = (
            spec.describe().with_history(history_conf)
            if isinstance(spec, TaskSpec)
            else spec.with_history(history_conf)
        )
        return cls(task=descriptor, snapshot=snapshot, ablate=frozenset(ablate))

    @property
    def devices(self) -> list[DeviceState]:
        return self.snapshot.devices

    @property
    def interconnect(self) -> InterconnectMatrix:
        return self.snapshot.interconnect

    @property
    def device_ids(self) -> list[int]:
        return self.snapshot.device_ids

    @property
    def n_devices(self) -> int:
        return self.snapshot.n_devices

    def effective_throughputs(self) -> np.ndarray:
        """``theta_i(T)`` for every device, in FLOP/s, load-adjusted."""
        apply_load = "occupancy" not in self.ablate
        return np.array(
            [
                d.effective_throughput(self.task.kernel_class, apply_load=apply_load)
                for d in self.devices
            ],
            dtype=float,
        )

    def observe(self) -> np.ndarray:
        return encode_observation(self)

    def to_dict(self) -> dict:
        return {
            "task": self.task.to_dict(),
            "snapshot": self.snapshot.to_dict(),
            "ablate": sorted(self.ablate),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "SystemState":
        from gpuhive.core.task import TaskDescriptor as _TD

        task_payload = dict(payload["task"])
        task = _TD(
            kernel_class=KernelClass.coerce(task_payload.pop("kernel_class")),
            dtype=task_payload.pop("dtype"),
            merge=Merge.coerce(task_payload.pop("merge")),
            **task_payload,
        )
        return cls(
            task=task,
            snapshot=SystemSnapshot.from_dict(payload["snapshot"]),
            ablate=frozenset(payload.get("ablate", ())),
        )


def encode_observation(state: SystemState) -> np.ndarray:
    """Flatten *state* into the fixed-length float32 vector for the policy net.

    Layout (all slices are contiguous and stable across versions -- the policy
    artefact records ``OBS_DIM`` and refuses to load against a different one):

    ``[task | per-device x MAX_DEVICES | bandwidth MxM | p2p MxM | global]``
    """
    task = state.task
    ablate = state.ablate
    parts: list[np.ndarray] = []

    # ---- task features ---------------------------------------------------
    parts.append(
        np.array(
            [
                task.log_work / 12.0,
                task.log_bytes / 10.0,
                task.log_mem / 10.0,
                task.log_intensity / 4.0,
                1.0 if task.divisible else 0.0,
                math.log10(max(1.0, float(task.split_extent))) / 6.0,
                math.log10(max(1.0, float(task.iterations))) / 3.0,
                0.0 if "history" in ablate else task.history_conf,
            ],
            dtype=np.float32,
        )
    )
    parts.append(_one_hot(task.kernel_class.index, len(KernelClass)))
    parts.append(_one_hot(list(Merge).index(task.merge), len(Merge)))

    # ---- per-device features --------------------------------------------
    devices = state.devices
    thr = state.effective_throughputs()
    thr_ref = float(thr.max()) if thr.size and thr.max() > 0 else 1.0
    task_mem = float(max(1, task.memory_bytes))

    for slot in range(MAX_DEVICES):
        if slot >= len(devices):
            parts.append(np.zeros(_N_DEVICE_FEATURES, dtype=np.float32))
            continue
        dev = devices[slot]
        occ = 0.0 if "occupancy" in ablate else dev.utilisation
        procs = 0.0 if "occupancy" in ablate else min(1.0, dev.resident_procs / 4.0)
        hint = 0.0 if "history" in ablate else float(thr[slot] / thr_ref)
        parts.append(
            np.array(
                [
                    1.0,                                              # presence bit
                    1.0 if dev.available else 0.0,
                    min(2.0, dev.peak_tflops / _REF_TFLOPS),
                    min(2.0, dev.mem_bandwidth_gbps / (_REF_BW_GBPS * 16)),
                    min(2.0, dev.total_mem_bytes / (_REF_MEM_GB * 1e9)),
                    min(2.0, dev.free_mem_bytes / (_REF_MEM_GB * 1e9)),
                    dev.free_mem_fraction,
                    occ,
                    procs,
                    hint,
                    min(2.0, dev.h2d_gbps / _REF_H2D_GBPS),
                    # Can this device hold the whole task? A first-order signal
                    # for the single-device action.
                    1.0 if dev.can_fit(int(task_mem)) else 0.0,
                ],
                dtype=np.float32,
            )
        )
        parts.append(_one_hot(list(DeviceClass).index(dev.device_class), len(DeviceClass)))

    # ---- interconnect ----------------------------------------------------
    bw = np.zeros((MAX_DEVICES, MAX_DEVICES), dtype=np.float32)
    p2p = np.zeros((MAX_DEVICES, MAX_DEVICES), dtype=np.float32)
    if "interconnect" not in ablate:
        ids = state.device_ids
        n = min(len(ids), MAX_DEVICES)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                bw[i, j] = min(2.0, state.interconnect.bw(ids[i], ids[j]) / _REF_BW_GBPS)
                if "topology" not in ablate:
                    p2p[i, j] = 1.0 if state.interconnect.has_p2p(ids[i], ids[j]) else 0.0
    parts.append(bw.reshape(-1))
    parts.append(p2p.reshape(-1))

    # ---- global ----------------------------------------------------------
    n_dev = len(devices)
    n_avail = sum(1 for d in devices if d.available)
    parts.append(
        np.array(
            [
                n_dev / MAX_DEVICES,
                n_avail / MAX_DEVICES,
                state.snapshot.nodes / 4.0,
                # Heterogeneity: spread of load-adjusted throughput.  When this
                # is ~0 the proposal expects the learned policy to be no better
                # than proportional splitting (supposition vi).
                float(thr.std() / thr.mean()) if thr.size and thr.mean() > 0 else 0.0,
                # Whether the task even fits on the best single device.
                1.0 if any(d.can_fit(int(task_mem)) for d in devices) else 0.0,
                min(2.0, state.snapshot.host_mem_bytes / (64 * 1e9)),
            ],
            dtype=np.float32,
        )
    )

    vec = np.concatenate(parts).astype(np.float32)
    if vec.size != OBS_DIM:  # pragma: no cover - guards a layout edit
        raise AssertionError(f"observation is {vec.size} long, expected {OBS_DIM}")
    return np.nan_to_num(vec, nan=0.0, posinf=2.0, neginf=-2.0)
