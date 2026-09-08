"""gpuhive.telemetry -- the GPU monitoring module (Sec. 3.3, component 3).

Three responsibilities, deliberately kept apart:

* :mod:`gpuhive.telemetry.monitor` -- read *live* device state cheaply and often.
  NVML when a real GPU is present, a deterministic simulator otherwise, so the
  decision plane can be developed and trained on a machine with no GPU at all.
* :mod:`gpuhive.telemetry.topology` -- *measure* the pairwise bandwidth matrix
  rather than infer it from topology tables (Sec. 3.9.1).
* :mod:`gpuhive.telemetry.characterise` -- the machine-characterisation harness
  that produces the ``theta_i(T)`` throughput table, the M3 milestone deliverable.

The distinction between live and characterised data matters: live readings are
re-taken before every decision and before every validation, whereas
characterisation is expensive and is done once per machine.
"""

from gpuhive.telemetry.monitor import (
    GPUMonitor,
    NVMLMonitor,
    SimulatedMonitor,
    ReplayMonitor,
    open_monitor,
    nvml_available,
)
from gpuhive.telemetry.topology import (
    TopologyProbe,
    measure_interconnect,
    estimate_interconnect,
)
from gpuhive.telemetry.characterise import (
    CharacterisationResult,
    Characteriser,
    load_characterisation,
    save_characterisation,
)
from gpuhive.telemetry.profiles import (
    DEVICE_PROFILES,
    DeviceProfile,
    build_profile_snapshot,
    profile_names,
)

__all__ = [
    "GPUMonitor",
    "NVMLMonitor",
    "SimulatedMonitor",
    "ReplayMonitor",
    "open_monitor",
    "nvml_available",
    "TopologyProbe",
    "measure_interconnect",
    "estimate_interconnect",
    "CharacterisationResult",
    "Characteriser",
    "load_characterisation",
    "save_characterisation",
    "DEVICE_PROFILES",
    "DeviceProfile",
    "build_profile_snapshot",
    "profile_names",
]
