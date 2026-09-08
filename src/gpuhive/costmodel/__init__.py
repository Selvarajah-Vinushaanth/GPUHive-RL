"""gpuhive.costmodel -- the calibrated analytical cost model (gap G5, milestone M4).

Two jobs, and it is worth being clear about which is which.

**Pretraining environment.**  Sec. 3.4.1 stages training as behaviour cloning,
then "large scale pretraining inside the calibrated cost model, which evaluates a
configuration analytically in microseconds and permits millions of steps", then
hardware fine-tuning.  This package is that middle stage.  It is what makes the
project tractable on one departmental GPU.

**Comparable evaluation basis.**  Gap G5 asks for "a calibrated cost model plus a
harness in which fixed, vendor, analytical, offline learned and RL policies are
measured on identical hardware and workloads".  The same model provides the
analytical baseline and the optimality reference.

The model is Eq. (1) of the proposal with the terms the equation abbreviates made
explicit: replicated input, chunked overlap, halo exchange, merge by
communication path, launch and synchronisation overhead, and memory failure.
Its error against real hardware is *measured and reported* (Sec. 3.4.1: "training
uses a calibrated cost model before hardware fine tuning, with the model's error
reported"), which is what :mod:`gpuhive.costmodel.calibrate` is for.
"""

from gpuhive.costmodel.params import CostParams, DEFAULT_PARAMS
from gpuhive.costmodel.model import CostModel, CostBreakdown
from gpuhive.costmodel.calibrate import (
    Calibrator,
    CalibrationReport,
    calibrate_from_records,
)
from gpuhive.costmodel.optimum import (
    exhaustive_optimum,
    analytic_divisible_load_shares,
    enumerate_configurations,
)

__all__ = [
    "CostParams",
    "DEFAULT_PARAMS",
    "CostModel",
    "CostBreakdown",
    "Calibrator",
    "CalibrationReport",
    "calibrate_from_records",
    "exhaustive_optimum",
    "analytic_divisible_load_shares",
    "enumerate_configurations",
]
