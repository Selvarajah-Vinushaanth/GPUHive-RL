"""Regression and audit verification tests for gpuhive-rl Decision Plane fixes."""

from __future__ import annotations

import os
from pathlib import Path

from gpuhive.agent import PipelineConfig, RLPolicy, TrainingPipeline, bundled_policy
from gpuhive.agent.ppo import PPOConfig
from gpuhive.baselines.regression import ProfileTable
from gpuhive.core import SystemState
from gpuhive.exec.simulated import SimulatedBackend
from gpuhive.security.injection import InjectionSuite
from gpuhive.security.masking import MaskBuilder
from gpuhive.telemetry import build_profile_snapshot
from gpuhive.telemetry.monitor import NVMLMonitor
from gpuhive_workloads import evaluation_tasks


def test_training_pipeline_does_not_clobber_canonical_policy(tmp_path, monkeypatch):
    """Running a smoke training pipeline in tmp_path must NOT overwrite production policy_latest."""
    monkeypatch.delenv("GPUHIVE_POLICY", raising=False)
    before = bundled_policy()
    assert before is not None and before.is_file()

    cfg = PipelineConfig(
        out_dir=str(tmp_path),
        run_name="smoke-isolated",
        seed=7,
        clone=False,
        pretrain_steps=64,
        pretrain_envs=2,
        ppo=PPOConfig(n_steps=16, n_envs=2, epochs=1, batch_size=16, seed=7),
    )
    assert cfg.publish_latest is False
    pipeline = TrainingPipeline(cfg)
    pipeline.run()

    assert os.environ.get("GPUHIVE_POLICY") is None
    after = bundled_policy()
    assert after is not None
    # Must NOT have switched to the 64-step tmp_path smoke policy
    assert str(tmp_path) not in str(after)
    pol = RLPolicy(artefact=after)
    assert pol.meta.get("training", {}).get("timesteps", 0) >= 1000


def test_rl_policy_records_decision_times():
    """RLPolicy.decision_times and mean_decision_ms must record real inference latency."""
    pol_path = bundled_policy()
    assert pol_path is not None
    pol = RLPolicy(artefact=pol_path, deterministic=True)
    snap = build_profile_snapshot("hetero-4")
    state = SystemState.build(evaluation_tasks(None)[0], snap)
    mask = MaskBuilder().build(state)

    for _ in range(10):
        pol(state, mask)

    assert len(pol.decision_times) == 10
    assert 0.0 < pol.mean_decision_ms < 5.0


def test_nvml_cores_per_sm_mapping():
    """Compute-capability cores-per-SM lookup must distinguish Ada/Ampere/Volta/Turing."""
    # RTX 4070 Ti SUPER (CC 8.9): 8448 cores / 128 = 66 SMs
    assert NVMLMonitor._cores_per_sm(8, 9) == 128
    assert 8448 // NVMLMonitor._cores_per_sm(8, 9) == 66
    # A100 (CC 8.0): 64 cores/SM; RTX 3090 (CC 8.6): 128 cores/SM; V100/T4 (CC 7.x): 64
    assert NVMLMonitor._cores_per_sm(8, 0) == 64
    assert NVMLMonitor._cores_per_sm(8, 6) == 128
    assert NVMLMonitor._cores_per_sm(7, 0) == 64
    assert NVMLMonitor._cores_per_sm(7, 5) == 64


def test_regression_profile_collect_uses_valid_task_attrs():
    """ProfileTable.collect and RegressionPolicy.decide must both use TaskSpec.kind and TaskSpec.flops."""
    from gpuhive.baselines.regression import RegressionPolicy

    snap = build_profile_snapshot("hetero-4")
    tasks = [t for t in evaluation_tasks(None) if t.kind.value == "matmul"][:3]
    backend = SimulatedBackend()
    table = ProfileTable.collect(backend, snap, tasks, repeats=1)
    assert len(table.coefficients) >= 2
    assert table.covers(0, "matmul")
    assert table.predict_ms(0, "matmul", tasks[0].flops) > 0.0

    # Verify RegressionPolicy.decide actually uses the collected profile cleanly
    pol = RegressionPolicy(profile=table)
    state = SystemState.build(tasks[-1], snap)
    mask = MaskBuilder().build(state)
    dec = pol.decide(state, mask)
    assert len(dec.selected_gpus) >= 2


def test_injection_suite_all_gates_pass(tmp_path):
    """Gate 1, Gate 2a, and Gate 2b injection suite must catch 100% of attacks with 0 FP."""
    snap = build_profile_snapshot("hetero-4")
    state = SystemState.build(evaluation_tasks(None)[0], snap)
    reports = InjectionSuite(state, tmp_path).run()
    for family, rep in reports.items():
        assert rep.caught == rep.malicious, f"{family}: caught {rep.caught}/{rep.malicious}"
        assert rep.false_positives == 0, f"{family}: {rep.false_positives} false positives"
