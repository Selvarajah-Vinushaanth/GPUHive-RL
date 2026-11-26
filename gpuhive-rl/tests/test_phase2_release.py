"""Phase 2 release verification tests for gpuhive-rl upgrades."""

from __future__ import annotations

import json
import numpy as np
import pytest

from gpuhive.agent.artefact import bundled_policy, save_policy
from gpuhive.agent.nets import ActorCritic, PolicyConfig
from gpuhive.agent.train import PipelineConfig, TrainingPipeline
from gpuhive.agent.warmstart import NearOptimalTeacher
from gpuhive.core import KernelClass, MAX_DEVICES, OBS_DIM, SystemState, TaskSpec
from gpuhive.costmodel.model import CostModel
from gpuhive.security.masking import MaskBuilder
from gpuhive.telemetry import build_profile_snapshot


def test_participation_conditioned_dirichlet_zero_unused_grad():
    """Non-participating GPUs must receive zero gradient from Dirichlet log_prob."""
    cfg = PolicyConfig(hidden=(64, 64), obs_dim=OBS_DIM, max_devices=MAX_DEVICES)
    net = ActorCritic(cfg, seed=123)

    obs = np.random.default_rng(7).uniform(-0.5, 0.5, size=(2, OBS_DIM)).astype(np.float32)
    masks = {
        "device_mask": np.array([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]], dtype=bool),
        "solo_mask": np.array([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]], dtype=bool),
        "chunk_mask": np.ones((2, 5), dtype=bool),
        "block_mask": np.ones((2, 5), dtype=bool),
        "mode_mask": np.ones((2, 3), dtype=bool),
        "comm_mask": np.ones((2, 5), dtype=bool),
    }
    dists = net.forward(obs, masks)

    # Row 0: 2 GPUs active (0, 1); Row 1: single GPU active (0)
    participation = np.array([[1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int8)
    shares_a = np.array([[0.65, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    shares_b = np.array([[0.65, 0.35, 0.99, 0.01, 0.0, 0.0, 0.0, 0.0], [0.2, 0.8, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]])
    chunk = np.array([2, 0])
    block = np.array([2, 2])
    mode = np.array([2, 0])
    comm = np.array([4, 0])

    lp_a = net.log_prob(dists, participation, shares_a, chunk, block, mode, comm)
    lp_b = net.log_prob(dists, participation, shares_b, chunk, block, mode, comm)
    # Unused shares on non-participating GPUs (and all shares on single-GPU row 1) must not alter log_prob!
    assert np.allclose(lp_a.data, lp_b.data, atol=1e-10)

    net.zero_grad()
    (-lp_a.mean()).backward()
    # Columns 2..7 of head_allocation.b were never active in multi_rows -> exact zero gradient!
    assert np.allclose(net.head_allocation.b.grad[2:], 0.0, atol=1e-12)


def test_cluster_fleet_3node_lan_calibration_and_crossover():
    """cluster-fleet-3node must price 0.115 GB/s Gigabit LAN + RPC latency so small tasks prefer solo GPU 0."""
    snap = build_profile_snapshot("cluster-fleet-3node")
    assert snap.devices[0].h2d_gbps == pytest.approx(12.0)
    assert snap.devices[1].h2d_gbps == pytest.approx(0.115)
    assert snap.devices[2].h2d_gbps == pytest.approx(0.115)

    small_task = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 512, "N": 512, "K": 512})
    state = SystemState.build(small_task, snap)
    mask = MaskBuilder().build(state)
    teacher = NearOptimalTeacher()
    dec = teacher.decide(state, mask)
    assert list(dec.selected_gpus) == [0]
    assert dec.is_single_device


def test_curriculum_per_env_scaling():
    """Vectorised training env must divide total_steps by n_envs so all 4 stages are traversed."""
    cfg = PipelineConfig(pretrain_steps=800, pretrain_envs=8, clone=False)
    pipe = TrainingPipeline(cfg)
    venv = pipe._make_env(machine="hetero-4", backend="simulated", n_envs=8, total_steps=800)
    try:
        assert venv.envs[0].curriculum.total_steps == 100
    finally:
        venv.close()


def test_bundled_policy_ignores_unpromoted_short_checkpoint(tmp_path, monkeypatch):
    """Unpromoted short policy_latest.npz must not shadow pretrained/default.npz."""
    monkeypatch.delenv("GPUHIVE_POLICY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    art_dir = tmp_path / "artifacts" / "policies"
    art_dir.mkdir(parents=True)

    short_net = ActorCritic(PolicyConfig(hidden=(32, 32)), seed=1)
    save_policy(
        art_dir / "policy_latest.npz",
        short_net,
        promoted=False,
        training={"timesteps": 4160, "iterations": 8},
    )

    chosen = bundled_policy()
    assert chosen is not None
    assert "pretrained/default.npz" in str(chosen).replace("\\", "/")


def test_training_manager_versioned_backup_and_champion_protection(tmp_path, monkeypatch):
    """Promoting a new model archives the previous Champion into backups/ and safe runs leave policy_latest intact."""
    import os
    from gpuhive.webui import training_dashboard as td

    orig_policy_env = os.environ.get("GPUHIVE_POLICY")
    monkeypatch.delenv("GPUHIVE_POLICY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    try:
        fake_repo = tmp_path / "repo"
        art_root = fake_repo / "artifacts" / "policies"
        rl_art = fake_repo / "gpuhive-rl" / "artifacts" / "policies"
        art_root.mkdir(parents=True)
        rl_art.mkdir(parents=True)

        monkeypatch.setattr(td, "REPO_ROOT", fake_repo)
        monkeypatch.setattr(td, "ARTIFACTS_DIR", rl_art)
        monkeypatch.chdir(fake_repo)

        champ_net = ActorCritic(PolicyConfig(hidden=(32, 32)), seed=1)
        save_policy(
            art_root / "policy_latest.npz",
            champ_net,
            promoted=True,
            training={"timesteps": 250_000, "iterations": 100},
        )
        old_sha = td.discover_experiments()["active_policy"].get("sha256", "")
        assert (art_root / "policy_latest.npz").is_file()

        chall_net = ActorCritic(PolicyConfig(hidden=(32, 32)), seed=2)
        chall_run = rl_art / "run_12345"
        chall_path = save_policy(
            chall_run / "policy_run_12345.npz",
            chall_net,
            promoted=False,
            training={"timesteps": 250_000, "iterations": 100},
        )

        mgr = td.TrainingManager()
        promoted = mgr._promote_to_champion(chall_path)
        assert promoted.is_file()
        backups = list((art_root / "backups").glob("backup_*/*.npz"))
        assert len(backups) == 1, f"Expected previous champion backup in {art_root / 'backups'}"
        from gpuhive.agent.artefact import sha256_file
        assert sha256_file(backups[0]) != sha256_file(promoted)
        if old_sha:
            assert sha256_file(backups[0]) == old_sha
    finally:
        # Undo direct os.environ["GPUHIVE_POLICY"] assignment from _promote_to_champion
        if orig_policy_env is None:
            os.environ.pop("GPUHIVE_POLICY", None)
        else:
            os.environ["GPUHIVE_POLICY"] = orig_policy_env
