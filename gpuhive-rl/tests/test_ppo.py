"""Unit tests for PPO Agent & Dirichlet Policy Architecture (Sec. 3.5.5)."""

import numpy as np
import pytest
from gpuhive.agent.nets import ActorCritic, PolicyConfig
from gpuhive.agent.train import PipelineConfig, TrainingPipeline
from gpuhive.agent.distributions import Dirichlet
from gpuhive.core import MAX_DEVICES, OBS_DIM


def test_dirichlet_distribution():
    # Concentration parameters alpha
    alpha = np.array([[2.0, 3.0, 5.0]])
    dist = Dirichlet(alpha)
    rng = np.random.default_rng(42)

    sample = dist.sample(rng)
    assert sample.shape == (1, 3)
    # Check on probability simplex
    assert np.all(sample >= 0.0)
    assert np.allclose(np.sum(sample, axis=-1), 1.0)

    logp = dist.log_prob(sample)
    assert np.isfinite(logp.data).all()


def test_actor_critic_forward_and_act():
    cfg = PolicyConfig(hidden=(64, 64), obs_dim=OBS_DIM, max_devices=MAX_DEVICES)
    net = ActorCritic(cfg, seed=42)

    obs = np.random.uniform(0.0, 1.0, size=(1, OBS_DIM)).astype(np.float32)
    masks = {
        "device_mask": np.ones((1, MAX_DEVICES), dtype=bool),
        "solo_mask": np.ones((1, MAX_DEVICES), dtype=bool),
        "chunk_mask": np.ones((1, 5), dtype=bool),
        "block_mask": np.ones((1, 4), dtype=bool),
        "mode_mask": np.ones((1, 3), dtype=bool),
        "comm_mask": np.ones((1, 4), dtype=bool),
    }

    rng = np.random.default_rng(42)
    action = net.act(obs, masks, rng, deterministic=True)

    assert action.shares.shape[-1] == MAX_DEVICES
    # Dirichlet shares should sum to 1
    assert np.isclose(np.sum(action.shares), 1.0)
    assert action.value.shape == (1,)


def test_training_pipeline_end_to_end(tmp_path):
    cfg = PipelineConfig(
        out_dir=str(tmp_path),
        run_name="test-run",
        clone=False,
        pretrain_steps=32,
        pretrain_envs=2,
        finetune_steps=0,
    )
    pipeline = TrainingPipeline(cfg)
    results = pipeline.run()

    assert len(results) >= 2
    pretrain_res = [r for r in results if r.name == "cost-model-pretraining"][0]
    assert pretrain_res.steps > 0
    assert pretrain_res.artefact != ""

