"""
Unit tests for GPUHive Explainable AI (XAI) Engine & Decision Interpretability.

Verifies:
1. Feature attribution physics (arithmetic intensity, interconnect, VRAM headroom, pipelining, thermal).
2. Counterfactual reasoning (Why this and NOT single-GPU / equal-split / monolithic?).
3. Interactive What-If simulation engine.
4. DecisionExplainer contract, confidence estimation, and bottleneck analysis.
5. High-level runtime API (gph.explain, gph.simulate_whatif, and metrics["xai"]).
"""

import pytest
import numpy as np

import gpuhive_runtime as gph
from gpuhive_runtime.xai import (
    FeatureAttributor,
    CounterfactualEngine,
    DecisionExplainer,
    XAIExplanation,
)


def test_feature_attributor_compute():
    attributor = FeatureAttributor()

    decision = {
        "selected_gpus": [0, 1],
        "work_distribution": [0.5, 0.5],
        "chunk_size": 256,
        "communication_pattern": "nvlink_p2p",
        "execution_mode": "hybrid_chunked",
    }

    task_info = {
        "kernel_name": "matmul",
        "dim_0": 2048,
        "dim_1": 2048,
        "dim_2": 2048,
        "bytes_in": 33554432,
        "bytes_out": 16777216,
    }

    telemetry = {
        "devices": [
            {"id": 0, "temperature_c": 52, "memory_free_mb": 4096, "memory_total_mb": 8192},
            {"id": 1, "temperature_c": 50, "memory_free_mb": 4096, "memory_total_mb": 8192},
        ]
    }

    metrics = {
        "t_exec_ms": 12.5,
        "t_comm_ms": 2.1,
        "t_total_ms": 14.6,
    }

    attrs = attributor.compute_attributions(
        decision=decision,
        task_info=task_info,
        telemetry=telemetry,
        metrics=metrics,
    )

    assert len(attrs) == 5
    feature_names = [a["feature"] for a in attrs]
    assert "Arithmetic Intensity" in feature_names
    assert "Interconnect Overhead" in feature_names
    assert "VRAM Headroom" in feature_names
    assert "Stream Pipeline Concurrency" in feature_names
    assert "Thermal Margin" in feature_names

    total_importance = sum(a["importance_pct"] for a in attrs)
    assert 99.0 <= total_importance <= 101.0

    ai_attr = next(a for a in attrs if a["feature"] == "Arithmetic Intensity")
    assert ai_attr["score"] > 0
    assert ai_attr["direction"] == "positive"
    assert "FLOP/B" in ai_attr["metric_value"]


def test_counterfactual_engine_rejections():
    engine = CounterfactualEngine()

    decision = {
        "selected_gpus": [0, 1],
        "work_distribution": [0.5, 0.5],
        "chunk_size": 256,
        "execution_mode": "hybrid_chunked",
    }

    task_info = {
        "kernel_name": "matmul",
        "dim_0": 1024,
    }

    metrics = {
        "t_exec_ms": 8.0,
        "t_comm_ms": 1.2,
        "t_total_ms": 9.2,
    }

    baselines = {
        "single_gpu_ms": 15.8,
        "equal_split_ms": 11.4,
    }

    cfs = engine.evaluate_counterfactuals(
        decision=decision,
        task_info=task_info,
        metrics=metrics,
        baselines=baselines,
    )

    assert len(cfs) >= 2

    single_cf = next(c for c in cfs if "single-gpu" in c["alternative"].lower())
    assert single_cf["status"] == "REJECTED"
    assert "+" in single_cf["latency_delta_ms"]

    eq_cf = next(c for c in cfs if "equal-split" in c["alternative"].lower())
    assert eq_cf["status"] == "REJECTED"


def test_whatif_simulation_matrix():
    res = CounterfactualEngine.simulate_whatif(
        workload="matmul",
        size=2048,
        target_gpus=4,
        interconnect="nvlink",
    )

    assert "scenario" in res
    assert "simulation" in res
    assert "explanation" in res

    sim = res["simulation"]
    assert sim["predicted_runtime_ms"] > 0
    assert sim["single_gpu_ref_ms"] > sim["predicted_runtime_ms"]
    assert sim["predicted_speedup"] > 1.0
    assert "%" in sim["effective_efficiency"]


def test_decision_explainer_full_contract():
    explainer = DecisionExplainer()

    decision = {
        "selected_gpus": [0, 1],
        "work_distribution": [0.5, 0.5],
        "chunk_size": 256,
        "execution_mode": "hybrid_chunked",
        "communication_pattern": "nvlink_p2p",
        "config_hash": "d595f297a72d9522",
    }

    task_info = {"kernel_name": "gemm"}

    metrics = {
        "t_exec_ms": 6.5,
        "t_comm_ms": 1.1,
        "t_total_ms": 7.6,
    }

    explanation = explainer.explain(
        decision=decision,
        task_info=task_info,
        metrics=metrics,
    )

    assert isinstance(explanation, XAIExplanation)
    assert explanation.confidence_score >= 0.8
    assert explanation.bottleneck_type in [
        "Compute / CUDA Core Bound",
        "Interconnect / Transfer Bound",
        "Balanced (Compute & Overlapped I/O)",
    ]
    assert len(explanation.attributions) == 5
    assert len(explanation.counterfactuals) >= 2
    assert explanation.primary_driver in [a["feature"] for a in explanation.attributions]

    d = explanation.to_dict()
    assert isinstance(d, dict)
    assert "summary" in d and "attributions" in d and "counterfactuals" in d
    assert "policy_metadata" in d
    assert "hardware_context" in d


def test_gpuhive_api_explain_and_whatif():
    sim_res = gph.simulate_whatif("conv2d", 512, 2, "pcie")
    assert isinstance(sim_res, dict)
    assert "simulation" in sim_res
    assert sim_res["simulation"]["predicted_speedup"] > 0

    dummy_metrics = {
        "decision": {
            "selected_gpus": [0],
            "work_distribution": {"GPU0": 1.0},
            "chunk_size": 1,
            "execution_mode": "single_device",
        },
        "t_exec_ms": 4.2,
        "t_comm_ms": 0.1,
        "t_total_ms": 4.3,
        "task_info": {"kernel_name": "reduce", "dim_0": 500000},
    }

    exp = gph.explain(dummy_metrics)
    assert isinstance(exp, XAIExplanation)
    assert "single_device" in exp.summary.lower() or "gpu 0" in exp.summary.lower()

