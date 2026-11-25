#!/usr/bin/env python3
"""
Phase 2 Release Benchmark, Target Check, Load-Adaptation & Security Re-Verification Suite.

Runs:
  1. Track A: Live 3-Server Physical CUDA Benchmarks (15 workloads x 7 strategies x 5 repeats + warmup)
     across gpuhive1 (10.8.100.15), gpuhive2 (10.8.100.16), gpuhive3 (10.8.100.17), comparing:
       BestSingle, Equal, Proportional, Regression, Dynamic, GPUHive-RL (v1 Release), GPUHive-RL-Phase1 (old 400k).
  2. Track B: Heterogeneous 4-GPU (hetero-4) Paired Evaluation Harness + Section 3.8 TargetCheck +
     1-to-4 GPU Scaling + Continuous Load Adaptation Sweep (0%..80% GPU0 load).
  3. Track C: Adversarial Security Gates (Gate 1 / Gate 2a / Gate 2b) + Remote Solo GPU Routing Proof.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "gpuhive-rl" / "src"))
sys.path.insert(0, str(REPO_ROOT / "gpuhive-workloads" / "src"))
sys.path.insert(0, str(REPO_ROOT / "gpuhive-runtime" / "src"))


def ci95(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    se = float(np.std(arr, ddof=1)) / math.sqrt(arr.size)
    return float(np.mean(arr) - 1.96 * se), float(np.mean(arr) + 1.96 * se)


def build_real_profile_table(orch, device_ids: List[int]):
    from gpuhive.baselines.regression import ProfileTable

    rng = np.random.default_rng(7)
    dec0 = {"selected_gpus": [0], "work_distribution": {"GPU0": 1.0}, "execution_mode": "single_device"}
    cal_points = [
        ("matmul", 2.0 * (256**3), lambda: orch.executor.run_matmul(rng.standard_normal((256, 256), dtype=np.float32), rng.standard_normal((256, 256), dtype=np.float32), dec0)[1]["wall_time_ms"]),
        ("matmul", 2.0 * (1024**3), lambda: orch.executor.run_matmul(rng.standard_normal((1024, 1024), dtype=np.float32), rng.standard_normal((1024, 1024), dtype=np.float32), dec0)[1]["wall_time_ms"]),
        ("matmul", 2.0 * (2048**3), lambda: orch.executor.run_matmul(rng.standard_normal((2048, 2048), dtype=np.float32), rng.standard_normal((2048, 2048), dtype=np.float32), dec0)[1]["wall_time_ms"]),
        ("conv2d", 2.0 * 4 * 62 * 62 * 3 * 16 * 9, lambda: orch.executor.run_conv2d(rng.standard_normal((4, 64, 64, 3), dtype=np.float32), rng.standard_normal((3, 3, 3, 16), dtype=np.float32), dec0)[1]["wall_time_ms"]),
        ("conv2d", 2.0 * 16 * 126 * 126 * 3 * 32 * 9, lambda: orch.executor.run_conv2d(rng.standard_normal((16, 128, 128, 3), dtype=np.float32), rng.standard_normal((3, 3, 3, 32), dtype=np.float32), dec0)[1]["wall_time_ms"]),
        ("stencil", 6.0 * 256 * 256 * 2, lambda: orch.executor.run_stencil(rng.standard_normal((256, 256), dtype=np.float32), 2, dec0)[1]["wall_time_ms"]),
        ("stencil", 6.0 * 1024 * 1024 * 4, lambda: orch.executor.run_stencil(rng.standard_normal((1024, 1024), dtype=np.float32), 4, dec0)[1]["wall_time_ms"]),
        ("reduce", float(1 << 16), lambda: orch.executor.run_reduce(rng.standard_normal(1 << 16, dtype=np.float32), "sum", dec0)[1]["wall_time_ms"]),
        ("reduce", float(1 << 22), lambda: orch.executor.run_reduce(rng.standard_normal(1 << 22, dtype=np.float32), "sum", dec0)[1]["wall_time_ms"]),
        ("batched_infer", 2.0 * 256 * 256 * 256, lambda: orch.executor.run_batched_infer(rng.standard_normal((256, 256), dtype=np.float32), rng.standard_normal((256, 256), dtype=np.float32), rng.standard_normal(256, dtype=np.float32), dec0)[1]["wall_time_ms"]),
        ("batched_infer", 2.0 * 2048 * 1024 * 1024, lambda: orch.executor.run_batched_infer(rng.standard_normal((2048, 1024), dtype=np.float32), rng.standard_normal((1024, 1024), dtype=np.float32), rng.standard_normal(1024, dtype=np.float32), dec0)[1]["wall_time_ms"]),
    ]
    _ = cal_points[0][2]()
    measured_pts: Dict[str, List[Tuple[float, float]]] = {}
    for kclass, flops, fn in cal_points:
        ts = [fn() for _ in range(3)]
        measured_pts.setdefault(kclass, []).append((flops, float(np.median(ts))))

    coeffs: Dict[Tuple[int, str], Tuple[float, float, int, float]] = {}
    for kclass, pts in measured_pts.items():
        w = np.log([max(1.0, x[0]) for x in pts])
        t = np.log([max(1e-6, x[1]) for x in pts])
        slope, intercept = np.polyfit(w, t, 1)
        pred = intercept + slope * w
        rmse = float(np.sqrt(np.mean((np.exp(pred) / np.exp(t) - 1.0) ** 2)))
        for g in device_ids:
            coeffs[(g, kclass)] = (float(intercept), float(slope), len(pts), rmse)

    transfer = {0: 12.0e6, 1: 0.115e6, 2: 0.115e6, 3: 12.0e6}
    return ProfileTable(coefficients=coeffs, transfer=transfer, host="csetuf01_measured_cuda", collected_at=time.time())


def run_track_a_physical() -> Dict[str, Any]:
    from gpuhive.agent import RLPolicy
    from gpuhive.baselines import (
        BestSingleGPUPolicy,
        DynamicPolicy,
        EqualPolicy,
        ProportionalPolicy,
        RegressionPolicy,
    )
    from gpuhive.core import SystemState
    from gpuhive.costmodel import CostModel
    from gpuhive.security import MaskBuilder, SecurityValidator
    from gpuhive_workloads import get_workload
    from gpuhive_runtime.orchestrator import GPUHiveOrchestrator

    orch = GPUHiveOrchestrator()
    orch.cluster.probe_cluster(force=True)
    pings = {n.name: round(n.ping_ms, 2) for n in orch.cluster.nodes}
    print(f"[Track A] Cluster telemetry pings (with TCP_NODELAY): {pings}", flush=True)

    real_profile = build_real_profile_table(orch, [0, 1, 2])
    release_npz = REPO_ROOT / "gpuhive-rl" / "src" / "gpuhive" / "agent" / "pretrained" / "default.npz"
    phase1_npz = OUT_DIR / "backup_checkpoints" / "default.npz"

    strategies = {
        "BestSingle": BestSingleGPUPolicy(),
        "Equal": EqualPolicy(),
        "Proportional": ProportionalPolicy(metric="measured", include_load=True),
        "Regression": RegressionPolicy(profile=real_profile),
        "Dynamic": DynamicPolicy(chunk_size=4),
        "GPUHive-RL": RLPolicy(artefact=release_npz, deterministic=True),
        "GPUHive-RL-Phase1": RLPolicy(artefact=phase1_npz, deterministic=True),
    }

    rng = np.random.default_rng(2026)
    workloads = [
        {"id": "matmul_small_512_3gpu", "category": "Small / Compute", "kind": "matmul", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("matmul").spec(M=512, N=512, K=512, dtype="fp32"),
         "make_inputs": lambda: {"A": rng.standard_normal((512, 512), dtype=np.float32), "B": rng.standard_normal((512, 512), dtype=np.float32)}},
        {"id": "matmul_med_2048_3gpu", "category": "Medium / Compute", "kind": "matmul", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("matmul").spec(M=2048, N=2048, K=2048, dtype="fp32"),
         "make_inputs": lambda: {"A": rng.standard_normal((2048, 2048), dtype=np.float32), "B": rng.standard_normal((2048, 2048), dtype=np.float32)}},
        {"id": "matmul_compute_2048x8192_3gpu", "category": "Large / Compute-Intensive", "kind": "matmul", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("matmul").spec(M=2048, N=2048, K=8192, dtype="fp32"),
         "make_inputs": lambda: {"A": rng.standard_normal((2048, 8192), dtype=np.float32), "B": rng.standard_normal((8192, 2048), dtype=np.float32)}},
        {"id": "conv2d_med_16x128_3gpu", "category": "Medium / Spatial Conv", "kind": "conv2d", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("conv2d").spec(N=16, C=3, H=128, W=128, K=32, R=3, S=3, dtype="fp32"),
         "make_inputs": lambda: {"input": rng.standard_normal((16, 128, 128, 3), dtype=np.float32), "filter": rng.standard_normal((3, 3, 3, 32), dtype=np.float32)}},
        {"id": "conv2d_heavy_32x192r5_3gpu", "category": "Large / Compute-Intensive Conv", "kind": "conv2d", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("conv2d").spec(N=32, C=3, H=192, W=192, K=64, R=5, S=5, dtype="fp32"),
         "make_inputs": lambda: {"input": rng.standard_normal((32, 192, 192, 3), dtype=np.float32), "filter": rng.standard_normal((5, 5, 3, 64), dtype=np.float32)}},
        {"id": "stencil_small_512s4_3gpu", "category": "Small / Iterative Halo", "kind": "stencil", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("stencil").spec(H=512, W=512, steps=4, dtype="fp32"),
         "make_inputs": lambda: {"input": rng.standard_normal((512, 512), dtype=np.float32), "iterations": 4}},
        {"id": "stencil_large_2048s6_3gpu", "category": "Large / Memory & Halo-Bound", "kind": "stencil", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("stencil").spec(H=2048, W=2048, steps=6, dtype="fp32"),
         "make_inputs": lambda: {"input": rng.standard_normal((2048, 2048), dtype=np.float32), "iterations": 6}},
        {"id": "reduce_small_256k_3gpu", "category": "Small / Memory-Bound", "kind": "reduce", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("reduce").spec(N=1 << 18, dtype="fp32"),
         "make_inputs": lambda: {"input": rng.standard_normal(1 << 18, dtype=np.float32), "op": "sum"}},
        {"id": "reduce_large_16m_3gpu", "category": "Large / Memory-Intensive", "kind": "reduce", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("reduce").spec(N=1 << 24, dtype="fp32"),
         "make_inputs": lambda: {"input": rng.standard_normal(1 << 24, dtype=np.float32), "op": "sum"}},
        {"id": "batched_infer_med_1024_3gpu", "category": "Medium / Batched Inference", "kind": "batched_infer", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("batched_infer").spec(B=1024, layers=1, hidden=512, dtype="fp32"),
         "make_inputs": lambda: {"input": rng.standard_normal((1024, 512), dtype=np.float32), "weights": rng.standard_normal((512, 512), dtype=np.float32), "bias": rng.standard_normal(512, dtype=np.float32)}},
        {"id": "batched_infer_large_4096_3gpu", "category": "Large / Batched Inference", "kind": "batched_infer", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("batched_infer").spec(B=4096, layers=1, hidden=2048, dtype="fp32"),
         "make_inputs": lambda: {"input": rng.standard_normal((4096, 2048), dtype=np.float32), "weights": rng.standard_normal((2048, 2048), dtype=np.float32), "bias": rng.standard_normal(2048, dtype=np.float32)}},
        {"id": "matmul_large_4096_3gpu", "category": "Large / Compute (4096^3)", "kind": "matmul", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("matmul").spec(M=4096, N=4096, K=4096, dtype="fp32"),
         "make_inputs": lambda: {"A": rng.standard_normal((4096, 4096), dtype=np.float32), "B": rng.standard_normal((4096, 4096), dtype=np.float32)}},
        {"id": "matmul_vram_asymmetric_5632_3gpu", "category": "Large / Live Asymmetric VRAM Contention (5632^3)", "kind": "matmul", "max_gpus": 3, "allowed_node_ids": [0, 1, 2],
         "spec": get_workload("matmul").spec(M=5632, N=5632, K=5632, dtype="fp32"),
         "make_inputs": lambda: {"A": rng.standard_normal((5632, 5632), dtype=np.float32), "B": rng.standard_normal((5632, 5632), dtype=np.float32)}},
    ]

    validator = SecurityValidator(cost_model=CostModel())
    summaries: List[Dict[str, Any]] = []
    REPEATS = 5

    for w_idx, w in enumerate(workloads, start=1):
        wid = w["id"]
        kind = w["kind"]
        spec = w["spec"]
        inputs = w["make_inputs"]()
        print(f"[Track A] ({w_idx}/{len(workloads)}) {wid}...", flush=True)

        orch.cluster.probe_cluster(force=True)
        base_snap = orch.cluster.build_system_snapshot()
        mask_builder = MaskBuilder(max_participants=w["max_gpus"])

        for strat_name, policy in strategies.items():
            # Warmup (using native orch.submit directly -- Bug I-1 is now fixed!)
            snap_w = replace(base_snap, timestamp=time.time())
            st_w = SystemState.build(spec, snap_w)
            mk_w = mask_builder.build(st_w)
            dec_w = policy(st_w, mk_w)
            val_w = validator.validate(dec_w, st_w, substitute=True)
            with contextlib.redirect_stdout(io.StringIO()):
                orch.submit(kind, inputs, decision_override=val_w.params.to_dict())

            trial_times, trial_infer, trial_comm, trial_compute = [], [], [], []
            gate1_fallbacks = 0
            last_dec_dict: Dict[str, Any] = {}
            last_nodes: List[str] = []

            for _ in range(REPEATS):
                snap_r = replace(base_snap, timestamp=time.time())
                st_r = SystemState.build(spec, snap_r)
                mk_r = mask_builder.build(st_r)
                t_inf0 = time.perf_counter()
                dec_r = policy(st_r, mk_r)
                infer_ms = (time.perf_counter() - t_inf0) * 1000.0

                val_r = validator.validate(dec_r, st_r, substitute=True)
                if val_r.params.fallback_used:
                    gate1_fallbacks += 1
                d_dict = val_r.params.to_dict()
                d_dict["decision_latency_ms"] = infer_ms

                t_wall0 = time.perf_counter()
                with contextlib.redirect_stdout(io.StringIO()):
                    _, met = orch.submit(kind, inputs, decision_override=d_dict)
                wall_ms = (time.perf_counter() - t_wall0) * 1000.0

                trial_times.append(wall_ms)
                trial_infer.append(infer_ms)
                trial_compute.append(float(met.get("t_exec_ms", wall_ms)))
                trial_comm.append(float(met.get("t_comm_ms", 0.0)))
                last_dec_dict = d_dict
                last_nodes = met.get("participating_nodes", ["gpuhive1"])

            mean_ms = float(np.mean(trial_times))
            med_ms = float(np.median(trial_times))
            std_ms = float(np.std(trial_times, ddof=1))
            lo95, hi95 = ci95(trial_times)
            tdesc_s = SystemState.build(spec, base_snap).task
            summaries.append({
                "workload_id": wid,
                "category": w["category"],
                "kind": kind,
                "strategy": strat_name,
                "n_trials": REPEATS,
                "mean_exec_ms": round(mean_ms, 3),
                "median_exec_ms": round(med_ms, 3),
                "std_exec_ms": round(std_ms, 3),
                "ci95_low_ms": round(lo95, 3),
                "ci95_high_ms": round(hi95, 3),
                "mean_compute_ms": round(float(np.mean(trial_compute)), 3),
                "mean_comm_ms": round(float(np.mean(trial_comm)), 3),
                "mean_inference_ms": round(float(np.mean(trial_infer)), 4),
                "throughput_gflops": round((tdesc_s.work / 1e9) / (mean_ms / 1000.0), 3),
                "n_selected_gpus": max(1, len(last_dec_dict.get("selected_gpus", [0]))),
                "selected_gpus": last_dec_dict.get("selected_gpus", []),
                "work_distribution": last_dec_dict.get("work_distribution", {}),
                "participating_nodes": last_nodes,
                "gate1_fallback_count": gate1_fallbacks,
            })

    by_w: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for s in summaries:
        by_w.setdefault(s["workload_id"], {})[s["strategy"]] = s

    # Aggregate geometric mean wall time across all 13 3-GPU physical workloads
    strat_names = ["BestSingle", "Equal", "Proportional", "Regression", "Dynamic", "GPUHive-RL", "GPUHive-RL-Phase1"]
    geomeans_ms: Dict[str, float] = {}
    total_sums_ms: Dict[str, float] = {}
    for sn in strat_names:
        vals = [by_w[wid][sn]["mean_exec_ms"] for wid in by_w]
        geomeans_ms[sn] = round(float(np.exp(np.mean(np.log(np.maximum(vals, 1e-6))))), 3)
        total_sums_ms[sn] = round(float(np.sum(vals)), 2)

    for wid, group in by_w.items():
        single_ms = group["BestSingle"]["mean_exec_ms"]
        equal_ms = group["Equal"]["mean_exec_ms"]
        rl_ms = group["GPUHive-RL"]["mean_exec_ms"]
        for st_name, row in group.items():
            t = row["mean_exec_ms"]
            row["speedup_vs_best_single"] = round(single_ms / max(1e-9, t), 4)
            row["speedup_vs_equal"] = round(equal_ms / max(1e-9, t), 4)
            row["rl_speedup_over_this_baseline"] = round(t / max(1e-9, rl_ms), 4)

    out = {
        "cluster_pings_ms": pings,
        "geomean_exec_ms_by_strategy": geomeans_ms,
        "total_suite_wall_ms_by_strategy": total_sums_ms,
        "summaries": summaries,
    }
    (OUT_DIR / "01_physical_cluster_release.json").write_text(json.dumps(out, indent=2))
    with open(OUT_DIR / "01_physical_cluster_release.csv", "w", newline="") as f:
        fields = [
            "workload_id", "category", "kind", "strategy", "mean_exec_ms", "median_exec_ms", "std_exec_ms",
            "mean_compute_ms", "mean_comm_ms", "mean_inference_ms", "throughput_gflops", "n_selected_gpus",
            "selected_gpus", "work_distribution", "speedup_vs_best_single", "speedup_vs_equal",
            "rl_speedup_over_this_baseline", "gate1_fallback_count",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in summaries:
            writer.writerow({k: (json.dumps(s[k]) if isinstance(s[k], (dict, list)) else s[k]) for k in fields})

    print(f"[Track A] Geomean ms across all 3-server CUDA workloads: {geomeans_ms}", flush=True)
    print(f"[Track A] Total suite makespan ms across all 3-server CUDA workloads: {total_sums_ms}", flush=True)
    return out


def run_track_b_hetero_and_targets() -> Dict[str, Any]:
    from gpuhive.agent import RLPolicy
    from gpuhive.baselines import (
        BestSingleGPUPolicy,
        DynamicPolicy,
        EqualPolicy,
        ExhaustivePolicy,
        HeuristicPolicy,
        ProportionalPolicy,
        RegressionPolicy,
        VendorLibraryPolicy,
    )
    from gpuhive.baselines.regression import ProfileTable
    from gpuhive.core import KernelClass, SystemState, TaskSpec
    from gpuhive.eval import (
        EvaluationHarness,
        HarnessConfig,
        OptimalityStudy,
        render_comparison_table,
        render_metric_table,
        run_target_check,
    )
    from gpuhive.eval.metrics import compare_all, summarise
    from gpuhive.eval.report import render_breakdown, render_crossover
    from gpuhive.security import MaskBuilder
    from gpuhive.telemetry import build_profile_snapshot
    from gpuhive_workloads import evaluation_tasks, training_tasks

    release_npz = REPO_ROOT / "gpuhive-rl" / "src" / "gpuhive" / "agent" / "pretrained" / "default.npz"
    phase1_npz = OUT_DIR / "backup_checkpoints" / "default.npz"

    print("[Track B] Running paired hetero-4 EvaluationHarness (10 repeats x 3 load levels x 19 tasks)...", flush=True)
    cfg = HarnessConfig(
        machine="hetero-4",
        backend="simulated",
        repeats=10,
        load_levels=(0.0, 0.35, 0.70),
        asymmetric_load=True,
        seed=42,
        compute_optimum=True,
        optimum_share_steps=10,
    )
    harness = EvaluationHarness(cfg)
    idle_snap = harness.monitor.snapshot(force=True)
    reg_profile = ProfileTable.collect(harness.backend, idle_snap, training_tasks()[:15], repeats=2)

    class CachedExhaustivePolicy(ExhaustivePolicy):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._cache = {}
        def decide(self, state, mask):
            fp = ";".join(f"{d.index}:{d.utilisation:.4f}:{d.free_mem_bytes}" for d in state.snapshot.devices)
            key = f"{state.task.name}|{fp}"
            if key not in self._cache:
                self._cache[key] = super().decide(state, mask)
            return self._cache[key]

    policies = {
        "single": BestSingleGPUPolicy(),
        "equal": EqualPolicy(),
        "proportional": ProportionalPolicy(metric="spec"),
        "proportional_measured": ProportionalPolicy(metric="measured"),
        "vendor": VendorLibraryPolicy(),
        "regression": RegressionPolicy(profile=reg_profile),
        "dynamic": DynamicPolicy(chunk_size=4),
        "heuristic": HeuristicPolicy(cost_model=harness.cost_model),
        "exhaustive": CachedExhaustivePolicy(cost_model=harness.cost_model, share_steps=10),
        "rl_phase1": RLPolicy(artefact=phase1_npz, deterministic=True),
        "rl": RLPolicy(artefact=release_npz, deterministic=True),
    }

    tasks_all = evaluation_tasks()
    results = harness.run(policies, tasks_all)
    harness.close()

    results.save(OUT_DIR / "02_hetero4_records.json")
    results.to_csv(OUT_DIR / "02_hetero4_records.csv")

    targets_v1 = run_target_check(results, "rl")
    targets_p1 = run_target_check(results, "rl_phase1")
    comps_v1 = compare_all(results, "rl", ["single", "equal", "proportional", "proportional_measured", "vendor", "regression", "dynamic", "heuristic", "rl_phase1"])

    report_txt = "\n\n".join([
        "=== METRIC SUMMARY TABLE (hetero-4) ===",
        render_metric_table(results),
        "=== PAIRED COMPARISONS FOR GPUHive-RL v1 RELEASE ===",
        render_comparison_table(results, "rl"),
        "=== SECTION 3.8 FALSIFIABLE TARGET CHECK (v1 RELEASE) ===",
        targets_v1.format(),
        "=== SECTION 3.8 FALSIFIABLE TARGET CHECK (PHASE 1 OLD 400k) ===",
        targets_p1.format(),
        "=== BREAKDOWN BY KERNEL CLASS ===",
        render_breakdown(results, "kernel_class", "rl"),
        "=== BREAKDOWN BY SIZE REGIME ===",
        render_breakdown(results, "size_regime", "rl"),
        "=== SINGLE-DEVICE CROSSOVER ===",
        render_crossover(results, "rl"),
        "=== OPTIMALITY GAP ===",
        OptimalityStudy(results).table(),
    ])
    (OUT_DIR / "02_hetero4_report.txt").write_text(report_txt)
    print(targets_v1.format(), flush=True)
    print("\n" + render_comparison_table(results, "rl"), flush=True)

    # Continuous GPU0 Load Adaptation Sweep (0% -> 80% on hetero-4 & uni-server-2gpu)
    rl_pol = RLPolicy(artefact=release_npz, deterministic=True)
    p1_pol = RLPolicy(artefact=phase1_npz, deterministic=True)
    task_mm = TaskSpec(kind=KernelClass.MATMUL, dims={"M": 8192, "N": 8192, "K": 8192})
    load_sweep = []
    for u0 in (0.0, 0.20, 0.40, 0.60, 0.80):
        sn = build_profile_snapshot("uni-server-2gpu", utilisation=[u0, 0.0])
        st = SystemState.build(task_mm, sn)
        mk = MaskBuilder().build(st)
        d_v1 = rl_pol(st, mk)
        d_p1 = p1_pol(st, mk)
        load_sweep.append({
            "gpu0_util": u0,
            "v1_selected_gpus": list(d_v1.selected_gpus),
            "v1_gpu0_share": round(d_v1.share_of(0), 4),
            "v1_gpu1_share": round(d_v1.share_of(1), 4),
            "phase1_gpu0_share": round(d_p1.share_of(0), 4),
        })

    # 1-to-4 GPU scaling on hetero-4
    dev_scaling = {}
    for k_devs in (1, 2, 3, 4):
        h_k = EvaluationHarness(HarnessConfig(
            machine="hetero-4", backend="simulated", repeats=5,
            load_levels=(0.0, 0.35, 0.70), seed=42, compute_optimum=False,
            max_participants=k_devs,
        ))
        rs_k = h_k.run(
            {
                "single": BestSingleGPUPolicy(),
                "equal": EqualPolicy(),
                "proportional": ProportionalPolicy(metric="spec"),
                "dynamic": DynamicPolicy(chunk_size=4),
                "rl": RLPolicy(artefact=release_npz, deterministic=True),
            },
            tasks_all,
        )
        h_k.close()
        dev_scaling[str(k_devs)] = {
            p: summarise(rs_k, p).to_dict() for p in ("single", "equal", "proportional", "dynamic", "rl")
        }

    summary = {
        "summaries": {p: summarise(results, p).to_dict() for p in policies},
        "comparisons_v1": [c.to_dict() for c in comps_v1],
        "targets_v1": targets_v1.to_dict(),
        "targets_phase1": targets_p1.to_dict(),
        "load_adaptation_sweep": load_sweep,
        "device_scaling_1_to_4": dev_scaling,
    }
    (OUT_DIR / "02_hetero4_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[Track B] Load adaptation sweep (GPU0 util 0.0 -> 0.8): {load_sweep}", flush=True)
    return summary


def run_track_c_security_and_remote_solo(tmp_dir: Path) -> Dict[str, Any]:
    from gpuhive.core import SystemState
    from gpuhive.security.injection import InjectionSuite
    from gpuhive.telemetry import build_profile_snapshot
    from gpuhive_workloads import evaluation_tasks
    from gpuhive_runtime.orchestrator import GPUHiveOrchestrator

    snap = build_profile_snapshot("hetero-4")
    state = SystemState.build(evaluation_tasks(None)[0], snap)
    reports = InjectionSuite(state, tmp_dir).run()
    sec_out = {}
    total_mal, total_caught, total_fp = 0, 0, 0
    for fam, rep in reports.items():
        sec_out[fam] = {"malicious": rep.malicious, "caught": rep.caught, "false_positives": rep.false_positives}
        total_mal += rep.malicious
        total_caught += rep.caught
        total_fp += rep.false_positives

    # Live proof of Bug I-1 fix on realgpuhive2 (10.8.100.16): solo GPU 1 execution on 363 MiB matmul 5632^3!
    orch = GPUHiveOrchestrator()
    orch.cluster.probe_cluster(force=True)
    rng = np.random.default_rng(99)
    A = rng.standard_normal((5632, 5632), dtype=np.float32)
    B = rng.standard_normal((5632, 5632), dtype=np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        C_rem, m_rem = orch.submit(
            "matmul",
            {"A": A, "B": B},
            decision_override={"selected_gpus": [1], "work_distribution": {"GPU1": 1.0}, "chunk_size": 1, "execution_mode": "single_device"},
        )
    # Spot-check 16 random entries against exact dot product
    check_ok = np.allclose(C_rem[:4, :4], A[:4, :] @ B[:, :4], atol=1e-2)

    out = {
        "security_gates": sec_out,
        "total_malicious": total_mal,
        "total_caught": total_caught,
        "total_false_positives": total_fp,
        "remote_solo_gpu1_5632_proof": {
            "participating_nodes": m_rem.get("participating_nodes"),
            "hardware_mode": m_rem.get("hardware_mode"),
            "wall_time_ms": round(float(m_rem.get("wall_time_ms", 0.0)), 2),
            "numerical_spotcheck_passed": bool(check_ok),
        },
    }
    (OUT_DIR / "03_security_and_routing_proof.json").write_text(json.dumps(out, indent=2))
    print(f"[Track C] Security Gates: {total_caught}/{total_mal} caught, {total_fp} FP | Remote Solo GPU1 5632^3: {out['remote_solo_gpu1_5632_proof']}", flush=True)
    return out


def main() -> None:
    tmp_sec = OUT_DIR / "tmp_sec_audit"
    tmp_sec.mkdir(parents=True, exist_ok=True)
    run_track_a_physical()
    run_track_b_hetero_and_targets()
    run_track_c_security_and_remote_solo(tmp_sec)
    print("\n[✨ ALL PHASE 2 RELEASE BENCHMARKS COMPLETED SUCCESSFULLY]", flush=True)


if __name__ == "__main__":
    main()
