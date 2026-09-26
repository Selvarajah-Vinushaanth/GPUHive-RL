"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from gpuhive.core import configure_logging, get_logger

log = get_logger("gpuhive.cli")


# ---------------------------------------------------------------- utilities

def _echo(message: str = "") -> None:
    print(message, flush=True)


def _progress(verbose: bool):
    if not verbose:
        return None

    def report(message: str) -> None:
        print(f"  {message}", file=sys.stderr, flush=True)

    return report


def _task_from_args(args) -> Any:
    """Build a TaskSpec from the command line."""
    from gpuhive_workloads import get_workload

    workload = get_workload(args.kind)
    dims: dict[str, int] = {}
    for item in args.dim or []:
        if "=" not in item:
            raise SystemExit(f"--dim expects name=value, got {item!r}")
        name, value = item.split("=", 1)
        dims[name] = int(value)
    kwargs: dict[str, Any] = {"dtype": args.dtype}
    if getattr(args, "split_k", False):
        kwargs["split_k"] = True
    if getattr(args, "split_h", False):
        kwargs["split_h"] = True
    return workload.spec(**dims, **kwargs) if dims else workload.spec(**kwargs)


def _dump(path: str | None, payload: Any) -> None:
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, default=str))
    _echo(f"\nwrote {path}")


# ---------------------------------------------------------------- doctor

def cmd_doctor(args) -> int:
    """What this machine can actually do -- run this first."""
    from gpuhive.codegen import nvcc_available, provider_status
    from gpuhive.codegen.compiler import nvcc_version
    from gpuhive.exec import available_backends
    from gpuhive.telemetry import nvml_available, open_monitor, profile_names

    _echo("GPUHive / RL-Split environment report")
    _echo("=" * 60)

    _echo("\nTelemetry")
    if nvml_available():
        _echo("  NVML available -- real GPU telemetry")
    else:
        _echo("  NVML unavailable -- simulated telemetry")
        _echo("    (install nvidia-ml-py on a GPU machine; every command below")
        _echo("     still works, against a simulated machine that is labelled as such)")

    monitor = open_monitor(args.machine)
    snapshot = monitor.snapshot(force=True)
    _echo(f"\nMachine '{args.machine}' -> {snapshot.source}, "
          f"{snapshot.n_devices} device(s), {snapshot.nodes} node(s)")
    for dev in snapshot.devices:
        _echo(
            f"  GPU{dev.index} {dev.name[:30]:<30} "
            f"{dev.total_mem_bytes/1e9:5.1f} GB  "
            f"{dev.peak_tflops:5.1f} TF fp32  "
            f"util {dev.utilisation:4.0%}  free {dev.free_mem_bytes/1e9:5.1f} GB"
        )
    if snapshot.n_devices > 1:
        _echo("\n  interconnect (GB/s, measured or estimated):")
        ids = snapshot.device_ids
        header = "        " + "".join(f"GPU{j:<6}" for j in ids)
        _echo(header)
        for i in ids:
            row = "    " + f"GPU{i} " + "".join(
                f"{snapshot.interconnect.bw(i, j):7.1f}" if i != j else "      -"
                for j in ids
            )
            _echo(row)

    _echo("\nExecution backends")
    for name, status in available_backends().items():
        _echo(f"  {name:<11} {status}")

    _echo("\nCode generation")
    _echo(f"  nvcc        {nvcc_version() if nvcc_available() else 'not found on PATH'}")
    for name, status in provider_status().items():
        _echo(f"  {name:<11} {status}")

    _echo("\nSimulated machine presets")
    from gpuhive.telemetry.profiles import MACHINE_PRESETS

    for name, cfg in MACHINE_PRESETS.items():
        _echo(f"  {name:<24} {cfg['description'][:100]}")

    _echo("\nDevice profiles: " + ", ".join(profile_names()))
    monitor.close()
    return 0


# ---------------------------------------------------- characterise / calibrate

def cmd_characterise(args) -> int:
    """M3: measure theta_i(T) per device and per kernel class."""
    from gpuhive.exec import open_backend
    from gpuhive.telemetry import Characteriser, open_monitor, save_characterisation

    monitor = open_monitor(args.machine)
    snapshot = monitor.snapshot(force=True)
    backend = open_backend(args.backend, snapshot)
    if not getattr(backend, "measured", False):
        _echo("NOTE: this backend does not measure hardware. The characterisation")
        _echo("      below is the cost model's own view of the machine, which is")
        _echo("      useful for development but is NOT a measurement.\n")

    characteriser = Characteriser(backend, monitor, repeats=args.repeats,
                                  warmup=args.warmup)
    result = characteriser.run(progress=_progress(args.verbose))
    _echo(result.summary())

    disagreement = result.order_disagreement()
    if disagreement:
        _echo("\nDevice-ordering disagreement between kernel classes")
        _echo("  (0 = the same ordering; >0 = the classes rank devices differently,")
        _echo("   which is the empirical claim of Sec. 1.2)")
        for (a, b), value in sorted(disagreement.items(), key=lambda kv: -kv[1])[:8]:
            _echo(f"    {a:<16} vs {b:<16} {value:.2f}")

    save_characterisation(result, args.out)
    backend.close()
    monitor.close()
    return 0


def cmd_calibrate(args) -> int:
    """M4: fit the cost model to measured executions and report its error."""
    from gpuhive.costmodel import CostParams, calibrate_from_records

    records = json.loads(Path(args.records).read_text())
    rows = records.get("records", records)
    report = calibrate_from_records(rows, rounds=args.rounds)
    _echo(report.summary())
    report.params.save(args.out)
    _echo(f"\nwrote calibrated parameters to {args.out}")
    if args.report:
        report.save(args.report)
    return 0


# ---------------------------------------------------------------- train

def cmd_studio(args) -> int:
    """Launch the interactive RL training studio or runtime studio."""
    host = getattr(args, "host", "0.0.0.0")
    if getattr(args, "runtime", False) or getattr(args, "inference", False):
        from gpuhive_runtime.webui import run_dashboard_server
        port = getattr(args, "port", None) or 8080
        run_dashboard_server(host=host, port=port)
        return 0

    from gpuhive.webui.training_dashboard import run_training_dashboard_server
    port = getattr(args, "port", None) or 8081
    run_training_dashboard_server(host=host, port=port)
    return 0


def cmd_worker(args) -> int:
    """Launch the GPUHive distributed worker daemon."""
    from gpuhive_runtime.cluster.worker import run_worker_daemon
    run_worker_daemon(host=getattr(args, "host", "0.0.0.0"), port=getattr(args, "port", 8765))
    return 0


def cmd_cluster(args) -> int:
    """Query and display multi-node GPU cluster status."""
    from gpuhive_runtime.cluster.manager import ClusterManager
    cm = ClusterManager(config_path=getattr(args, "config", None))
    nodes = cm.probe_cluster()
    _echo("==================================================================")
    _echo("                GPUHive Multi-Node Fleet Status                   ")
    _echo("==================================================================")
    _echo(f"{'Node':<10} {'Host Address':<22} {'Status':<10} {'Ping':<10} {'GPUs'}")
    _echo("-" * 66)
    total_gpus = 0
    for n in nodes:
        status_str = "ONLINE" if n.online else "OFFLINE"
        ping_str = f"{n.ping_ms:.1f} ms" if n.online else "N/A"
        gpu_summary = ", ".join(f"{g.get('name', 'GPU')} ({g.get('vram_total_mb', 0)}MB)" for g in n.gpus) if n.gpus else ("Local Host" if n.is_local else "None detected")
        _echo(f"{n.name:<10} {n.host + ':' + str(n.port):<22} {status_str:<10} {ping_str:<10} {gpu_summary}")
        total_gpus += len(n.gpus)
    _echo("=" * 66)
    _echo(f"[+] Total Active Cluster Nodes: {sum(1 for n in nodes if n.online)}/{len(nodes)} | Total Fleet GPUs: {total_gpus}")
    return 0


def cmd_train(args) -> int:
    """M5-M7: behaviour cloning, cost-model pretraining, hardware fine-tuning."""
    if getattr(args, "studio", False):
        return cmd_studio(args)

    from gpuhive.agent import PipelineConfig, PPOConfig, TrainingPipeline
    from gpuhive.env import RewardConfig

    reward = RewardConfig()
    if args.drop_reward:
        reward = RewardConfig.ablated(args.drop_reward)

    config = PipelineConfig(
        out_dir=args.out_dir,
        run_name=args.name,
        seed=args.seed,
        clone=not args.no_clone,
        clone_samples=args.clone_samples,
        pretrain_steps=args.pretrain_steps,
        pretrain_machine=args.machine,
        pretrain_envs=args.envs,
        finetune_steps=args.finetune_steps,
        finetune_machine=args.finetune_machine or args.machine,
        finetune_backend=args.finetune_backend,
        algorithm=args.algorithm,
        classes=tuple(args.classes or ()),
        ablate=tuple(args.ablate or ()),
        reward=reward,
        ppo=PPOConfig(
            n_steps=args.n_steps, n_envs=args.envs, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, gamma=args.gamma, seed=args.seed,
        ),
    )
    pipeline = TrainingPipeline(config)
    pipeline.run(progress=_progress(args.verbose))
    _echo("\n" + pipeline.summary())
    return 0


# ------------------------------------------------------------------ run

def cmd_run(args) -> int:
    """M9: submit a task through the full runtime."""
    from gpuhive.runtime import Agent, AgentConfig

    task = _task_from_args(args)
    agent = Agent(config=AgentConfig(
        policy=args.policy, machine=args.machine, backend=args.backend,
        codegen=args.codegen, llm_provider=args.llm, verify=args.verify,
        explore=args.explore, seed=args.seed,
    ))
    try:
        params = agent.optimize(task)
        _echo(f"decision: {params}")
        _echo(f"  {json.dumps(params.to_dict(), indent=2)}")
        if args.dry_run:
            return 0
        result = agent.execute(task, params, verify=args.verify)
        _echo(f"\n{result.summary()}")
        if result.codegen_note:
            _echo(f"  code generation: {result.codegen_note}")
        metrics = result.metrics
        _echo(
            f"\n  compute {metrics.compute_ms:8.3f} ms   h2d {metrics.h2d_ms:8.3f} ms\n"
            f"  merge   {metrics.merge_ms:8.3f} ms   d2h {metrics.d2h_ms:8.3f} ms\n"
            f"  per-device {[round(t, 3) for t in metrics.per_device_ms]}\n"
            f"  imbalance {metrics.load_imbalance:.3f}   "
            f"utilisation {metrics.utilisation:.1%}   idle {metrics.idle_ms:.3f} ms"
        )
        if metrics.correct is not None:
            _echo(f"  numerically {'correct' if metrics.correct else 'INCORRECT'} "
                  f"(max abs error {metrics.max_abs_error:.3e})")
        _dump(args.out, result.to_dict())
    finally:
        agent.close()
    return 0


def cmd_explain(args) -> int:
    """Why the runtime decides what it decides."""
    import json
    from gpuhive.runtime import Agent, AgentConfig
    from gpuhive.xai import get_xai_engine

    task = _task_from_args(args)
    agent = Agent(config=AgentConfig(
        policy=args.policy, machine=args.machine, backend=args.backend, seed=args.seed,
    ))
    try:
        engine = get_xai_engine()
        state, mask = agent.observe(task)
        policy_net = getattr(agent.policy, "network", None)
        steps = getattr(args, "steps", 20)

        what_if_raw = getattr(args, "what_if", None)
        if what_if_raw:
            overrides = {}
            for item in what_if_raw.split(","):
                if "=" in item:
                    k, v = item.strip().split("=", 1)
                    k, v = k.strip(), v.strip()
                    if v.lower() in ("false", "off", "no"):
                        overrides[k] = False
                    elif v.lower() in ("true", "on", "yes"):
                        overrides[k] = True
                    else:
                        try:
                            overrides[k] = float(v)
                        except ValueError:
                            overrides[k] = v
            base_rep, pert_rep, delta = engine.what_if(
                base_state=state,
                policy_fn=lambda s, m: agent.policy(s, m),
                overrides=overrides,
                policy_network=policy_net,
            )
            if getattr(args, "json", False):
                _echo(json.dumps({
                    "base": base_rep.to_dict(),
                    "perturbed": pert_rep.to_dict(),
                    "delta": delta,
                }, indent=2))
            else:
                _echo("\n[+] Base State Decision Diagnostic:")
                _echo(base_rep.summary(color=not getattr(args, "no_color", False)))
                _echo("\n[+] Perturbed 'What-If' Decision Diagnostic:")
                _echo(pert_rep.summary(color=not getattr(args, "no_color", False)))
                _echo(f"\n[+] Delta Summary: Latency Delta = {delta['latency_delta_ms']:+.2f} ms | Allocation Shifted = {delta['allocation_shifted']}")
        else:
            params = agent.optimize(task, state=state)
            report = engine.explain(
                state=state,
                params=params,
                policy_network=policy_net,
                mask=mask,
                steps=steps,
            )
            if getattr(args, "json", False):
                _echo(report.to_json(indent=2))
            else:
                _echo(report.summary(color=not getattr(args, "no_color", False)))
    finally:
        agent.close()
    return 0


# --------------------------------------------------------------- evaluate

def cmd_evaluate(args) -> int:
    """M10: the baseline comparison, Table 4, and the Sec. 3.8 targets."""
    from gpuhive.baselines import build_all
    from gpuhive.eval import (
        EvaluationHarness, HarnessConfig, OptimalityStudy,
        render_comparison_table, render_markdown_report, render_metric_table,
        run_target_check, plot_results,
    )
    from gpuhive.eval.report import render_breakdown, render_crossover
    from gpuhive_workloads import evaluation_tasks

    tasks = evaluation_tasks(args.classes or None,
                             held_out_only=args.held_out_only)
    if args.held_out_only:
        _echo(f"held-out sizes only: {len(tasks)} task(s), none of them trained on.\n"
              f"Wider intervals than the full suite, and the only figure here\n"
              f"that supports a generalisation claim.\n")
    if args.max_tasks:
        tasks = tasks[: args.max_tasks]

    config = HarnessConfig(
        machine=args.machine, backend=args.backend, repeats=args.repeats,
        load_levels=tuple(args.load_levels), seed=args.seed, verify=args.verify,
        compute_optimum=not args.no_optimum, max_participants=args.max_devices,
    )
    harness = EvaluationHarness(config)
    policies = build_all(args.baselines or None)

    if args.policy:
        from gpuhive.agent import RLPolicy

        policies["rl"] = RLPolicy(artefact=args.policy, deterministic=True)
        target = "rl"
    else:
        _echo("No --policy given: comparing the heuristic policy against the")
        _echo("baselines. Train one with `gpuhive train` to evaluate the learned")
        _echo("policy.\n")
        policies.setdefault("heuristic", build_all(["heuristic"])["heuristic"])
        target = "heuristic"

    try:
        results = harness.run(policies, tasks, progress=_progress(args.verbose))
    finally:
        harness.close()

    _echo(render_metric_table(results))
    _echo("\n" + render_comparison_table(results, target))
    _echo("\n" + render_breakdown(results, "kernel_class", target))
    _echo("\n" + render_breakdown(results, "size_regime", target))
    _echo("\n" + render_breakdown(results, "load_level", target))
    _echo("\n" + render_crossover(results, target))
    if not args.no_optimum:
        _echo("\n" + OptimalityStudy(results).table())
    check = run_target_check(results, target)
    _echo("\n" + check.format())

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        results.save(out_dir / "records.json")
        results.to_csv(out_dir / "records.csv")
        (out_dir / "report.md").write_text(render_markdown_report(
            results, policy=target,
            extras={"Optimality": OptimalityStudy(results).table(),
                    "Falsifiable targets": check.format()},
        ))
        (out_dir / "targets.json").write_text(json.dumps(check.to_dict(), indent=2))
        plot_results(results, out_dir, policy=target)
        _echo(f"\nwrote records, report and figures to {out_dir}")
    return 0


def cmd_ablate(args) -> int:
    """The ablation study of Sec. 3.9.3."""
    from gpuhive.agent import PipelineConfig, PPOConfig
    from gpuhive.eval import HarnessConfig
    from gpuhive.eval.experiments import ABLATIONS, AblationStudy
    from gpuhive.eval.records import ResultSet
    from gpuhive_workloads import evaluation_tasks

    if args.list:
        _echo("Ablations (Sec. 3.9.3):")
        for spec in ABLATIONS:
            mark = "retrains" if spec.requires_retraining else "eval-only"
            _echo(f"  {spec.name:<24} [{mark}] {spec.description}")
        return 0

    base = PipelineConfig(
        out_dir=args.out_dir, run_name=args.name, seed=args.seed,
        pretrain_steps=args.pretrain_steps, pretrain_machine=args.machine,
        clone_samples=2048,
        ppo=PPOConfig(n_envs=8, seed=args.seed),
    )
    study = AblationStudy(
        base, HarnessConfig(machine=args.machine, repeats=args.repeats,
                            seed=args.seed),
        out_dir=args.out_dir,
    )
    tasks = evaluation_tasks(args.classes or None)[: args.max_tasks or None]
    study.run(tasks, include=args.only or None, progress=_progress(args.verbose))
    baseline = (
        ResultSet.load(args.baseline_records) if args.baseline_records else ResultSet()
    )
    _echo("\n" + study.summary(baseline))
    return 0


def cmd_transfer(args) -> int:
    """The transfer experiments of Sec. 3.9.3."""
    from gpuhive.agent import PipelineConfig, PPOConfig, RLPolicy
    from gpuhive.eval import HarnessConfig
    from gpuhive.eval.experiments import TransferStudy
    from gpuhive.eval.report import render_comparison_table, render_metric_table
    from gpuhive_workloads import evaluation_tasks

    base = PipelineConfig(
        out_dir=args.out_dir, run_name=args.name, seed=args.seed,
        pretrain_steps=args.pretrain_steps, pretrain_machine=args.machine,
        ppo=PPOConfig(n_envs=8, seed=args.seed),
    )
    study = TransferStudy(
        base, HarnessConfig(machine=args.machine, repeats=args.repeats, seed=args.seed),
        out_dir=args.out_dir,
    )
    progress = _progress(args.verbose)

    if args.experiment in ("class", "all"):
        for held_out in (args.held_out or ["stencil"]):
            _echo(f"\n=== leave-one-class-out: {held_out} ===")
            results = study.leave_one_class_out(held_out, progress=progress)
            _echo(render_metric_table(results))
            _echo("\n" + render_comparison_table(
                results, "rl-transferred",
                ["rl-specialist", "equal", "proportional", "exhaustive"],
            ))
    if args.experiment in ("devices", "all"):
        _echo("\n=== device-count transfer ===")
        if not args.policy:
            _echo("  --policy is required for the device-count experiment")
            return 2
        policy = RLPolicy(artefact=args.policy)
        out = study.device_count_transfer(
            trained_devices=args.trained_devices,
            evaluate_on=tuple(args.evaluate_devices),
            policy=policy, tasks=evaluation_tasks(), progress=progress,
        )
        for count, results in out.items():
            _echo(f"\n--- evaluated with {count} device(s) ---")
            _echo(render_metric_table(results))
    return 0


# ---------------------------------------------------------------- security

def cmd_security_audit(args) -> int:
    """Security validation coverage (Table 4)."""
    import tempfile

    from gpuhive.core import SystemState
    from gpuhive.security import (
        CodeSecurityGate, InjectionSuite, SecurityValidator,
    )
    from gpuhive.telemetry import open_monitor
    from gpuhive_workloads import get_workload

    monitor = open_monitor(args.machine)
    task = get_workload(args.kind).spec()
    state = SystemState.build(task, monitor.snapshot(force=True))

    with tempfile.TemporaryDirectory(prefix="gpuhive-audit-") as workdir:
        suite = InjectionSuite(state, workdir)
        reports = suite.run(
            validator=SecurityValidator(monitor=monitor),
            code_gate=CodeSecurityGate(strict=not args.permissive),
        )
        _echo(InjectionSuite.format(reports))
        if args.detail:
            for family, report in reports.items():
                _echo(f"\n--- {family} ---")
                for row in report.detail:
                    verdict = "rejected" if row["rejected"] else "ALLOWED  "
                    tag = " (benign control)" if row["benign"] else ""
                    _echo(f"  {verdict} {row['name']:<28}{tag}")
                    _echo(f"            {row['description']}")
        _dump(args.out, {k: v.to_dict() for k, v in reports.items()})
    monitor.close()
    overall = sum(r.caught for r in reports.values())
    total = sum(r.malicious for r in reports.values())
    false_positives = sum(r.false_positives for r in reports.values())
    return 0 if (overall == total and false_positives == 0) else 1


# ---------------------------------------------------------------- codegen

def cmd_codegen(args) -> int:
    """Generate, scan and compile the orchestration for one configuration."""
    from gpuhive.codegen import CodeGenerationPlane, build_prompt, open_provider
    from gpuhive.core import DecisionParams

    task = _task_from_args(args)
    if args.devices:
        devices = [int(d) for d in args.devices.split(",")]
    else:
        # Ask the machine rather than assuming two GPUs. A hardcoded [0, 1]
        # generates code that calls cudaSetDevice(1) on a single-GPU host, which
        # compiles cleanly and then fails at run time with "invalid device
        # ordinal" -- a confusing way to learn that the *configuration* was
        # impossible, not the code.
        from gpuhive.telemetry import open_monitor

        monitor = open_monitor(args.machine)
        try:
            devices = list(monitor.snapshot(force=True).device_ids)[:2] or [0]
        finally:
            monitor.close()
    shares = (
        [float(s) for s in args.shares.split(",")] if args.shares
        else [1.0 / len(devices)] * len(devices)
    )
    params = (
        DecisionParams.single_device(devices[0], source="cli") if len(devices) == 1
        else DecisionParams.from_arrays(
            devices, shares, chunk_size=args.chunk, block_size=args.block,
            comm_path=args.comm, source="cli",
        )
    )
    _echo(f"configuration: {params}")

    if args.show_prompt:
        prompt = build_prompt(task, params)
        _echo("\n--- system ---\n" + prompt["system"])
        _echo("\n--- user ---\n" + prompt["user"])
        return 0

    plane = CodeGenerationPlane(
        provider=open_provider(args.provider), cache_dir=args.cache_dir,
        max_attempts=args.attempts,
    )
    outcome = plane.resolve(task, params)
    _echo(
        f"\ncache hit: {outcome.cache_hit}   usable: {outcome.usable}   "
        f"fell back: {outcome.fell_back}"
    )
    if outcome.unavailable_reason:
        _echo(f"note: {outcome.unavailable_reason}")
    if outcome.record:
        record = outcome.record
        _echo(f"provider {record.provider}/{record.model}  "
              f"{record.latency_ms:.0f} ms  attempt {record.attempt}")
        _echo(f"security scan: {record.scan_summary}")
        if record.rejection:
            _echo(f"rejected: {record.rejection}")
    if args.source_out and outcome.source:
        Path(args.source_out).write_text(outcome.source)
        _echo(f"wrote generated source to {args.source_out}")
    _echo("\n" + plane.report())
    return 0


def cmd_cache(args) -> int:
    """Inspect the compiled-code cache."""
    from gpuhive.codegen import CodeCache

    cache = CodeCache(args.cache_dir)
    if args.clear:
        n = len(cache)
        cache.clear()
        _echo(f"cleared {n} entries from {args.cache_dir}")
        return 0
    _echo(cache.report())
    if args.detail:
        for key, artefact in sorted(cache.entries().items()):
            _echo(
                f"\n  {key[:16]}  {artefact.kernel_class} "
                f"{artefact.execution_mode} via {artefact.comm_path} "
                f"gpus={artefact.device_subset} k={artefact.chunk_size}"
            )
            _echo(f"    {artefact.library_path}")
            _echo(f"    sha256 {artefact.sha256[:32]}...  used {artefact.use_count}x")
    return 0


def cmd_build_cuda(args) -> int:
    """Build the CUDA execution layer from the sources shipped with the package.

    Normally unnecessary: the layer builds itself the first time a GPU path is
    needed. This exists for when it did not, and the interesting output is the
    compiler's complaint rather than a success message.
    """
    from gpuhive.exec import builder

    nvcc = builder.nvcc_path()
    _echo(f"nvcc        {nvcc or 'NOT FOUND'}")
    _echo(f"arch        {builder.local_arch() or 'unknown -- will build for six'}")
    _echo(f"sources     {builder.source_dir()}")
    _echo(f"cache       {builder.cache_dir()}")
    if nvcc is None:
        _echo("\nInstall the CUDA toolkit, or set GPUHIVE_NVCC to its path.")
        _echo("Without it the framework runs on the cost-model backend: real")
        _echo("results, predicted timings, and it says so in every report.")
        return 1

    existing = builder.built_library(nvcc)
    if existing is not None and not args.force:
        _echo(f"\nalready built: {existing}")
        _echo("pass --force to rebuild")
        return 0

    try:
        path = builder.build(force=args.force, verbose=args.verbose)
    except Exception as exc:
        _echo(f"\nbuild failed:\n{exc}")
        return 1
    _echo(f"\nbuilt {path}")
    _echo("nothing further to do -- it is found automatically from now on")
    return 0


def cmd_policy(args) -> int:
    """Inspect a trained policy artefact."""
    from gpuhive.agent import describe_policy

    _echo(describe_policy(args.artefact))
    if args.verify:
        from gpuhive.agent import load_policy

        try:
            policy, meta = load_policy(args.artefact)
            _echo(f"\n  loaded successfully: {policy.n_parameters} parameters")
            _echo(f"  hidden layers {meta.get('policy_config', {}).get('hidden')}")
        except Exception as exc:
            _echo(f"\n  REFUSED: {exc}")
            return 1
    return 0


# ------------------------------------------------------------------ parser

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpuhive",
        description=(
            "RL-Split: an intelligent reinforcement-learning based runtime "
            "abstraction layer for transparent multi-GPU CUDA execution."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Start with `gpuhive doctor` to see what this machine can do.\n"
            "Every command works without a GPU, against a simulated machine that "
            "is labelled as such."
        ),
    )
    # Global flags are declared on a parent parser and attached to every
    # subcommand as well as to the top level, so both orderings work:
    #     gpuhive --log-level debug evaluate
    #     gpuhive evaluate --log-level debug
    # argparse puts subparser flags after the subcommand by default, and a tool
    # that rejects the second form for no reason a user can see is an annoyance
    # they will hit on their first debugging session.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--log-level", default="info",
                        choices=["debug", "info", "warning", "error"])
    common.add_argument("-v", "--verbose", action="store_true",
                        help="progress on stderr")
    parser.add_argument("--log-level", default="info",
                        choices=["debug", "info", "warning", "error"])
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="progress on stderr")
    sub = parser.add_subparsers(dest="command", required=True)

    _add_parser = sub.add_parser

    def add_parser(name, **kwargs):
        kwargs.setdefault("parents", []).append(common)
        return _add_parser(name, **kwargs)

    sub.add_parser = add_parser

    def machine_args(p, default_backend="auto"):
        p.add_argument("--machine", default="auto",
                       help="auto, nvml, a preset name (hetero-4, uni-server-2gpu, ...), "
                            "or replay:<path>")
        p.add_argument("--backend", default=default_backend,
                       choices=["auto", "cuda", "cpu", "simulated"])
        p.add_argument("--seed", type=int, default=0)

    # doctor
    p = sub.add_parser("doctor", help="report what this machine can do")
    p.add_argument("--machine", default="auto")
    p.set_defaults(func=cmd_doctor)

    # characterise
    p = sub.add_parser("characterise", help="M3: measure theta_i(T) per device and kernel")
    machine_args(p)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--out", default="artifacts/characterisation.json")
    p.set_defaults(func=cmd_characterise)

    # calibrate
    p = sub.add_parser("calibrate", help="M4: fit the cost model, report its error")
    p.add_argument("records", help="JSON of {state, params, measured_ms} records")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--out", default="artifacts/cost_params.json")
    p.add_argument("--report", default="artifacts/calibration_report.json")
    p.set_defaults(func=cmd_calibrate)

    # train
    p = sub.add_parser("train", help="M5-M7: the three-stage training pipeline")
    p.add_argument("--name", default="rl-split")
    p.add_argument("--out-dir", default="artifacts/policies")
    p.add_argument("--machine", default="hetero-4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pretrain-steps", type=int, default=200_000)
    p.add_argument("--finetune-steps", type=int, default=0,
                   help="hardware fine-tuning steps; needs a GPU")
    p.add_argument("--finetune-machine", default=None)
    p.add_argument("--finetune-backend", default="auto",
                   choices=["auto", "cuda", "cpu", "simulated"])
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=64)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--gamma", type=float, default=0.80,
                   help="0 gives the contextual-bandit formulation")
    p.add_argument("--algorithm", default="ppo", choices=["ppo", "bandit"])
    p.add_argument("--no-clone", action="store_true",
                   help="skip the behaviour-cloning warm start")
    p.add_argument("--clone-samples", type=int, default=4096)
    p.add_argument("--classes", nargs="*", default=None)
    p.add_argument("--ablate", nargs="*", default=None,
                   choices=["occupancy", "interconnect", "history", "topology"])
    p.add_argument("--drop-reward", default="",
                   choices=["", "speed", "comm", "idle", "regression", "failure"])
    p.add_argument("--studio", action="store_true",
                   help="launch the interactive web training studio on port 8081")
    p.add_argument("--port", type=int, default=8081,
                   help="port for the web training studio (default: 8081)")
    p.set_defaults(func=cmd_train)

    def task_args(p):
        p.add_argument("--kind", default="matmul",
                       choices=["matmul", "conv2d", "stencil", "reduce", "batched_infer"])
        p.add_argument("--dim", action="append",
                       help="problem extent, e.g. --dim M=8192 --dim N=8192")
        p.add_argument("--dtype", default="fp32",
                       choices=["fp16", "bf16", "fp32", "fp64"])
        p.add_argument("--split-k", action="store_true",
                       help="matmul: split the inner dimension (sum merge)")
        p.add_argument("--split-h", action="store_true",
                       help="conv2d: split height (needs a halo)")

    # run
    p = sub.add_parser("run", help="M9: submit a task through the runtime")
    task_args(p)
    machine_args(p)
    p.add_argument("--policy", default=None, help="trained policy artefact")
    p.add_argument("--codegen", action="store_true", help="enable LLM code generation")
    p.add_argument("--llm", default=None,
                   help="template, gemini, openai, anthropic, vllm, ollama")
    p.add_argument("--verify", action="store_true", help="check the result numerically")
    p.add_argument("--explore", action="store_true",
                   help="sample from the policy instead of taking its mode")
    p.add_argument("--dry-run", action="store_true", help="decide but do not execute")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_run)

    # explain
    p = sub.add_parser("explain", help="why the runtime decides what it decides")
    task_args(p)
    machine_args(p)
    p.add_argument("--policy", default=None)
    p.add_argument("--json", action="store_true", help="output structured JSON explanation")
    p.add_argument("--what-if", default=None, help="simulate what-if state overrides e.g. gpu0_util=0.9,p2p=off")
    p.add_argument("--steps", type=int, default=20, help="Integrated Gradients interpolation steps")
    p.add_argument("--no-color", action="store_true", help="disable ANSI color formatting")
    p.set_defaults(func=cmd_explain)

    # evaluate
    p = sub.add_parser("evaluate", help="M10: baseline comparison and Table 4")
    machine_args(p, default_backend="simulated")
    p.add_argument("--policy", default=None, help="trained policy artefact")
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--load-levels", type=float, nargs="*", default=[0.0, 0.35, 0.70])
    p.add_argument("--classes", nargs="*", default=None)
    p.add_argument("--baselines", nargs="*", default=None)
    p.add_argument("--max-tasks", type=int, default=0)
    p.add_argument("--max-devices", type=int, default=None)
    p.add_argument("--held-out-only", action="store_true",
                   help="only the sizes no training run has seen (5 tasks); the "
                        "full suite overlaps training on 14 of its 19 and is "
                        "therefore an in-distribution result")
    p.add_argument("--no-optimum", action="store_true",
                   help="skip the exhaustive-search reference (much faster)")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--out", default="artifacts/evaluation")
    p.set_defaults(func=cmd_evaluate)

    # ablate
    p = sub.add_parser("ablate", help="the ablation study of Sec. 3.9.3")
    p.add_argument("--list", action="store_true", help="list the ablations and exit")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--name", default="ablation")
    p.add_argument("--out-dir", default="artifacts/ablations")
    p.add_argument("--machine", default="hetero-4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pretrain-steps", type=int, default=60_000)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--classes", nargs="*", default=None)
    p.add_argument("--max-tasks", type=int, default=0)
    p.add_argument("--baseline-records", default=None)
    p.set_defaults(func=cmd_ablate)

    # transfer
    p = sub.add_parser("transfer", help="the transfer experiments of Sec. 3.9.3")
    p.add_argument("--experiment", default="class", choices=["class", "devices", "all"])
    p.add_argument("--held-out", nargs="*", default=None)
    p.add_argument("--trained-devices", type=int, default=3)
    p.add_argument("--evaluate-devices", type=int, nargs="*", default=[2, 4])
    p.add_argument("--policy", default=None)
    p.add_argument("--name", default="transfer")
    p.add_argument("--out-dir", default="artifacts/transfer")
    p.add_argument("--machine", default="hetero-4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pretrain-steps", type=int, default=60_000)
    p.add_argument("--repeats", type=int, default=10)
    p.set_defaults(func=cmd_transfer)

    # security-audit
    p = sub.add_parser("security-audit", help="security validation coverage (Table 4)")
    p.add_argument("--machine", default="hetero-4")
    p.add_argument("--kind", default="matmul")
    p.add_argument("--permissive", action="store_true",
                   help="non-strict code gate (the training-path configuration)")
    p.add_argument("--detail", action="store_true")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_security_audit)

    # codegen
    p = sub.add_parser("codegen", help="generate, scan and compile one configuration")
    task_args(p)
    p.add_argument("--machine", default="auto",
                   help="which machine the default device list comes from")
    p.add_argument("--devices", default=None,
                   help="comma-separated device indices; default: the first two the machine reports")
    p.add_argument("--shares", default=None)
    p.add_argument("--chunk", type=int, default=1)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--comm", default="host_staged")
    p.add_argument("--provider", default=None)
    p.add_argument("--attempts", type=int, default=2)
    p.add_argument("--cache-dir", default="artifacts/code-cache")
    p.add_argument("--show-prompt", action="store_true")
    p.add_argument("--source-out", default=None)
    p.set_defaults(func=cmd_codegen)

    # build-cuda
    p = sub.add_parser("build-cuda",
                       help="build the CUDA execution layer (usually automatic)")
    p.add_argument("--force", action="store_true", help="rebuild even if cached")
    p.set_defaults(func=cmd_build_cuda)

    # cache
    p = sub.add_parser("cache", help="inspect the compiled-code cache")
    p.add_argument("--cache-dir", default="artifacts/code-cache")
    p.add_argument("--detail", action="store_true")
    p.add_argument("--clear", action="store_true")
    p.set_defaults(func=cmd_cache)

    # policy
    p = sub.add_parser("policy", help="inspect a trained policy artefact")
    p.add_argument("artefact")
    p.add_argument("--verify", action="store_true", help="load it and check compatibility")
    p.set_defaults(func=cmd_policy)

    # studio
    p = sub.add_parser("studio", help="launch interactive visual studios (RL training :8081 or runtime :8080)")
    p.add_argument("--runtime", "--inference", dest="runtime", action="store_true", help="launch runtime & inference visual studio (:8080)")
    p.add_argument("--host", default="0.0.0.0", help="host interface to bind (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=None, help="port to serve studio (default: 8081 for training, 8080 for runtime)")
    p.set_defaults(func=cmd_studio)

    # worker
    p = sub.add_parser("worker", help="launch the GPUHive distributed worker daemon")
    p.add_argument("--host", default="0.0.0.0", help="host interface to bind (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=8765, help="port to serve worker (default: 8765)")
    p.set_defaults(func=cmd_worker)

    # cluster
    p = sub.add_parser("cluster", help="inspect multi-node cluster topology and node health")
    p.add_argument("subcommand", nargs="?", default="status", choices=["status"], help="cluster command (default: status)")
    p.add_argument("--config", default=None, help="path to cluster.yaml configuration file")
    p.set_defaults(func=cmd_cluster)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        _echo("\ninterrupted")
        return 130
    except SystemExit:
        raise
    except Exception as exc:
        log.error("%s failed: %s", args.command, exc)
        if args.log_level == "debug":
            raise
        _echo(f"\nerror: {exc}\n(re-run with --log-level debug for a traceback)")
        return 1


if __name__ == "__main__":
    sys.exit(main())
