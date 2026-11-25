# GPUHive-RL v1.0 Release Verification & Reproducibility Manifest

## 1. Release Policy Artefacts & SHA-256 Digests
- **Canonical Bundled Policy**: `gpuhive-rl/src/gpuhive/agent/pretrained/default.npz`
  - **SHA-256**: `c853619275c77ddc0ea330403e62c93edd059741c40ba86633ac9b3b98566a4f`
  - **Architecture**: `ActorCritic` (`OBS_DIM = 298`, `hidden = (192, 192)`, `101,219` parameters, pure NumPy)
  - **Training Schedule**:
    - Stage 1: `20,480` stratified multi-topology demonstrations (`99.1%` participation accuracy, `0.0021` share MAE)
    - Stage 2: `256,000` domain-randomised multi-topology PPO steps (`hetero-4`, `cluster-fleet-3node`, `uni-server-2gpu-induced`, `cluster-2x2`, `hetero-4-nvlink`)
    - Stage 3: `128` live 3-server CUDA hardware fine-tuning steps (`gpuhive1` + `gpuhive2` + `gpuhive3`)
  - **Median Deterministic Inference Latency**: `0.344 ms` (`< 1.0 ms` target)
- **Backed-Up Phase 1 Policy**: `experiments/release_v1/backup_checkpoints/default.npz`

## 2. Reproduction Commands
```bash
# 1. Run full unit, security, and regression test suite (96 tests)
./.venv/bin/pytest gpuhive-rl/tests gpuhive-runtime/tests -q

# 2. Re-train 3-stage release policy from scratch (optional)
./.venv/bin/python experiments/release_v1/train_release_policy.py

# 3. Run Track A (Live 3-Server CUDA), Track B (hetero-4 & 10/10 TargetCheck), and Track C (Security & Routing)
./.venv/bin/python experiments/release_v1/run_release_benchmarks.py

# 4. Generate vector SVG comparison charts
./.venv/bin/python experiments/release_v1/generate_release_charts.py
```

## 3. Generated Experimental Files
- `01_physical_cluster_release.json` / `01_physical_cluster_release.csv`: Live 3-server RTX 4070 Ti SUPER multi-node CUDA benchmarks (`13` workloads × `7` strategies × `5` timed trials + warmup).
- `02_hetero4_records.json` / `02_hetero4_records.csv`: Full `6,270`-record paired heterogeneous 4-GPU evaluation dataset.
- `02_hetero4_summary.json` / `02_hetero4_report.txt`: Complete statistical summary, Wilcoxon signed-rank + Holm-Bonferroni tests, `10/10` Section 3.8 target scorecard, load adaptation sweep, and 1-to-4 GPU scaling.
- `03_security_and_routing_proof.json`: `31/31` (`100%`) Gate 1 / Gate 2a / Gate 2b adversarial catch proof (`0` false positives) + remote solo `GPU 1` `5632^3` GEMM hardware routing & numerical accuracy verification.
- `charts/release_fig1_physical_geomean.svg` .. `charts/release_fig4_targets_scorecard.svg`: Zero-dependency publication vector charts.
