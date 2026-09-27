## What changed?

<!-- A clear, concise summary of the code changes, new features, or fixes in this PR -->

## Why?

<!-- The problem this solves, the issue it addresses, or the motivation for the change -->

## Subsystem Affected

<!-- Select all that apply with an [x] -->

- [ ] Plane 1: RL Agent & PPO Scheduler (`gpuhive-rl`)
- [ ] Plane 2: Runtime Engine & Dispatcher (`gpuhive-runtime`)
- [ ] Native C++ Execution Core (`libgpuhive_exec.so`)
- [ ] Multi-Node Cluster & Protocols (`cluster.yaml`, daemons)
- [ ] WebUI Dashboards & Studio (`webui`)
- [ ] Explainable AI & Attributions (`xai`)
- [ ] Documentation, Tests & CI

## How was it tested?

<!-- Select all testing methods performed -->

- [ ] Unit tests (`pytest gpuhive-rl/tests/ gpuhive-runtime/tests/`)
- [ ] Integration / Cluster tests (`test_cluster.py`, `test_e2e_submit.py`)
- [ ] Manual testing (Hardware GPU / Simulated cluster)

## Checklist

- [ ] Tests pass locally (`pytest`)
- [ ] No unnecessary files (scratch scripts, temporary data, cache files) committed
- [ ] Documentation / comments updated where relevant
- [ ] No secrets, private IPs, or API credentials committed
- [ ] PR title follows Conventional Commits (e.g., `feat:`, `fix:`, `refactor:`, `test:`, `docs:`)
