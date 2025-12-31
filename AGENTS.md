# Repository Guidelines

## Project Structure & Module Organization
- `agent/`: learning agents (DQN, DDQN) and policies.
- `phylayer/`, `linklayer/`, `net/`: simulation core for devices, links, and nodes.
- `examples/`: runnable scenarios and training scripts.
- `utils/`: shared helpers (logging, types, timing).
- `test/`: lightweight scripts (no formal test framework).
- `results/`: generated artifacts (plots, models, logs).
- `run_all_experiments.sh`, `run_experiments_2v2.sh`: experiment orchestration.

## Build, Test, and Development Commands
- `python examples/anti_jamming_dqn_learning_example.py ddqn results/anti_jamming`: train a single DDQN run and save figures to `results/anti_jamming`.
- `./run_all_experiments.sh`: long/short DQN and DDQN sweeps; writes to `results/anti_jamming_long` and `results/anti_jamming_short`.
- `./run_experiments_2v2.sh`: train/eval DQN/DDQN with 1 defender vs 2 jammers; outputs to `results/compare_2v2`.
- If running scripts directly, set module path: `PYTHONPATH=. python examples/simu_simplex_communication.py`.

## Coding Style & Naming Conventions
- Python 3, 4-space indentation.
- Use snake_case for modules, functions, and variables; CapWords for classes.
- Keep agent names consistent across files and CLI args (e.g., `dqn`, `ddqn`).
- Prefer `utils/logger.py` for consistent logging instead of ad-hoc prints.

## Testing Guidelines
- There is no pytest/unittest harness; tests are manual scripts in `test/`.
- Run a script directly, e.g., `python test/test_npz.py`.
- For new behavior, add a small reproducible example under `examples/` or a focused script in `test/`.

## Commit & Pull Request Guidelines
- History uses short, imperative commit subjects (e.g., "Add ..."); follow that pattern.
- PRs should include: a clear description, linked issue (if any), commands run, and plots or result snapshots when experiments change outputs.

## Configuration & Reproducibility
- Experiment scripts accept environment overrides such as `SEED`, `SIMU_TIMES`, `CHANNELS`, `QUICK=1`, and `JAMMER_ALGO`.
- Example: `SEED=7 QUICK=1 ./run_experiments_2v2.sh` for a faster, reproducible sweep.
