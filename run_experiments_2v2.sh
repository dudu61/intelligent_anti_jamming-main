#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export PYTHONPATH=.

# Customize via environment variables, e.g., SIMU_TIMES=5000 SEED=7 QUICK=1 ./run_experiments_2v2.sh
SIMU_TIMES="${SIMU_TIMES:-10000}"
SEED="${SEED:-42}"

MODEL_DIR="${MODEL_DIR:-results/models_2v2}"
OUT_DIR="${OUT_DIR:-results/compare_2v2}"

DQN_SIMU_TIMES="${DQN_SIMU_TIMES:-${SIMU_TIMES}}"
DDQN_SIMU_TIMES="${DDQN_SIMU_TIMES:-${SIMU_TIMES}}"

if [[ "${QUICK:-0}" == "1" ]]; then
  DQN_SIMU_TIMES=2000
  DDQN_SIMU_TIMES=2000
  echo "QUICK=1 enabled: DQN/DDQN SIMU_TIMES set to 2000"
fi

echo "Step 1/3: Train DQN/DDQN with fixed jammers (1 defender vs 2 jammers)"
python examples/compare_anti_jamming_2v2.py \
  --mode train \
  --jammer fixed \
  --algo dqn \
  --simu-times "${DQN_SIMU_TIMES}" \
  --seed "${SEED}" \
  --model-dir "${MODEL_DIR}" \
  --output-dir "${OUT_DIR}"

python examples/compare_anti_jamming_2v2.py \
  --mode train \
  --jammer fixed \
  --algo ddqn \
  --simu-times "${DDQN_SIMU_TIMES}" \
  --seed "${SEED}" \
  --model-dir "${MODEL_DIR}" \
  --output-dir "${OUT_DIR}"

echo "Step 2/3: Eval DQN/DDQN with fixed jammers"
python examples/compare_anti_jamming_2v2.py \
  --mode eval \
  --jammer fixed \
  --algo dqn \
  --simu-times "${DQN_SIMU_TIMES}" \
  --seed "${SEED}" \
  --model-dir "${MODEL_DIR}" \
  --output-dir "${OUT_DIR}"

python examples/compare_anti_jamming_2v2.py \
  --mode eval \
  --jammer fixed \
  --algo ddqn \
  --simu-times "${DDQN_SIMU_TIMES}" \
  --seed "${SEED}" \
  --model-dir "${MODEL_DIR}" \
  --output-dir "${OUT_DIR}"

echo "Step 3/3: Eval DQN/DDQN with random jammers"
python examples/compare_anti_jamming_2v2.py \
  --mode eval \
  --jammer random \
  --algo dqn \
  --simu-times "${DQN_SIMU_TIMES}" \
  --seed "${SEED}" \
  --model-dir "${MODEL_DIR}" \
  --output-dir "${OUT_DIR}"

python examples/compare_anti_jamming_2v2.py \
  --mode eval \
  --jammer random \
  --algo ddqn \
  --simu-times "${DDQN_SIMU_TIMES}" \
  --seed "${SEED}" \
  --model-dir "${MODEL_DIR}" \
  --output-dir "${OUT_DIR}"

echo "All experiments complete."
echo "Results:"
echo "  - ${OUT_DIR}"
