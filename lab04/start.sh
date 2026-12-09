#!/usr/bin/env bash
# Pełny pipeline lab04 (dane → kolejka na 2 GPU → raport).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ARCH_MARKER="${ROOT}/checkpoints/.arch_llama_v1"
OLD_DIR="${ROOT}/results/_old_sysmem_spill"

py() {
  if [[ -x build/venv/bin/python ]]; then
    exec build/venv/bin/python "$@"
  fi
  exec uv run python "$@"
}

run_py() {
  if [[ -x build/venv/bin/python ]]; then
    build/venv/bin/python "$@"
  else
    uv run python "$@"
  fi
}

archive_stale_results() {
  if [[ -f "${ARCH_MARKER}" ]]; then
    return 0
  fi
  mkdir -p "${OLD_DIR}"
  rm -f checkpoints/init_seed42.pt results/.checks_ok
  rm -f results/max_bs.json
  rm -rf results/memprof
  for name in tf32-max bf16-b0 smoke-tf32 smoke-bf16 smoke-flash smoke-gc smoke-win; do
    if [[ -e "results/${name}" ]]; then
      mv "results/${name}" "${OLD_DIR}/" 2>/dev/null || true
    fi
  done
  touch "${ARCH_MARKER}"
  echo "=== Zarchiwizowano stare wyniki → ${OLD_DIR} ==="
}

archive_stale_results

if [[ ! -f data/bins/meta.json ]]; then
  echo "=== [1/7] dane WikiText-103 + GPT-2 ==="
  run_py src/data.py
else
  echo "=== [1/7] dane — pominięto (meta.json) ==="
fi

if [[ ! -f checkpoints/init_seed42.pt ]]; then
  echo "=== [2/7] init checkpoint ==="
  run_py src/save_init.py
else
  echo "=== [2/7] init — pominięto ==="
fi

if [[ ! -f results/.checks_ok ]]; then
  echo "=== [3/7] testy + smoke ==="
  run_py src/checks.py && touch results/.checks_ok
else
  echo "=== [3/7] checks — pominięto ==="
fi

if [[ ! -f results/max_bs.json ]]; then
  echo "=== [4/7] max batch (GPU0) ==="
  run_py src/find_max_bs.py --gpu 0
else
  echo "=== [4/7] max_bs — pominięto ==="
fi

if [[ ! -f results/memprof/phase_peaks.json ]]; then
  echo "=== [5/7] profil pamięci (GPU0) ==="
  run_py src/memprof.py --gpu 0
else
  echo "=== [5/7] memprof — pominięto ==="
fi

echo "=== [6/7] kolejka treningu (2 GPU, subprocess / run) ==="
run_py src/train_queue.py --gpu 0 &
PID0=$!
run_py src/train_queue.py --gpu 1 &
PID1=$!
wait "${PID0}" "${PID1}"

echo "=== [7/7] dodatki + raport ==="
run_py src/extras.py
run_py src/report.py
./report/build.sh

echo "=== GOTOWE ==="