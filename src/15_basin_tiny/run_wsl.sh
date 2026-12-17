#!/usr/bin/env bash
set -euo pipefail
source ~/projects/basin-runtime/.venv-wsl/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "/mnt/e/PyCharm/PyCharm Community Edition 2022.2.3/Projects/Basin"
exec python "$@"
