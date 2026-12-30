#!/usr/bin/env bash
# Stage 1: From-scratch training of Basin-Tiny (29.83M) + WiSE-FT soup + Stage-3 head calibration.
set -euo pipefail

RUN_NAME="${1:-basin_tiny_stage1}"
STEPS="${2:-60000}"
EVAL_EVERY="${3:-4000}"
OUT_ROOT="${OUT_ROOT:-results/basin_tiny}"
KD_DIR="${KD_DIR:-data/02_processed/basin_tiny_kd_grand}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$OUT_ROOT/$RUN_NAME"
REAL_DIR="${REAL_DIR:-$REPO/data/02_processed/basin_220m_real}"
SCM_DIR="${SCM_DIR:-$REPO/data/02_processed/basin_215m_scm350k}"
SYN_V2_DIR="${SYN_V2_DIR:-$REPO/data/02_processed/basin_215m_synth_v2}"
VAL5_DIR="${VAL5_DIR:-$REPO/data/05_benchmarks/val_add_v5}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$RUN_DIR"
cd "$REPO"

RESUME_FLAG=""
if [ -f "$RUN_DIR/latest.pt" ]; then
  RESUME_FLAG="--resume"
fi

python src/18_basin_220m/train_220m.py \
  --name "$RUN_NAME" --out-root "$OUT_ROOT" \
  --real-pool-dir "$REAL_DIR" --scm-pool-dir "$SCM_DIR" \
  --synth-v2-pool-dir "$SYN_V2_DIR" --kd-dir "$KD_DIR" --val4-dir "$VAL5_DIR" \
  --d-model 384 --num-heads 6 --d-ff 992 --num-layers 12 --group-every 2 \
  --patch-size 16 --max-context-len 2048 --max-output-patches 0 \
  --use-logv-self-bias --self-bias-floor 0.05 --logv-bias-scale 0.50 \
  --use-dec-self-bias --dec-self-bias-init 3.5 --dec-sb-lr-mult 2.0 \
  --use-causal-conv-stem --use-multiscale-conv-stem \
  --use-last-patch-skip --use-local-boundary-head \
  --use-bidirectional-global --all-lengths \
  --steps "$STEPS" --warmup 1000 --lr 7.0e-4 --min-lr 1.5e-5 \
  --lr-schedule wsd --decay-frac 0.35 --wd 0.05 --ema-decay 0.9992 \
  --bs-1920 16 --grad-accum 4 \
  --precision bf16 --compile-mode default --use-memmap \
  --kd-batch-prob 0.50 --kd-batch-prob-end 0.38 --kd-weight 0.52 \
  --kd-near-boost 0.15 --kd-per-sample-gate --kd-no-jac \
  --multi-scale-prob 0.0 \
  --real-share 0.38 --synth-v2-share 0.18 --machinery-share 0.12 --machinery-version 9 \
  --rough-share 0.08 --kernel-share 0.05 --scm-share 0.05 --switching-share 0.04 \
  --battery-cap-share 0.25 --dynamic-boost 0.0 \
  --distractor-prob 0.08 --decoupled-prob 0.06 --cov-tail-shock-prob 0.05 --zoh-prob 0.06 \
  --w-smooth-l1 0.10 --smooth-cap 2.8 --extrap-cap 3.5 --w-linear-mase 0.0 \
  --near-h-boost 0.10 --near16-weight 0.16 --pinball-jacobian 0.25 --rel-crps-mix 0.50 \
  --dual-cov-prob 0.22 --dual-cov-weight 0.32 \
  --eval-every "$EVAL_EVERY" --save-eval-snaps --log-every 250 \
  --target-origins-m 12.0 --workers 8 --seed 2029 $RESUME_FLAG

python src/18_basin_220m/soup_220m.py \
  --cool-dir "$RUN_DIR" --val5-dir "$VAL5_DIR" \
  --out-dir "$RUN_DIR" --tag "basin_tiny_stage1"

SOUP_CKPT="$RUN_DIR/wise_soup.pt"
[ -f "$SOUP_CKPT" ] || SOUP_CKPT="$RUN_DIR/best_val4.pt"

python src/18_basin_220m/calibrate_head_220m.py \
  --ckpt "$SOUP_CKPT" --out-dir "$RUN_DIR" \
  --real-pool-dir "$REAL_DIR" --scm-pool-dir "$SCM_DIR" --val4-dir "$VAL5_DIR" \
  --steps 2400 --eval-every 400 --lr 3.0e-4 --wd 0.02 --w-linear-mase 0.0 --workers 6 --use-memmap --seed 209
