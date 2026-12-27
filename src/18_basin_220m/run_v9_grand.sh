#!/usr/bin/env bash
set -euo pipefail

RUN_NAME="${1:-basin_215m_v9_grand}"
STEPS="${2:-12000}"
BS_TOP="${3:-18}"
GRAD_ACCUM="${4:-6}"

ROOT="/workspace/Basin"
NVME="/tmp/basin215m"
RUN_DIR="$NVME/runs/$RUN_NAME"
BACKUP_DIR="/data/basin_215m_runs/$RUN_NAME"
INIT_CKPT="$NVME/init_v9_blend_70_20_10_sb35.pt"
VAL5_DIR="$NVME/val_add_v5"
REAL_DIR="$NVME/basin_220m_real"
SCM_DIR="$NVME/neon_scm_350k"
SYN_V2_DIR="$NVME/basin_215m_synth_v2"
KD_DIR="$NVME/basin_215m_kd_v9_grand"

mkdir -p "$RUN_DIR" "$BACKUP_DIR"

echo "=== [V9-GRAND] Starting $RUN_NAME (steps=$STEPS bs_top=$BS_TOP ga=$GRAD_ACCUM) at $(date -u) ==="

python3 "$ROOT/src/18_basin_220m/azure_sync_daemon.py" \
  --watch-dir "$RUN_DIR" --prefix "results/basin_215m/$RUN_NAME" \
  --root "$ROOT" --poll-seconds 30 --log-min-interval 600 \
  > "$RUN_DIR/azure_sync.log" 2>&1 &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true' EXIT

RESUME_FLAG=""
if [ -f "$RUN_DIR/latest.pt" ]; then
  RESUME_FLAG="--resume"
fi

python3 "$ROOT/src/18_basin_220m/train_220m.py" \
  --name "$RUN_NAME" --out-root "$NVME/runs" --backup-dir "$BACKUP_DIR" \
  --real-pool-dir "$REAL_DIR" --scm-pool-dir "$SCM_DIR" \
  --synth-v2-pool-dir "$SYN_V2_DIR" --kd-dir "$KD_DIR" --val4-dir "$VAL5_DIR" \
  --patch-size 16 --max-context-len 2048 --max-output-patches 0 \
  --use-logv-self-bias --self-bias-floor 0.05 --logv-bias-scale 0.50 \
  --use-dec-self-bias --dec-self-bias-init 3.5 --dec-sb-lr-mult 15.0 \
  --use-causal-conv-stem --use-multiscale-conv-stem \
  --use-last-patch-skip --use-local-boundary-head \
  --use-bidirectional-global --all-lengths \
  --init-from "$INIT_CKPT" --allow-partial-init $RESUME_FLAG \
  --steps "$STEPS" --warmup 400 --lr 4.5e-5 --min-lr 2.0e-6 \
  --lr-schedule wsd --decay-frac 0.50 --wd 0.05 --ema-decay 0.9990 \
  --bs-1920 "$BS_TOP" --grad-accum "$GRAD_ACCUM" \
  --precision bf16 --compile-mode default --grad-checkpoint --use-memmap \
  --kd-batch-prob 0.55 --kd-batch-prob-end 0.45 --kd-weight 0.52 \
  --kd-near-boost 0.15 --kd-per-sample-gate --kd-no-jac \
  --multi-scale-prob 0.0 \
  --real-share 0.38 --synth-v2-share 0.18 --machinery-share 0.12 --machinery-version 9 \
  --rough-share 0.08 --kernel-share 0.05 --scm-share 0.05 --switching-share 0.04 \
  --battery-cap-share 0.25 --dynamic-boost 0.0 \
  --distractor-prob 0.08 --decoupled-prob 0.06 --cov-tail-shock-prob 0.05 --zoh-prob 0.06 \
  --w-smooth-l1 0.10 --smooth-cap 2.8 --extrap-cap 3.5 --w-linear-mase 0.0 \
  --near-h-boost 0.10 --near16-weight 0.16 --pinball-jacobian 0.25 --rel-crps-mix 0.50 \
  --dual-cov-prob 0.24 --dual-cov-weight 0.32 \
  --eval-every 1500 --save-eval-snaps --log-every 250 \
  --target-origins-m 3.5 --workers 6 --seed 2099

echo "=== [V9-GRAND] Training done at $(date -u) | Running WiSE-FT Soup ==="
python3 "$ROOT/src/18_basin_220m/soup_220m.py" \
  --cool-dir "$RUN_DIR" --val5-dir "$VAL5_DIR" \
  --out-dir "$RUN_DIR" --backup-dir "$BACKUP_DIR" --tag "v9_grand"

SOUP_CKPT="$RUN_DIR/wise_soup.pt"
[ -f "$SOUP_CKPT" ] || SOUP_CKPT="$RUN_DIR/best_val4.pt"

echo "=== [V9-GRAND] Running Stage-3 SurgicalCopyTrend + SafeQ Calibration ==="
python3 "$ROOT/src/18_basin_220m/calibrate_head_220m.py" \
  --ckpt "$SOUP_CKPT" --out-dir "$RUN_DIR" --backup-dir "$BACKUP_DIR" \
  --real-pool-dir "$REAL_DIR" --scm-pool-dir "$SCM_DIR" --val4-dir "$VAL5_DIR" \
  --steps 2400 --eval-every 400 --lr 3.0e-4 --wd 0.02 --w-linear-mase 0.0 --workers 6 --use-memmap --seed 209

kill "$SYNC_PID" 2>/dev/null || true
wait "$SYNC_PID" 2>/dev/null || true
python3 "$ROOT/src/18_basin_220m/azure_sync_daemon.py" \
  --watch-dir "$RUN_DIR" --prefix "results/basin_215m/$RUN_NAME" \
  --root "$ROOT" --once

echo "V9_GRAND_DONE $(date -u)" > "$RUN_DIR/PIPELINE_DONE"
cp "$RUN_DIR/PIPELINE_DONE" "$BACKUP_DIR/PIPELINE_DONE"
echo "=== [V9-GRAND] ALL COMPLETE at $(date -u) ==="
