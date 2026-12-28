#!/usr/bin/env bash
# Resumable driver of the latency study (stage 20): runs every configuration of latency_all.py, one process each, the
# fastest first, and skips the ones whose JSON is already in results/latency_study/. Run it in WSL2, nothing else running.
#
#   bash src/20_latency_study/run_all.sh                       # every configuration
#   bash src/20_latency_study/run_all.sh --device cuda         # the GPU configurations only (--device cpu: the CPU ones)
#   bash src/20_latency_study/run_all.sh --only 'chronos3|simons' --skip 'compile'
#   bash src/20_latency_study/run_all.sh --dry-run             # what would run, in order, and what is done
#   bash src/20_latency_study/run_all.sh --force               # run again the configurations that are done
#   bash src/20_latency_study/run_all.sh --no-quiet-check      # do not wait for a quiet machine
#
# Per configuration it writes <id>.json (finished runs only), <id>.npz (time of every call, the quantiles) and <id>.log
# to results/latency_study/, and appends to run_all.log there. A configuration that fails is logged (<id>.failed) and
# the next one runs; start the script again to retry the failed ones. Ctrl-C is safe: a JSON is written only when
# its run is over. Stop it between two configurations with `touch results/latency_study/STOP`.
#
# The two virtual environments (override with VENV_DEFAULT / VENV_T214):
#   default  ~/projects/basin-runtime/.venv-wsl     torch 2.12.0+cu130, triton 3.7.0, every model package
#   t214     ~/projects/basin-torch214/.venv        torch 2.14.1+cu130, triton 3.8.0, only chronos-forecasting
#
# Before each configuration it waits (at most QUIET_WAIT_MINUTES, default 20) until the GPU shows under 10 % load (GPU
# configurations) and the Windows host under 30 % CPU load; after that it runs anyway and the JSON says what the machine
# was doing (machine_state_start / machine_state_end).
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${LATENCY_OUT:-$ROOT/results/latency_study}"
VENV_DEFAULT="${VENV_DEFAULT:-$HOME/projects/basin-runtime/.venv-wsl}"
VENV_T214="${VENV_T214:-$HOME/projects/basin-torch214/.venv}"
QUIET_WAIT_MINUTES="${QUIET_WAIT_MINUTES:-20}"

# LIMITS="id=N,id=N": time only N evenly spaced cases of these configurations (for the slowest GPU ones), e.g.
#   LIMITS="chronos3_base__gpu_plain=1000,tsfm1_224m__gpu_plain=1000" bash src/20_latency_study/run_all.sh
declare -A LIM
IFS=',' read -ra _pairs <<< "${LIMITS:-}"
for _p in "${_pairs[@]}"; do [ -n "$_p" ] && LIM["${_p%%=*}"]="${_p#*=}"; done

DEVICE="all"
ONLY=""
SKIP=""
DRY=0
FORCE=0
QUIET=1
while [ $# -gt 0 ]; do
  case "$1" in
    --device) DEVICE="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --skip) SKIP="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --force) FORCE=1; shift ;;
    --no-quiet-check) QUIET=0; shift ;;
    -h|--help) sed -n '2,24p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option $1 (see --help)"; exit 2 ;;
  esac
done
case "$DEVICE" in gpu) DEVICE=cuda ;; esac

mkdir -p "$OUT"
LOG="$OUT/run_all.log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

if [ ! -f "$VENV_DEFAULT/bin/activate" ]; then echo "no virtual environment at $VENV_DEFAULT (run this in WSL2)"; exit 1; fi
if [ "$DRY" = 0 ]; then
  exec 9>"$OUT/.run_all.lock"
  flock -n 9 || { echo "another run_all.sh is running (lock $OUT/.run_all.lock)"; exit 1; }
fi

# the configurations, from the registry of latency_all.py (fastest first)
# shellcheck disable=SC1091
source "$VENV_DEFAULT/bin/activate"
mapfile -t ROWS < <(python -W ignore "$HERE/latency_all.py" --list --format tsv --device "$DEVICE")
deactivate

gpu_load() {  # highest GPU utilisation over 5 samples, in percent
  local worst=0 u
  for _ in 1 2 3 4 5; do
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
    [ "${u:-0}" -gt "$worst" ] 2>/dev/null && worst=$u
    sleep 0.4
  done
  echo "$worst"
}
host_load() {  # CPU load of the Windows host in percent (empty when it cannot be read)
  powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average" 2>/dev/null | tr -d ' \r\n'
}
wait_quiet() {  # $1 = device of the next configuration
  [ "$QUIET" = 1 ] || return 0
  local waited=0 gpu host busy
  while :; do
    busy=""
    gpu=0
    [ "$1" = cuda ] && gpu=$(gpu_load)
    host=$(host_load)
    [ "$gpu" -gt 10 ] 2>/dev/null && busy="GPU at ${gpu} %"
    [ -n "$host" ] && [ "$host" -gt 30 ] 2>/dev/null && busy="$busy host CPU at ${host} %"
    [ -z "$busy" ] && return 0
    if [ "$waited" -ge "$((QUIET_WAIT_MINUTES * 60))" ]; then
      say "  machine not quiet after ${QUIET_WAIT_MINUTES} min ($busy): running anyway"
      return 0
    fi
    say "  waiting for a quiet machine ($busy)"
    sleep 30
    waited=$((waited + 30))
  done
}

todo=0
done_count=0
failed=()
say "=== run_all.sh: ${#ROWS[@]} configurations (device $DEVICE), output $OUT"
for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r id venv device cases est threads role model name <<<"$row"
  if [ -n "$ONLY" ] && ! [[ "$id" =~ $ONLY ]]; then continue; fi
  if [ -n "$SKIP" ] && [[ "$id" =~ $SKIP ]]; then continue; fi
  if [ -f "$OUT/$id.json" ] && [ "$FORCE" = 0 ]; then
    done_count=$((done_count + 1))
    [ "$DRY" = 1 ] && echo "done     $id"
    continue
  fi
  todo=$((todo + 1))
  if [ "$DRY" = 1 ]; then
    printf 'to run   %-36s venv %-8s %-5s cases %-5s about %s s\n' "$id" "$venv" "$device" "$cases" "$est"
    continue
  fi
  if [ -f "$OUT/STOP" ]; then say "STOP file found: stopping before $id"; break; fi
  case "$venv" in t214) activate="$VENV_T214/bin/activate" ;; *) activate="$VENV_DEFAULT/bin/activate" ;; esac
  wait_quiet "$device"
  say "--- $id  (venv $venv, $device, $cases cases, $threads threads, about $est s)"
  started=$SECONDS
  (
    # shellcheck disable=SC1090
    source "$activate"
    export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" PYTHONUNBUFFERED=1
    export PYTHONDONTWRITEBYTECODE=1
    [ "$device" = cpu ] && export CUDA_VISIBLE_DEVICES=  # a CPU run must not touch (or create a context on) the GPU
    cd "$ROOT"
    exec python -W ignore "$HERE/latency_all.py" --model "$model" --device "$device" --config "$name" --out "$OUT/$id.json" ${LIM[$id]:+--limit "${LIM[$id]}"}
  ) > "$OUT/$id.log" 2>&1
  code=$?
  if [ "$code" = 0 ] && [ -f "$OUT/$id.json" ]; then
    rm -f "$OUT/$id.failed"
    say "    done in $((SECONDS - started)) s: $(grep -a -h ' median ' "$OUT/$id.log" | tail -1)"
  else
    failed+=("$id")
    { echo "exit code $code"; tr '\r' '\n' < "$OUT/$id.log" | grep -a -v 'Loading weights' | tail -n 25; } > "$OUT/$id.failed"
    say "    FAILED ($code) after $((SECONDS - started)) s, see $OUT/$id.failed"
  fi
done

if [ "$DRY" = 1 ]; then
  echo "$todo to run, $done_count done"
  exit 0
fi
say "=== finished: $todo run, $done_count already done, ${#failed[@]} failed ${failed[*]:-}"
# shellcheck disable=SC1091
source "$VENV_DEFAULT/bin/activate"
python -W ignore "$HERE/latency_all.py" --summary --dir "$OUT" | tee "$OUT/summary.txt"
