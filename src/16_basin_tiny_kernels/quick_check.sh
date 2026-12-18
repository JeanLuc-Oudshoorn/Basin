#!/usr/bin/env bash
# The checks that ran before every commit of the Triton module (about 4 minutes on the RTX 5070): parity (single and batched),
# whole-model fuzz, head fuzz, and the unit / stage tests of triton_unit.py. Prints one QUICK PASS / QUICK FAIL line.
#
#     bash src/16_basin_tiny_kernels/quick_check.sh [fuzz_n] [seed] [module]
#
# Run it from a shell where `python` is the environment with torch, triton and a CUDA GPU (WSL2 here), after `git add`ing nothing:
# it checks the working tree.
cd "$(dirname "$0")/../.." || exit 2
S=src/16_basin_tiny_kernels
M=${3:-$S/basin_tiny_triton.py}
N=${1:-300}
SEED=${2:-5}
fail=0

out=$(python -W ignore $S/parity.py --device cuda --module "$M" --batched 2>&1)
echo "$out" | grep -E "bit-identical|PARITY" | tail -3
echo "$out" | grep -q "PARITY PASS" || { echo "FAIL: parity"; echo "$out" | tail -8; fail=1; }

out=$(python -W ignore $S/fuzz.py --device cuda --module "$M" --n "$N" --seed "$SEED" 2>&1)
echo "$out" | grep -E "^fuzz" | tail -1
echo "$out" | grep -qE "fuzz on cuda: ([0-9]+) of \1 identical, 0 mismatches, 0 behaviour" || { echo "FAIL: fuzz"; echo "$out" | tail -8; fail=1; }

out=$(python -W ignore $S/head_fuzz.py --device cuda --module "$M" --final-only --n 1200 --seed "$SEED" 2>&1)
echo "$out" | grep -E "^head fuzz" | tail -1
echo "$out" | grep -qE "random head calls identical in all [0-9]+ compared tensors, 0 differ" || { echo "FAIL: head fuzz"; echo "$out" | tail -6; fail=1; }

out=$(python -W ignore $S/triton_unit.py lsum block trends stage:_compute_cov_coupling stage:_readout_all stage:_readout_shared \
    stage:_prep_readout_cache stage:model._compute_causal_patch_features stage:forward decode decode_fuzz prelude block_fuzz \
    features_fuzz --n 30 2>&1)
echo "$out" | grep -E "bit-identical" | tail -14
# every result line reads "... A of B ... bit-identical": A must equal B
bad=$(echo "$out" | grep -E "bit-identical" | awk '{ for (i = 1; i <= NF; i++) if ($i == "of") { a = $(i-1); b = $(i+1); if (a != b) print "x" } }' | wc -l)
n_ok=$(echo "$out" | grep -cE "bit-identical")
if [ "$bad" != "0" ] || [ "$n_ok" -lt 14 ]; then
    echo "FAIL: unit/stage tests ($n_ok result lines, $bad unequal)"; echo "$out" | tail -12; fail=1
fi

if [ $fail = 0 ]; then echo "QUICK PASS"; else echo "QUICK FAIL"; fi
exit $fail
