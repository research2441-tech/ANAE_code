#!/usr/bin/env bash
# Usage: bash run_all.sh DATA_DIR OUT_DIR FIG_DIR
# DATA_DIR holds train/, dev/ (MIND-small) and mini/ (all-MiniLM-L6-v2).
set -euo pipefail
cd "$(dirname "$0")"
D=$(realpath "$1"); mkdir -p "$2" "$3"; O=$(realpath "$2"); F=$(realpath "$3"); export ANAE_OUT="$O"
python3 prep.py "$D" "$O"
for s in 1 2 3; do for b in nrms naml lstur; do python3 base.py "$O" $b $s; done; done
python3 pack.py "$O"
for s in 1 2 3; do for b in nrms naml lstur; do python3 main_exp.py $b $s; python3 ablate.py $b $s; done; done
python3 budget.py
for b in nrms naml lstur; do python3 labels.py $b; done
python3 listlen.py
for b in nrms naml; do python3 loop.py $b 1000; done
python3 latency.py
python3 example.py nrms
python3 analyse.py
python3 fig_arch.py "$F"
python3 figs.py "$O" "$F"
