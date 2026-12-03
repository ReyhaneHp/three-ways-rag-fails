#!/usr/bin/env bash
# Usage: bash scripts/mac_run.sh START END RUN_NAME   (Paper 1 conditions on MLX, questions START..END)
set -euo pipefail
caffeinate -i python -m src.run --backend mlx --conditions B C G_all --n-trap 0 --q-range "$1" "$2" --run-name "$3"
python -m src.analyze --run "results/$3"
