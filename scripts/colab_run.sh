#!/usr/bin/env bash
# Usage: [TAG=name] bash scripts/colab_run.sh <run-name> [extra args for src.run]  (TAG names the tarball, default = run name)
set -euo pipefail
RUN="$1"; shift
TAG="${TAG:-$RUN}"
python -m src.run --config configs/default.yaml --run-name "$RUN" "$@"
python -m src.analyze --run "results/$RUN"
tar czf "/content/${TAG}.tgz" "results/$RUN"
echo "wrote /content/${TAG}.tgz"
