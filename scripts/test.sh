#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
"${PYTHON:-python}" eval.py --config "${CONFIG:-configs/omnirseg.yaml}" \
  --checkpoint "${CHECKPOINT:-weights/best.pth}" --tests all "$@"
