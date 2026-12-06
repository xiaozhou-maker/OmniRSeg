#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
"$PYTHON" -m torch.distributed.run --standalone \
  --nproc_per_node="${NPROC_PER_NODE:-4}" train.py \
  --config "${CONFIG:-configs/omnirseg.yaml}" --modality omni --disable-swanlab "$@"
