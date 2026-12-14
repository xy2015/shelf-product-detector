#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python3 -m shelf_detector.cli generate-demo --out examples
python3 -m shelf_detector.cli detect \
  --image examples/shelf.jpg \
  --sku-dir examples/references \
  --out-dir examples/output
