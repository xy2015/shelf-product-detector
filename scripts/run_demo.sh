#!/usr/bin/env bash
# Generate the demo shelf, validate the SKU library and run detection.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"

"$PYTHON" -m shelf_detector demo --out examples
"$PYTHON" -m shelf_detector validate --sku-dir examples/references
"$PYTHON" -m shelf_detector detect \
  --image examples/shelf.jpg \
  --sku-dir examples/references \
  --out-dir examples/output

echo "Annotated image: examples/output/annotated.jpg"
echo "Reports:         examples/output/report.json, examples/output/report.csv"