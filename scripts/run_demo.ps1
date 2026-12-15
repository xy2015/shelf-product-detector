# Generate the demo shelf, validate the SKU library and run detection (PowerShell).
#   pwsh -File scripts\run_demo.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1
$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")

$python = $env:PYTHON
if (-not $python) { $python = "python" }

& $python -m shelf_detector demo --out examples
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $python -m shelf_detector validate --sku-dir examples/references
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $python -m shelf_detector detect --image examples/shelf.jpg --sku-dir examples/references --out-dir examples/output
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Annotated image: examples\output\annotated.jpg"
Write-Host "Reports:         examples\output\report.json, examples\output\report.csv"