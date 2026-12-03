$ErrorActionPreference = 'Stop'
$Python = 'C:\Users\10263\anaconda3\envs\nafnet\python.exe'
$Script = Join-Path $PSScriptRoot 'scripts\evaluate_six_metrics.py'
& $Python $Script
if ($LASTEXITCODE -ne 0) { throw "Six-metric evaluation failed with exit code $LASTEXITCODE" }
