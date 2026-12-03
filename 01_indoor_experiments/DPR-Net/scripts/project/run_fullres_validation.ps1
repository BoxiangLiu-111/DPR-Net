$ErrorActionPreference = 'Stop'
$Python = 'C:\Users\10263\anaconda3\envs\nafnet\python.exe'
$Script = Join-Path $PSScriptRoot 'scripts\validate_fullres.py'
& $Python $Script
if ($LASTEXITCODE -ne 0) { throw "Full-resolution validation failed with exit code $LASTEXITCODE" }
