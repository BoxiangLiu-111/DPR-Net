$ErrorActionPreference = 'Stop'
$Python = 'C:\Users\10263\anaconda3\envs\nafnet\python.exe'
$AuditScript = Join-Path $PSScriptRoot 'scripts\audit_data.py'
$BuildScript = Join-Path $PSScriptRoot 'scripts\build_proxy_data.py'
& $Python $AuditScript
if ($LASTEXITCODE -ne 0) { throw "Source audit failed with exit code $LASTEXITCODE" }
& $Python $BuildScript
if ($LASTEXITCODE -ne 0) { throw "Proxy build failed with exit code $LASTEXITCODE" }
