$ErrorActionPreference = 'Stop'
$Python = 'C:\Users\10263\anaconda3\envs\nafnet\python.exe'
$Script = Join-Path $PSScriptRoot 'scripts\train_global_curve.py'
$LogDir = Join-Path $PSScriptRoot 'logs'
$Log = Join-Path $LogDir 'train_console.log'
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
& $Python -u $Script --resume 2>&1 | Tee-Object -FilePath $Log -Append
$Code = $LASTEXITCODE
if ($Code -ne 0) {
    throw "Resume training failed with exit code $Code. Full Python output: $Log"
}
