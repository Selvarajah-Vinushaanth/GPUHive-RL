<#
.SYNOPSIS
    GPUHive Studio Desktop - Windows PowerShell One-Click Launcher
.DESCRIPTION
    Launches the GPUHive Studio Desktop application on Windows.
#>

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkspaceRoot = (Get-Item "$ScriptDir\..").FullName

# Activate virtualenv if present
$VenvActivate = "$WorkspaceRoot\.venv\Scripts\Activate.ps1"
if (Test-Path $VenvActivate) {
    & $VenvActivate
}

# Configure PYTHONPATH
$env:PYTHONPATH = "$WorkspaceRoot\gpuhive-rl\src;$WorkspaceRoot\gpuhive-runtime\src;$ScriptDir;" + $env:PYTHONPATH

# Detect Python executable
$PythonBin = Get-Command python -ErrorAction SilentlyContinue
if (-not $PythonBin) {
    $PythonBin = Get-Command py -ErrorAction SilentlyContinue
}

if (-not $PythonBin) {
    Write-Host "[ERROR] Python 3 not found in PATH. Please install Python 3.10+ from python.org" -ForegroundColor Red
    Read-Host "Press Enter to exit..."
    exit 1
}

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "       GPUHive Studio Desktop - Windows PowerShell Launcher       " -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "[*] Launching GPUHive Studio Desktop Application..." -ForegroundColor Green

& $PythonBin.Source "$ScriptDir\run_studio.py" --workspace "$WorkspaceRoot" @args
