@echo off
REM ==============================================================================
REM GPUHive Studio Desktop - Windows One-Click Launcher
REM ==============================================================================
setlocal EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%.."
set "WORKSPACE_ROOT=%CD%"
cd /d "%SCRIPT_DIR%"

if exist "%WORKSPACE_ROOT%\.venv\Scripts\activate.bat" (
    call "%WORKSPACE_ROOT%\.venv\Scripts\activate.bat"
)

set "PYTHONPATH=%WORKSPACE_ROOT%\gpuhive-rl\src;%WORKSPACE_ROOT%\gpuhive-runtime\src;%SCRIPT_DIR%;%PYTHONPATH%"

where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    where py >nul 2>&1
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Python not found in PATH. Please install Python 3.10+ from python.org
        pause
        exit /b 1
    ) else (
        set "PY_CMD=py -3"
    )
) else (
    set "PY_CMD=python"
)

echo [*] Launching GPUHive Studio Desktop Application on Windows...
%PY_CMD% "%SCRIPT_DIR%run_studio.py" --workspace "%WORKSPACE_ROOT%" %*

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Studio closed with exit code %ERRORLEVEL%.
    pause
)
