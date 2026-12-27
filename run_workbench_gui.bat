@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"

if exist "%SCRIPT_DIR%\脑电标准化处理工作台.exe" (
    start "" "%SCRIPT_DIR%\脑电标准化处理工作台.exe"
    exit /b 0
)

if exist "%SCRIPT_DIR%\.venv\Scripts\pythonw.exe" (
    start "" "%SCRIPT_DIR%\.venv\Scripts\pythonw.exe" "%SCRIPT_DIR%\scripts\eeg_workbench_gui.py"
    exit /b 0
)

call "%SCRIPT_DIR%\run_eeg_pipeline.bat" --help >nul 2>nul
if exist "%SCRIPT_DIR%\.venv\Scripts\python.exe" (
    "%SCRIPT_DIR%\.venv\Scripts\python.exe" "%SCRIPT_DIR%\scripts\eeg_workbench_gui.py"
) else (
    echo [提示] 未检测到内置 EXE 或本地 .venv 环境！
    pause
)
endlocal
