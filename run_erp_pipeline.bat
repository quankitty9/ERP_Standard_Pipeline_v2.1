@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

:: ==============================================================================
:: ⚡ 正念戒烟双选择 Oddball ERP 标准化 QC、双流 ICA 预处理与特征管线 (Windows 一键脚本)
:: ------------------------------------------------------------------------------
:: 提示：如果您拿到了【免安装离线 EXE 版】，请直接双击 `脑电标准化处理工作台.exe`！
:: 常用命令 (在 Positron 终端 / PowerShell / CMD 中运行):
::   .\run_erp_pipeline.bat --with-rseeg --open-report        (🐟 一鱼两吃：同时跑完 ERP + rsEEG！)
::   .\run_erp_pipeline.bat --open-report                     (自动处理全部 ERP 批次并打开报告)
::   .\run_erp_pipeline.bat --review                          (弹出滚动波形与 ICA 窗口复核警示数据)
::   .\run_erp_pipeline.bat --analyze-only                    (秒级重算 P200/N200/P300/LPP 与时频特征)
:: ==============================================================================

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
set "VENV_DIR=%SCRIPT_DIR%\.venv"
set "MPLCONFIGDIR=%SCRIPT_DIR%\.mplconfig"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

if not exist "%MPLCONFIGDIR%" mkdir "%MPLCONFIGDIR%"
if not exist "%SCRIPT_DIR%\data" mkdir "%SCRIPT_DIR%\data"
if not exist "%SCRIPT_DIR%\reports" mkdir "%SCRIPT_DIR%\reports"
if not exist "%SCRIPT_DIR%\preprocessed" mkdir "%SCRIPT_DIR%\preprocessed"

if exist "%SCRIPT_DIR%\脑电标准化处理工作台.exe" (
    set "FROZEN_EXE=%SCRIPT_DIR%\脑电标准化处理工作台.exe"
) else (
    set "FROZEN_EXE="
)

if defined FROZEN_EXE goto parse_args_init

:: 1. 自动检测或创建本地 .venv 虚拟环境 (避开微软商店空壳 python.exe，失败自动回退官方源)
if exist "%VENV_DIR%\Scripts\python.exe" (
    set "PYTHON_BIN=%VENV_DIR%\Scripts\python.exe"
) else (
    echo [环境初始化] 首次运行，正在为您自动创建本地 .venv Python 环境...
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
    if !errorlevel! equ 0 (
        py -3 -m venv "%VENV_DIR%"
    ) else (
        python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
        if !errorlevel! equ 0 (
            python -m venv "%VENV_DIR%"
        ) else (
            echo.
            echo [错误] 电脑尚未安装基础 Python 3.10~3.12 环境！
            echo 💡 建议直接使用课题组打包好的【免安装离线 EXE 工作台版本】（无需装 Python，解压即用）；
            echo 👉 或前往 https://www.python.org/downloads/ 安装 Python 3.11/3.12（勾选底部 "Add python.exe to PATH"）。
            goto exit_error
        )
    )
    if not exist "%VENV_DIR%\Scripts\python.exe" (
        echo [错误] 本地 .venv 虚拟环境创建失败，请检查磁盘权限或使用免安装离线 EXE 版本！
        goto exit_error
    )
    set "PYTHON_BIN=%VENV_DIR%\Scripts\python.exe"
    echo [环境初始化] 正在自动安装 MNE-Python 脑电工具包（首次约需 2~4 分钟，请保持联网）...
    "%PYTHON_BIN%" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple || "%PYTHON_BIN%" -m pip install --upgrade pip
    "%PYTHON_BIN%" -m pip install -r "%SCRIPT_DIR%\requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple || "%PYTHON_BIN%" -m pip install -r "%SCRIPT_DIR%\requirements.txt"
)

:: 自愈检查：若上次首次安装中途断网导致缺包，自动补齐
"%PYTHON_BIN%" -c "import mne, picard, mne_icalabel" >nul 2>nul
if !errorlevel! neq 0 (
    echo [依赖自愈] 检测到虚拟环境上次安装未完成，正在自动补齐依赖包...
    "%PYTHON_BIN%" -m pip install -r "%SCRIPT_DIR%\requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple || "%PYTHON_BIN%" -m pip install -r "%SCRIPT_DIR%\requirements.txt"
    if !errorlevel! neq 0 (
        echo [错误] 依赖包安装失败，请检查网络连接或改用免安装离线 EXE 版本！
        goto exit_error
    )
)

:parse_args_init
set "MODE=pipeline"
set "OPEN_REPORT=0"
set "SKIP_ANALYSIS=0"
set "IS_QC_ONLY=0"
set "EXTRACT_RS_ONLY=0"
set "WITH_RSEEG=0"
set "BATCH_FILTER="
set "CUSTOM_REPORT_DIR="
set "REVIEW_TARGET="
set "PASS_ARGS="
set "ANALYZE_ARGS="
set "RELAY_DIR_ARGS="

:parse_loop
if "%~1"=="" goto after_parse
if /i "%~1"=="--open-report" (
    set "OPEN_REPORT=1"
    shift
    goto parse_loop
)
if /i "%~1"=="--with-rseeg" (
    set "WITH_RSEEG=1"
    set "PASS_ARGS=!PASS_ARGS! --extract-rs"
    shift
    goto parse_loop
)
if /i "%~1"=="--dual-mode" (
    set "WITH_RSEEG=1"
    set "PASS_ARGS=!PASS_ARGS! --extract-rs"
    shift
    goto parse_loop
)
if /i "%~1"=="--extract-rs" (
    set "PASS_ARGS=!PASS_ARGS! --extract-rs"
    shift
    goto parse_loop
)
if /i "%~1"=="--extract-rs-only" (
    set "EXTRACT_RS_ONLY=1"
    set "PASS_ARGS=!PASS_ARGS! --extract-rs-only"
    shift
    goto parse_loop
)
if /i "%~1"=="--analyze-only" (
    set "MODE=analyze_only"
    shift
    goto parse_loop
)
if /i "%~1"=="--skip-analysis" (
    set "SKIP_ANALYSIS=1"
    shift
    goto parse_loop
)
if /i "%~1"=="--qc-only" (
    set "IS_QC_ONLY=1"
    set "PASS_ARGS=!PASS_ARGS! --qc-only"
    shift
    goto parse_loop
)
if /i "%~1"=="--review" (
    set "MODE=review"
    shift
    if not "%~1"=="" (
        set "NEXT_ARG=%~1"
        if not "!NEXT_ARG:~0,2!"=="--" (
            set "REVIEW_TARGET=%~1"
            shift
        )
    )
    goto parse_loop
)
if /i "%~1"=="--batch" (
    set "BATCH_FILTER=%~2"
    set "PASS_ARGS=!PASS_ARGS! --batch "%~2""
    set "ANALYZE_ARGS=!ANALYZE_ARGS! --batch "%~2""
    shift
    shift
    goto parse_loop
)
if /i "%~1"=="--report-dir" (
    set "CUSTOM_REPORT_DIR=%~2"
    set "PASS_ARGS=!PASS_ARGS! --report-dir "%~2""
    set "ANALYZE_ARGS=!ANALYZE_ARGS! --report-dir "%~2""
    set "RELAY_DIR_ARGS=!RELAY_DIR_ARGS! --report-dir "%~2""
    shift
    shift
    goto parse_loop
)
if /i "%~1"=="--preproc-dir" (
    set "PASS_ARGS=!PASS_ARGS! --preproc-dir "%~2""
    set "ANALYZE_ARGS=!ANALYZE_ARGS! --preproc-dir "%~2""
    set "RELAY_DIR_ARGS=!RELAY_DIR_ARGS! --preproc-dir "%~2""
    shift
    shift
    goto parse_loop
)
if /i "%~1"=="--input-dir" (
    set "PASS_ARGS=!PASS_ARGS! --input-dir "%~2""
    set "RELAY_DIR_ARGS=!RELAY_DIR_ARGS! --input-dir "%~2""
    shift
    shift
    goto parse_loop
)
set "PASS_ARGS=!PASS_ARGS! "%~1""
shift
goto parse_loop

:after_parse
if "%MODE%"=="review" (
    echo 🔍 正在启动 ERP 交互式人工复核窗口...
    if defined FROZEN_EXE (
        if defined REVIEW_TARGET (
            "%FROZEN_EXE%" --run-cli review_flagged_eeg --erp --target "%REVIEW_TARGET%" !PASS_ARGS!
        ) else (
            "%FROZEN_EXE%" --run-cli review_flagged_eeg --erp !PASS_ARGS!
        )
    ) else (
        if defined REVIEW_TARGET (
            "%PYTHON_BIN%" "%SCRIPT_DIR%\scripts\review_flagged_eeg.py" --erp --target "%REVIEW_TARGET%" !PASS_ARGS!
        ) else (
            "%PYTHON_BIN%" "%SCRIPT_DIR%\scripts\review_flagged_eeg.py" --erp !PASS_ARGS!
        )
    )
    if !errorlevel! neq 0 goto exit_error
    goto exit_ok
)

if "%MODE%"=="analyze_only" (
    if defined FROZEN_EXE (
        "%FROZEN_EXE%" --run-cli analyze_erp_features !ANALYZE_ARGS!
    ) else (
        "%PYTHON_BIN%" "%SCRIPT_DIR%\scripts\analyze_erp_features.py" !ANALYZE_ARGS!
    )
    if !errorlevel! neq 0 goto exit_error
) else (
    if defined FROZEN_EXE (
        "%FROZEN_EXE%" --run-cli erp_preprocess_pipeline !PASS_ARGS!
    ) else (
        "%PYTHON_BIN%" "%SCRIPT_DIR%\scripts\erp_preprocess_pipeline.py" !PASS_ARGS!
    )
    if !errorlevel! neq 0 goto exit_error
    if "%SKIP_ANALYSIS%"=="0" if "%IS_QC_ONLY%"=="0" if "%EXTRACT_RS_ONLY%"=="0" (
        echo.
        echo 🧬 正在自动启动第 2 阶段：ERP 四幕剧成分 ^(P200/N200/P300/LPP^) 与时频特征提取...
        if defined FROZEN_EXE (
            "%FROZEN_EXE%" --run-cli analyze_erp_features !ANALYZE_ARGS!
        ) else (
            "%PYTHON_BIN%" "%SCRIPT_DIR%\scripts\analyze_erp_features.py" !ANALYZE_ARGS!
        )
        if !errorlevel! neq 0 goto exit_error
    )
    if "%WITH_RSEEG%"=="1" (
        echo.
        echo 🐟 [一鱼两吃接力] 正在对刚从 .bdf 无损切出的 rs1/mt/rs2 分段启动 rsEEG 管线...
        set "PURE_SUBCALL=1"
        if defined BATCH_FILTER (
            call "%SCRIPT_DIR%\run_eeg_pipeline.bat" --batch "%BATCH_FILTER%_rs_from_bdf" !RELAY_DIR_ARGS!
        ) else (
            call "%SCRIPT_DIR%\run_eeg_pipeline.bat" --batch "_rs_from_bdf" !RELAY_DIR_ARGS!
        )
        set "PURE_SUBCALL="
        if !errorlevel! neq 0 goto exit_error
    )
)

if "%OPEN_REPORT%"=="1" (
    if defined CUSTOM_REPORT_DIR (
        set "PORTAL_HTML=%CUSTOM_REPORT_DIR%\ERP_INDEX_ALL_BATCHES.html"
    ) else (
        set "PORTAL_HTML=%SCRIPT_DIR%\reports\ERP_INDEX_ALL_BATCHES.html"
    )
    if exist "!PORTAL_HTML!" start "" "!PORTAL_HTML!"
)

:exit_ok
echo %CMDCMDLINE% | find /i "/c" >nul 2>nul && pause
endlocal
exit /b 0

:exit_error
echo.
echo %CMDCMDLINE% | find /i "/c" >nul 2>nul && pause
endlocal
exit /b 1
