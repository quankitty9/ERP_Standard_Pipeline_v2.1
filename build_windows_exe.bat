@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

:: ==============================================================================
:: 📦 Windows 全内置离线版 `脑电标准化处理工作台.exe` 一键打包脚本
:: ------------------------------------------------------------------------------
:: 在任意一台装有 Python 3.11 或 3.12 的 Windows 10/11 (x64) 电脑上双击或终端运行本脚本，
:: 即可自动产出【零依赖、拔网线可跑】的合作伙伴交付压缩包：
::   dist\EEG_ERP_Workbench_Win64.zip
:: ==============================================================================

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

set "BUILD_VENV=%ROOT_DIR%\.venv_win_build"
echo ==============================================================================
echo 🚀 正在构建 Windows 免安装离线版 [脑电标准化处理工作台.exe] ...
echo ==============================================================================

if not exist "%BUILD_VENV%\Scripts\python.exe" (
    echo [1/5] 创建干净的 Python 3.11/3.12 打包环境...
    py -3.11 -m venv "%BUILD_VENV%" 2>nul || py -3.12 -m venv "%BUILD_VENV%" 2>nul || py -3 -m venv "%BUILD_VENV%" 2>nul || python -m venv "%BUILD_VENV%"
    if not exist "%BUILD_VENV%\Scripts\python.exe" (
        echo [错误] 打包机未检测到 Python 3.10~3.12！请先在打包机上安装 Python 3.11 x64。
        pause
        exit /b 1
    )
)

set "PY=%BUILD_VENV%\Scripts\python.exe"

echo [2/5] 安装脑电管线锁定依赖与 PyInstaller 6...
"%PY%" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple || "%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r "%ROOT_DIR%\requirements.txt" "pyinstaller>=6.10.0" -i https://pypi.tuna.tsinghua.edu.cn/simple || "%PY%" -m pip install -r "%ROOT_DIR%\requirements.txt" "pyinstaller>=6.10.0"
if !errorlevel! neq 0 (
    echo [错误] 依赖包安装失败，请检查网络连接！
    pause
    exit /b 1
)

echo [3/5] 执行 PyInstaller --onedir 离线引擎冻结打包...
if exist "%ROOT_DIR%\build" rmdir /s /q "%ROOT_DIR%\build"
if exist "%ROOT_DIR%\dist\EEG_ERP_Workbench_Win64" rmdir /s /q "%ROOT_DIR%\dist\EEG_ERP_Workbench_Win64"

"%PY%" -m PyInstaller --noconfirm --clean "%ROOT_DIR%\EEG_ERP_Workbench.spec"
if !errorlevel! neq 0 (
    echo [错误] PyInstaller 打包失败！
    pause
    exit /b 1
)

set "OUT_DIR=%ROOT_DIR%\dist\EEG_ERP_Workbench_Win64"
echo [4/5] 组装合作伙伴目录结构、热更新脚本插槽与离线 VC++ 运行库兜底包...
mkdir "%OUT_DIR%\data" 2>nul
mkdir "%OUT_DIR%\reports" 2>nul
mkdir "%OUT_DIR%\preprocessed" 2>nul
mkdir "%OUT_DIR%\scripts" 2>nul
mkdir "%OUT_DIR%\tools" 2>nul

:: 放入外置热更新 scripts/*.py（后续若有微调，微信发单个 .py 覆盖即可生效，无需重传 300MB 大包！）
copy /y "%ROOT_DIR%\scripts\*.py" "%OUT_DIR%\scripts\" >nul
copy /y "%ROOT_DIR%\run_erp_pipeline.bat" "%OUT_DIR%\" >nul
copy /y "%ROOT_DIR%\run_eeg_pipeline.bat" "%OUT_DIR%\" >nul
copy /y "%ROOT_DIR%\COLLABORATOR_HANDOFF_GUIDE.md" "%OUT_DIR%\" >nul
if exist "%ROOT_DIR%\TUTORIAL_EEGLAB_TO_PYTHON.md" copy /y "%ROOT_DIR%\TUTORIAL_EEGLAB_TO_PYTHON.md" "%OUT_DIR%\" >nul

> "%OUT_DIR%\data\请将脑电批次文件夹拖入此处.txt" (
    echo 请将待处理的脑电数据文件夹直接拖入本 data 目录！
    echo 支持按随访波次建子文件夹：data\批次名\baseline\16jyt.bdf, post\16jyt.bdf 等，无需手动改文件名。
)

> "%OUT_DIR%\Windows免安装一键操作说明_必读.txt" (
    echo ============================================================================
    echo 🧠 正念戒烟与 MBSR 脑电 ^(ERP + rsEEG^) 标准化一键工作台 ^(Windows 离线免安装版^)
    echo ============================================================================
    echo ✅ 您完全不需要安装 Python、MNE 或 MATLAB，拔掉网线也能直接运行！
    echo.
    echo 【三步傻瓜式操作流程】：
    echo   第 1 步：把您的脑电批次文件夹拖进本目录下的 `data` 文件夹；
    echo            ^(注意：请勿删除或移动 `_internal` 文件夹，里面是内置脑电引擎^)
    echo   第 2 步：双击运行 `脑电标准化处理工作台.exe`；
    echo            - 原始完整 .bdf 原件请勾选【🐟 一鱼两吃模式】，点「🚀 一键开始自动处理」；
    echo            - 若有 🟡/🔴 警示数据，在表格中选中后点「🔍 弹出滚动波形与 ICA 窗口复核」；
    echo   第 3 步：处理完成后，点击底部绿色按钮「📦 一键生成轻量 reports.zip 回传包」，
    echo            把生成的压缩包（仅十几 MB）发到微信/飞书给项目负责人即可！
    echo ============================================================================
)

:: 尝试下载微软官方 VC++ 2015-2022 x64 离线安装包 (~24MB) 放入 tools\ 供极少数纯净老 Win10 离线兜底
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'https://aka.ms/vs/17/release/vc_redist.x64.exe' -OutFile '%OUT_DIR%\tools\vc_redist.x64.exe' -TimeoutSec 45 } catch { Write-Host '跳过可选 vc_redist 下载' }"

echo [5/5] 正在压缩生成最终交付包 dist\EEG_ERP_Workbench_Win64.zip ...
if exist "%ROOT_DIR%\dist\EEG_ERP_Workbench_Win64.zip" del /f /q "%ROOT_DIR%\dist\EEG_ERP_Workbench_Win64.zip"
powershell -NoProfile -Command "Compress-Archive -Path '%OUT_DIR%' -DestinationPath '%ROOT_DIR%\dist\EEG_ERP_Workbench_Win64.zip' -Force"

echo.
echo ==============================================================================
echo 🎉 打包全部完成！
echo   📂 免安装绿色目录: %OUT_DIR%
echo   📦 合作伙伴交付包: %ROOT_DIR%\dist\EEG_ERP_Workbench_Win64.zip
echo 👉 直接将该 .zip 发给合作伙伴，对方解压后双击 `脑电标准化处理工作台.exe` 即可使用！
echo ==============================================================================
pause
endlocal
