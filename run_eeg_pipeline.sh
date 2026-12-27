#!/usr/bin/env bash
# ==============================================================================
# 🧠 双项目静息态脑电 (rsEEG) 标准化质检 (QC) 与 MNE-Python 预处理一键脚本
# ------------------------------------------------------------------------------
# 标准分仓目录架构 (方案 A)：
#   📥 data/<批次文件夹>/          -> 协作者直接把数据文件夹丢进这里 (哪怕丢在根目录也会自动归入 data/!)
#   📊 reports/<批次文件夹>/       -> 自动生成轻量级 HTML总览、秒级清单、看板图与六步审计 Log (方便直接打包分享)
#   🌟 reports/INDEX_ALL_BATCHES.html -> 全局所有批次报告总导航页
#   💾 preprocessed/<批次文件夹>/  -> 清洗后的 .fif、ICA 权重与干净频谱特征表 (*_clean_bandpower.csv)
#
# 常用一键命令：
#   bash run_eeg_pipeline.sh                         # 自动扫描 data/ 下所有文件夹并分仓输出报告
#   bash run_eeg_pipeline.sh --batch raw_resting_test # 仅运行 data/ 下指定的某一个文件夹批次
#   bash run_eeg_pipeline.sh --report-dir ~/Desktop/my_report # 自定义报告输出到任意指定文件夹
#   bash run_eeg_pipeline.sh --open-report           # 处理后直接打开全局批次报告总导航网页
#   bash run_eeg_pipeline.sh --review                # 弹出类 EEGLAB 滚动波形窗口复核警示数据
#   bash run_eeg_pipeline.sh --positron              # 使用 Positron 前台打开工程与交互工作台
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"
MPL_DIR="${SCRIPT_DIR}/.mplconfig"
export MPLCONFIGDIR="${MPL_DIR}"
mkdir -p "${MPL_DIR}" "${SCRIPT_DIR}/data" "${SCRIPT_DIR}/reports" "${SCRIPT_DIR}/preprocessed"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
NC='\033[0m'

print_help() {
    cat <<EOF
================================================================================
🧠 双项目 rsEEG (64导正念戒烟 / 16导正念减压) 标准化 QC 与预处理工具
================================================================================
标准目录结构:
  data/           数据投递区（直接把待处理的整个文件夹丢入 data/；误丢在根目录也会自动归入）
  reports/        报告与Log中心（每个批次自动生成 reports/<文件夹名>/ 及全局总导航网页）
  preprocessed/   清洗后重型数据仓（每个批次自动生成 preprocessed/<文件夹名>/）

用法:
  bash run_eeg_pipeline.sh [选项]

核心选项:
  (无参数)                   自动执行【第1步: QC+预处理】与【第2步: 1/f解耦+IAF+FAA+微状态+dwPLI特征管线】
  --batch <文件夹名关键词>   仅处理 data/ 下匹配该名字的子文件夹（如 --batch raw_resting_test）
  --analyze-only             跳过预处理，直接对 preprocessed/ 已有数据秒级重跑特征、微状态与脑网络分析
  --skip-analysis            仅执行 QC 与预处理，暂不运行下游特征提取管线
  --report-dir <路径>        将报告与 Log 生成到您指定的任意目标文件夹（默认 ./reports）
  --preproc-dir <路径>       将清洗后 .fif 数据输出到指定文件夹（默认 ./preprocessed）
  --input-dir <路径>         直接读取外部路径下的数据文件夹（默认 ./data）
  --qc-only                  仅做快速 QC 扫描与生成报告/Log，不输出 .fif 预处理与下游特征
  --project <模式>           auto (默认自动识别 64导/16导) | smoking64 | mbsr16
  --review [文件名关键词]    启动 MNE-Qt 交互式滚动波形窗口复核 🟡/🔴 警示数据
  --positron                 启动 Positron IDE 前台调度并打开交互复核工作台
  --open-report              在浏览器打开生成的 reports/INDEX_ALL_BATCHES.html 总导航页
  -h, --help                 显示本帮助说明
================================================================================
EOF
}

ensure_python_env() {
    if [[ -x "${VENV_DIR}/bin/python" ]]; then
        PYTHON_BIN="${VENV_DIR}/bin/python"
    elif [[ -x "${VENV_DIR}/Scripts/python.exe" ]]; then
        PYTHON_BIN="${VENV_DIR}/Scripts/python.exe"
    else
        echo -e "${YELLOW}[环境初始化] 未检测到本地 .venv 虚拟环境，正在为您自动创建...${NC}"
        SYS_PY=""
        for candidate in /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3 python3 python; do
            if command -v "${candidate}" >/dev/null 2>&1; then
                SYS_PY="${candidate}"
                break
            fi
        done
        if [[ -z "${SYS_PY}" ]]; then
            echo -e "${RED}[错误] 未检测到 Python 3 环境，请先安装 Python 3.10+ 或 Positron！${NC}"
            exit 1
        fi
        "${SYS_PY}" -m venv "${VENV_DIR}"
        if [[ -x "${VENV_DIR}/bin/python" ]]; then
            PYTHON_BIN="${VENV_DIR}/bin/python"
        else
            PYTHON_BIN="${VENV_DIR}/Scripts/python.exe"
        fi
        echo -e "${CYAN}[环境初始化] 正在自动安装 MNE-Python 与脑电质检依赖包...${NC}"
        "${PYTHON_BIN}" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple || "${PYTHON_BIN}" -m pip install --upgrade pip
        "${PYTHON_BIN}" -m pip install -r "${SCRIPT_DIR}/requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple || "${PYTHON_BIN}" -m pip install -r "${SCRIPT_DIR}/requirements.txt"
    fi

    if ! "${PYTHON_BIN}" -c "import mne" >/dev/null 2>&1; then
        echo -e "${YELLOW}[依赖补齐] 检测到虚拟环境缺少 MNE-Python，正在自动安装...${NC}"
        "${PYTHON_BIN}" -m pip install -r "${SCRIPT_DIR}/requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple || "${PYTHON_BIN}" -m pip install -r "${SCRIPT_DIR}/requirements.txt"
    fi
}

MODE="pipeline"
REVIEW_TARGET=""
OPEN_REPORT_AFTER=0
SKIP_ANALYSIS=0
IS_QC_ONLY=0
CUSTOM_REPORT_DIR=""
PASS_ARGS=()
ANALYZE_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            print_help
            exit 0
            ;;
        --positron|--open-positron)
            MODE="positron"
            shift
            ;;
        --analyze-only)
            MODE="analyze_only"
            shift
            ;;
        --skip-analysis)
            SKIP_ANALYSIS=1
            shift
            ;;
        --qc-only)
            IS_QC_ONLY=1
            PASS_ARGS+=("$1")
            shift
            ;;
        --open-report)
            OPEN_REPORT_AFTER=1
            shift
            ;;
        --batch)
            PASS_ARGS+=("$1")
            ANALYZE_ARGS+=("$1")
            shift
            if [[ $# -gt 0 ]]; then
                PASS_ARGS+=("$1")
                ANALYZE_ARGS+=("$1")
                shift
            fi
            ;;
        --report-dir)
            PASS_ARGS+=("$1")
            ANALYZE_ARGS+=("$1")
            shift
            if [[ $# -gt 0 ]]; then
                CUSTOM_REPORT_DIR="$1"
                PASS_ARGS+=("$1")
                ANALYZE_ARGS+=("$1")
                shift
            fi
            ;;
        --preproc-dir)
            PASS_ARGS+=("$1")
            ANALYZE_ARGS+=("$1")
            shift
            if [[ $# -gt 0 ]]; then
                PASS_ARGS+=("$1")
                ANALYZE_ARGS+=("$1")
                shift
            fi
            ;;
        --review)
            MODE="review"
            shift
            if [[ $# -gt 0 && ! "$1" =~ ^-- ]]; then
                REVIEW_TARGET="$1"
                shift
            fi
            ;;
        *)
            PASS_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ "${MODE}" == "positron" ]]; then
    echo -e "${CYAN}🚀 正在启动 Positron 前台调度环境并打开脑电交互工作台...${NC}"
    if [[ -d "/Applications/Positron.app" ]]; then
        open -a "/Applications/Positron.app" "${SCRIPT_DIR}" "${SCRIPT_DIR}/scripts/positron_workbench.py"
        echo -e "${GREEN}✅ Positron 已打开！请在编辑器中点击每个 '# %%' 上方的 Run Cell 开始交互筛查。${NC}"
    elif command -v positron >/dev/null 2>&1; then
        positron "${SCRIPT_DIR}" "${SCRIPT_DIR}/scripts/positron_workbench.py"
    else
        echo -e "${RED}[提示] 未在默认路径找到 Positron.app，请手动打开 Positron -> File -> Open Folder 选择: ${SCRIPT_DIR}${NC}"
    fi
    exit 0
fi

ensure_python_env

if [[ "${MODE}" == "review" ]]; then
    echo -e "${CYAN}🔍 正在启动 MNE 交互式人工筛查工具...${NC}"
    if [[ -n "${REVIEW_TARGET}" ]]; then
        if [[ ${#PASS_ARGS[@]} -gt 0 ]]; then
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/review_flagged_eeg.py" --target "${REVIEW_TARGET}" "${PASS_ARGS[@]}"
        else
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/review_flagged_eeg.py" --target "${REVIEW_TARGET}"
        fi
    else
        if [[ ${#PASS_ARGS[@]} -gt 0 ]]; then
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/review_flagged_eeg.py" "${PASS_ARGS[@]}"
        else
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/review_flagged_eeg.py"
        fi
    fi
    exit 0
fi

echo -e "${CYAN}⚡ 使用 Python 环境: ${PYTHON_BIN}${NC}"
if [[ "${MODE}" == "analyze_only" ]]; then
    if [[ ${#ANALYZE_ARGS[@]} -gt 0 ]]; then
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/analyze_rs_features.py" "${ANALYZE_ARGS[@]}"
    else
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/analyze_rs_features.py"
    fi
else
    if [[ ${#PASS_ARGS[@]} -gt 0 ]]; then
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/preprocess_pipeline.py" "${PASS_ARGS[@]}"
    else
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/preprocess_pipeline.py"
    fi

    if [[ "${SKIP_ANALYSIS}" -eq 0 && "${IS_QC_ONLY}" -eq 0 ]]; then
        echo -e "\n${CYAN}🧬 正在自动启动第 2 阶段：rsEEG 频谱解耦 (1/f FOOOF)、个体IAF、微状态与 dwPLI 脑网络管线...${NC}"
        if [[ ${#ANALYZE_ARGS[@]} -gt 0 ]]; then
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/analyze_rs_features.py" "${ANALYZE_ARGS[@]}"
        else
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/analyze_rs_features.py"
        fi
    fi
fi

if [[ "${OPEN_REPORT_AFTER}" -eq 1 ]]; then
    if [[ -n "${CUSTOM_REPORT_DIR}" ]]; then
        PORTAL_FILE="${CUSTOM_REPORT_DIR}/INDEX_ALL_BATCHES.html"
    else
        PORTAL_FILE="${SCRIPT_DIR}/reports/INDEX_ALL_BATCHES.html"
    fi
    if [[ -f "${PORTAL_FILE}" ]]; then
        if [[ "$(uname)" == "Darwin" ]]; then
            open "${PORTAL_FILE}"
        elif command -v xdg-open >/dev/null 2>&1; then
            xdg-open "${PORTAL_FILE}"
        fi
    fi
fi
