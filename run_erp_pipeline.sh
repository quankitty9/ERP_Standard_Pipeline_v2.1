#!/usr/bin/env bash
# ==============================================================================
# ⚡ 正念戒烟双选择 Oddball ERP 标准化质检、双流 ICA 预处理与四幕剧特征一键管线
# ------------------------------------------------------------------------------
# 支持「一鱼两吃」(--with-rseeg)：
#   拖入一份完整 .bdf (~47分钟)，一键同时跑完【ERP 线索反应管线】与【rs1/mt/rs2 静息态管线】！
#
# 常用命令：
#   bash run_erp_pipeline.sh --open-report                 # 自动跑完 data/ 下全部 ERP 批次并打开报告
#   bash run_erp_pipeline.sh --batch raw_erp_test --with-rseeg --open-report
#                                                          # 一鱼两吃：跑完 ERP + 自动切出 rs1/mt/rs2 跑完 rsEEG！
#   bash run_erp_pipeline.sh --review                      # 交互式滚动波形与 ICA 窗口复核 🟡/🔴 警示数据
#   bash run_erp_pipeline.sh --analyze-only                # 秒级重算 P200/N200/P300/LPP 与时频特征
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
⚡ 正念戒烟双选择 Oddball ERP (64导 BioSemi BDF) 标准化管线 + 一鱼两吃分流工具
================================================================================
用法:
  bash run_erp_pipeline.sh [选项]

核心选项:
  (无参数)                   自动执行【第1步: Trigger法医质检+双流Picard ICA】与【第2步: P200/N200/P300/LPP+时频】
  --with-rseeg               🐟【一鱼两吃全自动模式】跑完 ERP 的同时，自动从 .bdf 无损切出 rs1(54)/mt(48)/rs2(54)
                             并一键接力跑完 rsEEG (1/f解耦 + IAF + FAA + 微状态A-D + dwPLI脑网络) 全套报告！
  --extract-rs               跑 ERP 时顺带无损切出 rs1/mt/rs2 存入 data/<批次>_rs_from_bdf/ (暂不自动启动 rsEEG)
  --extract-rs-only          仅从 .bdf 快速无损切出 rs1/mt/rs2 静息态文件 (每份仅需 ~1 秒)
  --batch <文件夹关键词>     仅处理 data/ 下匹配该名字的子文件夹（如 --batch raw_erp_test）
  --analyze-only             跳过 ICA 预处理，直接对 preprocessed/ 已清洗分段秒级重跑 ERP 与时频特征
  --skip-analysis            仅执行第 1 步 QC 与预处理，暂不运行特征提取
  --qc-only                  仅做快速 Trigger 审计与导联质检，不跑 ICA
  --review [文件名关键词]    启动 MNE 交互式滚动波形与 ICA 窗口复核 🟡/🔴 警示数据
  --open-report              处理完成后在浏览器打开 reports/ERP_INDEX_ALL_BATCHES.html 总导航页
  -h, --help                 显示帮助说明
================================================================================
EOF
}

ensure_python_env() {
    if [[ -x "${VENV_DIR}/bin/python" ]]; then
        PYTHON_BIN="${VENV_DIR}/bin/python"
    elif [[ -x "${VENV_DIR}/Scripts/python.exe" ]]; then
        PYTHON_BIN="${VENV_DIR}/Scripts/python.exe"
    else
        echo -e "${YELLOW}[环境初始化] 首次运行，正在自动创建本地 .venv 虚拟环境...${NC}"
        SYS_PY=""
        for candidate in /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3 python3 python; do
            if command -v "${candidate}" >/dev/null 2>&1; then
                SYS_PY="${candidate}"
                break
            fi
        done
        if [[ -z "${SYS_PY}" ]]; then
            echo -e "${RED}[错误] 未检测到 Python 3.10+ 环境！${NC}"
            exit 1
        fi
        "${SYS_PY}" -m venv "${VENV_DIR}"
        PYTHON_BIN="${VENV_DIR}/bin/python"
        "${PYTHON_BIN}" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple || "${PYTHON_BIN}" -m pip install --upgrade pip
        "${PYTHON_BIN}" -m pip install -r "${SCRIPT_DIR}/requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple || "${PYTHON_BIN}" -m pip install -r "${SCRIPT_DIR}/requirements.txt"
    fi
}

MODE="pipeline"
REVIEW_TARGET=""
OPEN_REPORT_AFTER=0
SKIP_ANALYSIS=0
IS_QC_ONLY=0
EXTRACT_RS_ONLY=0
WITH_RSEEG=0
BATCH_FILTER=""
CUSTOM_REPORT_DIR=""
PASS_ARGS=()
ANALYZE_ARGS=()
RELAY_DIR_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            print_help
            exit 0
            ;;
        --with-rseeg|--dual-mode)
            WITH_RSEEG=1
            PASS_ARGS+=("--extract-rs")
            shift
            ;;
        --extract-rs)
            PASS_ARGS+=("--extract-rs")
            shift
            ;;
        --extract-rs-only)
            EXTRACT_RS_ONLY=1
            PASS_ARGS+=("--extract-rs-only")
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
            PASS_ARGS+=("--qc-only")
            shift
            ;;
        --open-report)
            OPEN_REPORT_AFTER=1
            shift
            ;;
        --batch)
            shift
            if [[ $# -gt 0 ]]; then
                BATCH_FILTER="$1"
                PASS_ARGS+=("--batch" "$1")
                ANALYZE_ARGS+=("--batch" "$1")
                shift
            fi
            ;;
        --input-dir)
            shift
            if [[ $# -gt 0 ]]; then
                PASS_ARGS+=("--input-dir" "$1")
                RELAY_DIR_ARGS+=("--input-dir" "$1")
                shift
            fi
            ;;
        --report-dir)
            shift
            if [[ $# -gt 0 ]]; then
                CUSTOM_REPORT_DIR="$1"
                PASS_ARGS+=("--report-dir" "$1")
                ANALYZE_ARGS+=("--report-dir" "$1")
                RELAY_DIR_ARGS+=("--report-dir" "$1")
                shift
            fi
            ;;
        --preproc-dir)
            shift
            if [[ $# -gt 0 ]]; then
                PASS_ARGS+=("--preproc-dir" "$1")
                ANALYZE_ARGS+=("--preproc-dir" "$1")
                RELAY_DIR_ARGS+=("--preproc-dir" "$1")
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

ensure_python_env

if [[ "${MODE}" == "review" ]]; then
    echo -e "${CYAN}🔍 正在启动 ERP 交互式人工复核工具...${NC}"
    if [[ -n "${REVIEW_TARGET}" ]]; then
        if [[ ${#PASS_ARGS[@]} -gt 0 ]]; then
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/review_flagged_eeg.py" --erp --target "${REVIEW_TARGET}" "${PASS_ARGS[@]}"
        else
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/review_flagged_eeg.py" --erp --target "${REVIEW_TARGET}"
        fi
    else
        if [[ ${#PASS_ARGS[@]} -gt 0 ]]; then
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/review_flagged_eeg.py" --erp "${PASS_ARGS[@]}"
        else
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/review_flagged_eeg.py" --erp
        fi
    fi
    exit 0
fi

echo -e "${CYAN}⚡ 使用 Python 环境: ${PYTHON_BIN}${NC}"
if [[ "${MODE}" == "analyze_only" ]]; then
    if [[ ${#ANALYZE_ARGS[@]} -gt 0 ]]; then
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/analyze_erp_features.py" "${ANALYZE_ARGS[@]}"
    else
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/analyze_erp_features.py"
    fi
else
    if [[ ${#PASS_ARGS[@]} -gt 0 ]]; then
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/erp_preprocess_pipeline.py" "${PASS_ARGS[@]}"
    else
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/erp_preprocess_pipeline.py"
    fi

    if [[ "${SKIP_ANALYSIS}" -eq 0 && "${IS_QC_ONLY}" -eq 0 && "${EXTRACT_RS_ONLY}" -eq 0 ]]; then
        echo -e "\n${CYAN}🧬 正在启动第 2 阶段：ERP 四幕剧成分 (P200/N200/P300/LPP)、双轨 Bootstrap 与时频 ERSP 提取...${NC}"
        if [[ ${#ANALYZE_ARGS[@]} -gt 0 ]]; then
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/analyze_erp_features.py" "${ANALYZE_ARGS[@]}"
        else
            "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/analyze_erp_features.py"
        fi
    fi

    if [[ "${WITH_RSEEG}" -eq 1 ]]; then
        RS_BATCH_KEY="${BATCH_FILTER:+${BATCH_FILTER}_rs_from_bdf}"
        RS_BATCH_KEY="${RS_BATCH_KEY:-_rs_from_bdf}"
        echo -e "\n${GREEN}🐟 [一鱼两吃接力] 正在对刚从 .bdf 无损切出的 rs1/mt/rs2 分段自动启动 rsEEG 全套管线 (${RS_BATCH_KEY})...${NC}"
        if [[ ${#RELAY_DIR_ARGS[@]} -gt 0 ]]; then
            bash "${SCRIPT_DIR}/run_eeg_pipeline.sh" --batch "${RS_BATCH_KEY}" "${RELAY_DIR_ARGS[@]}"
        else
            bash "${SCRIPT_DIR}/run_eeg_pipeline.sh" --batch "${RS_BATCH_KEY}"
        fi
    fi
fi

if [[ "${OPEN_REPORT_AFTER}" -eq 1 ]]; then
    if [[ -n "${CUSTOM_REPORT_DIR}" ]]; then
        PORTAL_FILE="${CUSTOM_REPORT_DIR}/ERP_INDEX_ALL_BATCHES.html"
    else
        PORTAL_FILE="${SCRIPT_DIR}/reports/ERP_INDEX_ALL_BATCHES.html"
    fi
    if [[ -f "${PORTAL_FILE}" ]]; then
        if [[ "$(uname)" == "Darwin" ]]; then
            open "${PORTAL_FILE}"
        elif command -v xdg-open >/dev/null 2>&1; then
            xdg-open "${PORTAL_FILE}"
        fi
    fi
fi
