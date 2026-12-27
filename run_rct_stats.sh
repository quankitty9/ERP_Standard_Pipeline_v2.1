#!/usr/bin/env bash
# ==============================================================================
# 📊 正念戒烟 7 时间点纵向 RCT 混合模型 (MMRM) 与脑-行为耦合一键 R 管线
# ------------------------------------------------------------------------------
# 用法:
#   bash run_rct_stats.sh               # 自动读取 reports/features_wide_all_batches.csv (+ data/clinical_scales.csv 若存在)
#   bash run_rct_stats.sh --demo-rct    # 按 PLOS ONE 方案与表 2.3 真实留存率运行 N=90×7波次完整 MMRM 基准验证
#   bash run_rct_stats.sh --open-report # 运行完成后在浏览器打开生成的 RCT_MMRM_ANALYSIS_REPORT.html
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RSCRIPT_BIN=""
for cand in /opt/homebrew/bin/Rscript /usr/local/bin/Rscript /Library/Frameworks/R.framework/Resources/bin/Rscript Rscript; do
    if command -v "${cand}" >/dev/null 2>&1; then
        RSCRIPT_BIN="${cand}"
        break
    fi
done

if [[ -z "${RSCRIPT_BIN}" ]]; then
    echo "❌ 未检测到 R (Rscript) 环境，请先安装 R (https://cran.r-project.org/)！"
    exit 1
fi

OPEN_AFTER=0
IS_DEMO=0
R_ARGS=()

for arg in "$@"; do
    case "${arg}" in
        --open-report)
            OPEN_AFTER=1
            ;;
        --demo-rct)
            IS_DEMO=1
            R_ARGS+=("${arg}")
            ;;
        --install-r-pkgs)
            "${RSCRIPT_BIN}" "${SCRIPT_DIR}/r_rct_pipeline/00_install_optional_cran.R"
            exit 0
            ;;
        *)
            R_ARGS+=("${arg}")
            ;;
    esac
done

echo "⚡ 使用 R 环境: ${RSCRIPT_BIN}"
if [[ ${#R_ARGS[@]} -gt 0 ]]; then
    "${RSCRIPT_BIN}" "${SCRIPT_DIR}/r_rct_pipeline/run_rct_pipeline.R" "${R_ARGS[@]}"
else
    "${RSCRIPT_BIN}" "${SCRIPT_DIR}/r_rct_pipeline/run_rct_pipeline.R"
fi

if [[ "${OPEN_AFTER}" -eq 1 ]]; then
    if [[ "${IS_DEMO}" -eq 1 ]]; then
        HTML_TARGET="${SCRIPT_DIR}/reports/rct_mmrm_demo/RCT_MMRM_ANALYSIS_REPORT.html"
    else
        HTML_TARGET="${SCRIPT_DIR}/reports/rct_stats/RCT_MMRM_ANALYSIS_REPORT.html"
    fi
    if [[ -f "${HTML_TARGET}" && "$(uname)" == "Darwin" ]]; then
        open "${HTML_TARGET}"
    fi
fi
