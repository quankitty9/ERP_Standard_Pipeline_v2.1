#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="${SCRIPT_DIR}/.venv/bin/python"

if [[ ! -x "${VENV_PY}" ]]; then
    bash "${SCRIPT_DIR}/run_eeg_pipeline.sh" --help >/dev/null
    echo "正在初始化本地 .venv 环境..."
    SYS_PY="$(command -v python3.11 || command -v python3)"
    "${SYS_PY}" -m venv "${SCRIPT_DIR}/.venv"
    "${VENV_PY}" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple || "${VENV_PY}" -m pip install --upgrade pip
    "${VENV_PY}" -m pip install -r "${SCRIPT_DIR}/requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple || "${VENV_PY}" -m pip install -r "${SCRIPT_DIR}/requirements.txt"
fi

exec "${VENV_PY}" "${SCRIPT_DIR}/scripts/eeg_workbench_gui.py" "$@"
