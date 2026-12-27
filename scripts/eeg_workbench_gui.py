#!/usr/bin/env python3
"""
🧠 正念戒烟 & MBSR 脑电 (`ERP` + `rsEEG`) 标准化可视化一键工作台 (PyQt6 GUI + Frozen EXE Entry)
==================================================================================================
专为零编程基础的合作伙伴设计：
  1. 启动即自动执行【内置离线脑电引擎健康自检】（MNE / Picard / ICLabel ONNX / Qt 波形窗 / 磁盘空间 / VC++ 运行库）。
  2. 一键切换【🐟 原始 BDF 一鱼两吃 (ERP + rsEEG)】、【⚡ 仅跑 ERP】、【🌊 仅跑纯静息态 rsEEG】，实时显示中文进度日志。
  3. 内置【红黄绿灯质检总表】，点选即可弹出 MNE-Qt 交互式滚动波形与 ICA 地形图，图形弹窗保存复核结论。
  4. 内置【📦 一键打包轻量 reports.zip 回传】防呆按钮，自动排除几十 GB 的 data/ 与 preprocessed/。
  5. 同时作为 PyInstaller `--onedir` `.exe` 的统一多模块调度入口（`--run-cli <module> [args...]`），
     支持外部 `scripts/*.py` 热更新覆盖！
"""

import os
import sys
import json
import time
import runpy
import shutil
import zipfile
import platform
import importlib
import subprocess
import multiprocessing
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime_paths import bootstrap_runtime, is_frozen_exe

PROJECT_ROOT = bootstrap_runtime(__file__)

ALLOWED_CLI_MODULES = {
    "preprocess_pipeline",
    "analyze_rs_features",
    "erp_preprocess_pipeline",
    "analyze_erp_features",
    "review_flagged_eeg",
}


def _static_imports_for_pyinstaller_analyzer() -> None:
    """
    Never called at startup; ensures PyInstaller's AST dependency scanner bundles all 13 pipeline
    and engine modules + scientific backends into `_internal/` even if `scripts/` is omitted.
    """
    if False:  # pragma: no cover
        import config_profiles  # noqa: F401
        import qc_engine  # noqa: F401
        import preprocess_pipeline  # noqa: F401
        import spectral_fooof_engine  # noqa: F401
        import dynamics_network_engine  # noqa: F401
        import analyze_rs_features  # noqa: F401
        import erp_qc_trigger_engine  # noqa: F401
        import erp_preprocess_pipeline  # noqa: F401
        import erp_component_engine  # noqa: F401
        import ddm_computational_engine  # noqa: F401
        import analyze_erp_features  # noqa: F401
        import review_flagged_eeg  # noqa: F401
        import mne_qt_browser  # noqa: F401
        import picard  # noqa: F401
        import mne_icalabel  # noqa: F401
        import onnxruntime  # noqa: F401
        import pymatreader  # noqa: F401


def dispatch_cli_subcommand(mod_name: str, cli_args: List[str]) -> int:
    """
    Execute one of the pipeline modules cleanly inside a child process.
    Prioritizes external `<PROJECT_ROOT>/scripts/<mod_name>.py` (hot-patch slot!) if present,
    falling back seamlessly to the frozen module inside `_internal/`.
    """
    if mod_name not in ALLOWED_CLI_MODULES:
        print(f"[错误] 未知的内部模块名: {mod_name}", file=sys.stderr)
        return 2

    ext_script = PROJECT_ROOT / "scripts" / f"{mod_name}.py"
    sys.argv = [str(ext_script if ext_script.exists() else f"{mod_name}.py")] + list(cli_args)

    try:
        if ext_script.is_file():
            runpy.run_path(str(ext_script), run_name="__main__")
            return 0
        mod = importlib.import_module(mod_name)
        if hasattr(mod, "main"):
            rc = mod.main()
            return int(rc) if isinstance(rc, int) else 0
        return 0
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return int(exc.code) if isinstance(exc.code, int) else 1


def build_cli_invocation(mod_name: str, extra_args: List[str]) -> Tuple[str, List[str]]:
    """Build `(program, args_list)` for `QProcess` in both frozen `.exe` and `.py` source mode."""
    if is_frozen_exe():
        return sys.executable, ["--run-cli", mod_name] + extra_args
    return sys.executable, [str(Path(__file__).resolve()), "--run-cli", mod_name] + extra_args


def run_offline_health_check(project_root: Path) -> Dict[str, Any]:
    """
    Fast (<0.5s) offline self-diagnosis of built-in Python/MNE/Picard/ICLabel-ONNX/Qt engines,
    disk free space, and optional Windows VC++ runtime status.
    """
    report: Dict[str, Any] = {
        "all_ok": True,
        "warnings": [],
        "errors": [],
        "details": {},
        "missing_vcredist_likely": False,
    }

    report["details"]["python"] = f"{platform.python_version()} ({'内置离线EXE引擎' if is_frozen_exe() else '本地虚拟环境'})"
    hot_patch_active = is_frozen_exe() and (project_root / "scripts" / "config_profiles.py").is_file()
    report["details"]["engine_mode"] = "外置 scripts/ 热补丁优先" if hot_patch_active else "标准锁定引擎"

    # 1. Core MNE + Montage check
    try:
        import mne
        _ = mne.channels.make_standard_montage("standard_1020")
        report["details"]["mne"] = f"MNE {mne.__version__}"
    except Exception as exc:
        report["all_ok"] = False
        report["errors"].append(f"MNE 核心库异常: {exc}")

    # 2. Picard ICA check
    try:
        import picard
        report["details"]["picard"] = f"Picard {getattr(picard, '__version__', 'OK')}"
    except Exception as exc:
        report["all_ok"] = False
        report["errors"].append(f"Picard ICA 组件缺失: {exc}")

    # 3. ICLabel + ONNXRuntime check (catches missing VC++ Redistributable DLL on barebone Win10!)
    try:
        import onnxruntime as ort
        import mne_icalabel
        onnx_asset = Path(mne_icalabel.__file__).resolve().parent / "iclabel" / "network" / "assets"
        has_onnx = onnx_asset.is_dir() and any(onnx_asset.glob("*.onnx"))
        if not has_onnx:
            report["warnings"].append("未找到 ICLabel .onnx 权重资产文件，ICA 将回退至前额眼电相关系数模式")
        report["details"]["icalabel"] = f"ICLabel {mne_icalabel.__version__} (ONNX {ort.__version__})"
    except Exception as exc:
        err_s = str(exc)
        if "DLL load failed" in err_s or "126" in err_s or "vcruntime" in err_s.lower():
            report["missing_vcredist_likely"] = True
            report["warnings"].append(
                "检测到 Windows 缺少微软 VC++ 2015-2022 运行库 (导致 ONNXRuntime 无法加载)，请点击右侧按钮一键离线补装！"
            )
        else:
            report["warnings"].append(f"ICLabel 神经网络组件未就绪 ({exc})，将回退至保守眼电模式")

    # 4. Interactive Qt Waveform Browser check
    try:
        import mne_qt_browser
        report["details"]["qt_browser"] = f"QtBrowser {mne_qt_browser.__version__}"
    except Exception as exc:
        report["warnings"].append(f"MNE-Qt 交互波形插件异常: {exc}")

    # 5. Free Disk Space check
    try:
        project_root.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(project_root)
        free_gb = usage.free / (1024 ** 3)
        report["details"]["free_gb"] = round(free_gb, 1)
        if free_gb < 5.0:
            report["warnings"].append(f"当前磁盘剩余空间仅 {free_gb:.1f} GB，建议保留至少 15 GB 以存放清洗后 .fif 文件！")
        elif free_gb < 12.0:
            report["warnings"].append(f"当前磁盘剩余空间 {free_gb:.1f} GB，大批量处理 (>30份 .bdf) 请留意空间")
    except Exception:
        report["details"]["free_gb"] = -1.0

    return report


def open_path_in_os(target: Path, reveal_parent: bool = False) -> None:
    """Open an HTML report, PNG figure, or folder in the user's native OS viewer/Explorer/Finder."""
    if not target.exists():
        return
    sys_name = platform.system()
    try:
        if sys_name == "Windows":
            if reveal_parent and target.is_file():
                subprocess.Popen(["explorer", f"/select,{str(target)}"])
            else:
                os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys_name == "Darwin":
            if reveal_parent and target.is_file():
                subprocess.Popen(["open", "-R", str(target)])
            else:
                subprocess.Popen(["open", str(target)])
        else:
            open_target = target.parent if (reveal_parent and target.is_file()) else target
            subprocess.Popen(["xdg-open", str(open_target)])
    except Exception:
        pass


def create_collaborator_reports_zip(project_root: Path, out_zip_path: Optional[Path] = None) -> Tuple[Path, int, float]:
    """
    Package ONLY lightweight `reports/` deliverables (CSVs, HTML portals, PNG dashboards,
    `manual_decisions/`, and 6-step clinical `logs/`), strictly excluding `data/` and `preprocessed/`.
    Returns `(zip_path, file_count, size_mb)`.
    """
    reports_dir = project_root / "reports"
    if not reports_dir.is_dir():
        raise FileNotFoundError("尚未发现 reports/ 报告目录，请先运行至少一个批次的数据处理！")

    files_to_pack = [
        p for p in sorted(reports_dir.rglob("*"))
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in {".csv", ".html", ".md", ".png", ".svg", ".pdf", ".json", ".log", ".txt"}
    ]
    if not files_to_pack:
        raise FileNotFoundError("reports/ 目录下暂无任何报告文件，请先点击「一键开始自动处理」！")

    if out_zip_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        out_zip_path = project_root / f"脑电报告回传包_reports_{ts}.zip"

    with zipfile.ZipFile(out_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files_to_pack:
            arcname = Path("reports") / fp.relative_to(reports_dir)
            zf.write(fp, arcname=str(arcname).replace("\\", "/"))

    size_mb = out_zip_path.stat().st_size / (1024 * 1024)
    return out_zip_path, len(files_to_pack), round(size_mb, 2)


def launch_gui_workbench(self_test: bool = False, self_test_out: str = "") -> int:
    from PyQt6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer
    from PyQt6.QtGui import QColor, QFont, QTextCursor
    from PyQt6.QtWidgets import (
        QApplication,
        QMainWindow,
        QWidget,
        QVBoxLayout,
        QHBoxLayout,
        QGridLayout,
        QGroupBox,
        QLabel,
        QPushButton,
        QComboBox,
        QRadioButton,
        QCheckBox,
        QButtonGroup,
        QPlainTextEdit,
        QTableWidget,
        QTableWidgetItem,
        QHeaderView,
        QAbstractItemView,
        QMessageBox,
        QProgressBar,
        QSplitter,
        QFrame,
    )

    from preprocess_pipeline import auto_ingest_root_drops, discover_batches, SUPPORTED_EXTENSIONS

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("正念戒烟与MBSR脑电标准化处理工作台")

    class EEGWorkbenchWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.project_root = PROJECT_ROOT
            self.data_dir = self.project_root / "data"
            self.reports_dir = self.project_root / "reports"
            self.preproc_dir = self.project_root / "preprocessed"
            for d in (self.data_dir, self.reports_dir, self.preproc_dir):
                d.mkdir(parents=True, exist_ok=True)

            self.setWindowTitle("🧠 正念戒烟 & MBSR 脑电 (ERP + rsEEG) 标准化一键工作台 v2.2 (免配置离线版)")
            self.resize(1180, 860)

            self.proc: Optional[QProcess] = None
            self.task_queue: List[Tuple[str, str, List[str]]] = []
            self.total_steps_in_job = 0
            self.current_step_idx = 0
            self.post_job_portal: Optional[Path] = None
            self.flagged_records: List[Dict[str, Any]] = []
            self.batches_cache: List[Tuple[str, List[Path]]] = []

            self._apply_global_style()
            self._build_ui()
            self.refresh_health_banner()
            self.refresh_batches_and_table()

        def _apply_global_style(self) -> None:
            self.setStyleSheet(
                """
                QMainWindow, QWidget { background-color: #f8fafc; color: #0f172a; font-size: 13px; }
                QGroupBox {
                    background-color: #ffffff;
                    border: 1px solid #cbd5e1;
                    border-radius: 10px;
                    margin-top: 10px;
                    padding: 12px 12px 10px 12px;
                    font-weight: bold;
                }
                QGroupBox::title {
                    subcontrol-origin: margin;
                    left: 12px;
                    padding: 0 6px;
                    color: #1e293b;
                }
                QPushButton {
                    background-color: #f1f5f9;
                    border: 1px solid #94a3b8;
                    border-radius: 6px;
                    padding: 6px 13px;
                    font-weight: 600;
                }
                QPushButton:hover { background-color: #e2e8f0; }
                QPushButton:disabled { background-color: #e2e8f0; color: #94a3b8; border-color: #cbd5e1; }
                QComboBox {
                    background-color: #ffffff;
                    border: 1px solid #94a3b8;
                    border-radius: 6px;
                    padding: 5px 10px;
                }
                QTableWidget {
                    background-color: #ffffff;
                    border: 1px solid #cbd5e1;
                    border-radius: 6px;
                    gridline-color: #e2e8f0;
                }
                QHeaderView::section {
                    background-color: #f1f5f9;
                    color: #1e293b;
                    font-weight: bold;
                    padding: 6px;
                    border: none;
                    border-bottom: 1px solid #cbd5e1;
                }
                """
            )

        def _build_ui(self) -> None:
            central = QWidget()
            self.setCentralWidget(central)
            root_layout = QVBoxLayout(central)
            root_layout.setContentsMargins(14, 12, 14, 12)
            root_layout.setSpacing(8)

            # 0. Top Health Check Banner
            self.health_frame = QFrame()
            self.health_frame.setStyleSheet(
                "QFrame { background-color: #ecfdf5; border: 1px solid #6ee7b7; border-radius: 8px; padding: 6px 10px; }"
            )
            h_layout = QHBoxLayout(self.health_frame)
            h_layout.setContentsMargins(8, 4, 8, 4)
            self.health_lbl = QLabel("正在执行内置脑电引擎自检...")
            self.health_lbl.setWordWrap(True)
            h_layout.addWidget(self.health_lbl, stretch=1)

            self.vcredist_btn = QPushButton("🛠️ 一键安装 VC++ 运行库")
            self.vcredist_btn.setVisible(False)
            self.vcredist_btn.setStyleSheet(
                "QPushButton { background-color: #d97706; color: white; border: none; padding: 6px 12px; }"
            )
            self.vcredist_btn.clicked.connect(self._install_bundled_vcredist)
            h_layout.addWidget(self.vcredist_btn)

            guide_btn = QPushButton("📖 打开操作说明书")
            guide_btn.clicked.connect(lambda: open_path_in_os(self.project_root / "COLLABORATOR_HANDOFF_GUIDE.md"))
            h_layout.addWidget(guide_btn)
            root_layout.addWidget(self.health_frame)

            # Top Row: Step 1 (Data Drop & Batch Selection) + Step 2 (Pipeline Mode & Run)
            top_grid = QHBoxLayout()
            top_grid.setSpacing(10)

            # Group 1: Data & Batches
            grp_data = QGroupBox("第 1 步：投递原始脑电数据并选择批次 (data/)")
            g1 = QVBoxLayout(grp_data)
            g1.setSpacing(8)
            tip1 = QLabel(
                "将脑电文件夹直接拖入 <code>data/</code>（支持按 <code>baseline/ tr/ post/ 3m/ 6m/</code> 分文件夹摆放原始 <code>.bdf</code>，无需手动改文件名）。"
            )
            tip1.setWordWrap(True)
            tip1.setStyleSheet("color: #475569; font-weight: normal;")
            g1.addWidget(tip1)

            btn_row1 = QHBoxLayout()
            open_data_btn = QPushButton("📂 打开 data/ 投递文件夹")
            open_data_btn.setStyleSheet(
                "QPushButton { background-color: #eff6ff; border-color: #3b82f6; color: #1d4ed8; }"
            )
            open_data_btn.clicked.connect(lambda: open_path_in_os(self.data_dir))
            refresh_btn = QPushButton("🔄 扫描刷新批次")
            refresh_btn.clicked.connect(self.refresh_batches_and_table)
            btn_row1.addWidget(open_data_btn)
            btn_row1.addWidget(refresh_btn)
            g1.addLayout(btn_row1)

            batch_row = QHBoxLayout()
            batch_row.addWidget(QLabel("选择处理批次："))
            self.batch_combo = QComboBox()
            self.batch_combo.currentIndexChanged.connect(self._update_batch_hint)
            batch_row.addWidget(self.batch_combo, stretch=1)
            g1.addLayout(batch_row)

            self.batch_hint_lbl = QLabel("")
            self.batch_hint_lbl.setWordWrap(True)
            self.batch_hint_lbl.setStyleSheet("color: #0f766e; font-weight: normal; font-size: 12px;")
            g1.addWidget(self.batch_hint_lbl)
            g1.addStretch()
            top_grid.addWidget(grp_data, stretch=4)

            # Group 2: Mode Selection & One-Click Run
            grp_run = QGroupBox("第 2 步：选择处理模式并一键运行")
            g2 = QVBoxLayout(grp_run)
            g2.setSpacing(6)

            self.mode_group = QButtonGroup(self)
            self.rb_dual = QRadioButton(
                "🐟 【最推荐】完整 .bdf 一鱼两吃：同时跑完 ERP 线索反应 + 自动无损切出 rs1/mt/rs2 跑完静息态 rsEEG"
            )
            self.rb_erp = QRadioButton(
                "⚡ 仅运行【吸烟线索 Oddball ERP 管线】(Trigger 审计 + 慢波保护双流 ICA + P200/N200/P300/LPP/DDM)"
            )
            self.rb_rseeg = QRadioButton(
                "🌊 仅运行【纯静息态 rsEEG 管线】(适用于 16 导 MBSR 或已切好的纯静息态：1/f 频谱 + 微状态 + dwPLI)"
            )
            self.rb_dual.setChecked(True)
            for idx_rb, rb in enumerate((self.rb_dual, self.rb_erp, self.rb_rseeg)):
                self.mode_group.addButton(rb, idx_rb)
                rb.toggled.connect(self._update_batch_hint)
                g2.addWidget(rb)

            opt_row = QHBoxLayout()
            self.chk_qc_only = QCheckBox("仅快速质检 (--qc-only，跳过 ICA)")
            self.chk_analyze_only = QCheckBox("仅秒级重算特征 (--analyze-only)")
            self.chk_open_report = QCheckBox("完成后自动在浏览器打开总报告")
            self.chk_open_report.setChecked(True)
            self.chk_qc_only.toggled.connect(
                lambda c: self.chk_analyze_only.setChecked(False) if c else None
            )
            self.chk_analyze_only.toggled.connect(
                lambda c: self.chk_qc_only.setChecked(False) if c else None
            )
            opt_row.addWidget(self.chk_qc_only)
            opt_row.addWidget(self.chk_analyze_only)
            opt_row.addWidget(self.chk_open_report)
            opt_row.addStretch()
            g2.addLayout(opt_row)

            run_row = QHBoxLayout()
            self.run_btn = QPushButton("🚀 一键开始自动处理")
            self.run_btn.setMinimumHeight(38)
            self.run_btn.setStyleSheet(
                "QPushButton { background-color: #2563eb; color: white; border: none; font-size: 14px; font-weight: bold; border-radius: 7px; padding: 8px 20px; }"
                "QPushButton:hover { background-color: #1d4ed8; }"
                "QPushButton:disabled { background-color: #94a3b8; color: #f1f5f9; }"
            )
            self.run_btn.clicked.connect(self.start_pipeline_job)

            self.stop_btn = QPushButton("⏹ 停止任务")
            self.stop_btn.setMinimumHeight(38)
            self.stop_btn.setEnabled(False)
            self.stop_btn.setStyleSheet(
                "QPushButton { background-color: #fee2e2; color: #b91c1c; border-color: #fca5a5; }"
                "QPushButton:disabled { background-color: #f1f5f9; color: #94a3b8; border-color: #cbd5e1; }"
            )
            self.stop_btn.clicked.connect(self.stop_current_job)

            self.progress_bar = QProgressBar()
            self.progress_bar.setMinimumHeight(24)
            self.progress_bar.setFormat("就绪")
            self.progress_bar.setValue(0)

            run_row.addWidget(self.run_btn)
            run_row.addWidget(self.stop_btn)
            run_row.addWidget(self.progress_bar, stretch=1)
            g2.addLayout(run_row)
            top_grid.addWidget(grp_run, stretch=6)
            root_layout.addLayout(top_grid)

            # Middle Splitter: Step 3 (Red/Yellow/Green QC & Interactive Review Table) + Live Log Console
            splitter = QSplitter(Qt.Orientation.Vertical)

            # Group 3: QC Triage & Visual Review
            grp_review = QGroupBox("第 3 步：红黄绿灯质检总览与交互式人工复核 (选中一行即可弹出波形/ICA 窗口或查看看板)")
            g3 = QVBoxLayout(grp_review)
            g3.setSpacing(6)

            rev_toolbar = QHBoxLayout()
            self.chk_only_flagged = QCheckBox("仅显示需人工关注的数据 (🟡 MANUAL_REVIEW / 🔴 REJECT)")
            self.chk_only_flagged.setChecked(True)
            self.chk_only_flagged.toggled.connect(self.populate_qc_table)
            rev_toolbar.addWidget(self.chk_only_flagged)

            self.qc_stats_lbl = QLabel("")
            self.qc_stats_lbl.setStyleSheet("color: #334155; font-weight: 600; margin-left: 12px;")
            rev_toolbar.addWidget(self.qc_stats_lbl)
            rev_toolbar.addStretch()

            self.btn_review_wave = QPushButton("🔍 弹出滚动波形与 ICA 窗口复核选中数据")
            self.btn_review_wave.setStyleSheet(
                "QPushButton { background-color: #fef3c7; border-color: #f59e0b; color: #92400e; font-weight: bold; }"
                "QPushButton:hover { background-color: #fde68a; }"
            )
            self.btn_review_wave.clicked.connect(self.launch_interactive_review_selected)

            self.btn_open_dash = QPushButton("📊 查看选中项质检看板图")
            self.btn_open_dash.clicked.connect(self.open_selected_dashboard)
            rev_toolbar.addWidget(self.btn_open_dash)
            rev_toolbar.addWidget(self.btn_review_wave)
            g3.addLayout(rev_toolbar)

            self.qc_table = QTableWidget(0, 6)
            self.qc_table.setHorizontalHeaderLabels(
                ["管线", "批次文件夹", "被试_波次 ID (文件名)", "自动分流状态", "人工复核记录", "质检诊断与建议摘要"]
            )
            self.qc_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            self.qc_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
            self.qc_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            hdr = self.qc_table.horizontalHeader()
            hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
            hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
            hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
            hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
            self.qc_table.doubleClicked.connect(lambda _: self.open_selected_dashboard())
            g3.addWidget(self.qc_table)
            splitter.addWidget(grp_review)

            # Live Log Output Console
            grp_log = QGroupBox("实时运行日志与进度输出 (遇到问题可一键复制发给项目负责人)")
            g_log = QVBoxLayout(grp_log)
            g_log.setSpacing(5)
            self.log_box = QPlainTextEdit()
            self.log_box.setReadOnly(True)
            mono = QFont("Consolas" if platform.system() == "Windows" else "Menlo", 11)
            self.log_box.setFont(mono)
            self.log_box.setStyleSheet(
                "QPlainTextEdit { background-color: #0f172a; color: #e2e8f0; border-radius: 6px; padding: 8px; }"
            )
            g_log.addWidget(self.log_box)

            log_btns = QHBoxLayout()
            log_btns.addWidget(QLabel("💡 提示：大批量处理 (>20份 .bdf) 前请将电脑电源设为「从不自动睡眠」。"))
            log_btns.addStretch()
            copy_log_btn = QPushButton("📋 复制全部日志")
            copy_log_btn.clicked.connect(self._copy_logs)
            clear_log_btn = QPushButton("🧹 清空日志")
            clear_log_btn.clicked.connect(self.log_box.clear)
            log_btns.addWidget(copy_log_btn)
            log_btns.addWidget(clear_log_btn)
            g_log.addLayout(log_btns)
            splitter.addWidget(grp_log)

            splitter.setStretchFactor(0, 5)
            splitter.setStretchFactor(1, 4)
            root_layout.addWidget(splitter, stretch=1)

            # Group 4: Bottom Deliverables & Foolproof Reports Zip Export
            grp_export = QGroupBox("第 4 步：浏览网页总报告 & 一键打包轻量成果回传 (自动排除几十 GB 原始数据)")
            g4 = QHBoxLayout(grp_export)
            g4.setSpacing(10)

            self.btn_erp_portal = QPushButton("🌐 打开 ERP 网页总导航报告")
            self.btn_erp_portal.clicked.connect(
                lambda: self._open_report_or_tip(self.reports_dir / "ERP_INDEX_ALL_BATCHES.html", "ERP")
            )
            self.btn_rs_portal = QPushButton("🌐 打开 rsEEG 网页总导航报告")
            self.btn_rs_portal.clicked.connect(
                lambda: self._open_report_or_tip(self.reports_dir / "INDEX_ALL_BATCHES.html", "rsEEG")
            )
            btn_open_reports_dir = QPushButton("📁 打开 reports/ 目录")
            btn_open_reports_dir.clicked.connect(lambda: open_path_in_os(self.reports_dir))

            self.btn_pack_zip = QPushButton("📦 一键生成轻量 reports.zip 回传包 (发微信/飞书专用)")
            self.btn_pack_zip.setMinimumHeight(36)
            self.btn_pack_zip.setStyleSheet(
                "QPushButton { background-color: #059669; color: white; border: none; font-weight: bold; padding: 8px 18px; border-radius: 7px; }"
                "QPushButton:hover { background-color: #047857; }"
            )
            self.btn_pack_zip.clicked.connect(self.pack_reports_for_handoff)

            g4.addWidget(self.btn_erp_portal)
            g4.addWidget(self.btn_rs_portal)
            g4.addWidget(btn_open_reports_dir)
            g4.addStretch()
            g4.addWidget(self.btn_pack_zip)
            root_layout.addWidget(grp_export)

        def append_log(self, text: str) -> None:
            if not text:
                return
            self.log_box.moveCursor(QTextCursor.MoveOperation.End)
            self.log_box.insertPlainText(text if text.endswith("\n") else text + "\n")
            self.log_box.moveCursor(QTextCursor.MoveOperation.End)

        def refresh_health_banner(self) -> None:
            hc = run_offline_health_check(self.project_root)
            d = hc["details"]
            free_txt = f"{d['free_gb']} GB" if d.get("free_gb", -1) >= 0 else "未知"
            base_line = (
                f"<b>🟢 内置脑电引擎自检通过（无需配置 Python 环境，离线可用）</b> &nbsp;|&nbsp; "
                f"Python {d.get('python')} &nbsp;|&nbsp; {d.get('mne', '')} &nbsp;|&nbsp; "
                f"{d.get('icalabel', '保守眼电模式')} &nbsp;|&nbsp; 磁盘可用: <b>{free_txt}</b> &nbsp;|&nbsp; {d.get('engine_mode')}"
            )
            if hc["errors"]:
                self.health_frame.setStyleSheet(
                    "QFrame { background-color: #ffe4e6; border: 1px solid #fda4af; border-radius: 8px; padding: 6px 10px; }"
                )
                err_txt = "；".join(hc["errors"] + hc["warnings"])
                self.health_lbl.setText(f"<b>🔴 环境自检发现异常：</b>{err_txt}")
            elif hc["warnings"]:
                self.health_frame.setStyleSheet(
                    "QFrame { background-color: #fffbeb; border: 1px solid #fcd34d; border-radius: 8px; padding: 6px 10px; }"
                )
                warn_txt = "；".join(hc["warnings"])
                self.health_lbl.setText(f"{base_line}<br><span style='color:#b45309;'>⚠️ 提示：{warn_txt}</span>")
            else:
                self.health_frame.setStyleSheet(
                    "QFrame { background-color: #ecfdf5; border: 1px solid #6ee7b7; border-radius: 8px; padding: 6px 10px; }"
                )
                self.health_lbl.setText(base_line)

            vcredist_exe = self.project_root / "tools" / "vc_redist.x64.exe"
            self.vcredist_btn.setVisible(bool(hc["missing_vcredist_likely"] and vcredist_exe.is_file()))

        def _install_bundled_vcredist(self) -> None:
            vc_p = self.project_root / "tools" / "vc_redist.x64.exe"
            if vc_p.is_file():
                open_path_in_os(vc_p)

        def refresh_batches_and_table(self) -> None:
            moved = auto_ingest_root_drops(self.project_root, self.data_dir)
            for m in moved:
                self.append_log(f"📦 [自动归整] 检测到根目录新投递数据，已自动移入 data/: {m}")

            self.batches_cache = discover_batches(self.data_dir)
            prev_val = self.batch_combo.currentData()
            self.batch_combo.blockSignals(True)
            self.batch_combo.clear()
            total_files = sum(len(fps) for _, fps in self.batches_cache)
            self.batch_combo.addItem(f"全部批次文件夹 (共 {len(self.batches_cache)} 个批次, {total_files} 份脑电文件)", "")
            for bname, fps in self.batches_cache:
                exts = sorted({fp.suffix.lower() for fp in fps})
                tag = " [自动切分静息态]" if bname.endswith("_rs_from_bdf") else ""
                self.batch_combo.addItem(f"{bname} ({len(fps)} 份: {', '.join(exts)}){tag}", bname)
            if prev_val:
                idx = self.batch_combo.findData(prev_val)
                if idx >= 0:
                    self.batch_combo.setCurrentIndex(idx)
            self.batch_combo.blockSignals(False)
            self._update_batch_hint()
            self.populate_qc_table()

        def _update_batch_hint(self) -> None:
            if not self.batches_cache:
                self.batch_hint_lbl.setText(
                    "⚠️ 当前 data/ 目录为空！请点击上方「📂 打开 data/ 投递文件夹」，把脑电批次文件夹拖入后再点「🔄 扫描刷新批次」。"
                )
                return

            sel_batch = self.batch_combo.currentData() or ""
            target_batches = [
                (bn, fps) for bn, fps in self.batches_cache if (not sel_batch or bn == sel_batch)
            ]
            has_bdf = any(fp.suffix.lower() == ".bdf" for bn, fps in target_batches if not bn.endswith("_rs_from_bdf") for fp in fps)
            only_set = all(fp.suffix.lower() == ".set" for _, fps in target_batches for fp in fps)

            if (self.rb_dual.isChecked() or self.rb_erp.isChecked()) and only_set:
                self.batch_hint_lbl.setText(
                    "💡 检测到所选批次仅含 .set 文件（通常为纯静息态数据）：若无 49/50 任务刺激，建议右侧切换为「🌊 仅运行纯静息态 rsEEG 管线」。"
                )
            elif self.rb_rseeg.isChecked() and has_bdf and not sel_batch.endswith("_rs_from_bdf"):
                self.batch_hint_lbl.setText(
                    "💡 检测到原始 .bdf 会话文件：强烈建议右侧选择「🐟 完整 .bdf 一鱼两吃」，可自动切出 rs1/mt/rs2 并同时产出 ERP + 静息态两套报告！"
                )
            else:
                n_f = sum(len(fps) for _, fps in target_batches)
                self.batch_hint_lbl.setText(f"✅ 已就绪：当前选定范围共 {len(target_batches)} 个批次、{n_f} 份脑电文件。")

        def populate_qc_table(self) -> None:
            sidecar_dir = self.reports_dir / "manual_decisions"
            records: List[Dict[str, Any]] = []

            # 1. Load ERP QC Summary
            erp_csv = self.reports_dir / "erp_qc_summary_all_batches.csv"
            if erp_csv.is_file():
                try:
                    df_e = pd.read_csv(erp_csv)
                    for _, r in df_e.iterrows():
                        uid = str(r.get("recording_uid", Path(str(r.get("filename", ""))).stem))
                        bname = str(r.get("batch_folder", ""))
                        st = str(r.get("qc_triage_status", "UNKNOWN"))
                        man_p = sidecar_dir / f"{uid}_manual.json"
                        man_txt = "未复核"
                        if man_p.is_file():
                            try:
                                md = json.loads(man_p.read_text(encoding="utf-8"))
                                man_txt = f"已标记: {md.get('subject_decision', 'KEEP')}"
                            except Exception:
                                pass
                        dash_p = self.reports_dir / bname / "erp_qc_figures" / f"{uid}_erp_qc_dashboard.png"
                        records.append({
                            "pipeline": "ERP",
                            "is_erp": True,
                            "batch": bname,
                            "stem": uid,
                            "filename": str(r.get("filename", "")),
                            "source_filepath": str(r.get("source_filepath", "")),
                            "status": st,
                            "manual_txt": man_txt,
                            "reasons": str(r.get("reasons_zh", "")),
                            "dashboard": dash_p,
                        })
                except Exception:
                    pass

            # 2. Load rsEEG QC Summary
            rs_csv = self.reports_dir / "qc_summary_all_batches.csv"
            if rs_csv.is_file():
                try:
                    df_r = pd.read_csv(rs_csv)
                    for _, r in df_r.iterrows():
                        fname = str(r.get("filename", ""))
                        rstem = str(r.get("recording_stem", "")) if pd.notna(r.get("recording_stem", None)) else Path(fname).stem
                        if not rstem:
                            rstem = Path(fname).stem
                        bname = str(r.get("batch_folder", ""))
                        st = str(r.get("triage_status", "UNKNOWN"))
                        man_p = sidecar_dir / f"{rstem}_manual.json"
                        man_txt = "未复核"
                        if man_p.is_file():
                            try:
                                md = json.loads(man_p.read_text(encoding="utf-8"))
                                man_txt = f"已标记: {md.get('subject_decision', 'KEEP')}"
                            except Exception:
                                pass
                        dash_rel = str(r.get("dashboard_png", f"dashboards/{rstem}_qc_dashboard.png"))
                        dash_p = self.reports_dir / bname / dash_rel
                        records.append({
                            "pipeline": "rsEEG",
                            "is_erp": False,
                            "batch": bname,
                            "stem": rstem,
                            "filename": fname,
                            "source_filepath": str(r.get("source_filepath", "")),
                            "status": st,
                            "manual_txt": man_txt,
                            "reasons": str(r.get("qc_reasons_zh", "")),
                            "dashboard": dash_p,
                        })
                except Exception:
                    pass

            n_pass = sum(1 for x in records if x["status"] == "PASS")
            n_warn = sum(1 for x in records if x["status"] == "MANUAL_REVIEW")
            n_rej = sum(1 for x in records if x["status"] == "REJECT_OR_HEAVY_CLEAN")
            self.qc_stats_lbl.setText(
                f"已质检总计 {len(records)} 份：🟢 PASS {n_pass}  |  🟡 待人工复核 {n_warn}  |  🔴 严重警示 {n_rej}"
            )

            only_flagged = self.chk_only_flagged.isChecked()
            shown = [x for x in records if (not only_flagged or x["status"] != "PASS")]
            self.flagged_records = shown

            self.qc_table.setRowCount(len(shown))
            badge_map = {
                "PASS": ("🟢 PASS (放行)", "#d1fae5", "#065f46"),
                "MANUAL_REVIEW": ("🟡 需人工复核", "#fef3c7", "#92400e"),
                "REJECT_OR_HEAVY_CLEAN": ("🔴 严重污染警示", "#ffe4e6", "#9f1239"),
            }
            for row_i, rec in enumerate(shown):
                lbl_s, bg_hex, fg_hex = badge_map.get(rec["status"], (rec["status"], "#f1f5f9", "#334155"))
                vals = [
                    rec["pipeline"],
                    rec["batch"],
                    f"{rec['stem']} ({rec['filename']})" if rec["stem"] != Path(rec["filename"]).stem else rec["filename"],
                    lbl_s,
                    rec["manual_txt"],
                    rec["reasons"],
                ]
                for col_i, val in enumerate(vals):
                    item = QTableWidgetItem(val)
                    if col_i == 3:
                        item.setBackground(QColor(bg_hex))
                        item.setForeground(QColor(fg_hex))
                    self.qc_table.setItem(row_i, col_i, item)

        def _get_selected_record(self) -> Optional[Dict[str, Any]]:
            row = self.qc_table.currentRow()
            if row < 0 or row >= len(self.flagged_records):
                QMessageBox.information(self, "请先选择一行记录", "请先在上方质检列表里点击选中一条要查看或复核的数据记录！")
                return None
            return self.flagged_records[row]

        def open_selected_dashboard(self) -> None:
            rec = self._get_selected_record()
            if not rec:
                return
            dash_p: Path = rec["dashboard"]
            if dash_p.is_file():
                open_path_in_os(dash_p)
            else:
                QMessageBox.warning(self, "未找到看板图", f"尚未找到看板图像文件：\n{dash_p}")

        def launch_interactive_review_selected(self) -> None:
            if self.proc is not None and self.proc.state() != QProcess.ProcessState.NotRunning:
                QMessageBox.warning(self, "任务运行中", "请等待当前后台处理任务完成后再打开交互式波形窗口。")
                return
            rec = self._get_selected_record()
            if not rec:
                return

            # Resolve actual file path (even if project folder was moved)
            fp = Path(rec["source_filepath"])
            if not fp.is_file():
                cand_dir = self.data_dir / rec["batch"]
                found = list(cand_dir.rglob(rec["filename"])) if cand_dir.is_dir() else []
                if found:
                    fp = found[0]
                else:
                    QMessageBox.warning(
                        self,
                        "未找到原始脑电文件",
                        f"在 data/{rec['batch']}/ 下未找到源文件 {rec['filename']}，请确认原始数据仍在 data/ 目录中。",
                    )
                    return

            cli_args = [
                "--filepath", str(fp),
                "--batch", rec["batch"],
                "--stem", rec["stem"],
                "--input-dir", str(self.data_dir),
                "--report-dir", str(self.reports_dir),
                "--preproc-dir", str(self.preproc_dir),
                "--gui-dialog",
            ]
            if rec["is_erp"]:
                cli_args.append("--erp")

            self._review_context_batch = (rec["batch"], rec["is_erp"])
            self.post_job_portal = None
            self._enqueue_and_start([
                (f"交互式波形与 ICA 复核 [{rec['stem']}]", "review_flagged_eeg", cli_args)
            ], is_review_job=True)

        def start_pipeline_job(self) -> None:
            if self.proc is not None and self.proc.state() != QProcess.ProcessState.NotRunning:
                return

            self.refresh_batches_and_table()
            if not self.batches_cache and not self.chk_analyze_only.isChecked():
                QMessageBox.warning(
                    self,
                    "data/ 目录暂无脑电数据",
                    "尚未在 data/ 投递区发现任何脑电文件 (.bdf / .set / .fif / .edf / .vhdr / .cnt)！\n\n"
                    "请点击左上角「📂 打开 data/ 投递文件夹」，将待处理的批次文件夹拖入后再试。",
                )
                return

            sel_batch = str(self.batch_combo.currentData() or "")
            is_qc_only = self.chk_qc_only.isChecked()
            is_analyze_only = self.chk_analyze_only.isChecked()

            dir_args_pre = [
                "--input-dir", str(self.data_dir),
                "--report-dir", str(self.reports_dir),
                "--preproc-dir", str(self.preproc_dir),
            ]
            dir_args_ana = [
                "--report-dir", str(self.reports_dir),
                "--preproc-dir", str(self.preproc_dir),
            ]
            batch_args = ["--batch", sel_batch] if sel_batch else []

            steps: List[Tuple[str, str, List[str]]] = []
            if self.rb_dual.isChecked():
                # Dual Mode ("一鱼两吃"): ERP + lossless slice rs1/mt/rs2 + rsEEG
                rs_batch_key = f"{sel_batch}_rs_from_bdf" if sel_batch else "_rs_from_bdf"
                if is_analyze_only:
                    steps.append(("ERP 第 2 阶段：四幕剧成分与 DDM 特征提取", "analyze_erp_features", dir_args_ana + batch_args))
                    steps.append(("rsEEG 第 2 阶段：1/f 频谱、微状态与脑网络提取", "analyze_rs_features", dir_args_ana + ["--batch", rs_batch_key]))
                elif is_qc_only:
                    steps.append(("ERP 快速质检与无损静息切分", "erp_preprocess_pipeline", dir_args_pre + batch_args + ["--qc-only", "--extract-rs"]))
                    steps.append(("rsEEG 快速质检", "preprocess_pipeline", dir_args_pre + ["--batch", rs_batch_key, "--qc-only"]))
                else:
                    steps.append(("第 1/4 步：ERP Trigger 法医质检、双流 ICA 与无损切分静息态", "erp_preprocess_pipeline", dir_args_pre + batch_args + ["--extract-rs"]))
                    steps.append(("第 2/4 步：ERP 四幕剧 (P200/N200/P300/LPP) 与 DDM 特征提取", "analyze_erp_features", dir_args_ana + batch_args))
                    steps.append(("第 3/4 步：一鱼两吃接力 — 静息态 rs1/mt/rs2 质检与 ICA 清洗", "preprocess_pipeline", dir_args_pre + ["--batch", rs_batch_key]))
                    steps.append(("第 4/4 步：一鱼两吃接力 — 1/f 频谱、微状态与 dwPLI 脑网络分析", "analyze_rs_features", dir_args_ana + ["--batch", rs_batch_key]))
                self.post_job_portal = self.reports_dir / "ERP_INDEX_ALL_BATCHES.html"

            elif self.rb_erp.isChecked():
                if is_analyze_only:
                    steps.append(("ERP 特征秒级重算", "analyze_erp_features", dir_args_ana + batch_args))
                elif is_qc_only:
                    steps.append(("ERP 快速 Trigger 与导联质检", "erp_preprocess_pipeline", dir_args_pre + batch_args + ["--qc-only"]))
                else:
                    steps.append(("第 1/2 步：ERP 质检与慢波保护双流 Picard ICA", "erp_preprocess_pipeline", dir_args_pre + batch_args))
                    steps.append(("第 2/2 步：ERP 四幕剧成分、时频相位与 DDM 特征提取", "analyze_erp_features", dir_args_ana + batch_args))
                self.post_job_portal = self.reports_dir / "ERP_INDEX_ALL_BATCHES.html"

            else:
                if is_analyze_only:
                    steps.append(("rsEEG 频谱、微状态与脑网络特征重算", "analyze_rs_features", dir_args_ana + batch_args))
                elif is_qc_only:
                    steps.append(("rsEEG 快速质检扫描", "preprocess_pipeline", dir_args_pre + batch_args + ["--qc-only"]))
                else:
                    steps.append(("第 1/2 步：rsEEG 标准化质检与 Picard ICA 预处理", "preprocess_pipeline", dir_args_pre + batch_args))
                    steps.append(("第 2/2 步：rsEEG 1/f 频谱解耦、微状态与 dwPLI 脑网络提取", "analyze_rs_features", dir_args_ana + batch_args))
                self.post_job_portal = self.reports_dir / "INDEX_ALL_BATCHES.html"

            self._review_context_batch = None
            self._enqueue_and_start(steps, is_review_job=False)

        def _enqueue_and_start(self, steps: List[Tuple[str, str, List[str]]], is_review_job: bool = False) -> None:
            self.is_review_job = is_review_job
            self.task_queue = list(steps)
            self.total_steps_in_job = len(steps)
            self.current_step_idx = 0
            self.run_btn.setEnabled(False)
            self.btn_review_wave.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.progress_bar.setRange(0, 0)  # Smooth busy animation while running
            self.append_log("\n" + "=" * 84)
            self.append_log(f"🚀 [{datetime.now().strftime('%H:%M:%S')}] 开始执行任务（共 {self.total_steps_in_job} 个阶段）...")
            self._start_next_step()

        def _start_next_step(self) -> None:
            if not self.task_queue:
                self._on_all_steps_finished(success=True)
                return

            title, mod_name, args_list = self.task_queue.pop(0)
            self.current_step_idx += 1
            self.progress_bar.setFormat(f"运行中 ({self.current_step_idx}/{self.total_steps_in_job}): {title}")
            self.append_log(f"\n▶ [{self.current_step_idx}/{self.total_steps_in_job}] {title}")

            prog, full_args = build_cli_invocation(mod_name, args_list)
            proc = QProcess(self)
            env = QProcessEnvironment.systemEnvironment()
            env.insert("PYTHONUTF8", "1")
            env.insert("PYTHONIOENCODING", "utf-8")
            env.insert("PYTHONUNBUFFERED", "1")
            env.insert("PURE_PROJECT_ROOT", str(self.project_root))
            env.insert("MPLCONFIGDIR", str(self.project_root / ".mplconfig"))
            proc.setProcessEnvironment(env)
            proc.setWorkingDirectory(str(self.project_root))
            proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            proc.readyReadStandardOutput.connect(self._on_proc_output)
            proc.finished.connect(self._on_proc_finished)
            self.proc = proc
            proc.start(prog, full_args)

        def _on_proc_output(self) -> None:
            if self.proc is None:
                return
            raw_bytes = bytes(self.proc.readAllStandardOutput())
            txt = raw_bytes.decode("utf-8", errors="replace")
            if txt:
                self.log_box.moveCursor(QTextCursor.MoveOperation.End)
                self.log_box.insertPlainText(txt)
                self.log_box.moveCursor(QTextCursor.MoveOperation.End)

        def _on_proc_finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
            self._on_proc_output()
            self.proc = None
            if exit_status != QProcess.ExitStatus.NormalExit or exit_code != 0:
                self.task_queue.clear()
                self._on_all_steps_finished(success=False, exit_code=exit_code)
                return
            self._start_next_step()

        def stop_current_job(self) -> None:
            self.task_queue.clear()
            if self.proc is not None and self.proc.state() != QProcess.ProcessState.NotRunning:
                self.append_log("\n⏹ 正在终止当前后台任务...")
                self.proc.terminate()
                if not self.proc.waitForFinished(2500):
                    self.proc.kill()

        def _on_all_steps_finished(self, success: bool, exit_code: int = 0) -> None:
            self.run_btn.setEnabled(True)
            self.btn_review_wave.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.progress_bar.setRange(0, 100)
            self.refresh_batches_and_table()

            if success:
                self.progress_bar.setValue(100)
                self.progress_bar.setFormat("✅ 全部完成")
                self.append_log(f"\n🎉 [{datetime.now().strftime('%H:%M:%S')}] 任务执行完毕！")

                if getattr(self, "is_review_job", False) and getattr(self, "_review_context_batch", None):
                    bname, is_erp_rev = self._review_context_batch
                    ans = QMessageBox.question(
                        self,
                        "是否立即重跑该批次应用复核决策？",
                        f"人工复核记录已保存至 reports/manual_decisions/！\n\n"
                        f"是否现在立即自动重跑批次 [{bname}] 以将您的坏导/伪迹/剔除决策应用到最终报告中？",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.Yes,
                    )
                    if ans == QMessageBox.StandardButton.Yes:
                        idx = self.batch_combo.findData(bname)
                        if idx >= 0:
                            self.batch_combo.setCurrentIndex(idx)
                        if is_erp_rev:
                            self.rb_erp.setChecked(True)
                        else:
                            self.rb_rseeg.setChecked(True)
                        self.chk_qc_only.setChecked(False)
                        self.chk_analyze_only.setChecked(False)
                        self.start_pipeline_job()
                    return

                if self.chk_open_report.isChecked() and self.post_job_portal and self.post_job_portal.is_file():
                    open_path_in_os(self.post_job_portal)
                    # If Dual Mode also produced rsEEG portal, log quick note
                    if self.rb_dual.isChecked() and (self.reports_dir / "INDEX_ALL_BATCHES.html").is_file():
                        self.append_log("💡 一鱼两吃模式已同时更新【ERP 总报告】与【rsEEG 总报告】（可点击底部两个按钮随时切换查看）！")
            else:
                self.progress_bar.setValue(0)
                self.progress_bar.setFormat(f"⚠️ 已停止/异常 (代码 {exit_code})")
                self.append_log(f"\n⚠️ 任务未正常完成 (退出码: {exit_code})。请查看上方日志或点击「📋 复制全部日志」发给项目负责人。")

        def _copy_logs(self) -> None:
            QApplication.clipboard().setText(self.log_box.toPlainText())
            QMessageBox.information(self, "已复制", "运行日志已复制到剪贴板，可直接粘贴发送到微信或飞书！")

        def _open_report_or_tip(self, html_path: Path, label: str) -> None:
            if html_path.is_file():
                open_path_in_os(html_path)
            else:
                QMessageBox.information(
                    self,
                    f"尚未生成 {label} 报告",
                    f"暂未找到 {html_path.name}。\n请先在上方点击「🚀 一键开始自动处理」运行对应管线！",
                )

        def pack_reports_for_handoff(self) -> None:
            try:
                zip_p, n_files, mb = create_collaborator_reports_zip(self.project_root)
            except Exception as exc:
                QMessageBox.warning(self, "无法打包报告", str(exc))
                return

            self.append_log(f"\n📦 [成果打包完成] 已将 {n_files} 份轻量报告与审计日志打包为: {zip_p.name} ({mb:.2f} MB)")
            QMessageBox.information(
                self,
                "📦 轻量报告回传包已生成！",
                f"已成功打包轻量级 reports/ 成果（自动排除了体积庞大的 data/ 和 preprocessed/）：\n\n"
                f"• 文件名：{zip_p.name}\n"
                f"• 包含文件：{n_files} 个（宽表 CSV + 网页报告 + 看板图 + 复核记录 + 六步审计 Log）\n"
                f"• 压缩包体积：{mb:.2f} MB\n\n"
                f"点击「确定」将自动为您打开所在文件夹并高亮该压缩包，直接拖进微信/飞书发送给项目负责人即可！",
            )
            open_path_in_os(zip_p, reveal_parent=True)

    win = EEGWorkbenchWindow()
    win.show()

    if self_test:
        hc_res = run_offline_health_check(PROJECT_ROOT)
        summary = {
            "status": "ok" if hc_res["all_ok"] else "error",
            "batches_discovered": len(win.batches_cache),
            "qc_rows": win.qc_table.rowCount(),
            "health_check": hc_res,
        }
        if self_test_out:
            out_p = Path(self_test_out).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[GUI SELF-TEST] Window initialized OK | Batches discovered: {len(win.batches_cache)} | Flagged rows: {win.qc_table.rowCount()}")
        if not hc_res["all_ok"]:
            return 1

        def _finish_self_test() -> None:
            win.close()
            app.quit()

        QTimer.singleShot(250, _finish_self_test)

    return app.exec()


def main() -> int:
    try:
        if len(sys.argv) >= 3 and sys.argv[1] == "--run-cli":
            return dispatch_cli_subcommand(sys.argv[2], sys.argv[3:])

        is_self_test = "--self-test" in sys.argv
        self_test_out = ""
        if "--self-test-out" in sys.argv:
            idx = sys.argv.index("--self-test-out")
            if idx + 1 < len(sys.argv):
                self_test_out = sys.argv[idx + 1]
        return launch_gui_workbench(self_test=is_self_test, self_test_out=self_test_out)
    except Exception:
        import traceback
        err_log = PROJECT_ROOT / "workbench_startup_error.log"
        try:
            err_log.write_text(traceback.format_exc(), encoding="utf-8")
        except Exception:
            pass
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
