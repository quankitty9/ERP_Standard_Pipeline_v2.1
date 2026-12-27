#!/usr/bin/env python3
"""
Interactive Manual Screening Tool for Flagged EEG / ERP Datasets
================================================================
Works seamlessly in both CLI mode (`--review`) and Visual GUI Workbench mode (`--gui-dialog`).
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime_paths import bootstrap_runtime, resolve_rs_recording_stem

PROJECT_ROOT = bootstrap_runtime(__file__)

import pandas as pd
import mne

from config_profiles import detect_project_profile
from qc_engine import load_eeg_any_format, evaluate_raw_qc
from preprocess_pipeline import apply_qc_and_manual_annotations, load_manual_sidecar, discover_batches

mne.set_log_level("WARNING")


def _prompt_gui_ica_and_decision(
    filepath: Path,
    batch_name: str,
    stem: str,
    qc_status: str,
    final_bads: List[str],
    manual_anns: List[Dict[str, Any]],
    ica_file: Path,
    existing_ica_exclude: Optional[List[int]],
    existing_note: str,
    existing_decision: str,
) -> Optional[Tuple[str, str, Optional[List[int]]]]:
    """
    Graphical post-waveform review dialog using PyQt6 so non-technical collaborators
    never need to type `y/N` or `K/p/r` into a terminal window.
    Returns `(subj_decision, reviewer_note, ica_exclude)` or `None` if cancelled.
    """
    from PyQt6.QtWidgets import (
        QApplication,
        QDialog,
        QVBoxLayout,
        QHBoxLayout,
        QLabel,
        QComboBox,
        QLineEdit,
        QPushButton,
        QMessageBox,
        QGroupBox,
    )

    app = QApplication.instance() or QApplication(sys.argv)
    ica_exclude = existing_ica_exclude

    if ica_file.exists():
        ans = QMessageBox.question(
            None,
            "ICA 成分地形图核查",
            f"已记录波形窗口标记：\n"
            f"• 坏导 ({len(final_bads)} 根): {', '.join(final_bads) if final_bads else '无'}\n"
            f"• 手动标红伪迹段: {len(manual_anns)} 段\n\n"
            f"是否继续打开 [{stem}] 的 ICA 成分头皮地形图进行人工核查？\n"
            f"（点击成分标题可切换剔除/保留，关闭地形图窗口即生效）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            ica = mne.preprocessing.read_ica(str(ica_file), verbose="ERROR")
            if existing_ica_exclude is not None:
                ica.exclude = [int(x) for x in existing_ica_exclude if 0 <= int(x) < ica.n_components_]
            ica.plot_components(show=True)
            ica_exclude = [int(x) for x in ica.exclude]

    dlg = QDialog()
    dlg.setWindowTitle(f"保存人工复核结论 — {stem}")
    dlg.setMinimumWidth(500)
    layout = QVBoxLayout(dlg)
    layout.setSpacing(12)

    summary_box = QGroupBox("本次波形与 ICA 标记汇总")
    sum_layout = QVBoxLayout(summary_box)
    ica_txt = ", ".join(f"IC{i}" for i in ica_exclude) if ica_exclude else "沿用自动 ICLabel 判定"
    info_lbl = QLabel(
        f"<b>数据集：</b><code>[{batch_name}] {filepath.name}</code> (ID: <code>{stem}</code>)<br>"
        f"<b>原自动分流状态：</b><code>{qc_status}</code><br>"
        f"<b>当前选定坏导（待球面插值）：</b><code>{', '.join(final_bads) if final_bads else '无 (0根)'}</code><br>"
        f"<b>手动框选伪迹剔除段：</b><code>{len(manual_anns)} 段</code><br>"
        f"<b>ICA 剔除成分：</b><code>{ica_txt}</code>"
    )
    info_lbl.setWordWrap(True)
    sum_layout.addWidget(info_lbl)
    layout.addWidget(summary_box)

    layout.addWidget(QLabel("<b>请选择人工总体判定结论：</b>"))
    combo = QComboBox()
    combo.addItem("✅ 保留该被试，并应用上述坏导/伪迹段标记 (KEEP)", "KEEP")
    combo.addItem("🟢 确认信号质量合格，直接锁定放行 (PASS)", "PASS")
    combo.addItem("🔴 伪迹过于严重无法挽救，整份标记剔除 (REJECT)", "REJECT")
    idx_map = {"KEEP": 0, "PASS": 1, "REJECT": 2}
    combo.setCurrentIndex(idx_map.get(existing_decision, 0))
    layout.addWidget(combo)

    layout.addWidget(QLabel("<b>复核备注（可选，将记入临床六步审计 Log）：</b>"))
    note_edit = QLineEdit(existing_note)
    note_edit.setPlaceholderText("例如：Block 3 左右键记反已确认保留双轨 / 补标 C4 坏导")
    layout.addWidget(note_edit)

    btn_row = QHBoxLayout()
    btn_row.addStretch()
    cancel_btn = QPushButton("取消（不保存）")
    save_btn = QPushButton("💾 保存复核结论")
    save_btn.setDefault(True)
    save_btn.setStyleSheet(
        "QPushButton { background-color: #2563eb; color: white; font-weight: bold; padding: 7px 16px; border-radius: 6px; }"
    )
    cancel_btn.clicked.connect(dlg.reject)
    save_btn.clicked.connect(dlg.accept)
    btn_row.addWidget(cancel_btn)
    btn_row.addWidget(save_btn)
    layout.addLayout(btn_row)

    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None

    return str(combo.currentData()), note_edit.text().strip(), ica_exclude


def review_single_file(
    filepath: Path,
    batch_name: str,
    report_root: Path,
    preproc_root: Path,
    is_erp: bool = False,
    input_root: Path = PROJECT_ROOT / "data",
    gui_dialog: bool = False,
    recording_stem_override: str = "",
) -> None:
    if is_erp:
        try:
            from erp_qc_trigger_engine import (
                parse_erp_recording_metadata,
                strip_unattached_exg_channels,
                extract_and_audit_oddball_events,
                prepare_task_cropped_raw_and_qc,
            )
        except ImportError as exc:
            raise RuntimeError(
                "当前工具包未包含 ERP 引擎模块 (erp_qc_trigger_engine.py)，无法使用 --erp 模式！"
            ) from exc
        rec_meta = parse_erp_recording_metadata(filepath, input_root=input_root)
        stem = recording_stem_override or rec_meta.get("recording_uid", filepath.stem)
    else:
        batch_dir = (input_root / batch_name) if (input_root / batch_name).is_dir() else input_root
        stem = recording_stem_override or resolve_rs_recording_stem(filepath, batch_dir)

    sidecar_dir = report_root / "manual_decisions"
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = sidecar_dir / f"{stem}_manual.json"

    raw, meta = load_eeg_any_format(str(filepath))
    n_eeg = len(mne.pick_types(raw.info, eeg=True, exclude=[]))
    profile = detect_project_profile(n_eeg)

    if is_erp:
        strip_unattached_exg_channels(raw, drop_exg=profile.drop_unattached_exg)
        audit = extract_and_audit_oddball_events(raw, filepath)
        if audit.is_valid_erp_file:
            raw, qc = prepare_task_cropped_raw_and_qc(raw, str(filepath), profile, audit, meta=meta)
        else:
            qc = evaluate_raw_qc(raw, str(filepath), profile, meta=meta)
    else:
        qc = evaluate_raw_qc(raw, str(filepath), profile, meta=meta)

    existing_manual = load_manual_sidecar(sidecar_dir, stem) or load_manual_sidecar(sidecar_dir, filepath.stem)

    raw_view = raw.copy()
    nyq = raw_view.info["sfreq"] / 2.0
    if nyq > 51.0:
        raw_view.notch_filter(freqs=[50.0], picks="eeg", verbose="ERROR")
    l_f = profile.erp_l_freq if is_erp else 0.5
    h_f = profile.erp_h_freq if is_erp else min(45.0, nyq - 1.0)
    raw_view.filter(l_freq=l_f, h_freq=h_f, picks="eeg", verbose="ERROR")

    raw_view.info["bads"] = list(existing_manual.get("bad_channels", qc.bad_channels))
    if not is_erp:
        apply_qc_and_manual_annotations(raw_view, qc, existing_manual)
    elif existing_manual.get("manual_annotations"):
        # Reload previously saved manual red-box annotations in ERP mode so re-review preserves them
        ann_off = float(raw_view.first_time) if raw_view.info["meas_date"] is not None else 0.0
        cur_on = list(raw_view.annotations.onset)
        cur_du = list(raw_view.annotations.duration)
        cur_de = list(raw_view.annotations.description)
        for mann in existing_manual["manual_annotations"]:
            cur_on.append(float(mann["onset"]) + ann_off)
            cur_du.append(float(mann["duration"]))
            desc = str(mann["description"])
            if not desc.upper().startswith("BAD"):
                desc = f"BAD_manual_{desc}"
            cur_de.append(desc)
        raw_view.set_annotations(
            mne.Annotations(onset=cur_on, duration=cur_du, description=cur_de, orig_time=raw_view.info["meas_date"])
        )

    print("\n" + "=" * 80)
    print(f"🔍 正在打开交互式脑电复核窗口: [{batch_name}] {filepath.name} (ID: {stem})")
    print(f"   项目: {profile.project_name_zh} | 当前状态: {qc.status}")
    print("   【诊断提示】:")
    for r in qc.reasons_zh:
        print(f"     - {r}")
    print("\n   【交互式操作快捷键指南 (类似 EEGLAB eegplot)】:")
    print("     1. 点击左侧【导联名称】(如 C4, FT8) -> 变灰即标记为坏导(待插值)，再点恢复正常")
    print("     2. 按键盘【a】键进入标注模式 -> 鼠标左键拖拽框选严重肌电/伪迹区段 (自动标红剔除)")
    print("     3. 在标注模式下鼠标右键拖拽红区 -> 可取消误标的区段")
    print("     4. 按【+】/【-】调节波形幅值缩放，按【左右方向键】翻页浏览")
    print("     5. 检查完毕后，直接【关闭波形窗口】，进入保存确认步骤！")
    print("=" * 80)

    try:
        mne.viz.set_browser_backend("qt")
    except Exception:
        pass

    raw_view.plot(
        n_channels=min(32, len(raw_view.ch_names)),
        duration=10.0,
        scalings=dict(eeg=50e-6),
        title=f"人工筛查复核 [{batch_name}]: {stem} ({filepath.name}) — 关闭窗口后保存结论",
        block=True,
    )

    final_bads = list(raw_view.info["bads"])
    auto_descs = {"BAD_EMG_MASKING", "BAD_EXTREME_AMP", "BAD_SPLICE", "BAD_BREAK_INTERVAL"}
    manual_anns: List[Dict[str, Any]] = []
    ann_off = float(raw_view.first_time) if raw_view.info["meas_date"] is not None else 0.0
    for ann in raw_view.annotations:
        desc = str(ann["description"])
        if desc.upper().startswith("BAD") and desc.upper() not in auto_descs:
            manual_anns.append({
                "onset": round(max(0.0, float(ann["onset"]) - ann_off), 3),
                "duration": round(float(ann["duration"]), 3),
                "description": desc,
            })

    if is_erp:
        ica_file = preproc_root / batch_name / profile.erp_output_subdir / f"{stem}_desc-erp_ica.fif"
    else:
        ica_file = preproc_root / batch_name / profile.output_subdir / f"{stem}_ica.fif"
    ica_exclude = existing_manual.get("ica_exclude", None)

    if gui_dialog:
        gui_res = _prompt_gui_ica_and_decision(
            filepath=filepath,
            batch_name=batch_name,
            stem=stem,
            qc_status=qc.status,
            final_bads=final_bads,
            manual_anns=manual_anns,
            ica_file=ica_file,
            existing_ica_exclude=ica_exclude,
            existing_note=str(existing_manual.get("reviewer_note", "")),
            existing_decision=str(existing_manual.get("subject_decision", "KEEP")),
        )
        if gui_res is None:
            print("ℹ️ 用户取消了保存，本次复核未修改原有记录。")
            return
        subj_decision, note_in, ica_exclude = gui_res
    else:
        if ica_file.exists():
            ans_ica = input("\n是否打开该被试的 ICA 成分头皮地形图进行人工核查？[y/N]: ").strip().lower()
            if ans_ica == "y":
                ica = mne.preprocessing.read_ica(str(ica_file), verbose="ERROR")
                print(f"当前自动剔除的 ICA 成分编号: {ica.exclude} (点击成分标题可切换剔除/保留，关闭窗口生效)")
                ica.plot_components(show=True)
                ica_exclude = [int(x) for x in ica.exclude]

        decision_in = input("\n人工总体判定: [K]保留该被试并应用标记 / [P]确认放行(PASS) / [R]伪迹严重整份剔除 [K/p/r]: ").strip().lower()
        subj_decision = "REJECT" if decision_in == "r" else ("PASS" if decision_in == "p" else "KEEP")
        note_in = input("可选备注 (如 'Block 3按键反转已核查，保留双轨'，直接回车跳过): ").strip()

    payload: Dict[str, Any] = {
        "batch_folder": batch_name,
        "recording_stem": stem,
        "filename": filepath.name,
        "source_filepath": str(filepath),
        "reviewed_at": datetime.now().isoformat(timespec="seconds"),
        "subject_decision": subj_decision,
        "bad_channels": final_bads,
        "manual_annotations": manual_anns,
        "reviewer_note": note_in,
    }
    if ica_exclude is not None:
        payload["ica_exclude"] = ica_exclude

    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    if os.name == "nt":
        rerun_cmd = f".\\{'run_erp_pipeline.bat' if is_erp else 'run_eeg_pipeline.bat'} --batch \"{batch_name}\""
    else:
        rerun_cmd = f"bash {'run_erp_pipeline.sh' if is_erp else 'run_eeg_pipeline.sh'} --batch \"{batch_name}\""
    print(f"\n✅ 人工复核决策 [{subj_decision}] 已保存至: {sidecar_path}")
    print(f"👉 在图形工作台点击「重跑当前批次应用复核」（或执行 `{rerun_cmd}`）即可生效！")


def _resolve_source_filepath(row: pd.Series, input_dir: Path) -> Optional[Path]:
    """Resolve source filepath even if collaborator moved the whole toolkit directory since QC ran."""
    raw_p = Path(str(row.get("source_filepath", "")))
    if raw_p.exists():
        return raw_p
    bname = str(row.get("batch_folder", ""))
    fname = str(row.get("filename", ""))
    cand_dir = input_dir / bname
    if cand_dir.is_dir() and fname:
        direct = cand_dir / fname
        if direct.exists():
            return direct
        found = list(cand_dir.rglob(fname))
        if found:
            return found[0]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="打开 MNE 交互式浏览器复核被警示的 EEG/ERP 数据")
    parser.add_argument("--input-dir", type=str, default=str(PROJECT_ROOT / "data"), help="数据投递根目录")
    parser.add_argument("--batch", type=str, default="", help="筛选指定批次文件夹")
    parser.add_argument("--report-dir", type=str, default=str(PROJECT_ROOT / "reports"), help="报告根目录")
    parser.add_argument("--preproc-dir", type=str, default=str(PROJECT_ROOT / "preprocessed"), help="预处理数据目录")
    parser.add_argument("--target", type=str, default="", help="指定文件名或 recording_uid 关键词")
    parser.add_argument("--filepath", type=str, default="", help="直接指定精确源文件路径 (供 GUI 工作台调用)")
    parser.add_argument("--stem", type=str, default="", help="直接指定 recording_stem / recording_uid")
    parser.add_argument("--erp", action="store_true", help="复核 ERP 批次警示数据")
    parser.add_argument("--gui-dialog", action="store_true", help="关闭波形后使用图形弹窗保存判定结论")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    report_root = Path(args.report_dir).resolve()
    preproc_root = Path(args.preproc_dir).resolve()

    if args.filepath:
        fp = Path(args.filepath).resolve()
        if not fp.exists():
            print(f"❌ 未找到目标脑电文件: {fp}")
            return 1
        bname = args.batch or fp.parent.name
        review_single_file(
            fp,
            bname,
            report_root,
            preproc_root,
            is_erp=args.erp,
            input_root=input_dir,
            gui_dialog=args.gui_dialog,
            recording_stem_override=args.stem,
        )
        return 0

    if args.target:
        batches = discover_batches(input_dir, batch_filter=args.batch)
        matches = []
        for bname, flist in batches:
            bdir = (input_dir / bname) if (input_dir / bname).is_dir() else input_dir
            for fp in flist:
                cand_stem = resolve_rs_recording_stem(fp, bdir) if not args.erp else fp.stem
                if args.target.lower() in fp.name.lower() or args.target.lower() in cand_stem.lower():
                    matches.append((bname, fp))
        if not matches:
            print(f"[未找到匹配文件] 关键词: {args.target}")
            return 1
        for bname, fp in matches:
            review_single_file(
                fp,
                bname,
                report_root,
                preproc_root,
                is_erp=args.erp,
                input_root=input_dir,
                gui_dialog=args.gui_dialog,
            )
        return 0

    master_csv = report_root / ("erp_qc_summary_all_batches.csv" if args.erp else "qc_summary_all_batches.csv")
    if not master_csv.exists():
        hint = "run_erp_pipeline" if args.erp else "run_eeg_pipeline"
        print(f"[提示] 尚未生成 QC 报表，请先运行一次 `{hint}`（或在图形工作台点击一键处理）。")
        return 1

    df = pd.read_csv(master_csv)
    if args.batch:
        df = df[df["batch_folder"].astype(str).str.contains(args.batch, case=False, na=False)]
    status_col = "qc_triage_status" if "qc_triage_status" in df.columns else "triage_status"
    reason_col = "reasons_zh" if "reasons_zh" in df.columns else "qc_reasons_zh"
    stem_col = "recording_uid" if "recording_uid" in df.columns else ("recording_stem" if "recording_stem" in df.columns else "filename")
    flagged_df = df[df[status_col] != "PASS"].reset_index(drop=True)
    if flagged_df.empty:
        print("🎉 所选批次所有数据集均为 PASS 状态，无需人工筛查！")
        return 0

    print("\n📋 以下数据集触发了人工筛查警示 (🟡 MANUAL_REVIEW / 🔴 REJECT_OR_HEAVY_CLEAN):")
    for idx, row in flagged_df.iterrows():
        print(f"  [{idx + 1}] [{row['batch_folder']}] {row[status_col]} | {row[stem_col]} ({row['filename']}) | {str(row[reason_col])[:68]}...")

    sel = input("\n请输入要打开复核的序号 (如 1，输入 all 逐个复核，直接回车退出): ").strip().lower()
    if not sel:
        return 0
    if sel == "all":
        for _, row in flagged_df.iterrows():
            fpath = _resolve_source_filepath(row, input_dir)
            if fpath:
                rec_stem = str(row[stem_col]) if stem_col != "filename" else ""
                review_single_file(
                    fpath,
                    str(row["batch_folder"]),
                    report_root,
                    preproc_root,
                    is_erp=args.erp,
                    input_root=input_dir,
                    gui_dialog=args.gui_dialog,
                    recording_stem_override=rec_stem,
                )
    elif sel.isdigit() and 1 <= int(sel) <= len(flagged_df):
        row = flagged_df.iloc[int(sel) - 1]
        fpath = _resolve_source_filepath(row, input_dir)
        if fpath:
            rec_stem = str(row[stem_col]) if stem_col != "filename" else ""
            review_single_file(
                fpath,
                str(row["batch_folder"]),
                report_root,
                preproc_root,
                is_erp=args.erp,
                input_root=input_dir,
                gui_dialog=args.gui_dialog,
                recording_stem_override=rec_stem,
            )
    else:
        print("无效输入，已退出。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
