# %% [markdown]
# # 🧠 Positron 前台交互式 EEG 质检与人工筛查工作台 (`positron_workbench.py`)
# **专为习惯 MATLAB / EEGLAB 的协作者设计**：
# - 数据统一放在 `data/<批次文件夹>/`，报告统一在 `reports/<批次文件夹>/`，清洗数据在 `preprocessed/<批次文件夹>/`。
# - 点击每个 `# %%` 分节上方的 **`Run Cell`**，即可像 MATLAB `%%` 一样逐块运行！

# %% 1. 初始化环境并查看全批次数据 QC 质检红黄绿灯汇总表
import os
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if (PROJECT_ROOT / "scripts").exists():
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
elif PROJECT_ROOT.name == "scripts":
    sys.path.insert(0, str(PROJECT_ROOT))
    PROJECT_ROOT = PROJECT_ROOT.parent

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import pandas as pd
import mne
from config_profiles import detect_project_profile
from qc_engine import load_eeg_any_format, evaluate_raw_qc
from preprocess_pipeline import apply_qc_and_manual_annotations, load_manual_sidecar

DATA_ROOT = PROJECT_ROOT / "data"
REPORT_ROOT = PROJECT_ROOT / "reports"
PREPROC_ROOT = PROJECT_ROOT / "preprocessed"
master_csv = REPORT_ROOT / "qc_summary_all_batches.csv"

if master_csv.exists():
    df_qc = pd.read_csv(master_csv)
    print("✅ 已加载跨批次全量 QC 汇总表（可在 Positron 右上角 Variables 面板点击 `df_qc` 浏览）：\n")
    print(df_qc[["batch_folder", "filename", "triage_status", "effective_rank", "bad_channels", "emg_masked_pct", "final_clean_sec"]])
else:
    print("⚠️ 尚未生成 QC 汇总表，请先在终端运行 `bash run_eeg_pipeline.sh`！")

# %% 2. 选择批次文件夹与文件名，加载并查看详细秒级肌电/伪迹定位
# 👇 协作者只需修改下面这两行即可切换任意批次与被试！
TARGET_BATCH = "raw_resting_test"
TARGET_FILENAME = "16jyt_rsPT1_mt.set"

target_path = DATA_ROOT / TARGET_BATCH / TARGET_FILENAME
raw, meta = load_eeg_any_format(str(target_path))
n_eeg = len(mne.pick_types(raw.info, eeg=True, exclude=[]))
profile = detect_project_profile(n_eeg)
qc_result = evaluate_raw_qc(raw, str(target_path), profile, meta=meta)
manual_prev = load_manual_sidecar(REPORT_ROOT / "manual_decisions", target_path.stem)

print(f"\n📌 当前检查: [{TARGET_BATCH}] {TARGET_FILENAME} ({profile.project_name_zh})")
print(f"📌 自动分流状态: {qc_result.status} | 有效秩 Rank: {qc_result.effective_rank}/{qc_result.expected_full_rank}")
for r in qc_result.reasons_zh:
    print("   -", r)
for s in qc_result.flagged_segments:
    print(f"   ⏱️ {s.onset_sec:.1f}s ~ {s.onset_sec + s.duration_sec:.1f}s [{s.label}] 涉及导联: {s.channels} -> {s.detail_zh}")

# %% 3. 弹出交互式滚动脑电波形窗口 (对应 EEGLAB: Plot -> Channel data (scroll))
raw_scroll = raw.copy()
nyq = raw_scroll.info["sfreq"] / 2.0
if nyq > 51.0:
    raw_scroll.notch_filter([50.0], picks="eeg", verbose="ERROR")
raw_scroll.filter(0.5, min(45.0, nyq - 1.0), picks="eeg", verbose="ERROR")
raw_scroll.info["bads"] = list(manual_prev.get("bad_channels", qc_result.bad_channels))
apply_qc_and_manual_annotations(raw_scroll, qc_result, manual_prev)

try:
    mne.viz.set_browser_backend("qt")
except Exception:
    pass

raw_scroll.plot(
    n_channels=min(32, len(raw_scroll.ch_names)),
    duration=10.0,
    scalings=dict(eeg=50e-6),
    title=f"Positron 脑电人工筛查 [{TARGET_BATCH}]: {TARGET_FILENAME}",
    block=True,
)
print("当前选定的坏导列表:", raw_scroll.info["bads"])

# %% 4. 绘制全导联功率谱密度与头皮地形图 (对应 EEGLAB: Plot -> Channel spectra and maps)
psd_fig = raw_scroll.compute_psd(fmin=1.0, fmax=45.0).plot(average=False, spatial_colors=True, show=True)

# %% 5. 保存人工筛查结果到 reports/manual_decisions/（重跑 Bash 自动生效！）
SUBJECT_DECISION = "KEEP"   # 若整份数据脑电被肌电彻底淹没无法挽救，改为 "REJECT"

auto_labels = {"BAD_EMG_MASKING", "BAD_EXTREME_AMP", "BAD_SPLICE"}
saved_manual_anns = [
    {
        "onset": round(float(ann["onset"]), 3),
        "duration": round(float(ann["duration"]), 3),
        "description": str(ann["description"]),
    }
    for ann in raw_scroll.annotations
    if str(ann["description"]).upper().startswith("BAD") and str(ann["description"]) not in auto_labels
]

sidecar_dir = REPORT_ROOT / "manual_decisions"
sidecar_dir.mkdir(parents=True, exist_ok=True)
out_json = sidecar_dir / f"{target_path.stem}_manual.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(
        {
            "batch_folder": TARGET_BATCH,
            "filename": TARGET_FILENAME,
            "source_filepath": str(target_path),
            "subject_decision": SUBJECT_DECISION,
            "bad_channels": list(raw_scroll.info["bads"]),
            "manual_annotations": saved_manual_anns,
            "reviewer_note": "Reviewed interactively in Positron Workbench",
        },
        f,
        ensure_ascii=False,
        indent=2,
    )
print(f"✅ 已保存人工筛选记录至: {out_json}")

# %% 6. 一键浏览第 2 阶段深度特征宽表 (1/f斜率, IAF, FAA, 微状态 A-D 与 dwPLI 脑网络)
feat_master_csv = REPORT_ROOT / "features_wide_all_batches.csv"
if feat_master_csv.exists():
    df_features = pd.read_csv(feat_master_csv)
    print("🧬 已加载全批次深度特征宽表（可在右上角 Variables 面板双击 `df_features` 像看 SPSS 数据表一样浏览）：\n")
    preview_cols = [
        "batch_folder", "clean_recording_id", "subject_id", "timepoint_tag", "state_tag",
        "aperiodic_exponent_global", "iaf_cog_hz", "faa_f4_f3_iaf", "dwpli_ind_alpha_frontoparietal",
        "ms_total_gev", "ms_switch_C_D_bidir", "graph_ind_alpha_efficiency"
    ]
    print(df_features[[c for c in preview_cols if c in df_features.columns]])
else:
    print("💡 尚未运行特征管线，可在终端执行 `bash run_eeg_pipeline.sh --analyze-only` 生成。")

# %% 7. 一键浏览吸烟线索双选择 Oddball ERP 四幕剧特征宽表 (P200, N200, P300, LPP & dSTOP_ΔLPP)
erp_master_csv = REPORT_ROOT / "erp_visit_wide_all_batches.csv"
if erp_master_csv.exists():
    df_erp = pd.read_csv(erp_master_csv)
    print("⚡ 已加载全批次吸烟线索 ERP 宽表（可在 Positron Variables 面板双击 `df_erp` 浏览）：\n")
    erp_preview_cols = [
        "batch_folder", "clean_recording_id", "subject_id", "timepoint_tag", "qc_triage_status",
        "key_reversal_blocks", "erp_dCue_N200_pre", "erp_dCue_P300_pre",
        "erp_dCue_LPP_early_pre", "erp_dCue_LPP_late_pre", "dSTOP_erp_dCue_LPP_total",
        "beh_dRT_ms_pre", "beh_dRT_ms_post"
    ]
    print(df_erp[[c for c in erp_preview_cols if c in df_erp.columns]])
else:
    print("💡 尚未运行 ERP 管线，可在终端执行 `bash run_erp_pipeline.sh --with-rseeg` 生成。")
