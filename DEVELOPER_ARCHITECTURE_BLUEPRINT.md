# 🏗️ 多模态神经电生理与纵向 RCT 分析平台 — 开发者架构蓝图 (Developer Architecture Blueprint)

> **设计哲学（Engine-First & Contract-Driven）**
> 本管线遵循 **「算子进引擎（Engine），调度归管线（Pipeline），跨语言靠数据契约（Schema Contract），硬件按密度分级（Density-Gated Profiles）」** 的四项核心软件工程准则。
> 未来无论接入 **吸烟线索反应 `ERP`**、升级 **BioSemi `128/256` 导联高密度脑电**，还是融合 **`T1w/T2w` 个体解剖核磁共振源定位（ESI）**，都无需推翻现有目录与统计代码——只需在蓝图预留的分支插槽（Extension Slots）中挂载新 Engine 并注册 `ProjectProfile` 即可。

---

## 一、全局系统拓扑图（当前已投产主干 vs 未来扩展分支）

下面这张架构图展示了**实线已投产模块（v1.0 `16ch/64ch rsEEG` + v2.0 `双选择 Oddball ERP & BDF 一鱼两吃` + `R 7-Wave 多模态 MMRM`）**与**虚线预留扩展分支（v3.0 `256ch + T1w MRI 源空间`）**之间的精确挂载关系：

```mermaid
flowchart TD
    subgraph L0["Layer 0: 多源数据投递仓 (data/)"]
        D_EEG["原始脑电 (.bdf 一鱼两吃 / .set+.fdt)\n16导 | 64导 | 未来 128/256导"]
        D_DIG["未来: 3D 光学电极坐标\n(.pos / .elc / Structure Sensor)"]
        D_MRI["未来: 个体结构核磁\n(T1w + T2w -> FreeSurfer subjects/)"]
        D_CLIN["临床纵向随访量表\n(data/clinical_scales.csv)"]
    end

    subgraph L1["Layer 1: 硬件配置与自动分流中心 (config_profiles.py)"]
        PROF["ProjectProfile 注册表\ndetect_project_profile()"]
        P16["mbsr_16ch\n稀疏导联护脑模式"]
        P64["smoking_64ch\n标准64导满秩 + ERP慢波保护模式"]
        P256["未来分支: hd_256ch_mri\nBioSemi A-H 256导 + BEM源定位模式"]
        PROF --> P16
        PROF --> P64
        PROF -.-> P256
    end

    subgraph L2["Layer 2: 质检与信号清洗核心引擎 (QC & Preprocessing Engines)"]
        QC["qc_engine.py\nload_eeg_any_format()\nevaluate_raw_qc() [含BioSemi共模与50Hz校正]"]
        MAN["人工复核闭环\nreview_flagged_eeg.py (--erp)\nreports/manual_decisions/*.json"]
        PRE["preprocess_pipeline.py\nrun_standardized_preprocessing()\nPicard ICA + ICLabel + 单次球面插值"]
        ERP_PRE["✅ 已投产 v2.0: erp_qc_trigger_engine.py + erp_preprocess_pipeline.py\n4-Block/Trigger48审计 + 按键反转法医 + 一鱼两吃切分 + 0.1-30Hz双流ICA"]
        QC --> PRE
        MAN --> PRE
        QC --> ERP_PRE
        MAN --> ERP_PRE
        ERP_PRE -->|"--with-rseeg 无损切出 rs1/mt/rs2"| PRE
    end

    subgraph L3["Layer 3: 神经特征与源空间核心算子层 (Feature & Inverse Engines)"]
        SPEC["spectral_fooof_engine.py\nfit_specparam_1f() [1/f + 周期峰] + IAF自适应\nFAA(CAR/CSD) + 多尺度熵(RCMSE τ=1..20) + LZC + 谱熵"]
        DYN["dynamics_network_engine.py\n64导微状态(A-D) + Bootstrap dwPLI + 加权图论"]
        ERP_ENG["✅ 已投产 v2.1: erp_component_engine.py + ddm_computational_engine.py\nP200/N200/P300/LPP + ERSP + ITPC/PPC + Task-ISPC + 运动Beta回弹 + Wiener EEG-DDM"]
        MRI_ENG["未来分支 B: source_mri_engine.py\nT1w/T2w 3层BEM + ICP配准 + eLORETA/LCMV\ndACC / 前岛叶 / dlPFC 源空间 dwPLI"]
    end

    subgraph L4["Layer 4: 跨语言标准数据契约层 (reports/ 宽表与长表契约)"]
        CSV_W["主键契约: subject_id + timepoint_tag + state_tag\nfeatures_wide_all_batches.csv + erp_visit_wide_all_batches.csv\n(+ preprocessed/<batch>/features/erp_single_trials_ddm_all.csv.gz)"]
    end

    subgraph L5["Layer 5: R 纵向 RCT 统计与制图引擎 (r_rct_pipeline/)"]
        R_M1["01_schema_and_merge.R\n7波次时间轴对齐 + rsEEG/ERP/DDM合流 + MAR失访审计"]
        R_M2["02_mmrm_and_piecewise_engine.R\nICH-E9 非结构化 MMRM + 分段斜率LMM + ICC"]
        R_M3["03_brain_behavior_and_mediation.R\n个体内/间波动解耦 + 1000次Bootstrap中介 + 6个月无复吸 Cox 生存回归"]
        R_M4["04_7wave_plots_and_html_report.R\n临床+rsEEG+ERP出版级轨迹图 + Hedges' g森林图 + HTML总报"]
        R_M1 --> R_M2 --> R_M3 --> R_M4
    end

    D_EEG --> PROF
    PROF --> QC
    PRE --> SPEC
    PRE --> DYN
    ERP_PRE --> ERP_ENG
    PRE -.-> MRI_ENG
    D_DIG -.-> MRI_ENG
    D_MRI -.-> MRI_ENG
    SPEC --> CSV_W
    DYN --> CSV_W
    ERP_ENG --> CSV_W
    MRI_ENG -.-> CSV_W
    CSV_W --> R_M1
    D_CLIN --> R_M1
```

---

## 二、当前核心 Engine 注册表与函数职责边界（Function Registry）

为避免「面条式脚本」，所有数学计算、信号检测与统计推断必须封装为**无副作用（Pure / Stateless）的 Engine 函数**，而外层 `*_pipeline.py` 只负责文件遍历、日志记录与图表拼装。

### 2.1 Python 信号与特征引擎（`scripts/`）

| 所属模块文件 | 核心类 / 函数签名 | 输入 ➔ 输出契约 | 科学职责与硬边界 |
| :--- | :--- | :--- | :--- |
| `config_profiles.py` | `ProjectProfile` (dataclass)<br>`detect_project_profile(n_channels, forced_project)` | `int` 导联数 ➔ `ProjectProfile` 实例 | **唯一参数真值源（Single Source of Truth）**：锁定采样率、陷波、带通、坏导上限、`ICA` 模式。新增设备（如 `256导`）只在此处新增 Profile |
| `qc_engine.py` | `load_eeg_any_format(filepath)`<br>`evaluate_raw_qc(raw, filepath, profile, meta)` | 任意原始脑电路径 ➔ `(BaseRaw, meta)` ➔ `QCMetrics` | 自动剥离外电/Trigger通道、恢复 `15ch+Cz`、无偏相关矩阵有效秩检测、正念高 Alpha 保护锁、物理导电膏桥接检测（`r>0.996`）、秒级 `BAD_EMG_MASKING` 与 `BAD_SPLICE` 定位 |
| `preprocess_pipeline.py` | `run_standardized_preprocessing(...)`<br>`write_subject_audit_log(...)` | `BaseRaw + QCMetrics + manual_json` ➔ 清洗后 `BaseRaw (.fif) + ICA (.fif) + 六步审计 Log` | 双流滤波（`1Hz` 副本跑满秩 `Picard Extended Infomax ICA` + `ICLabel` ➔ 权重回投 `0.5–45Hz` 主信号）➔ **全流程仅执行一次球面样条插值** ➔ 重参考 `CAR` |
| `spectral_fooof_engine.py` | `fit_specparam_1f(freqs, psd, fmin=2, fmax=38)`<br>`rcmse_multiscale_entropy_epochs(...)`<br>`lempel_ziv_complexity_channels(...)`<br>`extract_spectral_and_complexity_features(...)` | `mne.Epochs` ➔ `SpecParamFit` + 标量字典 + `RCMSE(τ=1..20)` 曲线 + 长表行 | 在 `[2, 38] Hz` 解耦 `1/f` 非周期背景斜率（$\chi$）与纯周期振荡峰值；计算后部 `IAF` 自适应频段、`FAA`（`CAR` 与 `>=32导 CSD`）、**精细复合多尺度样本熵 `RCMSE`（细尺度 $\tau=1\text{–}5$ vs 粗尺度 $\tau=11\text{–}20$）**、**Hilbert 包络 `LZC` 复杂度**、谱熵、排列熵与 **Bootstrap 等时长校准** |
| `dynamics_network_engine.py` | `fit_batch_group_microstates(...)`<br>`backfit_subject_microstates(...)`<br>`extract_dwpli_and_network_features(...)`<br>`compute_weighted_graph_metrics(...)` | `mne.Epochs` 列表 ➔ 批次标准微状态 `A-D` 模板 + 个体回投语法 + `dwPLI` 矩阵 | **严格按导联密度分级**：`<32导` 自动熔断微状态与图论，仅输出跨脑区粗颗粒抗容积导体 `dwPLI`；`>=32导` 开启批次级极性无关微状态聚类（匈牙利原型对齐）与 `64×64` 等密度加权图论（全局效率 $E_{\text{glob}}$、Onnela 聚类系数） |
| `analyze_rs_features.py` | `parse_eeg_recording_metadata(stem)`<br>`compute_within_subject_contrasts(df_wide)` | `*_desc-preproc_raw.fif` ➔ 宽表 + 长表 + 同被试结构化差值表 | 自动拆解 `subject_id / timepoint_tag / state_tag (rs1, mt, rs2)`，自动生成同波次 `mt-rs1`（引导态切换）、`rs2-rs1`（引导后余效）及跨波次相对基线差值 |
| `erp_qc_trigger_engine.py` | `parse_erp_recording_metadata(fp, root)`<br>`extract_and_audit_oddball_events(raw, fp)`<br>`extract_resting_segments_from_bdf(...)`<br>`prepare_task_cropped_raw_and_qc(...)` | 原始 `.bdf` ➔ `OddballEventAudit` + 无损静息态 `.fif` + 任务连续窗 `BaseRaw` | 双保险解析文件名/父目录波次；破译 `54/48/49/50/51/52/53` 五阶段结构；侦测单 Block 左右键记反（`KEY_REVERSAL`）；前额眨眼高幅保护锁；一鱼两吃无损切出 `rs1/mt/rs2` |
| `erp_preprocess_pipeline.py` | `run_erp_dual_stream_preprocessing(...)`<br>`evaluate_erp_triage_status(...)` | 任务窗 `BaseRaw + OddballEventAudit` ➔ `*_desc-erp-epo.fif` + 六步审计 Log | 剥离未贴 `EXG1-8`；`1.0Hz` 满秩 `Picard ICA + ICLabel` 权重回投 `0.1–30.0Hz` 慢波保护流；单次球面插值 + `64导 CAR`；输出带完整试次 `metadata` 的双轨干净分段 |
| `erp_component_engine.py` | `quantify_stage_erp_components(...)`<br>`quantify_stage_ersp_tfr(...)`<br>`quantify_stage_itpc_and_task_ispc(...)`<br>`extract_response_locked_beta_and_single_trials(...)` | `mne.Epochs` ➔ `P200/N200/P300/LPP` + `SME` + `ERSP` + `ITPC/PPC` + `Task-ISPC` + 运动皮层 `Beta ERD/PMBR` + 单试次特征表 | 在 `_corr` 与 `_allresp` 双轨上无偏量化四幕剧成分、4:1 等试次相位重置 `ITPC`/`PPC`、`FCz↔dlPFC/Pz` 瞬态相位同步 `Task-ISPC`、反应锁定运动区 `Beta 回弹 (PMBR)` 及单试次神经回归矩阵 |
| `ddm_computational_engine.py` | `wiener_first_passage_density(...)`<br>`fit_stage_wiener_ddm(...)`<br>`fit_single_trial_neural_ddm_links(...)` | 单试次 `DataFrame` ➔ `ddm_a, ddm_v_smk, ddm_v_neu, ddm_t0_sec` + `FMT➔a / ISPC➔a / LPP➔v` 耦合斜率 | 实现精确 Navarro-Fuss (2009) 解析级数 Wiener 首达时似然（含 5% 异常试次混合抗噪与经验贝叶斯 MAP 收缩先验），量化冲动抑制决策边界 $a$ 与单试次神经耦合 |
| `analyze_erp_features.py` | `plot_subject_erp_dashboard(...)`<br>`plot_batch_grand_average_erp(...)` | `*_desc-erp-epo.fif` ➔ `erp_visit_wide_all_batches.csv` + `erp_single_trials_ddm_all.csv.gz` + 看板 + HTML 导航 | 自动生成波次级 `_pre`, `_post`, `dSTOP_ = post - pre`（含 ERP + 相位连接 + DDM 参数）宽表直通 R `7-Wave MMRM`，并将单试次 `HDDM/brms` 建模表存入 `preprocessed/` |

### 2.2 R 纵向 RCT 统计引擎（`r_rct_pipeline/`）

| 所属模块文件 | 核心函数签名 | 统计职责与审稿合规设计 |
| :--- | :--- | :--- |
| `01_schema_and_merge.R` | `normalize_wave_code(x)`<br>`pivot_eeg_rs_mt_and_stop_delta(eeg_df)`<br>`compute_consort_and_mar_audit(df)` | 将各种时间点写法统一映射至 `[0, 1, 2, 4, 8, 12, 24] 周` 七波次标准轴；合并临床量表、三阶段静息态（含 `RCMSE/LZC`）与任务态 ERP/DDM；执行 `MAR` 随机缺失 Logistic 审计 |
| `02_mmrm_and_piecewise_engine.R` | `fit_mmrm_endpoint(visit_df, outcome_col)`<br>`fit_piecewise_lmm(visit_df, outcome_col)`<br>`fit_stop_state_3way_lme(...)`<br>`compute_longitudinal_stability_icc(...)` | 实现 ICH-E9 标准基线校正 `MMRM`（内置 **`Unstructured ➔ 异方差连续时间 AR(1) ➔ 复合对称` 三级协方差自动降级保护**）、`0–2周` 急性期 vs `2–24周` 维持期两段斜率模型、以及跨波次重测信度 `ICC` |
| `03_brain_behavior_and_mediation.R` | `fit_within_between_coupling(...)`<br>`fit_longitudinal_mediation(..., n_boot=1000)`<br>`fit_relapse_cox_survival(...)` | 拆解「个体间特质均值」与「个体内跨时间点波动」检验动态渴求耦合；执行严格时序锚定非参数 Bootstrap 中介检验；内置 **Cox 比例风险回归**检验结课期 `Δa / ΔLPP / RCMSE` 对 6 个月无复吸生存率的保护效应 |

---

## 三、跨模块「神圣不可破坏」的数据契约（Data Contracts）

未来无论增加多少新引擎，只要遵守以下 **3 条数据契约**，前后端（Python ➔ HTML 报告 ➔ R `MMRM`）就能零修改自动打通：

1. **三仓物理隔离契约**：
   - `data/<batch>/`：**只读**原始输入区（任何脚本严禁原地修改 `data/` 内文件）。
   - `preprocessed/<batch>/<project_subdir>/`：存放体积大的二进制中间产物（`*_desc-preproc_raw.fif`、`*_ica.fif`、`features/*.npz` 连接矩阵、未来的 `*-stc.h5` 源空间时序文件）。
   - `reports/<batch>/`：仅存放轻量级表格（`.csv`）、矢量/高清看板图（`.png`）、网页（`.html`）与审计日志（`logs/*.log, *.json`），确保整个 `reports/` 永远保持在几 MB 量级，方便跨团队秒传。
2. **宽表主键契约（Primary Key Schema）**：
   - 所有进入 R 统计管线的特征宽表，前 6 列必须包含：
     `batch_folder, clean_recording_id, subject_id, timepoint_tag, state_tag, qc_triage_status`
   - 新增特征只需在宽表右侧追加新列（例如 `erp_lpp_smoking_minus_neutral_uv` 或 `src_dacc_theta_power`），`r_rct_pipeline/run_rct_pipeline.R` 只需把新列名加入 `eeg_visit_outcomes` 列表即可自动跑完全套 7 波次 `MMRM`、森林图与纵向中介！
3. **人工干预可复现契约（Sidecar JSON）**：
   - 任何人工审核动作绝不直接手改 `.fif`，统一写入 `reports/manual_decisions/<stem>_manual.json`（记录 `subject_decision`、`bad_channels`、`manual_annotations`、`ica_exclude`），保证重跑 100% 可复现。

---

## 四、未来三大核心升级分支施工路线图（Extension Blueprints）

### 🌿 分支 A：事件相关电位与时频动力学分支（`ERP`: 吸烟线索反应范式）

> **目标**：在不改动 `rsEEG` 逻辑的前提下，支持同一套 BioSemi 64 导 / 16 导采集的认知任务（如吸烟图片 vs 中性图片 Cue-Reactivity `P300 / LPP`）。

1. **`config_profiles.py` 扩展字段**：
   - 在 `ProjectProfile` 中增加任务滤波参数：`erp_l_freq: float = 0.1`（**极关键**：`0.5 Hz` 高通会削平 `P300/LPP` 慢波并产生反向伪峰，`ERP` 主信号必须用 `0.1 Hz` 高通 + `30 Hz` 低通，而 `ICA` 依然在 `1.0 Hz` 高通副本上拟合并回投！）。
2. **新建引擎 1：`scripts/erp_qc_trigger_engine.py`**
   - `extract_and_audit_events(raw, trigger_map)`：自动读取 BioSemi `Status` 通道或 `.set` 事件表，检查总试次数、各条件（`Smoking` vs `Neutral`）试次平衡度、按键反应时（RT）异常值以及是否漏打 Trigger。
   - `build_clean_erp_epochs(raw_clean, events, tmin=-0.2, tmax=1.0, baseline=(-0.2, 0.0), ptp_reject_uv=120.0)`：输出干净分段，若任一核心条件有效试次数 `< 20`，自动将 `triage_status` 置为 `🟡 MANUAL_REVIEW` 或 `🔴 REJECT`。
3. **新建引擎 2：`scripts/erp_component_engine.py`**
   - `quantify_erp_components(evoked_dict)`：计算时间窗均值波幅（Mean Amplitude，比峰值波幅更抗噪！）与 50% 面积潜伏期（Fractional Area Latency）：
     - `P200` (`150–250 ms`, `Fz/FCz`)：早期线索注意捕获；
     - `P300` (`300–500 ms`, `Pz/CPz`)：动机显著性分配；
     - `LPP_early` (`400–700 ms`) & `LPP_late` (`700–1000 ms`, `CPz/Pz`)：持续渴求情绪加工；
     - 核心靶点差值列：`dCUE_LPP_uv = LPP(Smoking) - LPP(Neutral)`，直接拼入宽表送往 R `MMRM`！

---

### 🌿 分支 B：`256 导 BioSemi HD-EEG + T1w/T2w MRI + 3D 光学坐标` 个体源空间分支

> **目标**：当实验室升级至 128/256 导 BioSemi 并采集基线（或三波次）`T1w (+T2w)` 结构核磁与 3D 电极光学扫描时，解锁毫米级个体解剖约束皮层源定位（Individualized ESI）。

```mermaid
flowchart LR
    T1["个体 T1w (+T2w) MRI"] --> FS["FreeSurfer recon-all\n+ watershed/flash 3层BEM"]
    DIG["iPad 3D 光学电极扫描\n(Nasion/LPA/RPA + A1..H32)"] --> COREG["mne.coreg.Coregistration\n自动 ICP 头表配准 (误差 <2mm)"]
    FS --> COREG
    COREG --> FWD["正向头模型 Forward Solution\n(oct6 双侧 8196 皮层偶极子)"]
    FIF256["256导清洗后脑电\n(*_desc-preproc_raw.fif)"] --> INV["逆算子反演 (eLORETA / dSPM / LCMV)\nsource_mri_engine.py"]
    FWD --> INV
    INV --> PARC["HCPMMP1 / 成瘾-正念靶点脑区提取\ndACC | 前岛叶 | dlPFC | vmPFC | PCC\n源空间 1/f + 周期功率 + 正交化包络/dwPLI"]
```

1. **挂载步骤 1：在 `config_profiles.py` 注册 `BIOSEMI_256CH_MRI_PROFILE`**
   - 识别条件：`n_channels >= 128`（兼容 128 导 `A–D` 与 256 导 `A–H`）。
   - 电极命名兼容：BioSemi 256 导采用球面等距编码 `A1..A32, B1..B32, ..., H1..H32`（非 10-20 命名）。在 `qc_engine.py` 的 `load_eeg_any_format()` 中加入分支：
     - 若 `data/<batch>/digitizer/<subject_id>_<wave>.elc`（或 `.pos`）存在 ➔ 调用 `mne.channels.read_custom_montage()` 注入**当天真实三维实测坐标**（消除跨随访波次戴帽偏移误差！）；
     - 若未提供实测坐标 ➔ 自动回退至 `mne.channels.make_standard_montage("biosemi256")`。
   - 坏导与桥接阈值适配：256 导间距仅 `~1.5 cm`，将 `max_bad_channels_warn` 设为 `16`，`max_bad_channels_reject` 设为 `38`（`15%`），并在 QC 看板上增加**头皮二维桥接热力连线图**辅助助教改进打膏手法。
   - 256 导前额/后部头皮 ROI 映射：因为没有 `F3/F4` 名字，在 `spectral_fooof_engine.py` 中新增按**三维头皮球面坐标区域（Spatial Coordinate Mask）**自动选取左右前额叶对称电极簇与枕顶叶电极簇的函数 `_pick_roi_by_3d_sector(info)`，使原有全套头皮特征在 256 导等距帽上零改动直接运行！

2. **挂载步骤 2：新建独立源空间引擎 `scripts/source_mri_engine.py`**
   将以下 5 个核心函数放入该引擎，供 `analyze_rs_features.py` 和未来的 `erp_pipeline.py` 共同调用：
   - `ensure_subject_bem_and_src(subject_id, subjects_dir)`：读取 `FreeSurfer` 分割结果，构建 `oct6` 皮层源空间与三层边界元（`inner_skull, outer_skull, outer_skin`）导电率模型 `bem_sol`。**注意缓存机制**：若仅基线扫 1 次 `T1w+T2w`，`BS / POST / 6M` 三个波次共享同一个 `bem_sol`，仅根据每次戴帽的 3D 光学坐标重新生成 `trans` 配准矩阵！
   - `auto_coregister_dig_to_mri(raw_info, subject_id, subjects_dir, out_fig)`：利用 `mne.coreg.Coregistration` 自动完成鼻根/双耳标志点对齐 + 头表点云 ICP 迭代配准，并将头表配准误差（`median distance in mm`）写入审计 Log，导出 3D 配准质检截图。
   - `compute_inverse_stc_epochs(epochs, fwd, method="eLORETA", lambda2=1.0/9.0)`：利用静息基线或空载噪声协方差构建空间滤波器（`eLORETA` 无深度偏倚，或 `LCMV Beamformer`），将 256 导头皮分段反演至皮层网格。
   - `extract_addiction_mindfulness_roi_timeseries(stcs, src, subjects_dir, parc="aparc.a2009s")`：利用 `mne.extract_label_time_course(..., mode="pca_flip")` 提取戒烟与正念五大核心皮层靶区时序：
     1. **dACC（背侧前扣带回）**：渴求冲突监控与正念觉察中枢；
     2. **Anterior Insula（双侧前岛叶）**：尼古丁内感受渴求核心发生器（吸烟成瘾头号靶点！）；
     3. **dlPFC（背外侧前额叶）**：自上而下执行抑制控制；
     4. **vmPFC / OFC（腹内侧前额叶/眶额皮层）**：奖赏价值重估；
     5. **PCC / Precuneus（后扣带回/楔前叶）**：默认模式网络自我卷入。
   - `extract_source_space_network_features(roi_ts)`：直接在上述皮层源时序上直接复用我们已写好的 `fit_specparam_1f()`（算皮层每个脑区的真实 `1/f` 斜率与周期振荡！）和 `extract_dwpli_and_network_features()`（算 **`dlPFC ↔ 前岛叶`**、**`dACC ↔ PCC`** 的毫秒级源空间相位耦合！），彻底复用现有算子！

---

### 🌿 分支 C：多模态融合（T1 皮层厚度 + 脑电）与临床复吸预测分支（`r_rct_pipeline/`）

当未来具备 `T1w` 皮层形态学指标（FreeSurfer 导出的 `aparc_stats_thickness.csv`）与随访复吸生存时间（Time-to-Relapse）时，在 `r_rct_pipeline/` 中追加 `05_multimodal_and_relapse_survival.R`：
1. **结构-功能纵向联合混合模型**：将基线或三波次的**岛叶/前额叶皮层厚度**并入 `merged_7wave_visit_master.csv`，检验戒烟半年后皮层结构恢复与源空间 `dlPFC-Insula dwPLI` 增强的协同效应。
2. **复吸生存分析与个体获益预测**：调用 R 内置 `survival::coxph()` 检验干预结束时的神经调控增量（如 `dSTOP_dwpli`、`dAFTER_alpha` 或 `ΔLPP`）能否预测半年随访期内的**无复吸生存率（Relapse-Free Survival Hazard Ratio）**。

---

## 五、给未来开发者的「三步标准扩展守则」（Checklist）

以后每当您或团队成员想往这套系统里加一个新算法或新模态，只需按这 3 步走：
1. **先写纯算子**：在 `scripts/*_engine.py` 中写好独立函数，输入标准 `mne.Epochs`（或三维数组 `n_epochs × n_nodes × n_times`），返回 `{"scalars": {...}, "long_rows": [...]}` 字典，并附带 Bootstrap 等长抽样选项。
2. **挂入调度器与审计 Log**：在 `preprocess_pipeline.py` 或 `analyze_rs_features.py` 中根据 `profile`（导联数、是否有 MRI、是否有 ERP Trigger）决定是否开启该引擎，并将关键质量指标（如配准误差 `mm`、拟合 $R^2$、有效试次数）写入 `logs/` 审计文件。
3. **自动流向 R 端**：新增的标量键名会自动出现在 `features_wide_all.csv` 中，在 `r_rct_pipeline/run_rct_pipeline.R` 的终点数组里加上该列名，即可自动获得 7 波次 `MMRM` 轨迹图、`Hedges' g` 森林图与纵向中介检验结果。
