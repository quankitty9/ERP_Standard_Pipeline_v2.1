# 📦 正念戒烟脑电 (`ERP` + `rsEEG`) 标准化质检、预处理与特征工具包 — 协作者交付与操作说明书 (v2.0)

欢迎使用课题组统一制定的 **MNE-Python 双模态脑电（双选择吸烟线索 `ERP` + 静息态 `rsEEG`）自动化质检、双流 ICA 预处理与深度特征提取平台**！
本工具包同时支持：
- **项目一（主力）：64 导联正念戒烟 RCT 项目**（支持 **原始完整 `.bdf` 一鱼两吃：一键同时产出 `ERP` 线索反应 + `rs1/mt/rs2` 三阶段静息态特征**！）
- **项目二：16 导联正念减压（MBSR）静息态项目**

> **🚨 核心原则（必读）**：
> 1. **您不需要写任何 Python/MATLAB 代码，也请彻底停止使用旧版 EEGLAB / ERPLAB 手工切静息段、跑 ASR 或跑旧版 `.m` 脚本！**
> 2. 当时采集时外接通道 `EXG1~EXG8` 未贴电极，新管线已自动安全剥离外电、采用 **64 导全脑平均参考 (`CAR`) + 慢波保护双流 `Picard ICA`**，自动留存全套六步临床审计日志（Log）供顶刊审稿核查。

---

## 一、工具包目录说明（请勿移动内部脚本）

解压后您将看到以下核心文件（若使用 **Windows 离线免安装版**，已内置全套脑电引擎，**无需安装 Python 或联网配置环境**）：

```text
EEG_ERP_Workbench/
├── 脑电标准化处理工作台.exe         # 🌟 Windows 零门槛可视化桌面工作台（双击即用，无需敲命令！）
├── run_workbench_gui.bat / .sh     # 🖥️ 源码模式下的一键图形界面启动器（Windows / Mac）
├── run_erp_pipeline.bat            # 🪟 Windows 命令行入口：吸烟线索 ERP (+ 支持 --with-rseeg 一鱼两吃!)
├── run_erp_pipeline.sh             # 🍎 Mac 一键入口：吸烟线索 ERP (+ 支持 --with-rseeg 一鱼两吃!)
├── run_eeg_pipeline.bat            # 🪟 Windows 一键入口：纯静息态 rsEEG 独立处理
├── run_eeg_pipeline.sh             # 🍎 Mac 一键入口：纯静息态 rsEEG 独立处理
├── run_rct_stats.sh                # 📊 R 7时间点纵向 MMRM 混合模型与中介统计一键入口
├── COLLABORATOR_HANDOFF_GUIDE.md   # 📋 本协作者交付与摆放规范说明书（必读！）
├── TUTORIAL_EEGLAB_TO_PYTHON.md    # 📖 旧版 EEGLAB 对照词典与人工复核图文教程
├── DEVELOPER_ARCHITECTURE_BLUEPRINT.md # 🏗️ 开发者系统架构与跨模块数据契约蓝图
├── scripts/                        # ⚙️ 核心质检、双流ICA、ERP四幕剧、1/f频谱、微状态与脑网络引擎
└── data/                           # 📥【唯一数据投递区】请按下方规范把文件夹拖入这里！
```

---

## 二、协作者标准操作四步法（SOP）

### 第 1 步：按波次文件夹规范摆放原始 `.bdf` 数据（极重要！）

#### ✅ 推荐摆放方式 A：按随访波次建子文件夹（最契合课题组现有习惯！）
即使采集保存的 `.bdf` 文件名只有被试编号（如 `16jyt.bdf`、`17hj.bdf`，不含波次后缀），您也**完全不需要逐个手动改文件名**！只需按随访波次分好子文件夹，整体拖进 `data/` 即可——程序会自动读取父文件夹名称识别波次，并自动生成绝不重名的唯一编号（如 `16jyt_BS`、`16jyt_POST`、`16jyt_3M`）：

```text
data/
└── batch_2026_all/                 # 您可以起任意批次总文件夹名（脑电共采集 5 个波次：0w/1w/2w/12w/24w）
    ├── baseline/                   # 识别为 W0 基线 [第0周] (支持写: baseline, bs, pre, 基线)
    │   ├── 16jyt.bdf
    │   ├── 17hj.bdf
    │   └── 18hs.bdf
    ├── tr/                         # 识别为 W1 干预培训期 [第1周] (支持写: tr, train, 培训)
    │   └── 16jyt.bdf
    ├── post/                       # 识别为 W2 干预后 [第2周] (支持写: post, pt, pt1, 干预后, 结课)
    │   └── 16jyt.bdf
    ├── 3m/                         # 识别为 W4 三个月随访 [第12周] (支持写: 3m, pt3m, fu3, 三月)
    │   └── 16jyt.bdf
    └── 6m/                         # 识别为 W5 六个月随访 [第24周] (支持写: 6m, pt6m, fu4, 六月, 半年)
        └── 16jyt.bdf
    # 注：第4周（1M）仅采集临床量表（无脑电 .bdf），第8周既无量表也无脑电！
```

#### ✅ 兼容摆放方式 B：直接在文件名中带波次后缀
如果您已经把文件名改成了 `被试编号_波次.bdf`（如 `16jyt_BS.bdf`、`16jyt_PT1.bdf`、`16jyt_3M.bdf`、`16jyt_6M.bdf`），直接放在同一个文件夹（如 `data/erp_batch1/`）里也完全支持！程序会**优先识别文件名中的波次标签，若文件名无波次则自动向上读取父文件夹名**。

#### 🚫 三条严禁踩坑红线：
1. **严禁把以前手工切出来的 `baseline_processed/*.set` 当作 ERP 数据投递！** 那些 `.set` 文件只保留了 3 段静息态（`54/48/54`），里面的 `800` 个吸烟/中性图片试次（`49/50`）已被彻底剪掉！跑 ERP（以及一鱼两吃）**必须使用原始约 300MB、时长约 45 分钟的 `.bdf` 原件**（若误放了纯静息 `.set`，程序会自动识别并安全拦截跳过）。
2. **不要再手工用 EEGLAB 切 `rs1 / mt / rs2`！** 一份原始 `.bdf` 里已经自带 `54 (前静息 rs1)`、`48 (5分钟 STOP 正念音频 mt)`、`54 (后静息 rs2)` 和 `4 个 Oddball Block`，开启下方的 `--with-rseeg` 参数即可全自动无损切分并跑完两套分析！
3. **防休眠提醒**：大批量处理（如 `>30` 份 `.bdf`）前，请将电脑电源设为**「从不自动睡眠」**。

---

### 第 2 步：启动处理（推荐直接双击「可视化工作台」，无需敲任何命令！）

#### 🌟 方式一（零门槛最推荐）：双击图形界面一键运行
- **🪟 Windows 离线免安装版**：直接双击 **`脑电标准化处理工作台.exe`**（源码版可双击 `run_workbench_gui.bat`，Mac 运行 `bash run_workbench_gui.sh`）：
  1. 顶部状态栏会自动完成**内置离线脑电引擎健康自检**；
  2. 选择 **`🐟 完整 .bdf 一鱼两吃`**（或仅跑 `ERP` / 仅跑纯静息态 `rsEEG`），点击 **「🚀 一键开始自动处理」**；
  3. 处理完后在窗口第 3 步表格中点击 `🟡/🔴` 警示记录，点 **「🔍 弹出滚动波形与 ICA 窗口复核」** 即可点选坏导并在图形弹窗中保存复核结论；
  4. 全部完成后点击底部绿色按钮 **「📦 一键生成轻量 reports.zip 回传包」**，直接拖入微信/飞书发送即可！

---

#### 💻 方式二（命令行批处理模式，供进阶用户或服务器使用）

打开 **Positron**（菜单 `File -> Open Folder` 打开本工程目录，点击下方 `Terminal` 终端标签页）：

#### 🐟 场景 A（最推荐！）：手里是原始完整 `.bdf`，想一键同时跑完【ERP 线索反应】+【rsEEG 三阶段静息态】
- **🪟 Windows 电脑**：
  ```powershell
  # 自动处理全部批次（同时产出 ERP 报告 + 自动无损切出 rs1/mt/rs2 产出 rsEEG 报告！）
  .\run_erp_pipeline.bat --with-rseeg --open-report

  # 若只想单独跑某一个批次文件夹（如 batch_2026_all）：
  .\run_erp_pipeline.bat --batch batch_2026_all --with-rseeg --open-report
  ```
- **🍎 Mac 电脑**：
  ```bash
  # 自动处理全部批次（一鱼两吃：ERP + rsEEG 全套自动完成！）
  bash run_erp_pipeline.sh --with-rseeg --open-report

  # 若只想单独跑某一个批次文件夹（如 batch_2026_all）：
  bash run_erp_pipeline.sh --batch batch_2026_all --with-rseeg --open-report
  ```

#### ⚡ 场景 B：只想单独跑【ERP 线索反应】（不跑静息态）
- Windows：`.\run_erp_pipeline.bat --open-report`
- Mac：`bash run_erp_pipeline.sh --open-report`

#### 🌊 场景 C：手里只有已经切好的纯静息态文件（如 16 导 MBSR 项目或旧版纯静息 `.set`）
- Windows：`.\run_eeg_pipeline.bat --open-report`
- Mac：`bash run_eeg_pipeline.sh --open-report`

---

### 第 3 步：对照红黄绿灯网页报告，仅对少数警示数据做复核

运行结束后，浏览器会自动打开：
- **ERP 总导航页**：`reports/ERP_INDEX_ALL_BATCHES.html`
- **rsEEG 总导航页**：`reports/INDEX_ALL_BATCHES.html`

| 状态标识 | 在 ERP 管线中的触发条件 | 协作者需要做的动作 |
| :--- | :--- | :--- |
| **🟢 `PASS`** | 导联完好、4 个 Block 按键准确率 `>=75%`、音频前后干净正确吸烟试次均 `>= 30` 次 | **直接放行！无需人工干预！** |
| **🟡 `MANUAL_REVIEW`** | ① 某单个 Block 出现 **`KEY_REVERSAL`（疑似左右键记反，如把中性键和吸烟键按反导致单轮正确码 `<=20%` 但按键率 `>=80%`）**；<br>② 干净吸烟试次在 `15~29` 次之间；或坏导 `>6` 根 | 先点开网页上的 **「📊 四宫格看板」**：<br>• 若仅为单轮**左右键记反**且波形清晰：**无需重跑或手动删改**！管线已在宽表中自动同时导出了 `_corr`（严格正确按键主轨）与 `_allresp`（全有效按键敏感性挽救轨）双轨数据；<br>• 若发现漏标坏导，运行下方 `--review` 花 30 秒点选坏导即可 |
| **🔴 `REJECT_OR_HEAVY_CLEAN`** | 音频前或后干净吸烟试次 `< 15` 次、全任务漏按率 `> 25%`、或坏导 `> 12` 根 | 运行 `--review` 打开波形确认：若确系被试睡着未按键或脑电被严重肌电彻底淹没，输入 `r` 确认标记剔除（`REJECT`） |

**ERP 交互式人工复核命令**：
- Windows：`.\run_erp_pipeline.bat --review`
- Mac：`bash run_erp_pipeline.sh --review`
- 复核保存后（决策自动记录于 `reports/manual_decisions/`），重跑一次批处理命令即可自动生效！

---

### 第 4 步：工作成果打包回传规范（非常重要！）

处理与复核完毕后，**严禁将体积达几十 GB 的 `data/`（原始 `.bdf`）或 `preprocessed/`（中间 `.fif`）发到微信/飞书群**！
- 请将 `data/` 与 `preprocessed/` 妥善保存在实验室本地移动硬盘备份；
- 您**只需将轻量级的 `reports/` 文件夹**（内含 `erp_visit_wide_all_batches.csv`、`features_wide_all_batches.csv`、全部看板图、红黄绿灯总览网页、`manual_decisions/` 及六步审计 `logs/`，通常仅十几 MB）压缩为 `.zip` 发给项目负责人，即可一键汇入 `run_rct_stats.sh` 完成 7 波次纵向 `MMRM` 与中介统计！
