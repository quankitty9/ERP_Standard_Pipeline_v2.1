# 🧠 从旧版 EEGLAB 到 MNE-Python + Positron：双项目静息态脑电 (rsEEG) 标准化质检与预处理保姆级教程

欢迎使用本套标准化脑电质检（QC）与预处理流水线！本手册专为**之前习惯使用 MATLAB 旧版 EEGLAB、初次接触 Python 与 Positron 的协作者**编写。

**您不需要会写 Python 代码**——日常 90% 的批量质检与预处理只需运行**一行 Bash 命令**；只有当程序自动报警（如**严重肌电污染遮盖脑电、可疑坏导或电极桥接**）时，才需要用我们配好的 **Positron 前台交互窗口**像以前点 `EEGLAB -> Plot -> Channel data (scroll)` 一样点选确认。

---

## 目录
1. [两个项目的自动识别与分流设计](#一两个项目的自动识别与分流设计)
2. [零基础 3 分钟极速上手（Bash 一键批处理）](#二零基础-3-分钟极速上手bash-一键批处理)
3. [老版 EEGLAB 用户专属「概念对照词典」与避坑指南](#三老版-eeglab-用户专属概念对照词典与避坑指南)
4. [核心实战：如何识别与手工筛查「严重肌电遮盖脑电」？](#四核心实战如何识别与手工筛查严重肌电遮盖脑电)
5. [Positron 前台交互式人工复核保姆级指南（类 MATLAB 体验）](#五positron-前台交互式人工复核保姆级指南类-matlab-体验)
6. [输出结果解读与下游统计指标说明](#六输出结果解读与下游统计指标说明)
7. [新手常见问题解答 (FAQ)](#七新手常见问题解答-faq)

---

## 一、两个项目的自动识别与分流设计

本流程专为团队当前的两个独立静息态脑电（`rsEEG`）项目定制，**把所有数据放进文件夹后，脚本会自动按导联数识别项目并套用各自的标准化参数**，结果互不混杂：

| 对比维度 | 项目 A：正念戒烟项目 (`smoking_64ch`) | 项目 B：正念减压训练项目 MBSR (`mbsr_16ch`) |
| :--- | :--- | :--- |
| **导联规格** | **64 导联** (BioSemi / 标准 10-20 扩展系统) | **16 导联** (标准 10-20 稀疏导联系统；含在线 `Cz` 参考恢复) |
| **数据投递方式** | 直接把整个文件夹拖进 `data/`（哪怕不小心丢在根目录也会自动归入 `data/`） | 同左，支持把不同批次文件夹一起放进 `data/` |
| **报告与 Log 位置** | `reports/<你的文件夹名>/`（含网页总览、4宫格看板图与六步审计 Log） | `reports/<你的文件夹名>/`（按投递文件夹自动隔离，方便直接打包发群里） |
| **清洗数据位置** | `preprocessed/<你的文件夹名>/project_64ch_smoking/` | `preprocessed/<你的文件夹名>/project_16ch_mbsr/` |
| **采样率与滤波** | 统一降采样至 `256 Hz`；`50 Hz/100 Hz` 陷波 + `0.5–45 Hz` 零相位带通 | 先在原始高频带宽完成肌电扫描，再统一至 `256 Hz` + `50 Hz` 陷波 + `0.5–45 Hz` 带通 |
| **参考电极处理** | 剔除坏导干扰后执行全脑平均参考 (`CAR`) | 若文件为 `15导 + 在线Cz参考`，自动重建第 16 导 `Cz` 后转全脑平均参考（严守有效秩 `Rank=15`） |
| **坏导插值安全上限** | `> 6` 导预警人工核查，`> 12` 导 (`>20%`) 建议剔除 | 稀疏导联严格限制：`>= 1` 导即提示人工核查，`> 3` 导 (`>20%`) 禁止盲目插值建议剔除 |
| **ICA 去伪迹策略** | **高密度满秩模式**：`Picard (Extended Infomax)` + `ICLabel` 神经网络自动剔除高置信眨眼、心电、独立肌电成分 | **低密度保守护脑模式**：仅自动剔除明确的额极眨眼成分 (`Fp1/Fp2` 强相关 + `ICLabel`)，最多剔除 2 个成分，严防误删皮层脑电；肌电通过时间窗标记剔除 |

---

## 二、零基础 3 分钟极速上手（拖文件夹 + Bash 一键批处理）

### 第 1 步：把你的数据文件夹丢进来
直接把你要处理的脑电数据文件夹拖进项目下的 **`data/`** 目录（例如 `data/raw_resting_test/`）。
> 💡 **防呆贴心设计**：就算协作者手快直接把整个数据文件夹丢在了项目最外层根目录，也不用担心！运行脚本时会自动检测到，并整齐归入 `data/<文件夹名>/`，绝不会把根目录弄乱。

### 第 2 步：打开终端（任选其一）
- **方式 A（推荐，在 Positron 内）**：打开 **Positron** 软件 -> 菜单栏 `File` -> `Open Folder...` 选择本文件夹 -> 在下方 `Terminal`（终端）标签页输入命令。
- **方式 B（系统终端）**：macOS 打开「终端 (`Terminal.app`)」（Windows 用户打开 `Git Bash` 或 `WSL`），输入 `cd 你的文件夹路径` 回车。

### 第 3 步：运行一键命令
无需手动配环境（首次在新电脑运行会自动创建 `.venv` 并安装好 `MNE-Python` 全部工具包）：

```bash
# 1.【最常用】一键扫描 data/ 下所有批次文件夹，自动完成 QC + 预处理 + 在 reports/<文件夹名>/ 生成专属报告与 Log
bash run_eeg_pipeline.sh

# 2. 如果只想单独跑某一个刚丢进来的文件夹（例如 raw_resting_test）：
bash run_eeg_pipeline.sh --batch raw_resting_test

# 3. 处理完后直接用浏览器打开全部批次的报告总导航网页（红黄绿灯一目了然！）：
bash run_eeg_pipeline.sh --open-report

# 4. 如果你想把生成的报告和 Log 指定输出到任意自定义文件夹（比如桌面上的 my_qc_report）：
bash run_eeg_pipeline.sh --batch raw_resting_test --report-dir ~/Desktop/my_qc_report

# 5. 如果已跑完预处理，只想秒级重跑下游深度特征（1/f解耦、IAF、FAA、微状态与dwPLI脑网络）：
bash run_eeg_pipeline.sh --analyze-only

# 6. 如果只想快速体检数据质量生成报告与 Log、暂不导出重型 .fif 预处理文件：
bash run_eeg_pipeline.sh --qc-only

# 7.【人工筛查】一键弹出类似 EEGLAB eegplot 的滚动波形窗口，专门检查被标黄/标红的数据：
bash run_eeg_pipeline.sh --review
```

> 💡 **支持的数据格式**：不仅支持 EEGLAB 的 `.set`（含配套 `.fdt`），还**直接支持设备导出的原始数据**（BioSemi `.bdf`、Neuroscan `.cnt`、BrainVision `.vhdr`、`.edf`、MNE `.fif`）！**以后采集的新被试无需再先进 EEGLAB 转格式，直接把原始文件丢进来跑即可！**

---

## 三、老版 EEGLAB 用户专属「概念对照词典」与避坑指南

### 3.1 菜单与操作一对一翻译表

| 你以前在 EEGLAB 里的操作 | 对应的本套 MNE-Python 自动化机制 | 升级优势 |
| :--- | :--- | :--- |
| `File -> Load existing dataset` | `load_eeg_any_format()` | 自动读取 `.set/.bdf/.cnt/.vhdr/.edf`，自动匹配 `standard_1020` 电极三维坐标 |
| `Tools -> Filter the data` | `raw.notch_filter(50)` + `raw.filter(0.5, 45)` | 全项目锁定完全一致的零相位 FIR 滤波器参数，彻底消除人为手填参数不一致 |
| `Tools -> Clean_rawdata and ASR` | `qc_engine.py` 多维量化坏导 + 滑窗伪迹注释 | **不篡改正常脑电波形**，精确区分「肌电遮盖」与「正念高幅值 Alpha 波」 |
| `Plot -> Channel data (scroll)` | `bash run_eeg_pipeline.sh --review` 或 `raw.plot()` | 操作完全一致：点导联名变灰=标坏导；按 `a` 键鼠标拖拽=标红剔除坏段，**且自动保存 JSON 记录可随时复现！** |
| `Tools -> Decompose data by ICA` (`runica`) | `ICA(method='picard', extended=True)` | 数学上严格等价于 EEGLAB 的 `Extended Infomax`，但速度提升 **5~10 倍**，且自动检测真实有效秩（Rank） |
| `Tools -> Classify components using ICLabel` | `mne_icalabel.label_components()` | 内置同一套官方 `ICLabel` 神经网络模型，离线直接运行 |
| `Tools -> Interpolate electrodes` | `raw.interpolate_bads()` | 严格遵循**全流程只做一次球面样条插值**，且在 ICA 之后执行 |
| `Tools -> Re-reference the data` | `raw.set_eeg_reference('average')` | 自动排除坏导计算全脑平均参考（坏导噪声绝不会污染全脑均值！） |

### 3.2 ⚠️ 扫描现有数据时发现的 3 个旧版 EEGLAB 典型「隐形大坑」（必读！）

在对当前目录示例数据的体检中，程序捕获到了旧版 EEGLAB 手工流程留下的三个极易影响论文审稿的隐患，请团队后续处理新数据时务必规避：

1. **大坑一：重复两次 ASR + 两次插值导致的「严重秩亏缺 (Rank Deficiency)」**
   - 文件名如 `*_fil_res_asr_inter_IC_rej_re_asr2_inter_res_reref.set` 经历了两次 ASR、两次插值、两次重采样和两次重参考。
   - 表面上看仍有 `64` 个导联，但经矩阵奇异值检测，真实独立信息维度（Rank）只剩 **`46 ~ 52` 维**（丢失了 12~18 个自由度，多对相邻导联相关系数高达 `0.9996`！）。
   - **正确做法**：**请尽量找到未经处理的原始数据重新输入本脚本**；若只能用旧版已处理完的 `.set`，本脚本已内置智能识别（`LEGACY_PREPROCESSED`），只会统一滤波并检查残余伪迹，绝不盲目二次跑满秩 ICA。
2. **大坑二：`pop_rejepoch` 删段后直接转回连续数据 (`_con.set`) 丢失拼接边界**
   - 在 `004_CRPOST1_con.set` 和 `005_CRPOST1_con.set` 中，旧流程先切成 2 秒段删掉伪迹段，再拼回连续波形，却丢失了 `boundary` 标记，导致每 2 秒整数倍处出现最高 **`76.5 µV` 的垂直断崖阶跃**！直接滤波会产生假性振荡（滤波振铃）。
   - **本流程保护**：已自动扫描 2 秒拼接断层并补打 `BAD_SPLICE` 隔离保护罩。
3. **大坑三：不同操作员滤波截止频率不统一**
   - 同批 64 导数据中，`17hj` 在 `40 Hz` 被低通截断，而 `15wyf` 和 `16jyt` 却保留了直到 `128 Hz` 的高频能量与 `50 Hz` 工频残余（相差 100 倍！），算相对功率（Relative Power）时会造成严重系统偏差。本流程已自动将其统一校准至 `0.5–45 Hz`。

---

## 四、核心实战：如何识别与手工筛查「严重肌电遮盖脑电」？

在正念冥想与静息态采集中，被试久坐容易出现**咬牙（颞肌）、皱眉（额肌）、耸肩或颈部僵硬（枕颈斜方肌）**。当肌电（EMG）非常严重时，脑电（EEG）会被彻底遮盖，单靠自动算法强行滤波或删 ICA 成分会留下假象，**必须人工筛查确认**！

### 4.1 一眼看懂三类波形（人工复核黄金法则）

打开每个被试生成的 `*_qc_dashboard.png` 四宫格看板图和滚动波形窗口时，请对照以下特征：

| 现象类型 | 看板图与频谱图 (PSD) 表现 | 滚动波形窗口 (`raw.plot`) 表现 | 协作者正确处理动作 |
| :--- | :--- | :--- | :--- |
| **🚨 严重肌电污染遮盖脑电 (`BAD_EMG_MASKING`)** | 看板右上图导联 `EMG/Brain > 0.65`（红柱）；左下图 `20–45Hz` 粉红区能量不下落反而水平翘起，**把蓝色 `8–13Hz` Alpha 峰淹没**；右下图出现大片红区 | 波形变成**密集黑毛刷/锯齿毛刺状**（常见于 `T7, T8, FT7, FT8` 颞叶或 `O1, Oz, O2` 枕颈部），看不出平滑脑电波浪 | **局部几秒爆发**：确认已被红框 `BAD_EMG_MASKING` 盖住（或按 `a` 键补框选）；<br>**全程 >25% 都被黑毛刷淹没**：在复核终端输入 `r` 整份剔除该被试！ |
| **💎 正念高幅值生理 Alpha 波（千万别误删！）** | 看板左上图柱子标为**深蓝色 (`正念高Alpha保护`)**；左下图蓝色 `8–13Hz` 区域耸立起极高的光滑尖峰（如被试 `16jyt`） | 集中在后脑勺 `O1, O2, Oz, PO7, PO8`，呈**每秒约 10 个周期的圆润纺锤形优美正弦波**，哪怕幅值冲到 `120~150 µV` 也是健康冥想脑电！ | **严禁当成坏导或伪迹删除！** 程序已自动保护蓝色导联 |
| **🔌 坏导 / 参考桥接衰减 / 眨眼体动** | 坏导在左上图极高（红柱）或异常极低（如 `005` 号的 `C4` 仅 `1.96 µV` 且与邻近导联不相关） | **断路/松动**：一条导联独自剧烈乱飘；<br>**桥接衰减**：一条线几乎变成平直细线（如 `C4`）；<br>**眨眼**：`Fp1/Fp2` 出现对称大慢波鼓包（ICA 会自动去除，无需删段！） | **整条线坏/平**：点击左侧导联名变灰（交给程序球面插值）；<br>**突然大幅度抬头/吞咽乱晃**：按 `a` 键左键拖红框剔除该几秒 |

### 4.2 红黄绿灯三级分流标准

跑完 `bash run_eeg_pipeline.sh` 后，请先双击打开总导航页 `reports/INDEX_ALL_BATCHES.html`（或对应批次文件夹下的 `reports/<批次名>/QC_OVERVIEW_REPORT.html` 与 `MANUAL_REVIEW_CHECKLIST.md`）：
- **🟢 `PASS`（自动通过）**：无坏导超标、肌电遮盖 `< 5%`、干净时长充足 -> **直接放行，无需人工点开看波形！**
- **🟡 `MANUAL_REVIEW`（需人工复核）**：存在局部肌电爆发、疑似衰减/坏导（如 `005` 的 `C4`）、导电膏物理桥接（如 `16jyt`）、未标记拼接跳变（如 `004`）或旧数据秩亏缺 -> **按清单给出的精确秒数定位（如 `102–105s`），花 30 秒打开波形确认即可。**
- **🔴 `REJECT_OR_HEAVY_CLEAN`（严重污染警示）**：全段 `>= 25%` 时间脑电被肌电淹没、坏导 `> 20%`、或剔除伪迹后干净时长 `< 90 秒` -> **重点人工复核，若确认皮层节律无法挽救，直接标记剔除（`REJECT`）。**

---

## 五、Positron 前台交互式人工复核保姆级指南（类 MATLAB 体验）

我们为您提供了**两种**人工复核方式，任选最顺手的一种即可：

### 方式一：命令行交互引导式（最省心，零代码）
1. 在终端输入：
   ```bash
   bash run_eeg_pipeline.sh --review
   ```
2. 屏幕会自动列出所有批次的 `🟡` 和 `🔴` 被试编号，输入序号（如 `1`）回车，立即弹出高清滚动脑电波形窗口！
3. **在脑电波形窗口中的鼠标/键盘操作**：
   - **标坏导 / 取消坏导**：直接用鼠标左键点击左侧的导联名字（如 `C4`），名字和波形变浅灰色即代表标记为坏导；再点一次恢复。
   - **手动画框剔除严重肌电段**：按一下键盘 **`a` 键**（进入 Annotation 标注模式），按住**鼠标左键左右拖拽**，即可把肌电严重遮盖脑电的那几秒涂成红色坏段！
   - **擦除误标的红框**：在 `a` 标注模式下，用**鼠标右键**在红框上拖拽即可删除或缩短红框。
   - **调节波形大小与翻页**：按键盘 **`+` / `-`** 放大或缩小幅值（对应 EEGLAB 右下角 Scale 框）；按 **`←` / `→` 方向键**翻页。
4. 检查满意后，**直接点击左上角关闭波形窗口** -> 回到终端按提示回车确认保留（`K`）或整份剔除（`r`）。
5. 您的所有人工修改会自动存进 `reports/manual_decisions/<被试名>_manual.json`！最后再跑一次 `bash run_eeg_pipeline.sh --batch <批次名>`，程序就会把您的人工判断永久、可复现地融合进最终预处理数据与审计 Log 中！

### 方式二：使用 Positron 前台工作台分步运行（像用 MATLAB 一样！）
如果您喜欢在界面里一步步看变量表和频谱图：
1. 在终端运行一键唤醒命令（或手动打开 Positron 打开本文件夹）：
   ```bash
   bash run_eeg_pipeline.sh --positron
   ```
2. Positron 会自动识别我们配好的 `.venv` Python 环境，并打开 `scripts/positron_workbench.py`。
3. **Positron 界面与 MATLAB 对照**：
   - **左侧文件栏** = MATLAB 的 `Current Folder`
   - **中间代码区（带 `# %%` 分割线）** = MATLAB 脚本的 `%%` 分节（点击每节上方的 **`Run Cell`** 即可单独运行这一小步！）
   - **右上角 `Variables` 面板** = MATLAB 的 `Workspace`（点击里面的 `df_qc` 就能直接弹出电子表格查看所有批次被试的指标！）
   - **右下角 `Plots` 面板** = 显示功率谱和地形图
4. 只需在 **`# %% 2`** 里改一下 `TARGET_BATCH = "你的批次文件夹名"` 和 `TARGET_FILENAME = "你要看的文件名.set"`，依次点击第 1~5 节上方的 **`Run Cell`** 即可完成加载、看滚动波形、看头皮频谱图与保存人工决策！

---

## 六、标准分仓目录架构与输出结果说明

采用**「数据投递区 / 轻量报告中心 / 重型清洗数据仓」三仓分离架构**，即使多位协作者陆续把不同文件夹丢进来，也绝不会混在一起（且**永远不会修改或覆盖您的原始 `.set/.fdt` 文件！**）：

```text
pure/
├── data/                                    # 📥【数据投递区】协作者直接把数据文件夹拖到这里
│   ├── raw_resting_test/                    #   例如：64导正念戒烟原始数据批次
│   └── mbsr_16ch_sample/                    #   例如：16导正念减压数据批次
│
├── reports/                                 # 📊【轻量报告与审计Log中心】（体积小，可直接打包发微信/飞书/邮件！）
│   ├── INDEX_ALL_BATCHES.html               #   🌟 全局所有批次报告总导航页（一键进入 QC 报告或特征脑网络报告！）
│   ├── qc_summary_all_batches.csv           #   跨批次全量被试 QC 汇总表
│   ├── features_wide_all_batches.csv        #   跨批次全量被试深度特征总宽表（SPSS/JASP/Excel 直接打开！）
│   ├── manual_decisions/                    #   协作者人工筛查保存的 JSON 审计记录（保证 100% 可复现）
│   └── <批次文件夹名>/                       #   每个投递文件夹自动生成同名独立报告仓：
│       ├── QC_OVERVIEW_REPORT.html          #     【第1阶段】本批次原始质检图文总览网页
│       ├── MANUAL_REVIEW_CHECKLIST.md       #     本批次秒级人工筛查清单
│       ├── qc_summary.csv                   #     本批次 QC 指标表
│       ├── dashboards/                      #     *_qc_dashboard.png（4宫格质检与肌电时间轴看板图）
│       ├── logs/                            #     latest_run.log + *_preproc.log（六步审计Log）+ *_provenance.json
│       └── features/                        #     【第2阶段】预处理后自动化深度特征、微状态与脑网络报告仓：
│           ├── FEATURE_ANALYSIS_REPORT.html #       深度特征与微状态/脑网络图文网页报告
│           ├── features_wide_all.csv        #       SPSS/JASP 专用宽表（1行=1份数据，含全部靶点指标）
│           ├── features_long_roi.csv        #       R / Python 混合模型专用长表（按脑区×频段×指标展开）
│           ├── within_subject_contrasts.csv #       同被试配对差值表（自动计算 mt-rs 状态切换差值 / 前后差值）
│           ├── group_microstates_64ch.png   #       64导批次统一聚类的 A/B/C/D 标准微状态头皮地形图
│           └── dashboards/                  #       *_feature_dashboard.png（1/f剥离 + 地形图 + FAA + 微状态/dwPLI看板）
│
└── preprocessed/                            # 💾【重型清洗数据仓】（体积较大的 .fif、ICA 与 64×64 连接矩阵集中存放）
    └── <批次文件夹名>/
        ├── project_64ch_smoking/            #   【项目A：正念戒烟 64导】专属输出目录
        │   ├── *_desc-preproc_raw.fif       #     MNE 标准化预处理后的干净连续脑电数据
        │   ├── *_ica.fif                    #     保存的 ICA 权重矩阵
        │   ├── *_clean_bandpower.csv        #     单导联基础干净频谱表
        │   └── features/                    #     *_dwpli_matrices.npz (64×64矩阵) + group_microstates_64ch_templates.npz
        └── project_16ch_mbsr/               #   【项目B：正念减压 16导】专属输出目录（结构同上，安全拦截微状态与图论）
```

### 下游直接进统计软件（SPSS / JASP / R）的六大自动化特征模块
运行 `bash run_eeg_pipeline.sh` 后，第 2 阶段管线（`scripts/analyze_rs_features.py`）会自动对所有纯净 2 秒分段执行 **Bootstrap 等时长抽样校准**（默认每次抽取 30 段 = 60 秒重复抽样取均值，彻底消除不同录音有效时长不等造成的统计偏倚），并按 16 导与 64 导的物理边界科学分级输出：
1. **`1/f` 非周期背景与纯周期振荡解耦 (`specparam` / FOOOF)**：`aperiodic_exponent_global`（反映皮层兴奋/抑制比 E/I balance）、`aperiodic_offset_global`、拟合优度 `specparam_r2_global`，以及剥离 `1/f` 背景后的纯周期能量 `posterior_alpha_periodic_log10` 与 `fmt_theta_periodic_log10`。
2. **个体 Alpha 峰值频率 (`IAF`) 与个体化自适应频段**：自动计算后部脑区重心频率 `iaf_cog_hz` 与峰值 `iaf_paf_hz`，并以此锚定个体化低频/高频 Alpha（`[IAF-2, IAF]`、`[IAF, IAF+2]`）与个体化 Theta。
3. **情绪趋近偏侧化 (`FAA`) 与正念核心比值**：固定频段与 `IAF` 自适应的 `faa_f4_f3_iaf`、`faa_f8_f7_fixed`；**64 导额外自动计算无参考表面拉普拉斯锐化指标 `faa_csd_f4_f3_iaf`**（消除容积传导污染）；同时输出额中线 `FMT`、`Theta/Beta` 比值（`TBR`）及归一化排列熵（`perm_entropy_norm`）。
4. **同被试状态差值自动配对 (`within_subject_contrasts.csv`)**：自动从文件名识别 `被试编号`、`时间点 (BS/PT1/POST1)` 与 `状态 (mt正念态 vs rs静息态)`，自动生成同被试状态切换差值（$\Delta = \text{mt} - \text{rs}$ 或跨波次差值）。
5. **64 导专属：标准脑电微状态 (`Microstates A, B, C, D`)**：全批次极性无关聚类并与标准头皮空间原型对齐，输出总解释方差 `ms_total_gev`、各微状态平均持续时间（`ms_*_duration_ms`）、每秒发生率（`occurrence_hz`）、时间覆盖率（`coverage_pct`）以及突显-执行网络双向转换概率 `ms_switch_C_D_bidir`（*16 导自动安全禁用以防空间混叠假阳性*）。
6. **抗容积导体功能连接 (`dwPLI`) 与图论脑网络**：全频段抗零相位伪迹的去偏加权相位滞后指数（`dwPLI`）。**16 导与 64 导**均输出跨脑区粗颗粒连接（额-顶控制 `dwpli_*_frontoparietal`、额-枕调控、半球间连接）；**64 导额外输出全脑加权图论全局效率 `graph_*_efficiency` 与聚类系数 `graph_*_clustering`**。

---

## 七、新手常见问题解答 (FAQ)

**Q1：协作者把代码拷到自己的 Mac 或 Windows 电脑上怎么跑？**
> 只要把以下 4 样东西拷过去：`run_eeg_pipeline.sh`、`requirements.txt`、`TUTORIAL_EEGLAB_TO_PYTHON.md` 和 `scripts/` 文件夹（**不需要拷贝 `.venv` 文件夹**！）。协作者电脑只要装了 Python（3.10 以上）或 Positron，把数据文件夹丢进 `data/` 后第一次运行 `bash run_eeg_pipeline.sh`，脚本会自动建好 `data/`、`reports/`、`preprocessed/` 与 `.venv` 并装齐所有依赖包。

**Q2：为什么 `.set` 文件一定要和同名的 `.fdt` 文件放在一起？**
> 在 EEGLAB 格式中，`.set` 只存头文件信息（导联名、采样率等），真正的脑电电压矩阵存在同名的 `.fdt` 文件里。拷贝数据时请务必把 `.set` 和 `.fdt` 成对放在同一文件夹内。

**Q3：如果我想把生成的报告直接输出到自己指定的外部文件夹（比如桌面或共享网盘），怎么操作？**
> 只需加上 `--report-dir` 参数即可，例如：
> ```bash
> bash run_eeg_pipeline.sh --batch raw_resting_test --report-dir ~/Desktop/戒烟项目第一批质检报告
> ```

**Q4：如果我想在 Python 里读取预处理完的 `*_desc-preproc_raw.fif` 继续做连接性分析，怎么写？**
> 只需要两行代码：
> ```python
> import mne
> raw_clean = mne.io.read_raw_fif("preprocessed/raw_resting_test/project_64ch_smoking/15wyf_rsPT1_mt_desc-preproc_raw.fif", preload=True)
> epochs_clean = mne.make_fixed_length_epochs(raw_clean, duration=2.0, reject_by_annotation=True, preload=True)
> ```
> 注意 `reject_by_annotation=True` 会自动帮您跳过所有被自动或人工标红的肌电/伪迹区段！

---

## 八、七时间点纵向 RCT 混合模型 (MMRM) 与脑-行为耦合 R 管线

针对多时间点纵向随访（`基线 BS ➔ 干预培训 TR ➔ 干预后 POST ➔ 随访 FU1~FU4`）及存在间歇性缺失的临床试验数据，项目内置了开箱即用的 R 统计与出版制图管线（`r_rct_pipeline/`）：

```bash
# 1. 对当前已跑完的脑电特征表执行纵向个体轨迹质检（如检验全勤被试跨7个时间点的 IAF 稳定性；若已放入 data/clinical_scales.csv 则自动运行全套双组 MMRM！）
bash run_rct_stats.sh

# 2. 运行 N=90 (CON vs BMT) × 7波次全流程 MMRM + 分段斜率 + 纵向中介基准演示并打开报告网页
bash run_rct_stats.sh --demo-rct --open-report
```
- **临床量表接入模板**：参照 `data/clinical_scales_TEMPLATE.csv` 将量表另存为 `data/clinical_scales.csv`（自动兼容中英文列名与时间点写法），即可一键合并脑电与临床量表，输出 `reports/rct_stats/RCT_MMRM_ANALYSIS_REPORT.html`、各波次 `Hedges' g` 与 `FDR` 校正表、MAR 失访审计表及 4 张高清面板图。
