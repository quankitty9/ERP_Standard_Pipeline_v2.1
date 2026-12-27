# 🧠 正念戒烟 & MBSR 脑电 (`ERP` + `rsEEG`) 标准化质检、双流 ICA 预处理与特征工作台 (v2.2)

课题组统一制定的 **MNE-Python 双模态脑电（双选择吸烟线索 `Oddball ERP` + 三阶段静息态 `rsEEG`）自动化质检、慢波保护双流 `Picard ICA` 预处理、计算精神病学 `Wiener DDM` 与 `R 7-Wave MMRM` 纵向统计平台**。

---

## 🌟 合作伙伴零门槛使用方式（Windows 免安装离线 `.exe` 版）

> **完全不需要安装 Python、MNE 或 MATLAB，拔掉网线也能直接运行！**

1. 前往本仓库右侧 **[Releases 页面](../../releases)**（或顶部 **[Actions 页面](../../actions)** 最新构建产物的 `Artifacts`）下载 **`EEG_ERP_Workbench_Win64_Offline.zip`** 并解压到 D 盘任意目录；
2. 将脑电批次文件夹拖入 `data/` 目录（支持按 `baseline/ tr/ post/ 3m/ 6m/` 子文件夹摆放原始 `.bdf`，无需手动改文件名）；
3. 双击运行 **`脑电标准化处理工作台.exe`**：
   - 勾选 **🐟 完整 `.bdf` 一鱼两吃模式** ➔ 点击 **「🚀 一键开始自动处理」**；
   - 若列表中有 `🟡/🔴` 警示数据，选中后点击 **「🔍 弹出滚动波形与 ICA 窗口复核」**；
   - 处理完毕后点击底部绿色按钮 **「📦 一键生成轻量 `reports.zip` 回传包」**，将生成的十几 MB 报告包发给项目负责人即可！

---

## 📚 核心文档

- 📋 **[协作者交付与标准操作说明书 (`COLLABORATOR_HANDOFF_GUIDE.md`)](COLLABORATOR_HANDOFF_GUIDE.md)**（必读 SOP）
- 📖 **[EEGLAB 对照词典与人工复核图文教程 (`TUTORIAL_EEGLAB_TO_PYTHON.md`)](TUTORIAL_EEGLAB_TO_PYTHON.md)**
- 🏗️ **[开发者系统架构与跨模块数据契约蓝图 (`DEVELOPER_ARCHITECTURE_BLUEPRINT.md`)](DEVELOPER_ARCHITECTURE_BLUEPRINT.md)**

---

## 💻 开发者 / macOS 源码运行与本地打包

- **启动可视化工作台 GUI**：
  - macOS / Linux：`bash run_workbench_gui.sh`
  - Windows（源码模式）：双击 `run_workbench_gui.bat`
- **命令行一键运行（一鱼两吃）**：
  - macOS / Linux：`bash run_erp_pipeline.sh --with-rseeg --open-report`
  - Windows：`.\run_erp_pipeline.bat --with-rseeg --open-report`
- **在本地 Windows 机器构建离线 `.exe` 发行包**：双击运行 `build_windows_exe.bat`（自动产出 `dist\EEG_ERP_Workbench_Win64.zip`）。
