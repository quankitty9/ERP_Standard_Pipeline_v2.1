# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller 6+ `--onedir` Specification for Full-Offline EEG & ERP Workbench
============================================================================
Bundles Python 3.11 + MNE (including `lazy_loader` `.pyi` stubs & montages) + Picard ICA +
MNE-ICLabel (`.onnx` weights) + ONNXRuntime + PyQt6 + MNE-Qt-Browser into a fast-launching,
antivirus-friendly `--onedir` Windows distribution (`脑电标准化处理工作台.exe` + `_internal/`).
"""

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_submodules,
    copy_metadata,
)

SPEC_ROOT = Path(SPECPATH).resolve()
SCRIPTS_DIR = SPEC_ROOT / "scripts"

datas = []
binaries = []
hiddenimports = [
    "runtime_paths",
    "config_profiles",
    "qc_engine",
    "preprocess_pipeline",
    "spectral_fooof_engine",
    "dynamics_network_engine",
    "analyze_rs_features",
    "erp_qc_trigger_engine",
    "erp_preprocess_pipeline",
    "erp_component_engine",
    "ddm_computational_engine",
    "analyze_erp_features",
    "review_flagged_eeg",
    "scipy._cyutility",
    "scipy.sparse.csgraph._validation",
    "sklearn.utils._typedefs",
    "sklearn.utils._heap",
    "sklearn.utils._sorting",
    "sklearn.utils._vector_sentinel",
]

# Collect full data/stubs/binaries/submodules for dynamic & asset-heavy EEG packages
for pkg in (
    "mne",
    "mne_icalabel",
    "onnxruntime",
    "mne_qt_browser",
    "pyqtgraph",
    "qdarkstyle",
    "picard",
):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as exc:
        print(f"[WARN] collect_all({pkg}) warning: {exc}")

for sub_pkg in ("scipy", "sklearn", "pymatreader", "xmltodict", "h5py"):
    try:
        hiddenimports += collect_submodules(sub_pkg)
    except Exception:
        pass

# Explicitly collect ALL non-code assets (.elc/.tsv/.mat montages, .onnx ICLabel weights,
# .pyi lazy_loader stubs, icons, stylesheets, HTML templates) directly from package directories
# so PyInstaller hook filters can never omit runtime data assets!
import importlib as _importlib

_SKIP_CODE_EXTS = {".py", ".pyc", ".pyo", ".pyd", ".so", ".dylib", ".dll"}
for _asset_pkg in ("mne", "mne_icalabel", "mne_qt_browser", "qdarkstyle", "pyqtgraph"):
    try:
        _mod = _importlib.import_module(_asset_pkg)
        _pkg_root = Path(_mod.__file__).resolve().parent
        for _f in _pkg_root.rglob("*"):
            if not _f.is_file() or "__pycache__" in _f.parts or _f.suffix.lower() in _SKIP_CODE_EXTS:
                continue
            _rel_parent = _f.relative_to(_pkg_root).parent
            _dest_dir = str(Path(_asset_pkg) / _rel_parent) if str(_rel_parent) != "." else _asset_pkg
            datas.append((str(_f), _dest_dir))
    except Exception as _exc:
        print(f"[WARN] asset collection for {_asset_pkg}: {_exc}")

for _stub_pkg in ("scipy", "sklearn"):
    try:
        _mod = _importlib.import_module(_stub_pkg)
        _pkg_root = Path(_mod.__file__).resolve().parent
        for _pyi_f in _pkg_root.rglob("*.pyi"):
            _rel_parent = _pyi_f.relative_to(_pkg_root).parent
            _dest_dir = str(Path(_stub_pkg) / _rel_parent) if str(_rel_parent) != "." else _stub_pkg
            datas.append((str(_pyi_f), _dest_dir))
    except Exception as _exc:
        print(f"[WARN] .pyi stub collection for {_stub_pkg}: {_exc}")

# Copy importlib.metadata dist-info required at runtime by MNE / lazy_loader / ICLabel
for meta_pkg in (
    "mne",
    "mne-icalabel",
    "mne-qt-browser",
    "onnxruntime",
    "python-picard",
    "lazy-loader",
    "scipy",
    "scikit-learn",
    "numpy",
    "pandas",
    "matplotlib",
    "QtPy",
    "pyqtgraph",
    "pymatreader",
):
    try:
        datas += copy_metadata(meta_pkg)
    except Exception:
        pass

# Also bundle `scripts/*.py` inside `_internal/scripts` as fallback when external hot-patch `scripts/` is absent
datas += [(str(SCRIPTS_DIR), "scripts")]
datas = list(dict.fromkeys(datas))

# Strictly exclude competing Qt bindings & heavyweight unused ML/notebook frameworks
excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "tensorflow",
    "cupy",
    "PyQt5",
    "PySide2",
    "PySide6",
    "tkinter",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
]

a = Analysis(
    [str(SCRIPTS_DIR / "eeg_workbench_gui.py")],
    pathex=[str(SPEC_ROOT), str(SCRIPTS_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="脑电标准化处理工作台",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # Keep UPX OFF so Windows Defender / 360 / Huorong never false-flag compressed DLLs!
    console=False,
    disable_windowed_traceback=True,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="EEG_ERP_Workbench_Win64",
)
