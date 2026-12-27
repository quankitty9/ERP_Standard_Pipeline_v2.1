#!/usr/bin/env python3
"""
Unified Runtime Path, Frozen-EXE & UTF-8 Console Resolver
=========================================================
Supports three execution modes seamlessly:
  1. Source mode (`python scripts/xxx.py` or `.bat` / `.sh` launchers)
  2. Frozen PyInstaller `--onedir` `.exe` mode (`sys.frozen == True`, where data/reports/preprocessed
     live alongside the `.exe`, NOT inside `_internal/` or `%TEMP%`)
  3. External hot-patch slot (`<exe_dir>/scripts/*.py` takes precedence over frozen bytecode when present,
     allowing 20 KB single-file scientific patches without re-shipping the 300 MB `.exe` bundle!)
"""

import os
import re
import sys
from pathlib import Path
from typing import Optional


def configure_utf8_stdio() -> None:
    """Prevent Windows cp936/gbk UnicodeEncodeError AND windowed-EXE NoneType stdout crashes."""
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                enc = getattr(stream, "encoding", "") or ""
                if enc.lower().replace("-", "") != "utf8":
                    stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def is_frozen_exe() -> bool:
    """Return True when running inside a PyInstaller / frozen executable bundle."""
    return bool(getattr(sys, "frozen", False))


def get_project_root(anchor_file: Optional[str] = None) -> Path:
    """
    Resolve workspace root containing `data/`, `reports/`, and `preprocessed/`.
    - Override via `PURE_PROJECT_ROOT` env var if explicitly set.
    - When frozen (`PyInstaller --onedir`), use the directory containing the `.exe`.
    - Otherwise, use the parent directory of `scripts/`.
    """
    env_root = os.environ.get("PURE_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    if is_frozen_exe():
        return Path(sys.executable).resolve().parent
    ref = Path(anchor_file).resolve() if anchor_file else Path(__file__).resolve()
    if ref.is_file():
        ref = ref.parent
    if ref.name == "scripts":
        return ref.parent
    return ref


def bootstrap_runtime(anchor_file: Optional[str] = None) -> Path:
    """
    Initialize UTF-8 console streams, `MPLCONFIGDIR`, and module import search order
    (external hot-patch `scripts/` first, bundled `_MEIPASS/scripts` or local `scripts/` second).
    Returns `PROJECT_ROOT`.
    """
    configure_utf8_stdio()
    project_root = get_project_root(anchor_file)

    mpl_dir = project_root / ".mplconfig"
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    try:
        mpl_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    search_dirs = []
    # 1. External hot-patch `scripts/` directory next to `.exe` (or normal dev `scripts/`)
    ext_scripts = project_root / "scripts"
    if ext_scripts.is_dir():
        search_dirs.append(str(ext_scripts))

    # 2. Local anchor file directory
    if anchor_file:
        anchor_dir = str(Path(anchor_file).resolve().parent)
        if anchor_dir not in search_dirs:
            search_dirs.append(anchor_dir)

    # 3. PyInstaller `_MEIPASS` internal scripts directory if frozen
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mei_scripts = Path(meipass) / "scripts"
        if mei_scripts.is_dir() and str(mei_scripts) not in search_dirs:
            search_dirs.append(str(mei_scripts))
        if str(meipass) not in search_dirs:
            search_dirs.append(str(meipass))

    for d in reversed(search_dirs):
        if d not in sys.path:
            sys.path.insert(0, d)

    return project_root


# Shared Wave-Token Matcher used by BOTH ERP and rsEEG folder/filename parsers
_WAVE_PATTERNS = [
    (r"(?:^|[_\-])(12M|M12|FU5|12个月|一年)(?:$|[_\-])", "12M"),
    (r"(?:^|[_\-])(6M|M6|PT6M|FU6M|FU4|F4|FOLLOW4|W6|T6|6个月|六个月|半年|随访4)(?:$|[_\-])", "6M"),
    (r"(?:^|[_\-])(3M|M3|PT3M|FU3M|FU3|F3|FOLLOW3|W5|T5|3个月|三个月|随访3)(?:$|[_\-])", "3M"),
    (r"(?:^|[_\-])(1M|M1|PT1M|FU1M|FU2|F2|FOLLOW2|W4|T4|1个月|一个月|随访2)(?:$|[_\-])", "1M"),
    (r"(?:^|[_\-])(FU1|F1|FOLLOW1|1W|2W|W3|T3|随访1|一周|两周)(?:$|[_\-])", "FU1"),
    (r"(?:^|[_\-])(BS|BASE|BASELINE|PRE\d*|W0|T0|基线|前测)(?:$|[_\-])", "BS"),
    (r"(?:^|[_\-])(TR\d*|TRAIN\w*|INT\d*|MID\d*|W1|T1|培训|干预中)(?:$|[_\-])", "TR"),
    (r"(?:^|[_\-])(PT\d*|POST\d*|W2|T2|干预后|后测|结课)(?:$|[_\-])", "POST"),
]

_RS_EXPLICIT_TP_TOKEN_RE = re.compile(
    r"^(?:(?:RS|CR|PT|FU)?(?:12M|M12|6M|M6|3M|M3|1M|M1)"
    r"|(?:RS|CR)?(?:BS|BASE|BASELINE|PRE\d*|TR\d*|TRAIN\w*|INT\d*|MID\d*|PT\d*|POST\d*|FU\d+|FOLLOW\d*|F[1-6])"
    r"|(?:T[0-7]|S[0-7]|W[0-7])"
    r"|(?:基线|前测|培训|干预中|干预后|后测|结课|一个月|三个月|六个月|半年|一年))$",
    flags=re.IGNORECASE,
)


def match_canonical_wave_token(text: str) -> Optional[str]:
    """Match an English or Chinese wave token from a filename or subfolder name."""
    u = text.strip().upper()
    if not u:
        return None
    u_stripped = re.sub(r"^(RS|CR|ERP|EEG|WAVE|SESSION|BATCH|DATA|ORIGIN|RAW)[_\-]*", "", u)
    for cand in (u, u_stripped):
        for pat, norm_code in _WAVE_PATTERNS:
            if re.search(pat, cand):
                return norm_code
    return None


def resolve_rs_recording_stem(filepath: Path, batch_dir: Path, used_stems: Optional[set] = None) -> str:
    """
    Disambiguate rsEEG recording stem when collaborators organize files in wave subfolders
    (e.g. `data/batch_all/baseline/16jyt.set` and `data/batch_all/post/16jyt.set`) without
    renaming files:
      - If filename already carries an explicit wave token (`004_CRPOST1_con.set`, `16jyt_BS_rs1.fif`,
        `16jyt_rsPT1_mt.set`), keeps `filepath.stem` unchanged for 100% backward compatibility.
      - Otherwise walks parent directories up to `batch_dir`; if a wave folder is found (e.g. `baseline` -> `BS`),
        injects `<subject>_<WAVE>[_<rest>]` so waves never overwrite each other and `analyze_rs_features.py`
        parses the exact longitudinal timepoint!
    """
    raw_stem = filepath.stem
    clean = re.sub(r"_fil_res_asr.*$", "", raw_stem, flags=re.IGNORECASE)
    clean = re.sub(r"_(reref|con|clean|ica|preproc)$", "", clean, flags=re.IGNORECASE)
    tokens = [t for t in re.split(r"[_\-]+", clean) if t]

    has_explicit_wave = any(_RS_EXPLICIT_TP_TOKEN_RE.match(tok) for tok in tokens[1:])
    stem_out = raw_stem

    if not has_explicit_wave:
        cur = filepath.parent.resolve()
        stop = batch_dir.resolve()
        folder_wave: Optional[str] = None
        visited = 0
        while cur != stop and cur.parent != cur and visited < 6:
            matched = match_canonical_wave_token(cur.name)
            if not matched:
                for sub_tok in re.split(r"[_\-\s]+", cur.name):
                    matched = match_canonical_wave_token(sub_tok)
                    if matched:
                        break
            if matched:
                folder_wave = matched
                break
            cur = cur.parent
            visited += 1

        if folder_wave:
            raw_tokens = [t for t in re.split(r"[_\-]+", raw_stem) if t]
            if len(raw_tokens) <= 1:
                stem_out = f"{raw_stem}_{folder_wave}"
            else:
                stem_out = f"{raw_tokens[0]}_{folder_wave}_{'_'.join(raw_tokens[1:])}"

    if used_stems is not None:
        if stem_out in used_stems and filepath.parent.resolve() != batch_dir.resolve():
            sub_tag = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", filepath.parent.name).strip("_")
            if sub_tag:
                stem_out = f"{stem_out}_{sub_tag}"
        base_cand = stem_out
        dup_i = 2
        while stem_out in used_stems:
            stem_out = f"{base_cand}_dup{dup_i}"
            dup_i += 1
        used_stems.add(stem_out)

    return stem_out
