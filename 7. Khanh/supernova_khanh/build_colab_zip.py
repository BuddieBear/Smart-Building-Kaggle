"""Build `supernova_overlay.zip` for Colab Pro on top of `MyDrive/sb_ablation/sb_colab.zip`."""
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_ZIP = HERE / "supernova_overlay.zip"

SBK_TRAIN = ROOT / "SBK-DungPC" / "5. Experiment" / "dispatch_experiments" / "fresh_panel_dec09" / "training"
FA_TEMPLATE = ROOT / "SBK-DungPC" / "3. Our Solutions" / "FanAwareEconomizer - Kaggle submission.ipynb"


def _iter_files():
    entries = []
    # 1. Top-level scripts in supernova_khanh/
    for p in sorted(HERE.glob("*.py")):
        entries.append((p, f"work/supernova_khanh/{p.name}"))

    # 2. Standalone Kaggle submission notebooks
    sub_dir = HERE / "submissions"
    if sub_dir.is_dir():
        for p in sorted(sub_dir.glob("*.ipynb")):
            entries.append((p, f"work/supernova_khanh/submissions/{p.name}"))

    # 3. FanAwareEconomizer template notebook (so make_submission_notebooks works on Colab too)
    if FA_TEMPLATE.exists():
        entries.append(
            (FA_TEMPLATE, "work/SBK-DungPC/3. Our Solutions/FanAwareEconomizer - Kaggle submission.ipynb")
        )

    # 4. fresh_panel_dec09/training/** (36 training cases + weather + buildings)
    if not SBK_TRAIN.is_dir():
        raise FileNotFoundError(f"Missing training fresh panel directory: {SBK_TRAIN}")
    for p in sorted(SBK_TRAIN.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".tmp"):
            continue
        rel = p.relative_to(ROOT).as_posix()
        entries.append((p, f"work/{rel}"))

    return entries


def main():
    entries = _iter_files()
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arc in entries:
            assert ":" not in arc and not arc.startswith("/"), f"Bad archive path: {arc}"
            zf.write(src, arcname=arc)

    train_gins = [arc for _, arc in entries if "/training/cases/" in arc and arc.endswith("/config.gin")]
    size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"Built {OUT_ZIP} ({size_mb:.2f} MB, {len(entries)} files, {len(train_gins)} tr36 config.gin files)")
    assert len(train_gins) == 36, f"Expected 36 tr36 config.gin files, got {len(train_gins)}"
    assert size_mb < 15.0, f"Overlay zip too large: {size_mb:.2f} MB"


if __name__ == "__main__":
    main()
