"""Build a compact, self-contained ZIP bundle for Google Colab parallel runs.

Includes:
  - 2. Simulator kit/starter-kit-main (source + training_scenarios + weather + uv.lock, NO .venv)
  - 3. Our Solutions/ (top baseline & active submission notebooks)
  - 5. Experiment/colab_parallel_runner.py + 5. Experiment/dispatch_experiments/*.py
Output:
  5. Experiment/colab_breakthrough_bundle.zip
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = ROOT / "5. Experiment" / "colab_breakthrough_bundle.zip"

INCLUDE_SOLUTIONS = [
    "StableCoolingEconomizer - Kaggle submission.ipynb",
    "GuardedDepartureEconomizer - Kaggle submission.ipynb",
    "V2CD_SuperV3 - Kaggle submission.ipynb",
    "OverlapEconomizer - Kaggle submission.ipynb",
    "ConfirmedFanEconomizer - Kaggle submission.ipynb",
    "Fan reset - Kaggle submission.ipynb",
]

SKIP_DIR_NAMES = {".venv", "__pycache__", ".git", ".pytest_cache", "images"}


def add_tree(zf: zipfile.ZipFile, base: Path, rel_root: Path):
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_DIR_NAMES for part in p.relative_to(base).parts):
            continue
        arcname = (rel_root / p.relative_to(base)).as_posix()
        zf.write(p, arcname)


def build():
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # 1. Simulator kit (no .venv)
        kit = ROOT / "2. Simulator kit" / "starter-kit-main"
        add_tree(zf, kit, Path("2. Simulator kit/starter-kit-main"))

        # 2. Top solution notebooks
        sol_dir = ROOT / "3. Our Solutions"
        for nb_name in INCLUDE_SOLUTIONS:
            p = sol_dir / nb_name
            if p.exists():
                zf.write(p, f"3. Our Solutions/{nb_name}")

        # 3. Experiment runner & Python modules
        exp_root = ROOT / "5. Experiment"
        runner = exp_root / "colab_parallel_runner.py"
        if runner.exists():
            zf.write(runner, "5. Experiment/colab_parallel_runner.py")
        for py in sorted((exp_root / "dispatch_experiments").glob("*.py")):
            zf.write(py, f"5. Experiment/dispatch_experiments/{py.name}")

    digest = sha256(OUT_ZIP.read_bytes()).hexdigest()
    size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"Built {OUT_ZIP} ({size_mb:.2f} MB, sha256={digest})")
    return digest


if __name__ == "__main__":
    build()
