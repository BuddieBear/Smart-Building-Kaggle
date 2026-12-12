"""Repackage SpatialRCGraphEconomizer directly from Kaggle-executed template
sce-arrivalcap-dualzero-kaggle-01f949151b.ipynb + recursive /kaggle/input discovery."""
import copy
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
TPL_NB = Path(r"C:\Users\dat\.gemini\antigravity\brain\b589b0bc-bd8c-47c5-8b45-5818fbd58a04\.user_uploaded\media_1796929833415_a2de1e1f.ipynb")
OUT_NB = BASE / "SpatialRCGraphEconomizer - Kaggle submission.ipynb"


def build_spatial_cell_source():
    text = (BASE / "run_spatial_rc_ab.py").read_text(encoding="utf-8")
    m = re.search(
        r"(    class SpatialRCGraphEconomizer\(BasePolicy\):.*?)(?=\n    return SpatialRCGraphEconomizer)",
        text,
        re.S,
    )
    assert m is not None
    lines = m.group(1).splitlines()
    dedented = []
    for line in lines:
        s = line[4:] if line.startswith("    ") else line
        s = s.replace("class SpatialRCGraphEconomizer(BasePolicy):", "class SpatialRCGraphEconomizer(StableCoolingEconomizer):")
        s = s.replace("RC_ENABLED = bool(enable_spatial)", "RC_ENABLED = True")
        dedented.append(s)
    code = "import math\nimport re\nimport numpy as np\n\n\n" + "\n".join(dedented) + "\n"
    return [ln + "\n" for ln in code.splitlines()]


ROBUST_CELL1 = """import os
import sys
from importlib.util import find_spec
from pathlib import Path

slug = "neurips-2026-smart-buildings"
mount = Path("/kaggle/input")
roots = [mount / "competitions" / slug, mount / slug, Path.cwd() / slug, Path.cwd()]
if os.environ.get("SMART_BUILDINGS_DATA_ROOT"):
    roots.insert(0, Path(os.environ["SMART_BUILDINGS_DATA_ROOT"]))

def find_root(marker):
    parts = Path(marker).parts
    for root in roots:
        if (root / marker).exists():
            return root.resolve()
    for base in (mount, Path("/kaggle")):
        if base.is_dir():
            for match in base.rglob(parts[-1]):
                rel = match.as_posix()
                if rel.endswith(Path(marker).as_posix()):
                    return match.parents[len(parts) - 1].resolve()
    return None

evaluator = find_root("kaggle_evaluation/smart_buildings_inference_server.py")
if evaluator is not None:
    sys.path.insert(0, str(evaluator))
spec = find_spec("kaggle_evaluation")
if spec is None or not spec.submodule_search_locations:
    mounted = sorted(p.name for p in mount.iterdir()) if mount.is_dir() else []
    raise ImportError(
        f"Missing competition dataset in /kaggle/input (currently attached: {mounted}). "
        "In Kaggle right sidebar: click '+ Add Input' -> Competition Datasets -> 'NeurIPS 2026 Smart Buildings' (and turn Internet OFF)."
    )
for location in reversed(list(spec.submodule_search_locations)):
    sys.path.insert(0, location)
from kaggle_evaluation import smart_buildings_inference_server
"""


def main():
    nb = json.loads(TPL_NB.read_text(encoding="utf-8"))
    out_nb = copy.deepcopy(nb)
    out_nb["metadata"].pop("papermill", None)

    # Clear execution outputs/counts and strip SCE_ArrivalCap_DualZero cell
    kept_cells = []
    for cell in out_nb["cells"]:
        cell["metadata"] = {}
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
            src = "".join(cell["source"])
            if "class ArrivalCapDualZeroMixin" in src or "class SCE_ArrivalCap_DualZero" in src:
                if "SmartBuildingsInferenceServer" not in src:
                    continue
        kept_cells.append(cell)
    out_nb["cells"] = kept_cells

    # Cell 0: Markdown
    out_nb["cells"][0]["source"] = [
        "# SpatialRCGraphEconomizer\n",
        "\n",
        "Extends `StableCoolingEconomizer` with a geometry-informed Spatial RC-Graph extracted from `zone_map` (online pooled first-difference RLS of exterior facade and inter-zone shared wall conductances).\n",
    ]

    # Cell 1: Robust Kaggle mount discovery
    out_nb["cells"][1]["source"] = [ln + "\n" for ln in ROBUST_CELL1.splitlines()]

    # Insert SpatialRCGraphEconomizer right before final server cell
    spatial_cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": "spatial-rc-graph",
        "metadata": {},
        "outputs": [],
        "source": build_spatial_cell_source(),
    }
    last_src = "".join(out_nb["cells"][-1]["source"])
    last_src = re.sub(
        r"class SubmissionPolicy\([^,]+,",
        "class SubmissionPolicy(SpatialRCGraphEconomizer,",
        last_src,
    )
    out_nb["cells"][-1]["source"] = [ln + "\n" for ln in last_src.splitlines()]
    out_nb["cells"].insert(len(out_nb["cells"]) - 1, spatial_cell)

    OUT_NB.write_text(json.dumps(out_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    sha = hashlib.sha256(OUT_NB.read_bytes()).hexdigest()
    print("Wrote:", OUT_NB)
    print("SHA-256:", sha)

    # Verify exact 48-step parity
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(BASE), str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(KIT)
    import numpy as np
    from smart_buildings import evaluate as ev
    from run_spatial_rc_ab import load_baseline_class, build_spatial_rc_class

    nb_scope = {}
    for idx, cell in enumerate(out_nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if "SmartBuildingsInferenceServer" in src or "kaggle_evaluation" in src:
            continue
        exec(compile(src, f"{OUT_NB}#cell_{idx}", "exec"), nb_scope)
    NbPolicy = nb_scope["SpatialRCGraphEconomizer"]
    BaseCls, _ = load_baseline_class()
    RefPolicy = build_spatial_rc_class(BaseCls, enable_spatial=True)

    cfg = KIT / "smart_buildings" / "training_scenarios" / "building_train_2" / "fairbanks_2" / "config.gin"
    random.seed(42)
    np.random.seed(42)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    p_nb = ev.initialize_policy(NbPolicy, meta, env.action_spec())
    p_ref = ev.initialize_policy(RefPolicy, meta, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    tracker.reset()
    obs = tracker.last_obs
    max_c, max_d = 0.0, 0
    for _ in range(48):
        a1, a2 = p_nb.get_action(obs), p_ref.get_action(obs)
        max_c = max(max_c, float(np.max(np.abs(a1["continuous_action"] - a2["continuous_action"]))))
        max_d = max(max_d, int(np.max(np.abs(a1["discrete_action"] - a2["discrete_action"]))))
        obs, _, term, trunc, _ = tracker.step(ev.validate_action(a1, env.action_spec()))
        if term or trunc:
            break
    assert max_c == 0.0 and max_d == 0 and p_nb.stats.get("guarded_steps", 0) == 0
    print(f"PARITY_OK cont={max_c:.2e} disc={max_d} cells={len(out_nb['cells'])}")


if __name__ == "__main__":
    main()
