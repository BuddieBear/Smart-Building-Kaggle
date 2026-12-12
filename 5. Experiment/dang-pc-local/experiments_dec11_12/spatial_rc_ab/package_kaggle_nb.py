"""Package and verify SpatialRCGraphEconomizer - Kaggle submission.ipynb."""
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
SRC_NB = Path(r"D:\chatbot\Smart-Building-Kaggle\0.Other Agent\StableCoolingEconomizer - Kaggle submission.ipynb")
OUT_NB = BASE / "SpatialRCGraphEconomizer - Kaggle submission.ipynb"


def build_spatial_cell_source():
    text = (BASE / "run_spatial_rc_ab.py").read_text(encoding="utf-8")
    m = re.search(
        r"(    class SpatialRCGraphEconomizer\(BasePolicy\):.*?)(?=\n    return SpatialRCGraphEconomizer)",
        text,
        re.S,
    )
    assert m is not None, "Could not extract SpatialRCGraphEconomizer class"
    lines = m.group(1).splitlines()
    # Dedent 4 spaces and bind BasePolicy -> StableCoolingEconomizer, enable_spatial -> True
    dedented = []
    for line in lines:
        s = line[4:] if line.startswith("    ") else line
        s = s.replace("class SpatialRCGraphEconomizer(BasePolicy):", "class SpatialRCGraphEconomizer(StableCoolingEconomizer):")
        s = s.replace("RC_ENABLED = bool(enable_spatial)", "RC_ENABLED = True")
        dedented.append(s)
    code = "import math\nimport re\nimport numpy as np\n\n\n" + "\n".join(dedented) + "\n"
    return [ln + "\n" for ln in code.splitlines()]


def main():
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    out_nb = copy.deepcopy(nb)

    # 1. Update title cell
    out_nb["cells"][0]["source"] = [
        "# SpatialRCGraphEconomizer\n",
        "\n",
        "Geometry-informed multi-zone Spatial RC-Graph (exterior facade & inter-zone partition wall conductances learned online via pooled first-difference RLS from `zone_map`) layered on `StableCoolingEconomizer`.\n",
    ]

    # 2. Insert SpatialRCGraphEconomizer cell right before final submission cell
    spatial_cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": "spatial-rc-graph-policy",
        "metadata": {},
        "outputs": [],
        "source": build_spatial_cell_source(),
    }
    submit_cell = out_nb["cells"][-1]
    submit_src = "".join(submit_cell["source"])
    assert "class SubmissionPolicy(StableCoolingEconomizer," in submit_src
    submit_src = submit_src.replace(
        "class SubmissionPolicy(StableCoolingEconomizer,",
        "class SubmissionPolicy(SpatialRCGraphEconomizer,",
    )
    submit_cell["source"] = [ln + "\n" for ln in submit_src.splitlines()]
    out_nb["cells"].insert(len(out_nb["cells"]) - 1, spatial_cell)

    # Verify offline Kaggle competition metadata
    assert out_nb["metadata"]["kaggle"]["isInternetEnabled"] is False
    assert out_nb["metadata"]["kaggle"]["dataSources"][0]["sourceId"] == 157303

    OUT_NB.write_text(json.dumps(out_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    sha = hashlib.sha256(OUT_NB.read_bytes()).hexdigest()
    print(f"Wrote: {OUT_NB}")
    print(f"SHA-256: {sha}")

    # Gate 2: Bit-for-bit 48-step parity check against run_spatial_rc_ab.py on fairbanks_2
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(BASE), str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(KIT)

    import numpy as np
    from smart_buildings import evaluate as ev
    from run_spatial_rc_ab import load_baseline_class, build_spatial_rc_class

    # Compile all policy cells from the newly packaged notebook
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
    max_c_diff = 0.0
    max_d_diff = 0
    for _ in range(48):
        a_nb = p_nb.get_action(obs)
        a_ref = p_ref.get_action(obs)
        max_c_diff = max(max_c_diff, float(np.max(np.abs(a_nb["continuous_action"] - a_ref["continuous_action"]))))
        max_d_diff = max(max_d_diff, int(np.max(np.abs(a_nb["discrete_action"] - a_ref["discrete_action"]))))
        obs, _, term, trunc, _ = tracker.step(ev.validate_action(a_nb, env.action_spec()))
        if term or trunc:
            break

    assert max_c_diff == 0.0 and max_d_diff == 0, (max_c_diff, max_d_diff)
    assert p_nb.stats.get("guarded_steps", 0) == 0
    print(f"PARITY_OK max_cont_diff={max_c_diff:.2e} max_disc_diff={max_d_diff} guarded={p_nb.stats.get('guarded_steps', 0)} rc_updates={p_nb.stats.get('rc_updates', 0)}")


if __name__ == "__main__":
    main()
