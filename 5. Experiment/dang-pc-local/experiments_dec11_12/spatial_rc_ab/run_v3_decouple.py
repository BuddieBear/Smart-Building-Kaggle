"""v3 = SpatialRC v2 with CleanDrift decoupled (no q_sp_step subtraction from cd_q_cur,
and consistently no bumpless shift of cd_q_prev / pre_event_load).
Builds the Kaggle notebook, then runs 2 jobs (atl_961800, denver_7) executing the NOTEBOOK code itself."""
import argparse, copy, hashlib, json, math, os, random, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent
KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
OUT_NB = BASE / "sce-arrivalcap-dualzero-spatialrc-v3-kaggle-submission.ipynb"
OUT_DIR = BASE / "v3_results"
CACHED_A = {"atl_961800": 0.002212602708089064, "denver_7": 0.0014375374679955425}
CFG = {
    "atl_961800": BASE / "local_12jobs/scenarios/atl_961800/config.gin",
    "denver_7": KIT / "smart_buildings/training_scenarios/building_train_1/denver_7/config.gin",
}


def build_notebook():
    sys.path.insert(0, str(BASE))
    import package_v2_kaggle_nb as p2
    cell = p2.SPATIAL_V2_CELL
    edits = [
        ("        if self.cd_q_cur is not None and np.any(q_sp_step != 0.0):\n            self.cd_q_cur = self.cd_q_cur - q_sp_step\n",
         "        # v3: CleanDrift signal (cd_q_cur) is deliberately NOT corrected by the wall flux,\n"
         "        # so the 70 W departure detector sees exactly the baseline signal.\n"),
        ("                    shift = self._rc_last_phi @ d_eff\n                    self.load = self.load - shift\n"
         "                    if self.cd_q_prev is not None:\n                        self.cd_q_prev = self.cd_q_prev - shift\n"
         "                    if getattr(self, \"pre_event_load\", None) is not None and self._rc_prev_phi is not None:\n"
         "                        self.pre_event_load = self.pre_event_load - (self._rc_prev_phi @ d_eff)\n",
         "                    self.load = self.load - (self._rc_last_phi @ d_eff)\n"),
        ("Geometry-Informed Spatial RC-Graph v2.", "Geometry-Informed Spatial RC-Graph v3 (CleanDrift decoupled)."),
    ]
    for a, b in edits:
        assert a in cell, a[:60]
        cell = cell.replace(a, b)
    nb = json.loads(p2.TPL_NB.read_text(encoding="utf-8"))
    nb["cells"][0]["source"] = [
        "# SCE_ArrivalCap_DualZero_SpatialRC (v3)\n", "\n",
        "`SCE_ArrivalCap_DualZero` + `SpatialRCGraphV2` wall-flux model used only in the thermal observer / load (`self.load`, `_mode_load`); the CleanDrift departure signal is left untouched.\n"]
    new = {"cell_type": "code", "execution_count": None, "id": "spatial-rc-graph-v3", "metadata": {},
           "outputs": [], "source": [l + "\n" for l in cell.splitlines()]}
    last = "".join(nb["cells"][-1]["source"])
    last, n = re.subn(r"class SubmissionPolicy\([^,]+,", "class SubmissionPolicy(SCE_ArrivalCap_DualZero_SpatialRC,", last)
    assert n == 1
    nb["cells"][-1]["source"] = [l + "\n" for l in last.splitlines()]
    nb["cells"].insert(len(nb["cells"]) - 1, new)
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Wrote", OUT_NB, hashlib.sha256(OUT_NB.read_bytes()).hexdigest(), flush=True)


def worker(case, steps, seed=42):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(BASE), str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(KIT)
    import numpy as np
    from smart_buildings import evaluate as ev
    nb = json.loads(OUT_NB.read_text(encoding="utf-8"))
    scope = {}
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if "SmartBuildingsInferenceServer" in s or "kaggle_evaluation" in s:
            continue
        exec(compile(s, f"nb#{i}", "exec"), scope)
    Cls = scope["SCE_ArrivalCap_DualZero_SpatialRC"]
    random.seed(seed); np.random.seed(seed)
    cfg = CFG[case]
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    policy = ev.initialize_policy(Cls, meta, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    t0 = time.perf_counter()
    res = ev.run_policy(env, tracker, policy, steps)
    assert res["num_steps"] == steps and np.isfinite(tracker.rewards).all()
    occ = hashlib.sha256()
    for o in tracker.occupancy:
        occ.update(f"{float(o):.3f};".encode())
    comps = {}
    for row in (tracker.reward_components or []):
        for k, v in row.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                comps[k] = comps.get(k, 0.0) + float(v)
    stats = {k: (float(v) if isinstance(v, float) else int(v)) for k, v in policy.stats.items() if isinstance(v, (int, float))}
    score = float(-res["mean_reward"])
    out = {"case": case, "score_v3": score, "score_A": CACHED_A[case],
           "delta_pct": round((score - CACHED_A[case]) / CACHED_A[case] * 100, 4),
           "wall": round(time.perf_counter() - t0, 1), "occ_sha": occ.hexdigest(), "stats": stats,
           "comps": {k: round(v, 5) for k, v in comps.items()}}
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / f"{case}_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[DONE]", case, out["score_v3"], out["delta_pct"], flush=True)


def launch(steps):
    build_notebook()
    OUT_DIR.mkdir(exist_ok=True)
    py, me = sys.executable, str(Path(__file__).resolve())

    def run(case):
        with open(OUT_DIR / f"{case}.log", "w") as lf:
            rc = subprocess.run([py, me, "--mode", "worker", "--case", case, "--steps", str(steps)],
                                stdout=lf, stderr=subprocess.STDOUT).returncode
        print("[FINISHED]", case, rc, flush=True)
        return case, rc

    with ThreadPoolExecutor(2) as pool:
        print(dict(pool.map(run, list(CFG))), flush=True)
    summ = {c: json.loads((OUT_DIR / f"{c}_v3.json").read_text()) for c in CFG}
    (OUT_DIR / "v3_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["worker", "launch", "build"], required=True)
    ap.add_argument("--case", default="atl_961800")
    ap.add_argument("--steps", type=int, default=8640)
    a = ap.parse_args()
    if a.mode == "worker":
        worker(a.case, a.steps)
    elif a.mode == "build":
        build_notebook()
    else:
        launch(a.steps)
