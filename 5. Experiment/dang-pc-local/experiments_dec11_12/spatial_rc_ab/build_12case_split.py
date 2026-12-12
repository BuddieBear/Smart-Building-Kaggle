"""Build the 12-case (24-job) non-overlapping OOD generalization split:
- Local PC (12 jobs = 6 OOD cases x 2 arms): Fairbanks (2), Phoenix (2), Atlanta (2)
- Google Colab (12 jobs = 6 OOD cases x 2 arms): Minneapolis (2), Denver (2), Singapore (2)

Produces:
1. colab_6cases_ood.zip  (minimal ZIP with 6 validation OOD cases + 3 weather CSVs)
2. SpatialRCGraph_Colab_12Jobs.ipynb  (self-contained 12-job Colab notebook)
3. local_12jobs/scenarios/... + run_local_12jobs.py  (4-worker queue for Local PC)
"""
import hashlib
import inspect
import json
import re
import shutil
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
EXPANDED = Path(r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel")
NB_SRC = Path(r"D:\chatbot\Smart-Building-Kaggle\0.Other Agent\StableCoolingEconomizer - Kaggle submission.ipynb")

LOCAL_CASES = [
    ("fb_961800", "training", "building_961800", "fairbanks_blend"),
    ("fb_962000", "training", "building_962000", "fairbanks_blend"),
    ("phx_961700", "training", "building_961700", "phoenix_blend"),
    ("phx_962200", "training", "building_962200", "phoenix_blend_2"),
    ("atl_961800", "training", "building_961800", "atlanta_blend"),
    ("atl_962200", "training", "building_962200", "atlanta_blend_2"),
]

COLAB_CASES = [
    ("msp_973200", "validation", "building_973200", "minneapolis_blend"),
    ("msp_973000", "validation", "building_973000", "minneapolis_blend"),
    ("den_973000", "validation", "building_973000", "denver_blend"),
    ("den_973200", "validation", "building_973200", "denver_blend"),
    ("sg_973200", "validation", "building_973200", "singapore_blend"),
    ("sg_973000", "validation", "building_973000", "singapore_blend"),
]


def extract_baseline_cells():
    raw = NB_SRC.read_bytes()
    nb = json.loads(raw)
    cells = []
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "SmartBuildingsInferenceServer" in src or "kaggle_evaluation" in src:
            continue
        cells.append(src)
    return cells, hashlib.sha256(raw).hexdigest()


def extract_spatial_rc_code():
    # Read build_spatial_rc_class from run_spatial_rc_ab.py directly so A/B code is 100% identical
    text = (BASE / "run_spatial_rc_ab.py").read_text(encoding="utf-8")
    m = re.search(r"(def build_spatial_rc_class\(BasePolicy.*?    return SpatialRCGraphEconomizer)", text, re.S)
    assert m is not None, "Could not locate build_spatial_rc_class"
    return m.group(1)


def rewrite_gin(text, floor_path, zone_path, weather_path, metrics_path):
    repls = [
        ("floor_plan_filepath", floor_path),
        ("zone_map_filepath", zone_path),
        ("weather_csv_path", weather_path),
        ("metrics_path", metrics_path),
    ]
    for key, val in repls:
        pattern = r"(?m)^" + key + r"\s*=.*$"
        if re.search(pattern, text):
            text, cnt = re.subn(pattern, f'{key} = "{val}"', text)
            assert cnt == 1, (key, cnt)
    return text


def build_colab_zip():
    zip_path = BASE / "colab_6cases_ood.zip"
    weathers_added = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for cid, split, bldg, weather in COLAB_CASES:
            src_dir = EXPANDED / split / "cases" / bldg / weather
            for fname in ("config.gin", "floor_plan.npy", "zone_map.npy"):
                fp = src_dir / fname
                assert fp.exists(), f"Missing {fp}"
                zf.write(fp, f"cases/{cid}/{fname}")
            w_csv = EXPANDED / split / "weather" / f"{weather}.csv"
            assert w_csv.exists(), f"Missing {w_csv}"
            if weather not in weathers_added:
                zf.write(w_csv, f"weather/{weather}.csv")
                weathers_added.add(weather)
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Built {zip_path.name}: {size_mb:.2f} MB ({len(COLAB_CASES)} cases, {len(weathers_added)} weathers)")
    return zip_path


def build_colab_notebook(baseline_cells, nb_sha, spatial_code):
    colab_case_meta = [
        {"id": cid, "label": f"{bldg}/{weather}", "weather": weather}
        for cid, _, bldg, weather in COLAB_CASES
    ]

    md_intro = [
        "# SpatialRCGraphEconomizer vs StableCoolingEconomizer — 6 ca OOD (12 jobs)\n",
        "\n",
        "Kiểm chứng mở rộng **Ý tưởng 2 (`SpatialRCGraphEconomizer`)** trên **6 ca OOD 2 tầng khó tổng quát hóa** thuộc 3 vùng khí hậu **không trùng Local PC**:\n",
        "- **Minneapolis (2 ca):** `building_973200/minneapolis_blend`, `building_973000/minneapolis_blend`\n",
        "- **Denver (2 ca):** `building_973000/denver_blend`, `building_973200/denver_blend`\n",
        "- **Singapore (2 ca):** `building_973200/singapore_blend`, `building_973000/singapore_blend`\n",
        "\n",
        "**Hướng dẫn chạy trên Google Colab Pro:**\n",
        "1. Chọn Runtime **CPU High-RAM** *(simulator chạy 100% CPU NumPy, không cần GPU)*.\n",
        "2. Chạy lần lượt các cell; ở Cell 2 upload file `colab_6cases_ood.zip`.\n",
        "3. Cell 4 chạy song song 12 job (8.640 bước, seed 42), tự in bảng so sánh và tải về `colab_summary.json`.\n",
    ]

    cell_install = [
        "import os, sys, subprocess, pathlib\n",
        "KIT = pathlib.Path('/content/starter-kit')\n",
        "if not KIT.exists():\n",
        "    subprocess.run(['git', 'clone', 'https://github.com/smart-buildings-2026/starter-kit.git', str(KIT)], check=True)\n",
        "subprocess.run(['git', '-C', str(KIT), 'checkout', '1fb75606d12e016463fbc63de704967c5b2bf9d5'], check=True)\n",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', str(KIT)], check=True)\n",
        "print('CPU cores:', os.cpu_count(), '| Simulator:', subprocess.check_output(['git', '-C', str(KIT), 'rev-parse', 'HEAD'], text=True).strip())\n",
    ]

    cell_upload = [
        "import re, zipfile, pathlib\n",
        "from google.colab import files\n",
        "\n",
        "ZIP_PATH = pathlib.Path('/content/colab_6cases_ood.zip')\n",
        "if not ZIP_PATH.exists():\n",
        "    uploaded = files.upload()\n",
        "    name = next(iter(uploaded))\n",
        "    ZIP_PATH.write_bytes(uploaded[name])\n",
        "\n",
        "DATA = pathlib.Path('/content/colab_ood_data')\n",
        "with zipfile.ZipFile(ZIP_PATH) as z:\n",
        "    z.extractall(DATA)\n",
        "\n",
        f"COLAB_CASES = {json.dumps(colab_case_meta, indent=2)}\n",
        "for item in COLAB_CASES:\n",
        "    cid = item['id']\n",
        "    cdir = DATA / 'cases' / cid\n",
        "    (cdir / 'metrics').mkdir(exist_ok=True)\n",
        "    cfg = cdir / 'config.gin'\n",
        "    text = cfg.read_text()\n",
        "    for key, val in [\n",
        "        ('floor_plan_filepath', str((cdir / 'floor_plan.npy').resolve())),\n",
        "        ('zone_map_filepath', str((cdir / 'zone_map.npy').resolve())),\n",
        "        ('weather_csv_path', str((DATA / 'weather' / (item['weather'] + '.csv')).resolve())),\n",
        "        ('metrics_path', str((cdir / 'metrics').resolve())),\n",
        "    ]:\n",
        "        pat = r'(?m)^' + key + r'\\s*=.*$'\n",
        "        if re.search(pat, text):\n",
        "            text, cnt = re.subn(pat, f'{key} = \"{val}\"', text)\n",
        "            assert cnt == 1, (cid, key, cnt)\n",
        "    cfg.write_text(text)\n",
        "    print('Prepared:', cid, item['label'])\n",
    ]

    policy_script = (
        "import hashlib, json, math, os, random, re, sys, time\n"
        "from pathlib import Path\n"
        "import numpy as np\n\n"
        f"BASELINE_SHA = {nb_sha!r}\n"
        f"BASELINE_CELLS = {json.dumps(baseline_cells)}\n\n"
        + spatial_code
        + "\n\n"
        "def load_policies():\n"
        "    scope = {}\n"
        "    for i, src in enumerate(BASELINE_CELLS):\n"
        "        exec(compile(src, f'StableCooling#cell_{i}', 'exec'), scope)\n"
        "    base = scope['StableCoolingEconomizer']\n"
        "    rc = build_spatial_rc_class(base, enable_spatial=True)\n"
        "    return base, rc\n\n"
        "def run_job(cid, label, cfg_path, arm, out_dir, steps=8640, seed=42):\n"
        "    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):\n"
        "        os.environ[k] = '1'\n"
        "    os.chdir('/content/starter-kit')\n"
        "    from smart_buildings import evaluate as ev\n"
        "    BaseCls, RCCls = load_policies()\n"
        "    PolicyCls = BaseCls if arm == 'A' else RCCls\n"
        "    random.seed(seed)\n"
        "    np.random.seed(seed)\n"
        "    env = ev.load_hybrid_environment(Path(cfg_path))\n"
        "    env.metrics_path = None\n"
        "    env._occupancy_normalization_constant = 125.0\n"
        "    meta = ev.create_building_meta_data(env, Path(cfg_path).parent)\n"
        "    policy = ev.initialize_policy(PolicyCls, meta, env.action_spec())\n"
        "    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)\n"
        "    t0 = time.perf_counter()\n"
        "    res = ev.run_policy(env, tracker, policy, steps)\n"
        "    wall = time.perf_counter() - t0\n"
        "    assert res['num_steps'] == steps and np.isfinite(tracker.rewards).all()\n"
        "    occ_sig = hashlib.sha256()\n"
        "    for o in tracker.occupancy:\n"
        "        occ_sig.update(f'{float(o):.3f};'.encode())\n"
        "    comp_sums = {}\n"
        "    for row in (tracker.reward_components or []):\n"
        "        for k, v in row.items():\n"
        "            if isinstance(v, (int, float)) and math.isfinite(v):\n"
        "                comp_sums[k] = comp_sums.get(k, 0.0) + float(v)\n"
        "    out = {\n"
        "        'case_id': cid, 'label': label, 'arm': arm,\n"
        "        'policy': 'StableCoolingEconomizer' if arm == 'A' else 'SpatialRCGraphEconomizer',\n"
        "        'score': float(-res['mean_reward']), 'wall_seconds': round(wall, 2),\n"
        "        'guarded_steps': int(policy.stats.get('guarded_steps', 0)),\n"
        "        'occupancy_sha256': occ_sig.hexdigest(),\n"
        "        'reward_component_sums': {k: round(v, 5) for k, v in comp_sums.items()},\n"
        "        'rc_updates': int(policy.stats.get('rc_updates', 0)),\n"
        "        'rc_theta_ext': float(policy.stats.get('rc_theta_ext', 0.0)),\n"
        "        'rc_theta_int': float(policy.stats.get('rc_theta_int', 0.0)),\n"
        "    }\n"
        "    out_file = Path(out_dir) / f'{cid}_{arm}.json'\n"
        "    out_file.write_text(json.dumps(out, indent=2))\n"
        "    print(f'[DONE] {cid}_{arm} | score={out[\"score\"]:.7f} | {wall:.1f}s | guarded={out[\"guarded_steps\"]} | th_ext={out[\"rc_theta_ext\"]:.3f} th_int={out[\"rc_theta_int\"]:.3f}', flush=True)\n"
        "    return out\n\n"
        "if __name__ == '__main__':\n"
        "    import argparse\n"
        "    p = argparse.ArgumentParser()\n"
        "    p.add_argument('cid'); p.add_argument('label'); p.add_argument('cfg'); p.add_argument('arm'); p.add_argument('out_dir')\n"
        "    a = p.parse_args()\n"
        "    run_job(a.cid, a.label, a.cfg, a.arm, a.out_dir)\n"
    )

    cell_write_worker = [
        "import pathlib\n",
        f"pathlib.Path('/content/colab_worker.py').write_text({policy_script!r})\n",
        "print('Wrote /content/colab_worker.py')\n",
    ]

    cell_run = [
        "import json, os, subprocess, sys, time, pathlib\n",
        "from concurrent.futures import ThreadPoolExecutor\n",
        "from google.colab import files\n",
        "\n",
        "OUT = pathlib.Path('/content/colab_results')\n",
        "OUT.mkdir(exist_ok=True)\n",
        "MAX_WORKERS = max(1, min(os.cpu_count() or 2, 6))\n",
        "print(f'CPU cores={os.cpu_count()} -> running 12 jobs (8,640 steps each) with {MAX_WORKERS} parallel workers...')\n",
        "\n",
        "jobs = []\n",
        "for item in COLAB_CASES:\n",
        "    cfg = str((DATA / 'cases' / item['id'] / 'config.gin').resolve())\n",
        "    for arm in ('A', 'B'):\n",
        "        jobs.append((item['id'], item['label'], cfg, arm))\n",
        "\n",
        "def _run(job):\n",
        "    cid, label, cfg, arm = job\n",
        "    p = subprocess.run([sys.executable, '/content/colab_worker.py', cid, label, cfg, arm, str(OUT)], text=True, capture_output=True)\n",
        "    print(p.stdout, end='', flush=True)\n",
        "    if p.returncode != 0:\n",
        "        print(f'[ERR] {cid}_{arm}:', p.stderr, flush=True)\n",
        "    return cid, arm, p.returncode\n",
        "\n",
        "t0 = time.perf_counter()\n",
        "with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:\n",
        "    statuses = list(ex.map(_run, jobs))\n",
        "\n",
        "summary = {'cases': {}, 'total_wall_seconds': round(time.perf_counter() - t0, 2)}\n",
        "for item in COLAB_CASES:\n",
        "    cid = item['id']\n",
        "    fa, fb = OUT / f'{cid}_A.json', OUT / f'{cid}_B.json'\n",
        "    if fa.exists() and fb.exists():\n",
        "        a, b = json.loads(fa.read_text()), json.loads(fb.read_text())\n",
        "        pct = (b['score'] - a['score']) / a['score'] * 100.0\n",
        "        summary['cases'][cid] = {\n",
        "            'label': item['label'], 'score_A': a['score'], 'score_B': b['score'],\n",
        "            'delta_pct': round(pct, 4), 'occ_match': a['occupancy_sha256'] == b['occupancy_sha256'],\n",
        "            'guarded_A': a['guarded_steps'], 'guarded_B': b['guarded_steps'],\n",
        "            'rc_theta_ext': round(b['rc_theta_ext'], 4), 'rc_theta_int': round(b['rc_theta_int'], 4),\n",
        "            'comps_A': a['reward_component_sums'], 'comps_B': b['reward_component_sums'],\n",
        "        }\n",
        "if len(summary['cases']) == len(COLAB_CASES):\n",
        "    ma = sum(v['score_A'] for v in summary['cases'].values()) / len(COLAB_CASES)\n",
        "    mb = sum(v['score_B'] for v in summary['cases'].values()) / len(COLAB_CASES)\n",
        "    summary['mean_A'], summary['mean_B'] = ma, mb\n",
        "    summary['mean_delta_pct'] = round((mb - ma) / ma * 100.0, 4)\n",
        "(OUT / 'colab_summary.json').write_text(json.dumps(summary, indent=2))\n",
        "print('\\n=== COLAB 6-CASE OOD SUMMARY ===')\n",
        "print(json.dumps({k: v for k, v in summary.items() if k != 'cases'}, indent=2))\n",
        "for cid, v in summary['cases'].items():\n",
        "    print(f\"{cid:12s} | {v['label']:34s} | A={v['score_A']:.7f} B={v['score_B']:.7f} | {v['delta_pct']:+.4f}% | occ={v['occ_match']} | th=({v['rc_theta_ext']},{v['rc_theta_int']})\")\n",
        "files.download(str(OUT / 'colab_summary.json'))\n",
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": md_intro},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_install},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_upload},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_write_worker},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell_run},
        ],
    }
    nb_out = BASE / "SpatialRCGraph_Colab_12Jobs.ipynb"
    nb_out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Built {nb_out.name} ({nb_out.stat().st_size / 1024:.1f} KB)")
    return nb_out


def build_local_package():
    loc_dir = BASE / "local_12jobs"
    scen_dir = loc_dir / "scenarios"
    res_dir = loc_dir / "results"
    scen_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for cid, split, bldg, weather in LOCAL_CASES:
        src = EXPANDED / split / "cases" / bldg / weather
        dst = scen_dir / cid
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "metrics").mkdir(exist_ok=True)
        for fn in ("floor_plan.npy", "zone_map.npy"):
            shutil.copy2(src / fn, dst / fn)
        w_csv = EXPANDED / split / "weather" / f"{weather}.csv"
        assert w_csv.exists(), f"Missing {w_csv}"
        text = (src / "config.gin").read_text(encoding="utf-8")
        text = rewrite_gin(
            text,
            (dst / "floor_plan.npy").as_posix(),
            (dst / "zone_map.npy").as_posix(),
            w_csv.as_posix(),
            (dst / "metrics").as_posix(),
        )
        (dst / "config.gin").write_text(text, encoding="utf-8")
        manifest.append({"id": cid, "label": f"{bldg}/{weather}", "config": str(dst / "config.gin")})

    (loc_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(manifest)} Local OOD scenarios in {loc_dir}")
    return loc_dir


def main():
    baseline_cells, nb_sha = extract_baseline_cells()
    spatial_code = extract_spatial_rc_code()
    build_colab_zip()
    build_colab_notebook(baseline_cells, nb_sha, spatial_code)
    build_local_package()


if __name__ == "__main__":
    main()
