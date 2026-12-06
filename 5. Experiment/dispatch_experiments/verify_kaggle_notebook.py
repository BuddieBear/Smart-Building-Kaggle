"""Execute a submission notebook verbatim and validate the gateway's parquet."""
import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "neurips-2026-smart-buildings"


def execute(path, scope):
    for i, cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"]):
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), f"{path.name}:cell{i}", "exec"), scope)


def verify(path, steps, remote=False):
    import polars as pl
    os.environ["SMART_BUILDINGS_DATA_ROOT"] = str(DATA)
    os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    if steps:
        os.environ["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = str(steps)
    else:
        os.environ.pop("HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS", None)
    expected = {p.parent.relative_to(DATA / "smart_buildings/evaluation_scenarios").as_posix()
                for p in DATA.glob("smart_buildings/evaluation_scenarios/*/*/config.gin")}
    scope = {"__name__": "__main__"}
    with TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        if remote:
            test_remote(path, Path(tmp))
        else:
            execute(path, scope)
        table = pl.read_parquet("submission.parquet")
        assert set(table.columns) == {"row_id", "reward"}
        assert table.height == len(expected) and set(table["row_id"]) == expected
        assert all(math.isfinite(r) for r in table["reward"])
        if not remote:
            assert scope["server"].agent._policy.stats.get("guarded_steps", 0) == 0
        print(json.dumps(dict(notebook=path.name, remote=remote, step_cap=steps, rows=table.to_dicts())))


def test_remote(path, tmp):
    # The policy process gets the evaluator on PYTHONPATH; only the gateway
    # process receives the simulator data directory.
    sys.path[:0] = [str(DATA), str(DATA/"kaggle_evaluation")]
    from gateway import SmartBuildingsGateway
    from kaggle_evaluation.core.relay import Client
    child_env = dict(os.environ, KAGGLE_IS_COMPETITION_RERUN="1", PYTHONPATH=str(DATA))
    child_env.pop("SMART_BUILDINGS_DATA_ROOT", None)
    ready = tmp / "port.txt"
    child = subprocess.Popen([sys.executable, __file__, str(path), "--serve", str(ready)], env=child_env)
    try:
        deadline = time.monotonic()+90
        while not ready.exists():
            if child.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("Submission server failed to start")
            time.sleep(0.1)
        gateway = SmartBuildingsGateway(competition_data_folder=DATA)
        gateway.clients = {gateway.server_names[0]: Client(port=int(ready.read_text()))}
        gateway.run()
    finally:
        child.terminate()
        child.wait(timeout=20)


def serve(path, ready):
    scope = {"__name__": "__main__"}
    def publish_port():
        while "server" not in scope:
            time.sleep(0.05)
        temp = ready.with_suffix(".tmp")
        temp.write_text(str(scope["server"].port))
        temp.replace(ready)
    threading.Thread(target=publish_port, daemon=True).start()
    execute(path, scope)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--serve", type=Path)
    args = parser.parse_args()
    if args.serve:
        serve(args.notebook.resolve(), args.serve)
    else:
        verify(args.notebook.resolve(), args.steps, args.remote)
