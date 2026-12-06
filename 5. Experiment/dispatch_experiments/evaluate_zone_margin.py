"""Evaluate edits to the deployable Heating Economy notebook on matched scenarios."""
import argparse
import ast
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "heat-balance-dispatch-heating-economy.ipynb"
OUTPUT = ROOT / "dispatch_experiments" / "zone_margin_results"


def notebook(variant):
    doc = json.loads(BASE.read_text(encoding="utf-8"))
    cell = next(c for c in doc["cells"] if "class HeatBalanceDispatchPolicy:" in "".join(c["source"]))
    source = "".join(cell["source"])
    edits = []
    if variant in ("area", "combined"):
        area = 'self.area = self._floor_areas(meta.get("zone_map"))'
        edits.append((area, area + "\n        self.margin_scale = np.clip(np.sqrt(np.median(self.area) / self.area), 1/3, 3)"))
        for key in ("comfort_low = self.comfort[0] + margin", "comfort_high = self.comfort[1] - margin"):
            edits.append((key, key + " * self.margin_scale"))
        # HeatingEconomy subsequently subtracts a fraction of this same margin.
        economy = next(c for c in doc["cells"] if "class NarrowAfterOpening(" in "".join(c["source"]))
        body = "".join(economy["source"])
        for side in ("cold", "warm"):
            term = f"margin * self.{side}_reduction"
            assert body.count(term) == 1
            body = body.replace(term, term + " * self.margin_scale")
        economy["source"] = body.splitlines(keepends=True)
    if variant in ("pump", "combined", "pressure", "stack", "search"):
        edits.append(("np.max(want) ** 2 * 1.03", "np.max(want) ** 2"))
    if variant == "search":
        edits.extend([
            ("fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR)",
             "fraction_open = conductance / np.maximum(full, 1e-9)\n"
             "        reset_pressure = np.maximum(self.PRESSURE_FLOOR, p * np.max(fraction_open, axis=1) ** 2)\n"
             "        fan = air / self.AIR_WK * reset_pressure"),
            ('"pressure": float(p[best])', '"pressure": float(reset_pressure[best])'),
            ("conductance[best] / np.maximum(full[best], 1e-9)",
             "fraction_open[best] * math.sqrt(p[best] / reset_pressure[best])"),
        ])
    for old, new in edits:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    cell["source"] = source.splitlines(keepends=True)
    if variant in ("fan", "pressure", "stack"):
        # Embed the tested policies so the exported notebook is self-contained.
        module = Path(__file__).with_name("research_dispatch.py").read_text()
        names = ["FlowPreservingReset"]
        if variant == "stack":
            names.extend(["ZoneRecoveryMixin", "WaterResetMixin"])
        classes = {n.name: ast.get_source_segment(module, n) for n in ast.parse(module).body
                   if isinstance(n, ast.ClassDef) and n.name in names}
        extra = "\n\n".join(classes[name] for name in names)
        if variant == "stack":
            extra += ("\n\nclass HeatingReset(ZoneRecoveryMixin, WaterResetMixin, FlowPreservingReset):\n"
                      "    stagger_cooling = False\n")
        economy = next(c for c in doc["cells"] if "class NarrowAfterOpening(" in "".join(c["source"]))
        economy["source"] = ("".join(economy["source"]) + "\n\n" +
                             extra + "\n").splitlines(keepends=True)
        submission = next(c for c in doc["cells"] if "class SubmissionPolicy(" in "".join(c["source"]))
        submission["source"] = "".join(submission["source"]).replace(
            "SubmissionPolicy(HeatingEconomy,", f"SubmissionPolicy({policy_name(variant)},").splitlines(keepends=True)
    if variant == "fan":
        heading = ("# Heat-balance dispatch with fan-pressure reset\n\n"
                   "After Heating Economy chooses zone airflow, each air handler lowers its static pressure "
                   "until its most open damper reaches full travel or the 200 Pa floor binds. The remaining "
                   "dampers open proportionally to deliver the planned flow.\n\n")
        doc["cells"][0]["source"] = (heading + "".join(doc["cells"][0]["source"]).split("\n", 1)[1]).splitlines(keepends=True)
    return doc


def policy_name(variant):
    return {"fan": "FlowPreservingReset", "pressure": "FlowPreservingReset",
            "stack": "HeatingReset"}.get(variant, "HeatingEconomy")


def evaluate_case(job):
    from run import run
    scenario, steps, variant = job
    dest = OUTPUT / scenario / str(steps) / (variant + ".json")
    scope = {}
    for c in notebook(variant)["cells"]:
        source = "".join(c["source"])
        if c["cell_type"] == "code" and any(s in source for s in (
                "class HeatBalanceDispatchPolicy:", "class GroupPolicy(", "class NarrowAfterOpening(")):
            exec(source, scope)
    directory = (ROOT / "dispatch_experiments" / "research_results" / scenario
                 if scenario.startswith("generated/") else scenario)
    row = run(str(directory), scope[policy_name(variant)], steps)
    row["scenario"] = scenario
    assert row["steps"] == steps and row["guarded"] == 0 and row["components"] is not None
    row["variant"] = variant
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(row, indent=2))
    temp.replace(dest)
    print(scenario, variant, row["reward"], flush=True)


def evaluate_fan_pair(scenario):
    base = ROOT / "dispatch_experiments" / "official_8640" / scenario / "HeatingEconomy/summary.json"
    archived = ROOT / "dispatch_experiments" / "research_results" / scenario / "8640/FlowPreservingReset.json"
    for variant, reference in (("baseline", base), ("fan", archived)):
        local = OUTPUT / scenario / "8640" / (variant + ".json")
        for p in (local, reference):
            if p.exists():
                row = json.loads(p.read_text())
                expected = "HeatingEconomy" if variant == "baseline" else "FlowPreservingReset"
                if (row["scenario"] == scenario and row["steps"] == 8640 and row["policy"] == expected
                        and row["guarded"] == 0 and row["components"] is not None):
                    break
        else:
            evaluate_case((scenario, 8640, variant))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", type=int)
    parser.add_argument("scenarios", nargs="*")
    parser.add_argument("--variants", nargs="+", choices=("baseline", "area", "pump", "combined", "fan", "pressure", "stack", "search"))
    parser.add_argument("--fan-manifest", action="store_true")
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.fan_manifest:
            assert args.steps == 8640
            manifest = ROOT / "starter-kit-main/starter-kit-main/smart_buildings/training_set.yaml"
            scenarios = [f"{b}/{w}" for b, w in re.findall(r"- building: (\S+)\s+weather: (\S+)", manifest.read_text())]
            assert len(set(scenarios)) == 30
            assert set(args.scenarios).issubset(scenarios)
            list(pool.map(evaluate_fan_pair, (s for s in (args.scenarios or scenarios) if s not in args.exclude)))
        else:
            if not args.scenarios or not args.variants:
                parser.error("Supply scenarios and --variants, or use --fan-manifest.")
            list(pool.map(evaluate_case, [(s, args.steps, v) for v in args.variants for s in args.scenarios]))
