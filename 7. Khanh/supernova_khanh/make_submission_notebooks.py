"""Generate self-contained Kaggle submission notebooks for SuperNova V5 policies.

Uses `SBK-DungPC/3. Our Solutions/FanAwareEconomizer - Kaggle submission.ipynb`
as the read-only template and embeds the exact V5 mixins from `supernova_policies.py`.
"""
import argparse
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATE = ROOT / "SBK-DungPC" / "3. Our Solutions" / "FanAwareEconomizer - Kaggle submission.ipynb"
SUPERNOVA_PY = HERE / "supernova_policies.py"
SUBMISSIONS_DIR = HERE / "submissions"

DEFAULT_POLICIES = [
    "SN_CoreV5",
    "SN_CoreV5_DeepEcon",
    "SN_CoreV5_MildBlast",
    "SN_MaxBreakthrough",
]


def _extract_v5_cell_source():
    text = SUPERNOVA_PY.read_text(encoding="utf-8")
    start_marker = "ELEC_WEIGHT_HOURLY = ("
    end_marker = "\nPOLICIES = {"
    s_idx = text.index(start_marker)
    e_idx = text.index(end_marker)
    body = text[s_idx:e_idx].rstrip() + "\n"
    return body


def _to_source_lines(code_str):
    lines = code_str.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1][:-1]
    return lines


def build_notebook(policy_name, out_path):
    nb = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    new_nb = copy.deepcopy(nb)

    # Update Cell 0 markdown title
    new_nb["cells"][0]["source"] = _to_source_lines(
        f"# {policy_name} (SuperNova V5)\n\n"
        f"Self-contained Kaggle submission built on `FanAwareEconomizer` + SuperNova V5 physics mixins.\n"
    )

    # Insert V5 mixins cell right before the final SubmissionPolicy cell (index -1)
    v5_cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": "supernova-v5-mixins",
        "metadata": {},
        "outputs": [],
        "source": _to_source_lines(_extract_v5_cell_source()),
    }

    final_cell = copy.deepcopy(new_nb["cells"][-1])
    final_src = "".join(final_cell["source"]).replace(
        "class SubmissionPolicy(FanAwareEconomizer, smart_buildings_inference_server.Policy):",
        f"class SubmissionPolicy({policy_name}, smart_buildings_inference_server.Policy):",
    )
    assert f"SubmissionPolicy({policy_name}," in final_src, f"Template replacement failed for {policy_name}"
    final_cell["source"] = _to_source_lines(final_src)
    final_cell["id"] = "supernova-v5-submit"

    new_nb["cells"] = new_nb["cells"][:-1] + [v5_cell, final_cell]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(new_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", help="Single policy name to export")
    ap.add_argument("--out", help="Output .ipynb path (used with --policy)")
    args = ap.parse_args()

    if args.policy:
        out = Path(args.out) if args.out else (SUBMISSIONS_DIR / f"{args.policy} - Kaggle submission.ipynb")
        written = build_notebook(args.policy, out)
        print(f"Wrote {written} ({written.stat().st_size} bytes)")
        return

    for p in DEFAULT_POLICIES:
        out = SUBMISSIONS_DIR / f"{p} - Kaggle submission.ipynb"
        written = build_notebook(p, out)
        print(f"Wrote {written} ({written.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
