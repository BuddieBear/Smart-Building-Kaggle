"""Export the evaluated recovery policy as a standalone Kaggle notebook."""
import argparse
import ast
import json
from fairbanks_recovery import NOTEBOOK
from pathlib import Path


def export(method):
    source = Path(__file__).with_name("zone_heating_rate.py").read_text()
    classes = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.ClassDef)}
    lineage = []
    name = method
    while name in classes:
        node = classes[name]
        lineage.insert(0, ast.get_source_segment(source, node))
        name = node.bases[0].id
    assert name == "FlowPreservingReset"
    doc = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = next(c for c in doc["cells"] if "class FlowPreservingReset(" in "".join(c["source"]))
    cell["source"] = ("".join(cell["source"]) + "\n\n" + "\n\n\n".join(lineage) + "\n").splitlines(keepends=True)
    last = "".join(doc["cells"][-1]["source"])
    assert "SubmissionPolicy(FlowPreservingReset," in last
    doc["cells"][-1]["source"] = last.replace("SubmissionPolicy(FlowPreservingReset,", f"SubmissionPolicy({method},").splitlines(keepends=True)
    doc["cells"][0]["source"] = (f"# Fan reset with zone recovery · {method}\n\n" +
                                 ast.get_docstring(classes[method]) + "\n\n" +
                                 "".join(doc["cells"][0]["source"]).split("\n", 1)[1]).splitlines(keepends=True)
    path = NOTEBOOK.parent / f"Fan reset with zone recovery - {method}.ipynb"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    for c in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), str(path), "exec")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method")
    print(export(parser.parse_args().method).name)
