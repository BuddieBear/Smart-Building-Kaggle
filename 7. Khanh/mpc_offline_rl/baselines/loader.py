"""Builds the controller classes of the two notebooks (and ablations) from the extracted cells.

Variants
  rb        ApexCrownPolicy (Rishabh base, 'earlier' cell 4)
  earlier   GroupPolicy on 'earlier' cell 4          (earlier-start-after-long-setbacks.ipynb)
  mpc       ArrivalFeedbackPolicy on 'mpc' cell 4    (mpc-improve.ipynb)
  mpc_ret   GroupPolicy on 'mpc' cell 4              (airflow-weighted return air only)
  mpc_fb    ArrivalFeedbackPolicy on 'earlier' cell 4 (arrival feedback only)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "baselines"

VARIANTS = {
    #            cell4            cell5  cell6  impl class        wrapper
    "rb":       ("cell4_earlier", False, False, "ApexCrownPolicy", "wrapper_earlier"),
    "earlier":  ("cell4_earlier", True,  False, "GroupPolicy", "wrapper_earlier"),
    "mpc":      ("cell4_mpc",     True,  True,  "ArrivalFeedbackPolicy", "wrapper_mpc"),
    "mpc_ret":  ("cell4_mpc",     True,  False, "GroupPolicy", "wrapper_mpc"),
    "mpc_fb":   ("cell4_earlier", True,  True,  "ArrivalFeedbackPolicy", "wrapper_mpc"),
}


def setup_paths():
    for p in (str(BASE / "mods"), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _exec_file(name, ns):
    path = BASE / f"{name}.py"
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)


def build(variant):
    """Return the namespace in which the variant's classes are defined."""
    setup_paths()
    cell4, use5, use6, impl, wrapper = VARIANTS[variant]
    ns = {"__name__": f"baseline_{variant}"}
    _exec_file(cell4, ns)
    if use5:
        _exec_file("cell5", ns)
    if use6:
        _exec_file("cell6_mpc", ns)
    ns["ImplClass"] = ns[impl]
    text = (BASE / f"{wrapper}.py").read_text(encoding="utf-8")
    # the notebook wrapper hard-codes its impl class; swap in this variant's
    for old in ("ArrivalFeedbackPolicy(", "GroupPolicy(", "ApexCrownPolicy("):
        text = text.replace("self._impl = " + old, "self._impl = ImplClass(")
    exec(compile(text, str(BASE / f"{wrapper}.py"), "exec"), ns)
    return ns


def submission_class(variant):
    return build(variant)["SubmissionPolicy"]
