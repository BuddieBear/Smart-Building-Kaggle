"""Extract the controller modules and cells from the two uploaded notebooks.

Output layout (under mpc_offline_rl/baselines):
  mods/*.py          embedded modules of the *mpc* notebook (ctrl_y there only adds a no-op hook
                     when no arrival offsets are active, so it serves every variant)
  cell4_earlier.py   ApexCrownPolicy of the 'earlier' notebook
  cell4_mpc.py       ApexCrownPolicy of the 'mpc' notebook (airflow-weighted return air)
  cell5.py           GroupPolicy (long-setback start)
  cell6_mpc.py       ArrivalFeedbackPolicy
  wrapper_earlier.py / wrapper_mpc.py  SubmissionPolicy wrapper, server line cut
"""
import base64
import json
import re
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
UP = Path(r"C:/Users/Dell/.gemini/antigravity/brain/7c162cfb-803b-4086-9b73-3c70e60742bf/.user_uploaded")
EARLIER = UP / "media_1796218252878_f3fa1b0a.ipynb"
MPC = UP / "media_1796218252878_e8d0bd46.ipynb"
OUT = HERE / "baselines"


def cell_src(nb, i):
    return "".join(nb["cells"][i]["source"])


def modules(nb):
    src = cell_src(nb, 2)
    for ln in src.splitlines():
        if ln.startswith("MODULE_SOURCES"):
            d = eval(ln.split("=", 1)[1].strip())
            return {k: zlib.decompress(base64.b64decode(v)).decode("utf-8") for k, v in d.items()}
    raise RuntimeError("MODULE_SOURCES not found")


def cut_server(text):
    for marker in ("server = smart_buildings_inference_server", "smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy)"):
        if marker in text:
            return text[: text.index(marker)]
    return text


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mods").mkdir(exist_ok=True)
    nb_e = json.load(open(EARLIER, encoding="utf-8"))
    nb_m = json.load(open(MPC, encoding="utf-8"))
    for name, text in modules(nb_m).items():
        (OUT / "mods" / f"{name}.py").write_text(text, encoding="utf-8")
    (OUT / "cell4_earlier.py").write_text(cell_src(nb_e, 4), encoding="utf-8")
    (OUT / "cell4_mpc.py").write_text(cell_src(nb_m, 4), encoding="utf-8")
    assert cell_src(nb_e, 5) == cell_src(nb_m, 5)
    (OUT / "cell5.py").write_text(cell_src(nb_m, 5), encoding="utf-8")
    (OUT / "cell6_mpc.py").write_text(cell_src(nb_m, 6), encoding="utf-8")
    (OUT / "wrapper_earlier.py").write_text(cut_server(cell_src(nb_e, 6)), encoding="utf-8")
    (OUT / "wrapper_mpc.py").write_text(cut_server(cell_src(nb_m, 7)), encoding="utf-8")
    print("extracted to", OUT)
    for p in sorted(OUT.rglob("*.py")):
        print(" ", p.relative_to(OUT), p.stat().st_size)


if __name__ == "__main__":
    main()
