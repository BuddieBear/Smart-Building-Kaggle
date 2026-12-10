"""Audit matched runs and summarize positive contributions to mean per-step loss."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def summarize(root):
    arms = ["base","thermal"]
    base, variant = [read(root/"train"/arm/"paired/training.json") for arm in arms]
    for key in ["data","seed","batch","updates","cfg"]:
        assert base[key] == variant[key], key
    for name, expected in base["data"].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected
    rows = []
    for arm in arms:
        for full in sorted((root/"full"/arm).glob("*/*/audit.json")):
            audit = read(full)
            scenario = full.parent.relative_to(root/"full"/arm)
            smoke = root/"smoke"/arm/scenario
            assert audit["num_steps"] == 8640 and read(smoke/"audit.json")["num_steps"] == 288
            assert audit["checkpoint"] == hashlib.sha256((root/"train"/arm/"paired/weights.pt").read_bytes()).hexdigest()
            rc = pd.read_csv(full.parent/arm/"reward_components.csv")
            pd.testing.assert_frame_equal(rc.iloc[:288],pd.read_csv(smoke/arm/"reward_components.csv"),check_exact=True)
            assert len(rc) == 8640
            row = dict(scenario=scenario.as_posix(), arm=arm, score=audit["score"],
                       comfort=-.6*rc.normalized_productivity_regret.mean(),
                       energy=.2*rc.normalized_energy_cost.mean(),
                       carbon=.2*rc.normalized_carbon_emission.mean())
            assert np.isclose(row["score"],sum(row[k] for k in ["comfort","energy","carbon"]))
            rows.append(row)
    df = pd.DataFrame(rows)
    assert len(df) == 4 and (df.groupby("scenario").arm.nunique()==2).all()
    df.to_csv(root/"comparison.csv",index=False)
    print(df.to_string(index=False))
    print(df.groupby("arm").mean(numeric_only=True))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    summarize(parser.parse_args().root)
