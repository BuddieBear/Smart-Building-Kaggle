"""Paired comparison and detailed loss decomposition for Round-2 evaluation CSVs.

Usage:
  python diagnose.py --dirs results/earlier results/mpc --ref ../code_dem_2_12/final_table.csv
  python diagnose.py --dirs results/earlier_10d results/mpc_10d results/mpc_ret_10d results/mpc_fb_10d
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_dir(d: Path):
    rows = {}
    for jf in sorted(d.glob("*.json")):
        meta = json.load(open(jf))
        rows[jf.stem] = meta
    return rows


def decompose_csv(csv_path: Path):
    df = pd.read_csv(csv_path)
    n = len(df)
    ts = pd.to_datetime(df["timestamp"])
    h = ts.dt.hour.values + ts.dt.minute.values / 60.0
    h_int = ts.dt.hour.values
    comfort = -0.6 * df["normalized_productivity_regret"].values / n
    e_cost = 0.2 * df["normalized_energy_cost"].values / n
    e_carb = 0.2 * df["normalized_carbon_emission"].values / n
    energy = e_cost + e_carb
    total = comfort + energy

    day = ts.dt.normalize()
    occ_day = df.groupby(day)["occ"].max() > 0
    is_occ_day = day.map(occ_day).values.astype(bool)
    od = occ_day.values
    fad_vals = np.r_[True, od[1:] & ~od[:-1]] & od  # day 0 if occupied, or first occ day after empty day
    fad = pd.Series(fad_vals, index=occ_day.index)
    is_fad = day.map(fad).values.astype(bool)

    gas = float(df["natural_gas_energy_cost"].sum())
    el = float(df["electricity_energy_cost"].sum())
    gas_share = gas / max(gas + el, 1e-12)

    m_pre = is_occ_day & (h < 6.0)
    m_arr = is_occ_day & (h >= 6.0) & (h < 7.0)
    m_morn = is_occ_day & (h >= 7.0) & (h < 12.0)
    m_peak = is_occ_day & (h >= 12.0) & (h < 17.5)
    m_late = is_occ_day & (h >= 17.5) & (h < 19.0)
    m_post = is_occ_day & (h >= 19.0)
    m_off = ~is_occ_day

    hourly = np.array([total[h_int == hr].sum() for hr in range(24)])
    hourly_c = np.array([comfort[h_int == hr].sum() for hr in range(24)])
    hourly_e = np.array([energy[h_int == hr].sum() for hr in range(24)])

    return dict(
        n=n,
        score=float(total.sum()),
        comfort=float(comfort.sum()),
        energy=float(energy.sum()),
        gas_share=gas_share,
        c_fad=float(comfort[is_fad].sum()),
        c_ord=float(comfort[~is_fad].sum()),
        pre=float(total[m_pre].sum()),
        arr=float(total[m_arr].sum()),
        morn=float(total[m_morn].sum()),
        peak=float(total[m_peak].sum()),
        late=float(total[m_late].sum()),
        post=float(total[m_post].sum()),
        off=float(total[m_off].sum()),
        hourly=hourly,
        hourly_c=hourly_c,
        hourly_e=hourly_e,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--ref", default=None, help="Optional final_table.csv for RB/RBLL parity check")
    ap.add_argument("--detail", default=None, help="Directory name to print full loss decomposition")
    a = ap.parse_args()

    dirs = [Path(p) for p in a.dirs]
    data = {d.name: load_dir(d) for d in dirs}
    common = sorted(set.intersection(*(set(v.keys()) for v in data.values())))
    print(f"=== PAIRED COMPARISON ({len(common)} common scenarios) ===")
    ref_df = pd.read_csv(a.ref, index_col=0) if a.ref and Path(a.ref).exists() else None

    rows = []
    for k in common:
        row = {"scen": k}
        if ref_df is not None and k in ref_df.index:
            row["RB_ref"] = float(ref_df.loc[k, "RB"])
            row["RBLL_ref"] = float(ref_df.loc[k, "RBLL"])
        for d in dirs:
            m = data[d.name][k]
            row[d.name] = m.get("mean_loss", abs(m["total_reward"]) / max(m["steps"], 1))
        rows.append(row)
    tbl = pd.DataFrame(rows).set_index("scen")
    if len(dirs) >= 2:
        n0, n1 = dirs[0].name, dirs[1].name
        tbl[f"{n1}-{n0}"] = tbl[n1] - tbl[n0]
        tbl["pct"] = 100.0 * (tbl[n1] - tbl[n0]) / tbl[n0]
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", "{:.6f}".format)
    print(tbl)
    print("\n--- MEANS (lower is better) ---")
    print(tbl.mean(numeric_only=True))
    if len(dirs) >= 2:
        n0, n1 = dirs[0].name, dirs[1].name
        wins = int((tbl[n1] < tbl[n0]).sum())
        losses = int((tbl[n1] > tbl[n0]).sum())
        print(f"Wins for {n1} vs {n0}: {wins} better, {losses} worse, {len(tbl)-wins-losses} tie")

    # Detailed decomposition
    detail_dir = next((d for d in dirs if d.name == a.detail), dirs[0])
    print(f"\n=== LOSS DECOMPOSITION FOR {detail_dir.name} ===")
    drows = []
    h_tot = np.zeros(24)
    h_c = np.zeros(24)
    h_e = np.zeros(24)
    for k in common:
        csv_p = detail_dir / f"{k}.csv"
        if not csv_p.exists():
            continue
        dec = decompose_csv(csv_p)
        h_tot += dec.pop("hourly")
        h_c += dec.pop("hourly_c")
        h_e += dec.pop("hourly_e")
        dec["scen"] = k
        drows.append(dec)
    if drows:
        ddf = pd.DataFrame(drows).set_index("scen")
        print(ddf[["score", "comfort", "energy", "gas_share", "c_fad", "c_ord", "pre", "arr", "morn", "peak", "late", "off"]])
        m = ddf.mean(numeric_only=True)
        print("\nMean decomposition (% of total loss):")
        for col in ("comfort", "energy", "c_fad", "c_ord", "pre", "arr", "morn", "peak", "late", "post", "off"):
            print(f"  {col:10s}: {m[col]:.6f}  ({100.0*m[col]/max(m['score'],1e-12):5.1f}%)")
        h_tot /= len(drows)
        h_c /= len(drows)
        h_e /= len(drows)
        print("\nHourly profile (mean across scenarios):")
        for hr in range(24):
            print(f"  {hr:02d}h: total={h_tot[hr]:.6f}  comfort={h_c[hr]:.6f}  energy={h_e[hr]:.6f}")


if __name__ == "__main__":
    main()
