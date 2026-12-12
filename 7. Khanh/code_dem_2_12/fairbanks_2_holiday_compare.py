"""Compare matched five-minute controller runs on building_train_2/fairbanks_2."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SIM_TZ = "America/Los_Angeles"
STEP = pd.Timedelta(minutes=5)
HISTORICAL_SCORE = {"NM": 0.010240592951221815, "LongRatio": 0.010292592909972524}
CLOCKS = ("interval_start", "interval_end", "reward_interval_start", "reward_interval_end")


def local_clock(column):
    """Keep the simulated wall clock for display and absolute instants for matching."""
    offsets = column.str.contains(r"(?:Z|[+-]\d\d:\d\d)$")
    if offsets.all():
        return pd.to_datetime(column, utc=True, format="mixed").dt.tz_convert(SIM_TZ)
    if offsets.any():
        raise ValueError(f"Mixed timezone-aware and naive values in {column.name}")
    return pd.to_datetime(column, format="mixed")


def read_run(path):
    run = pd.read_csv(path)
    for key in CLOCKS:
        run[key] = local_clock(run[key])
    if len(run) != 8640 or not run["interval_start"].diff().iloc[1:].eq(STEP).all():
        raise ValueError(f"{path}: expected 8640 consecutive five-minute steps")
    if not ((run.interval_end - run.interval_start).eq(STEP).all()
            and (run.reward_interval_end - run.reward_interval_start).eq(STEP).all()
            and run.reward_interval_start.equals(run.interval_end)):
        raise ValueError(f"{path}: unexpected physical or reward interval labels")
    fields = ["physical_occupancy", "occupancy", "zone_reheat_w", "zone_reheat_kwh",
              "boiler_gas_w", "boiler_gas_kwh", "electricity_kwh", "electricity_cost",
              "gas_cost", "normalized_comfort_regret", "normalized_energy_cost",
              "normalized_carbon_emission", "person_degree_hours", "reward"]
    if not np.isfinite(run[fields].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: missing or non-finite measurements")
    if not run.preconditioning.isin([True, False]).all():
        raise ValueError(f"{path}: invalid preconditioning flag")
    return run


def compare_clocks_and_people(base, trial):
    for key in CLOCKS:
        if not base[key].equals(trial[key]):
            raise ValueError(f"The two policies' {key} timestamps differ")
    for key in ("physical_occupancy", "occupancy"):
        np.testing.assert_allclose(base[key], trial[key], rtol=0, atol=1e-7,
                                   err_msg=f"The two policies' {key} values differ")


def summary(run):
    return {
        "peak_people": run.physical_occupancy.max(),
        "zone_heat_kWh": run.zone_reheat_kwh.sum(),
        "gas_kWh": run.boiler_gas_kwh.sum(),
        "elec_kWh": run.electricity_kwh.sum(),
        "gas_USD": run.gas_cost.sum(),
        "elec_USD": run.electricity_cost.sum(),
        "comfort_person_K_h": run.person_degree_hours.sum(),
        "comfort_penalty_sum": -0.6 * run.normalized_comfort_regret.sum(),
        "energy_penalty_sum": 0.2 * run.normalized_energy_cost.sum(),
        "carbon_penalty_sum": 0.2 * run.normalized_carbon_emission.sum(),
        "penalty_sum": -run.reward.sum(),
        "mean_score": -run.reward.mean(),
    }


def paired_table(base, trial):
    table = base[list(CLOCKS) + ["physical_occupancy", "occupancy"]].copy()
    for label, run in (("nm", base), ("lr", trial)):
        table[f"zone_reheat_kW_{label}"] = run.zone_reheat_w / 1000
        table[f"boiler_gas_kW_{label}"] = run.boiler_gas_w / 1000
        table[f"preconditioning_{label}"] = run.preconditioning
        table[f"gas_USD_{label}"] = run.gas_cost
        table[f"electricity_USD_{label}"] = run.electricity_cost
        table[f"comfort_person_K_h_{label}"] = run.person_degree_hours
        table[f"penalty_{label}"] = -run.reward
    for key in ("zone_reheat_kW", "boiler_gas_kW", "gas_USD", "electricity_USD", "penalty"):
        table[f"delta_{key}"] = table[f"{key}_lr"] - table[f"{key}_nm"]
    return table


def morning_plot(base, trial, path):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 5.8))
    fig.subplots_adjust(top=.83, left=.12, right=.97, bottom=.13, hspace=.33)
    fig.suptitle("Sưởi trong buổi sáng ngày lễ tại Fairbanks", x=.12, y=.97,
                 ha="left", fontsize=16, fontweight="bold")
    low, high = base.physical_occupancy.min(), base.physical_occupancy.max()
    occupancy = f"{low:g} người" if low == high else f"{low:g}–{high:g} người"
    fig.text(.12, .905, f"20/02/2023  ·  Số người trong tòa nhà từ 00–12 giờ: {occupancy}",
             fontsize=10, color="#444444")
    hours = np.append((base.interval_start - base.interval_start.iloc[0]).dt.total_seconds().to_numpy() / 3600, 12)
    for axis, (column, title) in zip(axes, [
        ("zone_reheat_w", "Nhiệt cấp thực tế cho các phòng (kW)"),
        ("boiler_gas_w", "Công suất nhiên liệu khí của nồi hơi (kW)"),
    ]):
        for run, name, color, style in [(base, "nmindui gốc", "#285796", "-"),
                                          (trial, "LongRatio", "#B14416", "--")]:
            kw = run[column].to_numpy() / 1000
            axis.step(hours, np.append(kw, kw[-1]), where="post", label=name,
                      color=color, linestyle=style, linewidth=1.8)
        axis.set_title(title, loc="left", fontsize=10)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=.23)
        axis.spines[["right", "top"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper right")
    axes[1].set(xlim=(0, 12), xticks=range(13), xlabel="Giờ địa phương trong mô phỏng")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nm", type=Path, help="CSV from HeatBalanceDispatchPolicy")
    parser.add_argument("longratio", type=Path, help="CSV from GroupPolicy (LongRatio)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    base, trial = read_run(args.nm), read_run(args.longratio)
    compare_clocks_and_people(base, trial)
    for name, run in (("NM", base), ("LongRatio", trial)):
        score = -run.reward.mean()
        print(f"{name} score={score:.12f}, historical={HISTORICAL_SCORE[name]:.12f}, "
              f"difference={score - HISTORICAL_SCORE[name]:+.3g}")
        step_score = (-.6 * run.normalized_comfort_regret + .2 * run.normalized_energy_cost
                      + .2 * run.normalized_carbon_emission)
        np.testing.assert_allclose(-run.reward, step_score, atol=1e-7, rtol=1e-6,
                                   err_msg=f"{name}: reward components do not add up")

    clock = base.interval_start
    start = pd.Timestamp("2023-02-20", tz=clock.dt.tz)
    day = (clock >= start) & (clock < start + pd.Timedelta(days=1))
    morning = day & (clock < start + pd.Timedelta(hours=12))
    if day.sum() != 288 or morning.sum() != 144:
        raise ValueError("Missing part of the holiday")
    print("Periods use physical interval_start, including charges/rewards returned by those steps.")
    for name, mask in [("holiday_00_12", morning), ("holiday_00_24", day),
                       ("all_steps", np.ones(len(base), dtype=bool))]:
        rows = pd.DataFrame({"NM": summary(base.loc[mask]),
                             "LongRatio": summary(trial.loc[mask])})
        rows["LongRatio_minus_NM"] = rows.LongRatio - rows.NM
        print(f"\n{name} ({mask.sum()} steps)\n{rows.to_string(float_format='%.9f')}")
    for name, run in (("NM", base), ("LongRatio", trial)):
        for label, active in (("preconditioning", run.preconditioning.astype(bool)),
                              ("physical room heat >1 W", run.zone_reheat_w > 1)):
            observed = run.loc[morning & active, "interval_start"]
            print(f"{name} first {label} after midnight: "
                  f"{'none' if observed.empty else observed.iloc[0].isoformat()} "
                  f"({len(observed)} active five-minute intervals)")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paired_table(base.loc[day], trial.loc[day]).to_csv(args.out_dir / "holiday_5min.csv", index=False)
    morning_plot(base.loc[morning], trial.loc[morning], args.out_dir / "holiday_morning.png")


if __name__ == "__main__":
    main()
