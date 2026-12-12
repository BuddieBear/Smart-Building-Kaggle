"""Compare three matched fairbanks_2 traces through the end of the holiday."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fairbanks_2_holiday_compare import CLOCKS, STEP, compare_clocks_and_people, local_clock, summary
from matplotlib import pyplot as plt


def validate_prefix(run):
    for field in CLOCKS:
        run[field] = local_clock(run[field])
    start = run.interval_start
    expected_start = pd.Timestamp("2023-02-12 06:00", tz=start.dt.tz)
    if start.iloc[0] != expected_start or not start.diff().iloc[1:].eq(STEP).all():
        raise ValueError("Expected consecutive five-minute steps from 2023-02-12 06:00")
    np.testing.assert_array_equal(run.step, np.arange(1, len(run) + 1))
    if not ((run.interval_end - start).eq(STEP).all()
            and run.reward_interval_start.equals(run.interval_end)
            and (run.reward_interval_end - run.reward_interval_start).eq(STEP).all()):
        raise ValueError("Invalid physical or reward timestamps")
    measures = ["physical_occupancy", "occupancy", "zone_reheat_w", "boiler_gas_w",
                "zone_reheat_kwh", "boiler_gas_kwh", "electricity_kwh", "electricity_cost",
                "gas_cost", "person_degree_hours", "normalized_comfort_regret",
                "normalized_energy_cost", "normalized_carbon_emission", "reward"]
    if not np.isfinite(run[measures].to_numpy()).all() or not run.preconditioning.isin([0, 1]).all():
        raise ValueError("Invalid physical, cost, comfort or controller measurements")
    for power, energy in [("zone_reheat_w", "zone_reheat_kwh"), ("boiler_gas_w", "boiler_gas_kwh")]:
        np.testing.assert_allclose(run[energy], run[power] / 12000, rtol=1e-7, atol=1e-9)
    score = -.6 * run.normalized_comfort_regret + .2 * run.normalized_energy_cost + .2 * run.normalized_carbon_emission
    np.testing.assert_allclose(-run.reward, score, atol=1e-7, rtol=1e-6)


def intervals(frame, active):
    """Return active half-open intervals, clipping at the observation window."""
    starts = frame.loc[active & ~active.shift(fill_value=False), "interval_start"]
    stops = frame.loc[active & ~active.shift(-1, fill_value=False), "interval_end"]
    return ", ".join(f"{a:%H:%M}–{b:%H:%M}" for a, b in zip(starts, stops)) or "none"


def report(label, data):
    metrics = pd.DataFrame({name: summary(run) for name, run in data.items()}).T
    metrics["total_USD"] = metrics.gas_USD + metrics.elec_USD
    metrics = metrics[["zone_heat_kWh", "gas_kWh", "elec_kWh", "gas_USD", "elec_USD",
                       "total_USD", "comfort_person_K_h", "mean_score"]]
    trial = metrics.loc["RecoveryFloor"]
    for control in ["NM", "LongRatio"]:
        metrics.loc[f"RecoveryFloor - {control}"] = trial - metrics.loc[control]
    print(f"\n{label}\n{metrics.to_string(float_format='%.8f')}")


def morning_plot(morning, path):
    base = morning["NM"]
    hours = (base.interval_start - base.interval_start.iloc[0]).dt.total_seconds().to_numpy() / 3600
    x = np.append(hours, 12)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.subplots_adjust(left=.10, right=.975, top=.71, bottom=.14)
    fig.text(.10, .92, "Công suất sưởi cấp cho các phòng trong sáng ngày lễ",
             fontweight="bold", fontsize=15)
    low, high = base.physical_occupancy.min(), base.physical_occupancy.max()
    people = f"{low:g}" if low == high else f"{low:g}–{high:g}"
    fig.text(.10, .865, f"Fairbanks · 20/02/2023 · Số người trong tòa nhà từ 00–12 giờ: {people}",
             fontsize=10, color="#404346")
    styles = [
        ("NM", "nmindui gốc", "#3868A2", "-", 3.4),
        ("LongRatio", "LongRatio", "#CE672C", (0, (5, 3)), 2.2),
        ("RecoveryFloor", "RecoveryFloor", "#185C43", (0, (1.2, 2)), 1.5),
    ]
    for key, label, color, linestyle, width in styles:
        values = morning[key].zone_reheat_w.to_numpy() / 1000
        ax.step(x, np.append(values, values[-1]), where="post", label=label, color=color,
                linestyle=linestyle, linewidth=width, marker="o" if key == "RecoveryFloor" else None,
                markevery=(6, 12), markersize=3.6, markerfacecolor="white")
    peak = max(1, *(frame.zone_reheat_w.max() / 1000 for frame in morning.values()))
    ax.set(xlim=(0, 12), ylim=(-.035 * peak, 1.07 * peak),
           xticks=range(13), ylabel="Công suất nhiệt (kW)", xlabel="Giờ địa phương trong mô phỏng")
    ax.grid(axis="y", color="#D8DDE0", linewidth=.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=3,
              borderaxespad=0, frameon=False, handlelength=3.2)
    fig.savefig(path, format="png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["baseline", "longratio", "recoveryfloor"]:
        parser.add_argument(arg, type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    runs = {name: pd.read_csv(path) for name, path in [("NM", args.baseline),
            ("LongRatio", args.longratio), ("RecoveryFloor", args.recoveryfloor)]}
    n = min(map(len, runs.values()))
    if n == 0 or max(map(len, runs.values())) > 8640:
        raise ValueError("Each episode must contain 1 to 8640 steps")
    for name in runs:
        runs[name] = runs[name].iloc[:n].copy()
        validate_prefix(runs[name])
        compare_clocks_and_people(runs["NM"], runs[name])
        np.testing.assert_array_equal(runs["NM"].scheduled_comfort, runs[name].scheduled_comfort)

    base = runs["NM"]
    holiday = pd.Timestamp("2023-02-20", tz=base.interval_start.dt.tz)
    day = (base.interval_start >= holiday) & (base.interval_start < holiday + pd.Timedelta(days=1))
    if day.sum() != 288:
        raise ValueError("Need all 288 physical steps on 20 February for all three controllers")
    morning = day & (base.interval_start < holiday + pd.Timedelta(hours=12))
    print(f"Matched {n} five-minute steps [{base.interval_start.iloc[0]}, {base.interval_end.iloc[-1]}). "
          f"Peak physical occupancy on 20 February: {base.loc[day, 'physical_occupancy'].max():g}.")
    morning_runs = {k: v.loc[morning] for k, v in runs.items()}
    report("20 February 00:00-12:00", morning_runs)
    for name, am in morning_runs.items():
        print(f"{name}: preconditioning {intervals(am, am.preconditioning.astype(bool))}; "
              f"delivered room heat >1 W {intervals(am, am.zone_reheat_w > 1)}")
    daily = {k: v.loc[day] for k, v in runs.items()}
    report("20 February 00:00-24:00", daily)
    report(f"Common prefix ({n} steps)", runs)
    table = base.loc[day, ["step", *CLOCKS, "physical_occupancy", "occupancy", "scheduled_comfort"]].copy()
    for name, frame in daily.items():
        table[f"{name}_preconditioning"] = frame.preconditioning
        table[f"{name}_zone_reheat_kW"] = frame.zone_reheat_w / 1000
        table[f"{name}_boiler_gas_kW"] = frame.boiler_gas_w / 1000
        table[f"{name}_electricity_kWh"] = frame.electricity_kwh
        table[f"{name}_gas_USD"] = frame.gas_cost
        table[f"{name}_electricity_USD"] = frame.electricity_cost
        table[f"{name}_comfort_person_K_h"] = frame.person_degree_hours
        table[f"{name}_penalty"] = -frame.reward
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_dir / "recoveryfloor_holiday_5min.csv", index=False)
    morning_plot(morning_runs, args.out_dir / "recoveryfloor_morning.png")


if __name__ == "__main__":
    main()
