"""Plot the 30-day V0 audit from the official evaluator's policy directory."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot(directory):
    def read(name):
        frame = pd.read_csv(directory / name)
        frame.index = pd.to_datetime(frame.pop("timestamp"))
        return frame

    ts = read("timeseries.csv")
    rc = read("reward_components.csv")
    summary = json.loads((directory / "summary.json").read_text())
    assert len(ts) == 8640 and ts.index.equals(rc.index) and ts.index.is_unique
    temps = ts.filter(regex=r"^zone_\d+_temp$") - 273.15
    costs = pd.DataFrame({
        "Comfort": -summary["productivity_weight"] * rc.normalized_productivity_regret,
        "Energy": summary["energy_weight"] * rc.normalized_energy_cost,
        "Carbon": summary["carbon_weight"] * rc.normalized_carbon_emission,
    })
    residual = (costs.sum(axis=1) + ts.reward).abs().max()
    assert residual < 1e-5
    occupancy = rc.total_occupancy
    occupied = occupancy > 0
    first_hour = pd.Series(False, index=ts.index)
    for _, group in occupied[occupied].groupby(occupied[occupied].index.date):
        start = group.index[0]
        first_hour.loc[group.index[group.index < start + pd.Timedelta(hours=1)]] = True
    print("First occupied hour: steps, comfort share:", first_hour.sum(),
          costs.Comfort[first_hour].sum() / costs.Comfort.sum())
    daily = costs.sum(axis=1).resample("D").sum()
    worst = daily.idxmax()
    print("Steps, zones, max residual:", len(ts), temps.shape[1], residual)
    print("Mean loss by component:", costs.mean().to_dict())
    print("Occupied steps:", occupied.sum(), "empty steps:", (~occupied).sum())
    print("Empty share of each component:", (costs[~occupied].sum()/costs.sum()).to_dict())
    print("Worst simulator day:", worst, "totals:", costs.loc[str(worst.date())].sum().to_dict())
    print("Peak comfort loss:", costs.Comfort.idxmax(), costs.Comfort.max())
    peak = costs.Comfort.idxmax()
    print("At peak comfort loss (people, zone min/mean/max C):",
          occupancy.loc[peak], temps.loc[peak].min(),
          temps.loc[peak].mean(), temps.loc[peak].max())
    fuel = rc[["electricity_energy_cost", "natural_gas_energy_cost"]].sum()
    print("Energy bill by source:", fuel.to_dict())
    print("Gas share of energy bill:", fuel.iloc[1] / fuel.sum())
    fig, axes = plt.subplots(5, 2, figsize=(14, 10), sharex="col", sharey="row",
                             gridspec_kw={"width_ratios": [1.65, 1]}, layout="constrained")
    for col, index in enumerate([ts.index, ts.loc[str(worst.date())].index]):
        t = temps.loc[index]
        ax = axes[0, col]
        ax.fill_between(index, t.min(axis=1), t.max(axis=1), alpha=.25, label="Min–max zones")
        ax.plot(index, t.mean(axis=1), linewidth=.8, label="Zone mean")
        ax.legend(fontsize=8)
        axes[1, col].plot(index, occupancy.loc[index], color="#146b68", linewidth=.8)
        for row, (key, color) in enumerate(zip(costs, ["#a73e56", "#ae6a17", "#4460a4"]), 2):
            axes[row, col].plot(index, costs.loc[index, key], color=color, linewidth=.8)
        for row, label in enumerate(["Temperature (°C)", "Occupancy (people)", "Comfort loss",
                                     "Energy cost loss", "Carbon loss"]):
            axes[row, col].grid(alpha=.2)
            if col == 0:
                axes[row, col].set_ylabel(label)
    axes[0, 0].set_title("Full episode · five-minute samples")
    axes[0, 1].set_title(f"Highest total loss day · {worst.date()}")
    fig.suptitle("V0 / pid_water · building_train_8 / fairbanks_8", weight="bold")
    fig.autofmt_xdate(rotation=15)
    fig.savefig(directory / "v0_audit.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy_directory", type=Path)
    plot(parser.parse_args().policy_directory)
