"""Plot the ten zones with the most occupied discomfort on the focal Fairbanks case."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
from fairbanks_recovery import OUT

case = OUT / "building_train_1/fairbanks_1/8640"
with np.load(case / "baseline.npz") as t:
    degree = t["occupancy"].astype(float) * (t["cold_K"] + t["hot_K"]) / 12
    hours = np.array([datetime.fromisoformat(s).hour for s in t["times"]])
    by_hour = np.stack([degree[hours == h].sum(axis=0) for h in range(24)], axis=1)
    zones = np.argsort(-by_hour.sum(axis=1))[:10]
    labels = t["rooms"][zones]
fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
image = ax.imshow(by_hour[zones], cmap="YlOrRd", aspect="auto", interpolation="nearest", vmin=0)
ax.set(yticks=range(len(zones)), yticklabels=labels, xticks=range(0,24,2), xlabel="Hour on the building schedule",
       title="Fairbanks building 1 · occupied discomfort by room and hour")
fig.colorbar(image, ax=ax, label="Person-degree-hours over 30 days")
fig.savefig(OUT / "fairbanks_zone_hours.png", dpi=160)
