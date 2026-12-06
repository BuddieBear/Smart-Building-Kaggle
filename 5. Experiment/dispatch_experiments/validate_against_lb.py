import json
import random
from pathlib import Path
from statistics import mean

EXP = Path("5. Experiment/dispatch_experiments")
val = json.loads((EXP / "validation_set.json").read_text(encoding="utf-8"))
cases = val["held_out_training"] + val["fresh_random"]
pols = ["HeatingEconomy", "TripleCombinedV2Safe", "V4_All"]
lb = val["leaderboard_reference"]
out = EXP / "combined_results"

rows, missing = {}, []
for c in cases:
    for p in pols:
        f = out / c / "8640" / f"{p}.json"
        if f.exists():
            rows[(c, p)] = json.loads(f.read_text(encoding="utf-8"))
        else:
            missing.append((c, p))
done = [c for c in cases if all((c, p) in rows for p in pols)]
print(f"complete scenarios: {len(done)}/{len(cases)}  missing jobs: {len(missing)}")
if not done:
    raise SystemExit


def summarize(label, subset):
    if not subset:
        return
    he = mean(rows[(c, "HeatingEconomy")]["score"] for c in subset)
    print(f"\n=== {label} (n={len(subset)}) ===")
    for p in pols:
        sc = mean(rows[(c, p)]["score"] for c in subset)
        wins = sum(rows[(c, p)]["reward"] > rows[(c, "HeatingEconomy")]["reward"] + 1e-9 for c in subset)
        reg = sum(rows[(c, p)]["components"]["normalized_productivity_regret"] for c in subset)
        pdh = sum(rows[(c, p)]["person_degree_hours"] for c in subset)
        print(f"  {p:22s} score={sc:.6f}  vs_HE={(1 - sc / he) * 100:+.3f}%  wins_vs_HE={wins}/{len(subset)}  "
              f"regret={reg:9.4f}  PDH={pdh:8.2f}  LB={lb[p]}")


summarize("ALL VALIDATION", done)
summarize("HELD-OUT TRAINING", [c for c in done if not c.startswith("random/")])
summarize("FRESH RANDOM", [c for c in done if c.startswith("random/")])

# Paired bootstrap on per-scenario score difference vs HeatingEconomy
rng = random.Random(0)
print("\n=== Bootstrap 90% interval of mean improvement vs HeatingEconomy (% of HE mean) ===")
he_mean = mean(rows[(c, "HeatingEconomy")]["score"] for c in done)
for p in pols[1:]:
    d = [rows[(c, "HeatingEconomy")]["score"] - rows[(c, p)]["score"] for c in done]
    boots = sorted(mean(rng.choice(d) for _ in d) / he_mean * 100 for _ in range(4000))
    print(f"  {p:22s} mean={mean(d) / he_mean * 100:+.3f}%  90%CI=[{boots[200]:+.3f}%, {boots[3800]:+.3f}%]")

print("\n=== Leaderboard agreement check ===")
s = {p: mean(rows[(c, p)]["score"] for c in done) for p in pols}
lb_gap_v4 = (lb["V4_All"] - lb["HeatingEconomy"]) / lb["HeatingEconomy"] * 100
print(f"  LB:    V2Safe vs HE = +0.000% (tie at 5 dp, |gap| < ~0.05%) | V4 vs HE = {-lb_gap_v4:+.3f}%")
print(f"  Local: V2Safe vs HE = {(1 - s['TripleCombinedV2Safe'] / s['HeatingEconomy']) * 100:+.3f}% | "
      f"V4 vs HE = {(1 - s['V4_All'] / s['HeatingEconomy']) * 100:+.3f}%")
order_ok = s["V4_All"] > s["HeatingEconomy"] and s["V4_All"] > s["TripleCombinedV2Safe"]
print(f"  V4 ranked worst locally (matches LB): {order_ok}")

print("\n=== Per-scenario (score x1e3; + means better than HE) ===")
for c in done:
    h = rows[(c, "HeatingEconomy")]["score"]
    v2 = rows[(c, "TripleCombinedV2Safe")]["score"]
    v4 = rows[(c, "V4_All")]["score"]
    print(f"  {c:40s} HE={h * 1e3:8.4f}  V2Safe={(1 - v2 / h) * 100:+7.3f}%  V4={(1 - v4 / h) * 100:+7.3f}%")
