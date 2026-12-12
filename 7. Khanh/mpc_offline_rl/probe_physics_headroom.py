"""Diagnostic probe on TRAINING scenarios ONLY (building_train_2, 4, 5) to find
where `mpc` genuinely loses reward and compute exact true marginal comfort/energy rates.
NEVER touches held-out building_train_1, 7, 8!
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
ROOT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(ROOT / ".mplcache")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))
sys.path.insert(0, str(ROOT.parent / "starter-kit"))

import numpy as np
import eval_runner as er
from smart_buildings.smart_control.utils import conversion_utils

TRAIN_SCENS = [
    "building_train_2/fairbanks_2",
    "building_train_2/phoenix_6",
    "building_train_4/denver_2",
    "building_train_4/singapore_3",
    "building_train_5/atlanta_6",
    "building_train_5/fairbanks_5",
]


def analyze_one(args):
    scen, steps = args
    ev, env, meta = er.make_env(scen, scen_root=None)
    import loader as base_loader
    cls = base_loader.submission_class("mpc")
    pol = ev.initialize_policy(cls, meta, env.action_spec())
    impl = pol._impl
    er.install_reward_cache(env)
    obs, _ = env.reset()
    spec = env.action_spec()
    sim = env.building.simulator
    hvac = sim._hvac
    rf = env.reward_function

    K = len(impl.groups)
    V = impl.n_zones

    # Track per-hour reward components: comfort, fan, chiller, pump, gas_reheat, gas_dissip, gas_other
    h_tot = np.zeros(24)
    h_comf = np.zeros(24)
    h_fan = np.zeros(24)
    h_chill = np.zeros(24)
    h_pump = np.zeros(24)
    h_gas = np.zeros(24)
    h_cnt = np.zeros(24)
    h_occ = np.zeros(24)
    h_ahu_on = np.zeros(24)

    # Also measure exact true comfort_cost (W_elec / K_violation_one_zone)
    true_cc_samples = []
    pred_errs = []

    for t in range(steps):
        hr = int(impl._hour(np.asarray(obs, dtype=float).reshape(-1))) % 24
        action = ev.validate_action(ev.get_policy_action(pol, obs), spec)
        obs, reward, term, trunc, _ = env.step(action)
        ri, rr = env._cached_reward_pair
        st = conversion_utils.proto_to_pandas_timestamp(ri.start_timestamp)
        et = conversion_utils.proto_to_pandas_timestamp(ri.end_timestamp)

        # Compute exact marginal reward per Watt elec and per Watt gas
        max_ec = rf._electricity_energy_cost.cost(st, et, rf._max_electricity_rate)
        max_gc = rf._natural_gas_energy_cost.cost(st, et, rf._max_natural_gas_rate)
        max_ek = rf._electricity_energy_cost.carbon(st, et, rf._max_electricity_rate)
        max_gk = rf._natural_gas_energy_cost.carbon(st, et, rf._max_natural_gas_rate)
        e_per_w = (
            0.2 * rf._electricity_energy_cost.cost(st, et, 1.0) / max(max_ec + max_gc, 1e-12)
            + 0.2 * rf._electricity_energy_cost.carbon(st, et, 1.0) / max(max_ek + max_gk, 1e-12)
        )
        g_per_w = (
            0.2 * rf._natural_gas_energy_cost.cost(st, et, 1.0) / max(max_ec + max_gc, 1e-12)
            + 0.2 * rf._natural_gas_energy_cost.carbon(st, et, 1.0) / max(max_ek + max_gk, 1e-12)
        )

        # True marginal comfort cost per 1 K deviation in 1 zone (inside knee w=5K) when all V zones equally occupied
        w_knee = rf._productivity_deviation_ref
        comf_per_K_1zone = 0.6 / (V * w_knee)
        if rr.total_occupancy > 0:
            true_cc_samples.append(comf_per_K_1zone / max(e_per_w, 1e-12))

        # Power breakdown
        fan_w = 0.0
        chill_w = 0.0
        for ai in ri.air_handler_reward_infos.values():
            fan_w += ai.blower_electrical_energy_rate
            chill_w += abs(ai.air_conditioning_electrical_energy_rate)
        pump_w = 0.0
        for bi in ri.boiler_reward_infos.values():
            pump_w += bi.pump_electrical_energy_rate
        gas_w = rf._sum_natural_gas_energy_rate(ri)

        h_tot[hr] += -float(reward)
        h_comf[hr] += -0.6 * float(rr.normalized_productivity_regret)
        h_fan[hr] += fan_w * e_per_w
        h_chill[hr] += chill_w * e_per_w
        h_pump[hr] += pump_w * e_per_w
        h_gas[hr] += gas_w * g_per_w
        h_cnt[hr] += 1
        h_occ[hr] += float(rr.total_occupancy)
        h_ahu_on[hr] += float(np.mean(action["discrete_action"][:K]))
        if term or trunc:
            break

    n = max(int(h_cnt.sum()), 1)
    return dict(
        scen=scen, K=K, V=V, steps=n,
        mean_loss=float(h_tot.sum() / n),
        comf=float(h_comf.sum() / n),
        fan=float(h_fan.sum() / n),
        chill=float(h_chill.sum() / n),
        pump=float(h_pump.sum() / n),
        gas=float(h_gas.sum() / n),
        true_cc=float(np.mean(true_cc_samples)) if true_cc_samples else 0.0,
        h_tot=h_tot / n,
        h_comf=h_comf / n,
        h_fan=h_fan / n,
        h_chill=h_chill / n,
        h_pump=h_pump / n,
        h_gas=h_gas / n,
        h_occ=h_occ / np.maximum(h_cnt, 1),
        h_ahu_on=h_ahu_on / np.maximum(h_cnt, 1),
    )


def main():
    t0 = time.time()
    steps = 2016
    with Pool(6) as p:
        rows = p.map(analyze_one, [(sc, steps) for sc in TRAIN_SCENS])

    print(f"Done in {time.time()-t0:.1f}s ({steps} steps = 7 days on 6 TRAINING scenarios)\n")
    print(f"{'Scenario':30s} {'K/V':>5s} {'TrueCC':>7s} | {'Total':>8s} | {'Comf':>8s} {'Fan':>8s} {'Chill':>8s} {'Pump':>8s} {'Gas':>8s}")
    print("-" * 102)
    for r in rows:
        print(
            f"{r['scen']:30s} {r['K']:d}/{r['V']:<2d} {r['true_cc']:7.0f} | "
            f"{r['mean_loss']:8.6f} | {r['comf']:8.6f} {r['fan']:8.6f} {r['chill']:8.6f} {r['pump']:8.6f} {r['gas']:8.6f}"
        )
    tot = np.mean([r["mean_loss"] for r in rows])
    print("-" * 102)
    print(
        f"{'MEAN':30s} {'':>5s} {np.mean([r['true_cc'] for r in rows]):7.0f} | "
        f"{tot:8.6f} | {np.mean([r['comf'] for r in rows]):8.6f} "
        f"{np.mean([r['fan'] for r in rows]):8.6f} {np.mean([r['chill'] for r in rows]):8.6f} "
        f"{np.mean([r['pump'] for r in rows]):8.6f} {np.mean([r['gas'] for r in rows]):8.6f}"
    )

    print("\nMean hourly decomposition across 6 training scenarios (contribution to mean_loss):")
    print(f"{'Hr':>2s} | {'Total':>8s} {'%':>5s} | {'Comf':>8s} {'Fan':>8s} {'Chill':>8s} {'Pump':>8s} {'Gas':>8s} | {'Occ':>5s} {'AHUon':>5s}")
    h_tot = np.mean([r["h_tot"] for r in rows], axis=0)
    h_comf = np.mean([r["h_comf"] for r in rows], axis=0)
    h_fan = np.mean([r["h_fan"] for r in rows], axis=0)
    h_chill = np.mean([r["h_chill"] for r in rows], axis=0)
    h_pump = np.mean([r["h_pump"] for r in rows], axis=0)
    h_gas = np.mean([r["h_gas"] for r in rows], axis=0)
    h_occ = np.mean([r["h_occ"] for r in rows], axis=0)
    h_on = np.mean([r["h_ahu_on"] for r in rows], axis=0)
    for h in range(24):
        print(
            f"{h:02d} | {h_tot[h]:8.6f} {100*h_tot[h]/tot:5.1f} | "
            f"{h_comf[h]:8.6f} {h_fan[h]:8.6f} {h_chill[h]:8.6f} {h_pump[h]:8.6f} {h_gas[h]:8.6f} | "
            f"{h_occ[h]:5.1f} {h_on[h]:5.2f}"
        )


if __name__ == "__main__":
    main()
