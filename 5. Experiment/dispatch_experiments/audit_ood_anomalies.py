"""Full 30-day (8,640-step) Time-of-Day & Sudden-Score-Anomaly X-Ray on Unseen OOD Buildings.

Logs for each unseen validation building:
  1. 24-hour reward, gas, electricity, productivity regret, PDH, and AHU-ON profile.
  2. Top-10 worst 1-hour anomaly windows & top-10 worst 5-min steps (exact day, hour,
     count, outside temp, worst zone temp, released flag, and regret/energy breakdown).
  3. Exact breakdown of where OverlapEconomizer vs StableCoolingEconomizer win/lose.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
KIT = ROOT / "2. Simulator kit" / "starter-kit-main"
sys.path.insert(0, str(ROOT / "5. Experiment"))
sys.path.insert(0, str(ROOT / "5. Experiment" / "dispatch_experiments"))

UNSEEN_CASES = [
    "6. Data/expanded_panel/validation/cases/building_972800/minneapolis_blend",
    "6. Data/expanded_panel/validation/cases/building_973000/denver_blend",
    "6. Data/expanded_panel/validation/cases/building_973103/denver_blend_2",
    "6. Data/expanded_panel/validation/cases/building_973200/singapore_blend",
    "6. Data/expanded_panel/validation/cases/building_973300/minneapolis_blend",
    "6. Data/expanded_panel/validation/cases/building_972901/singapore_blend_2",
]


def _audit_one(args: tuple[str, str, int]) -> dict:
    case_rel, pol_name, steps = args
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MPLBACKEND"] = "Agg"

    if str(ROOT / "5. Experiment" / "dispatch_experiments") not in sys.path:
        sys.path.insert(0, str(ROOT / "5. Experiment" / "dispatch_experiments"))

    import random
    import combined_experiments as ce
    import breakthrough_experiments as be

    ce._setup_kit()
    from smart_buildings import evaluate

    random.seed(42)
    np.random.seed(42)

    policies = be.build_policies()
    cls = policies[pol_name]
    case_dir = (ROOT / case_rel).resolve()

    t0 = time.time()
    env = evaluate.load_hybrid_environment(case_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = evaluate.create_building_meta_data(env, case_dir)
    pol = cls(meta, env.action_spec())
    obs, _ = env.reset()

    actual_response = env.get_reward_info_and_response
    last_info = None
    last_response = None

    def observe_response():
        nonlocal last_info, last_response
        result = actual_response()
        last_info, last_response = result
        return result

    env.get_reward_info_and_response = observe_response

    comfort_lo, comfort_hi = float(meta["comfort_temp_window"][0]), float(meta["comfort_temp_window"][1])
    vav_to_room = {v: v.replace("VAV_", "room_") for v in pol.zones}

    # 24-hour accumulators
    hr_rew = np.zeros(24)
    hr_regret = np.zeros(24)
    hr_elec = np.zeros(24)
    hr_gas = np.zeros(24)
    hr_pdh = np.zeros(24)
    hr_ahu_on = np.zeros(24)
    hr_steps = np.zeros(24, dtype=int)
    hr_unrel_empty_cnt = np.zeros(24)
    hr_rel_occ_cnt = np.zeros(24)

    block_stats: dict[tuple[int, int], dict] = {}
    step_anomalies: list[dict] = []

    tot_rew = 0.0
    tot_pdh = 0.0

    for k in range(steps):
        action = evaluate.validate_action(pol.get_action(obs), env.action_spec())
        last_info = None
        last_response = None
        obs, reward, terminated, truncated, _ = env.step(action)
        rw = float(reward)
        tot_rew += rw

        hour_f, dow = pol._clock(np.asarray(obs, dtype=float).reshape(-1))
        h = int((hour_f + 1e-5) % 24.0)
        day_idx = k // 288

        elec_c = float(getattr(last_response, "electricity_energy_cost", 0.0)) if last_response is not None else 0.0
        gas_c = float(getattr(last_response, "natural_gas_energy_cost", 0.0)) if last_response is not None else 0.0
        reg_val = float(getattr(last_response, "normalized_productivity_regret", 0.0)) if last_response is not None else 0.0
        pdh_step = 0.0
        worst_miss = 0.0
        worst_zone = -1
        worst_temp = 295.0
        worst_rel = False
        occ_tot = 0.0

        ri = last_info
        if ri is not None and hasattr(ri, "zone_reward_infos"):
            zmap = ri.zone_reward_infos
            rel_arr = getattr(pol, "released", np.zeros(pol.nz, dtype=bool))
            az_rel = getattr(pol, "_az_rel", np.zeros(pol.nz, dtype=bool))
            md_rel = getattr(pol, "_md_rel", np.zeros(pol.nz, dtype=bool))
            any_rel = rel_arr | az_rel | md_rel
            for zi, vav_id in enumerate(pol.zones):
                r_id = vav_to_room[vav_id]
                zri = zmap.get(r_id)
                if zri is None:
                    continue
                n_occ = float(zri.average_occupancy)
                tz = float(zri.zone_air_temperature)
                occ_tot += n_occ
                if n_occ <= 0.01:
                    if not any_rel[zi]:
                        hr_unrel_empty_cnt[h] += 1.0
                else:
                    if any_rel[zi]:
                        hr_rel_occ_cnt[h] += 1.0
                    miss = max(0.0, float(zri.heating_setpoint_temperature) - tz, tz - float(zri.cooling_setpoint_temperature))
                    if miss > 0.0:
                        pdh_step += n_occ * miss / 12.0
                        if miss > worst_miss:
                            worst_miss = miss
                            worst_zone = zi
                            worst_temp = tz
                            worst_rel = bool(any_rel[zi])

        tot_pdh += pdh_step
        hr_rew[h] += rw
        hr_regret[h] += reg_val
        hr_elec[h] += elec_c
        hr_gas[h] += gas_c
        hr_pdh[h] += pdh_step
        hr_ahu_on[h] += float(np.mean(action["discrete_action"][:pol.na]))
        hr_steps[h] += 1

        bkey = (day_idx, h)
        b = block_stats.get(bkey)
        if b is None:
            outs = [pol._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) for c in pol.outside_col if c is not None]
            b = {
                "day": day_idx,
                "dow": int(dow) if dow is not None else -1,
                "hour": h,
                "rew": 0.0,
                "regret": 0.0,
                "pdh": 0.0,
                "elec": 0.0,
                "gas": 0.0,
                "out_c": float(np.mean(outs)) - 273.15 if outs else 15.0,
                "max_miss": 0.0,
                "worst_z": -1,
                "worst_rel": False,
                "min_occ": 999.0,
                "max_occ": 0.0,
                "rel_occ_steps": 0,
            }
            block_stats[bkey] = b
        b["rew"] += rw
        b["regret"] += reg_val
        b["pdh"] += pdh_step
        b["elec"] += elec_c
        b["gas"] += gas_c
        if occ_tot > 0:
            b["min_occ"] = min(b["min_occ"], occ_tot)
            b["max_occ"] = max(b["max_occ"], occ_tot)
        if worst_miss > b["max_miss"]:
            b["max_miss"] = worst_miss
            b["worst_z"] = worst_zone
            b["worst_rel"] = worst_rel
        if worst_rel and worst_miss > 0.05:
            b["rel_occ_steps"] += 1

        if rw < -0.15 or pdh_step > 0.05:
            outs = [pol._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) for c in pol.outside_col if c is not None]
            step_anomalies.append({
                "k": k, "day": day_idx, "dow": int(dow) if dow is not None else -1,
                "hour": round(hour_f, 2), "rew": round(rw, 4), "regret": round(reg_val, 4),
                "pdh": round(pdh_step, 4), "elec": round(elec_c, 3), "gas": round(gas_c, 3),
                "occ": round(occ_tot, 1), "out_c": round(float(np.mean(outs)) - 273.15, 1) if outs else 15.0,
                "worst_z": worst_zone, "worst_miss": round(worst_miss, 2),
                "worst_temp_c": round(worst_temp - 273.15, 2), "worst_rel": worst_rel,
            })

        if terminated or truncated:
            break

    blocks = list(block_stats.values())
    top_rew_blocks = sorted(blocks, key=lambda x: x["rew"])[:8]
    top_pdh_blocks = sorted(blocks, key=lambda x: -x["pdh"])[:8]
    top_steps = sorted(step_anomalies, key=lambda x: x["rew"])[:10]

    return {
        "case": Path(case_rel).parent.name + "/" + Path(case_rel).name,
        "policy": pol_name,
        "score": abs(tot_rew) / steps,
        "tot_rew": tot_rew,
        "tot_pdh": tot_pdh,
        "elapsed": round(time.time() - t0, 1),
        "hourly": [
            {
                "h": h,
                "rew": round(float(hr_rew[h]), 3),
                "regret": round(float(hr_regret[h]), 3),
                "elec": round(float(hr_elec[h]), 2),
                "gas": round(float(hr_gas[h]), 2),
                "pdh": round(float(hr_pdh[h]), 3),
                "ahu_on_pct": round(100.0 * float(hr_ahu_on[h]) / max(1, int(hr_steps[h])), 1),
                "unrel_empty_z": round(float(hr_unrel_empty_cnt[h]) / max(1, int(hr_steps[h])), 2),
                "rel_occ_z": round(float(hr_rel_occ_cnt[h]), 1),
            }
            for h in range(24)
        ],
        "top_rew_blocks": top_rew_blocks,
        "top_pdh_blocks": top_pdh_blocks,
        "top_steps": top_steps,
    }


def main():
    jobs = [(c, "OE_V2_MiddayNA", 8640) for c in UNSEEN_CASES]
    # Also audit SCE on 973000/denver_blend and 973300/minneapolis_blend for direct anomaly diff
    jobs.append((UNSEEN_CASES[1], "StableCoolingEconomizer", 8640))
    jobs.append((UNSEEN_CASES[4], "StableCoolingEconomizer", 8640))

    print(f"Launching {len(jobs)} full 30-day unseen-OOD anomaly audits (3 workers)...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_audit_one, j): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(
                f"  DONE {res['case']:34s} | {res['policy']:24s} | score={res['score']:.6f} | PDH={res['tot_pdh']:5.2f} | {res['elapsed']}s",
                flush=True,
            )

    out_path = ROOT / "5. Experiment" / "dispatch_experiments" / "ood_anomaly_audit_30d.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full audit to {out_path}", flush=True)

    # Print crisp summary
    for res in sorted(results, key=lambda x: (x["case"], x["policy"])):
        print(f"\n==================== {res['case']} | {res['policy']} (score={res['score']:.6f}, PDH={res['tot_pdh']:.2f}) ====================")
        print("  Hr |   Rew   |  Regret |   Elec  |   Gas   |  PDH  | AHU% | UnrEmp | RelOcc")
        for row in res["hourly"]:
            if abs(row["rew"]) > 0.2 or row["pdh"] > 0.01 or row["rel_occ_z"] > 0:
                print(
                    f"  {row['h']:02d} | {row['rew']:7.3f} | {row['regret']:7.3f} | {row['elec']:7.2f} | {row['gas']:7.2f} | {row['pdh']:5.2f} | {row['ahu_on_pct']:4.0f} | {row['unrel_empty_z']:6.2f} | {row['rel_occ_z']:6.0f}"
                )
        print("  Top-5 Worst 1-Hour PDH Anomalies:")
        for b in res["top_pdh_blocks"][:5]:
            if b["pdh"] > 0.005:
                print(
                    f"    Day {b['day']:2d} (dow={b['dow']}) {b['hour']:02d}:00 | PDH={b['pdh']:5.2f} | reg={b['regret']:6.3f} | rew={b['rew']:6.3f} | out={b['out_c']:5.1f}C | maxMiss={b['max_miss']:4.2f}K (z={b['worst_z']}, rel={b['worst_rel']}) | occ={b['min_occ']:.0f}-{b['max_occ']:.0f} | relOccSteps={b['rel_occ_steps']}"
                )
        print("  Top-5 Worst 1-Hour Total Reward Anomalies:")
        for b in res["top_rew_blocks"][:5]:
            print(
                f"    Day {b['day']:2d} (dow={b['dow']}) {b['hour']:02d}:00 | rew={b['rew']:6.3f} | gas={b['gas']:6.2f} | elec={b['elec']:6.2f} | PDH={b['pdh']:5.2f} | out={b['out_c']:5.1f}C | maxMiss={b['max_miss']:4.2f}K (rel={b['worst_rel']})"
            )


if __name__ == "__main__":
    main()
