"""15-second deep physics trace of `mpc` on TRAINING building_train_4 (denver_2 & singapore_3)
to see EVERY detail of actual AHU/VAV actions, prediction errors, comfort margin utilization,
simultaneous heating+cooling, pressure, supply temp, recirc, and energy waste!
"""
import os
import sys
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
import loader as base_loader


def inspect_scen(scen, steps=576):
    ev, env, meta = er.make_env(scen, scen_root=None)
    cls = base_loader.submission_class("mpc")
    pol = ev.initialize_policy(cls, meta, env.action_spec())
    impl = pol._impl
    er.install_reward_cache(env)
    obs, _ = env.reset()
    spec = env.action_spec()

    print(f"\n================ {scen} (K={impl.num_ahus}, V={impl.n_zones}) ================")
    print("Action norm limits:")
    for k, v in sorted(meta.get("action_normalization_metadata", {}).items()):
        print(f"  {k}: [{v.get('min_native_value')}, {v.get('max_native_value')}]")
    print(f"Comfort band: {impl.comfort_band}, Eco band: {impl.eco_band}, start={impl.start_hour}, end={impl.end_hour}")

    K = impl.num_ahus
    # Track Monday (steps 288..575) stats
    mon_rows = []
    pred_errs = []
    zone_viol_lo = 0.0
    zone_viol_hi = 0.0
    sim_heat_cool_steps = 0
    occ_steps = 0
    sat_recirc = []
    sat_temp = []
    sat_pres = []
    zone_t_hist = []

    prev_pred_next = None
    for t in range(steps):
        flat = np.asarray(obs, dtype=float).reshape(-1)
        hr = impl._hour(flat)
        z_obs = impl._zone_temperatures(flat)
        if prev_pred_next is not None and t >= 288:
            pred_errs.append(z_obs - prev_pred_next)

        action = ev.validate_action(ev.get_policy_action(pol, obs), spec)
        # Predict next temp according to impl's own model
        last = impl.history[-1]
        gain = impl.theta[:, 5] / 1000.0
        # rough check: impl.record['base'] + applied
        if impl.record is not None:
            t_est = impl.record["temperature"]
            d_est = impl.record["base"]
            prev_pred_next = (t_est + d_est + gain * (last["conductance"] * last["supply"] + last["reheat"])) / (
                1.0 + gain * last["conductance"]
            )

        obs, rew, term, trunc, _ = env.step(action)
        ri, rr = env._cached_reward_pair
        if t >= 288:
            fan_w = sum(ai.blower_electrical_energy_rate for ai in ri.air_handler_reward_infos.values())
            chill_w = sum(abs(ai.air_conditioning_electrical_energy_rate) for ai in ri.air_handler_reward_infos.values())
            gas_w = env.reward_function._sum_natural_gas_energy_rate(ri)
            c = action["continuous_action"]
            d = action["discrete_action"]
            sa_t = [float(impl._native_value("supply_air_temperature_setpoint", c[idx], 285.0, 305.0)) for idx in impl.temp_indices]
            pr = [float(impl._native_value("supply_air_static_pressure_setpoint", c[idx], 0.0, 2000.0)) for idx in impl.pressure_indices[:K]]
            rc = [float(impl._native_value("recirculation_percentage_command", c[idx], 0.0, 1.0)) for idx in impl.recirculation_indices]
            dm = impl._native_value("supply_air_damper_percentage_command", c[impl.damper_indices], 0.0, 1.0)
            vl = impl._native_value("reheat_valve_percentage_command", c[impl.valve_indices], 0.0, 1.0)
            wt = float(impl._native_value("supply_water_temperature_setpoint", c[impl.water_indices[0]], 310.0, 350.0)) if impl.water_indices else 0.0
            out_t = float(np.mean(last["outside"]))

            if chill_w > 100 and gas_w > 100:
                sim_heat_cool_steps += 1
            if rr.total_occupancy > 0:
                occ_steps += 1
                zone_t_hist.append(z_obs.copy())
                zone_viol_lo += float(np.mean(np.maximum(impl.comfort_band[0] - z_obs, 0.0)))
                zone_viol_hi += float(np.mean(np.maximum(z_obs - impl.comfort_band[1], 0.0)))

            if t % 12 == 0 or (5 <= int(hr) <= 7 and t % 4 == 0):
                mon_rows.append((
                    hr, float(rew), float(rr.total_occupancy),
                    float(np.min(z_obs)), float(np.mean(z_obs)), float(np.max(z_obs)),
                    out_t, float(np.mean(d[:K])), float(np.mean(sa_t)), float(np.mean(pr)),
                    float(np.mean(rc)), float(np.mean(dm)), float(np.max(vl)), wt,
                    fan_w / 1e3, chill_w / 1e3, gas_w / 1e3, -0.6 * float(rr.normalized_productivity_regret)
                ))

    pe = np.array(pred_errs)
    zt = np.array(zone_t_hist)
    print(f"Monday stats: occ_steps={occ_steps}, simultaneous_chill+gas_steps={sim_heat_cool_steps}")
    print(f"1-step model pred err (obs - pred): mean={pe.mean():+.4f} K, rmse={np.sqrt((pe**2).mean()):.4f} K, p95|err|={np.quantile(np.abs(pe), 0.95):.4f} K")
    if len(zt):
        print(f"Occupied zone temps: min={zt.min():.3f} p05={np.quantile(zt,0.05):.3f} med={np.median(zt):.3f} p95={np.quantile(zt,0.95):.3f} max={zt.max():.3f}")
        print(f"Mean excess below c_lo={zone_viol_lo/max(occ_steps,1):.5f} K, above c_hi={zone_viol_hi/max(occ_steps,1):.5f} K")
        # How far INSIDE the comfort band are zones sitting?
        in_lo = np.maximum(zt - impl.comfort_band[0], 0.0)
        in_hi = np.maximum(impl.comfort_band[1] - zt, 0.0)
        print(f"Occupied dist inside band: mean(T-c_lo)={in_lo.mean():.3f} K, mean(c_hi-T)={in_hi.mean():.3f} K")

    print(f"{'Hr':>5s} {'Rew':>8s} {'Occ':>5s} | {'Tmin':>6s} {'Tavg':>6s} {'Tmax':>6s} {'Tout':>6s} | {'On':>4s} {'Tsa':>5s} {'Pres':>5s} {'Rec':>4s} {'Dmp':>4s} {'Vlv':>4s} {'Tw':>5s} | {'Fan':>5s} {'Chl':>6s} {'Gas':>6s} {'Cmf':>7s}")
    for r in mon_rows:
        print(f"{r[0]:5.2f} {r[1]:8.5f} {r[2]:5.1f} | {r[3]:6.2f} {r[4]:6.2f} {r[5]:6.2f} {r[6]:6.2f} | {r[7]:4.2f} {r[8]:5.1f} {r[9]:5.0f} {r[10]:4.2f} {r[11]:4.2f} {r[12]:4.2f} {r[13]:5.1f} | {r[14]:5.1f} {r[15]:6.1f} {r[16]:6.1f} {r[17]:7.5f}")


if __name__ == "__main__":
    for sc in ("building_train_4/singapore_3", "building_train_4/denver_2"):
        inspect_scen(sc, 576)
