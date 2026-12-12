"""Exact per-AHU-group reward attribution for offline RL credit assignment.

Used ONLY during offline dataset collection (never at inference time).
Decomposes the simulator's exact step reward r_t into per-AHU-group rewards r_{g,t}
(g = 0..K-1) scaled by K so that:
  1. mean_g(r_{g,t}) == r_t  (exact conservation to ~1e-12)
  2. r_{g,t} is scale-invariant across buildings with different numbers of AHUs K.
"""
from __future__ import annotations

import numpy as np
from smart_buildings.smart_control.utils import conversion_utils


class PerAhuRewardAttributor:
    """Computes exact K-scaled per-AHU-group rewards matching env.step()'s reward."""

    def __init__(self, env, policy_impl):
        self.env = env
        self.sim = env.building.simulator
        self.hvac = self.sim._hvac
        self.rf = env.reward_function

        ahs = self.hvac.air_handler
        if hasattr(ahs, "ahus"):
            self.ahus = list(ahs.ahus)
            self.ahu_zones_map = ahs.ahu_zones_map
            self.is_multi = True
        else:
            self.ahus = [ahs]
            all_rooms = [
                z for z in self.sim.building.room_dict
                if z not in ("exterior_space", "interior_wall")
            ]
            self.ahu_zones_map = {ahs: all_rooms}
            self.is_multi = False

        # Align AHU ordering with policy_impl.ahu_ids (natural sorted order in TransferPolicy)
        id_to_ahu = {ahu.device_id(): ahu for ahu in self.ahus}
        self.ordered_ahus = [id_to_ahu[aid] for aid in policy_impl.ahu_ids]
        self.K = len(self.ordered_ahus)

        # Map each ordered AHU index -> rooms and VAVs
        self.group_rooms = [list(self.ahu_zones_map[ahu]) for ahu in self.ordered_ahus]
        self.group_vavs = [[] for _ in range(self.K)]
        ahu_id_to_idx = {aid: i for i, aid in enumerate(policy_impl.ahu_ids)}
        for vav in self.hvac.vavs.values():
            idx = ahu_id_to_idx[vav.air_handler.device_id()]
            self.group_vavs[idx].append(vav)

    def attribute(self, reward_info, reward_response, policy_impl=None) -> np.ndarray:
        """Return array of shape (K,) of K-scaled per-AHU-group rewards."""
        K = self.K
        rf = self.rf
        start_time = conversion_utils.proto_to_pandas_timestamp(reward_info.start_timestamp)
        end_time = conversion_utils.proto_to_pandas_timestamp(reward_info.end_timestamp)
        dt = (end_time - start_time).total_seconds()

        # 1. Exact per-group comfort regret (sums to normalized_productivity_regret)
        total_occ = float(reward_response.total_occupancy)
        regret_g = np.zeros(K, dtype=np.float64)
        if total_occ > 0.0:
            max_prod_tot = rf._max_productivity_personhour_usd * total_occ * dt / 3600.0
            min_prod_tot = rf._min_productivity_personhour_usd * total_occ * dt / 3600.0
            denom_prod = max_prod_tot - min_prod_tot
            if denom_prod > 0.0:
                zinfos = reward_info.zone_reward_infos
                for i, rooms in enumerate(self.group_rooms):
                    prod_i = 0.0
                    occ_i = 0.0
                    for zid in rooms:
                        if zid not in zinfos:
                            continue
                        zi = zinfos[zid]
                        occ_i += zi.average_occupancy
                        prod_i += rf._get_zone_productivity_reward(
                            zi.heating_setpoint_temperature,
                            zi.cooling_setpoint_temperature,
                            zi.zone_air_temperature,
                            dt,
                            zi.average_occupancy,
                        )
                    max_prod_i = rf._max_productivity_personhour_usd * occ_i * dt / 3600.0
                    regret_g[i] = (prod_i - max_prod_i) / denom_prod

        # 2. Reheat demand split weights across AHU groups
        reheat_g = np.zeros(K, dtype=np.float64)
        ambient = self.sim._weather_controller.get_current_temp(self.sim._current_timestamp)
        avg_temps = self.sim.building.get_zone_average_temps()
        recirc_temps = self.sim._recirculation_temps(avg_temps)
        water_temp = self.hvac.hot_water_system.supply_water_temperature_sensor

        blower_ac_g = np.zeros(K, dtype=np.float64)
        for i, ahu in enumerate(self.ordered_ahus):
            aid = ahu.device_id()
            rec_t = recirc_temps[aid]
            blower = ahu.compute_intake_fan_energy_rate() + ahu.compute_exhaust_fan_energy_rate()
            ac = abs(ahu.compute_cooling_electrical_energy_rate(rec_t, ambient))
            blower_ac_g[i] = blower + ac
            sa_t = ahu.get_supply_air_temp(rec_t, ambient)
            for vav in self.group_vavs[i]:
                reheat_g[i] += max(0.0, vav.compute_reheat_energy_rate(sa_t, water_temp))

        if reheat_g.sum() > 1e-6:
            reheat_share = reheat_g / reheat_g.sum()
        elif policy_impl is not None and policy_impl.history:
            rh_pol = np.asarray(policy_impl.history[-1]["reheat"], dtype=np.float64)
            rh_g = np.array([float(rh_pol[g].sum()) if g.size else 0.0 for g in policy_impl.groups])
            reheat_share = rh_g / rh_g.sum() if rh_g.sum() > 1e-6 else np.full(K, 1.0 / K)
        else:
            reheat_share = np.full(K, 1.0 / K)

        # 3. Exact electricity split (AHU blower + chiller + reheat-weighted pump power)
        pump_w = 0.0
        for binfo in reward_info.boiler_reward_infos.values():
            pump_w += binfo.pump_electrical_energy_rate
        for hpinfo in reward_info.heat_pump_reward_infos.values():
            pump_w += abs(hpinfo.pump_electrical_energy_rate) + abs(hpinfo.electricity_heating_energy_rate)
        elec_g = blower_ac_g + reheat_share * pump_w
        tot_elec_true = rf._sum_electricity_energy_rate(reward_info)
        if tot_elec_true > 1e-12:
            if elec_g.sum() > 1e-12:
                elec_g = elec_g * (tot_elec_true / elec_g.sum())
            else:
                elec_g = np.full(K, tot_elec_true / K)
        else:
            elec_g[:] = 0.0

        # 4. Exact natural gas split (standing dissipation shared 1/K, active draw by reheat_share)
        tot_gas_true = rf._sum_natural_gas_energy_rate(reward_info)
        if tot_gas_true > 1e-12:
            loss_w = min(
                tot_gas_true,
                max(0.0, self.hvac.hot_water_system.compute_thermal_dissipation_rate(water_temp, ambient)),
            )
            gas_g = (loss_w / K) + reheat_share * (tot_gas_true - loss_w)
        else:
            gas_g = np.zeros(K, dtype=np.float64)

        # 5. Exact cost & carbon normalization (strictly linear in power)
        max_e_cost = rf._electricity_energy_cost.cost(start_time, end_time, rf._max_electricity_rate)
        max_g_cost = rf._natural_gas_energy_cost.cost(start_time, end_time, rf._max_natural_gas_rate)
        denom_cost = max_e_cost + max_g_cost

        max_e_carb = rf._electricity_energy_cost.carbon(start_time, end_time, rf._max_electricity_rate)
        max_g_carb = rf._natural_gas_energy_cost.carbon(start_time, end_time, rf._max_natural_gas_rate)
        denom_carb = max_e_carb + max_g_carb

        e_cost_tot = float(reward_response.electricity_energy_cost)
        g_cost_tot = float(reward_response.natural_gas_energy_cost)
        e_carb_tot = rf._electricity_energy_cost.carbon(start_time, end_time, tot_elec_true)
        g_carb_tot = rf._natural_gas_energy_cost.carbon(start_time, end_time, tot_gas_true)

        e_frac = elec_g / tot_elec_true if tot_elec_true > 1e-12 else np.zeros(K)
        g_frac = gas_g / tot_gas_true if tot_gas_true > 1e-12 else np.zeros(K)

        norm_cost_g = (e_frac * e_cost_tot + g_frac * g_cost_tot) / denom_cost if denom_cost > 0 else np.zeros(K)
        norm_carb_g = (e_frac * e_carb_tot + g_frac * g_carb_tot) / denom_carb if denom_carb > 0 else np.zeros(K)

        w_p = rf._productivity_weight
        w_e = rf._energy_cost_weight
        w_c = rf._carbon_emission_weight
        w_sum = w_p + w_e + w_c

        r_g = K * (w_p * regret_g - w_e * norm_cost_g - w_c * norm_carb_g) / w_sum
        return r_g.astype(np.float64)
