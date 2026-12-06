"""Screen source-inspired changes on the real simulator; compare each with HeatingEconomy."""
import argparse
import json
from run import HeatBalanceDispatchPolicy, HeatingEconomy, RESULTS, np, run


class DemandWater(HeatingEconomy):
    """Set active loop temperature from requested discharge and coil duty."""
    def _decide(self, obs):
        action = super()._decide(obs)
        if self.water_slot and self.heat_clock == 0:
            conductance, supply, heat = self.applied[-1][:3]
            active = (heat > 1) & (conductance > 0)
            if active.any():
                # Satisfy both the air discharge temperature and the water-side
                # heat transfer at a nominal four-bar pump differential.
                rise = np.maximum(heat[active] / conductance[active],
                                  heat[active] / (2 * self.COIL_WK))
                target = float(np.clip(np.max(supply[active] + rise) + 3, 310, 350))
                action["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", target, 310, 350)
        return action


class ShortStandby(HeatingEconomy):
    """After 30 minutes without a coil call, let the loop return to idle."""
    def _decide(self, obs):
        action = super()._decide(obs)
        if self.water_slot and self.heat_clock >= 6:
            action["continuous_action"][self.water_slot[0]] = self._encode(
                "supply_water_temperature_setpoint", self.HOT_WATER_IDLE, 310, 350)
        return action


class FineEconomizer(HeatingEconomy):
    """Offer more outdoor/return air mixtures to the existing cost search."""
    RECIRCULATIONS = np.linspace(0.7, 0.0, 8)


class FinePressure(HeatingEconomy):
    """Search intermediate fan pressures in the low-pressure operating range."""
    PRESSURES = np.array([200., 230., 260., 300., 340., 395., 450., 525., 600.,
                          700., 800., 950., 1100., 1500., 2000.])


class FlowPreservingReset(HeatingEconomy):
    """Reduce fan pressure until a damper reaches full open, preserving each zone's flow."""
    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        old = plan["pressure"]
        if old > self.PRESSURE_FLOOR:
            new = max(self.PRESSURE_FLOOR, old * float(np.max(plan["damper"])) ** 2)
            if old - new > 1.0:
                plan["damper"] = np.minimum(1.0, plan["damper"] * np.sqrt(old / new))
                plan["pressure"] = new
        return plan


class MixedAirReset(HeatingEconomy):
    """Find the outdoor-air fraction that can deliver the planned supply temperature."""
    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        if not plan["run"]:
            return plan
        weights = plan["conductance"]
        back = float(np.average(temp, weights=weights))
        desired = plan["setpoint"]
        old = plan["recirc"]
        old_mix = old * back + (1.0 - old) * outside
        if old_mix <= desired + 0.15 or back <= outside:
            return plan
        # For fixed airflow and supply temperature the fan and chiller costs
        # are linear in recirculation until the chiller can switch off.
        cooling_slope = self.AIR_WK * (back - outside) / self.COOLING_COP
        fan_slope = plan["pressure"] / self.FAN_EFFICIENCY
        if cooling_slope > fan_slope:
            fraction = (desired + 0.15 - outside) / (back - outside)
            plan["recirc"] = float(np.clip(fraction, 0, old))
        else:
            plan["recirc"] = self.RECIRCULATION_CAP
        return plan


class DirectionalMargin(HeatingEconomy):
    """Use the observed direction of forecast errors to allocate the comfort buffer."""
    def reset(self):
        super().reset()
        self.cold_error = self.noise.copy()
        self.warm_error = self.noise.copy()

    def _observe(self, reading):
        super()._observe(reading)
        if self.innovation is not None:
            error = np.clip(self.innovation, -1, 1)
            self.cold_error = 0.95 * self.cold_error + 0.10 * np.maximum(-error, 0)
            self.warm_error = 0.95 * self.warm_error + 0.10 * np.maximum(error, 0)

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged:
            def margin(error):
                return np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * error,
                               self.BASE_MARGIN, self.MAX_MARGIN)
            common = margin(self.noise)
            low = np.where(low > self.comfort[0],
                           self.comfort[0] + (low - self.comfort[0]) * margin(self.cold_error) / common, low)
            high = np.where(high < self.comfort[1],
                            self.comfort[1] - (self.comfort[1] - high) * margin(self.warm_error) / common, high)
        return low, high, now, engaged


class ScheduledRecovery(HeatingEconomy):
    """Consult the observed schedule one hour ahead before conditioning a closed building."""
    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        soon = self.col.get("comfort_mode_soon")
        if not now and engaged and soon is not None and obs[soon] < 0.5:
            wait = self._hours_to_start(hour, day)
            if 0 < wait < 1:
                engaged = False
        return low, high, now, engaged


class NightPurge(HeatingEconomy):
    """Use cool outdoor air at minimum fan pressure before scheduled recovery."""
    def _targets(self, obs, estimate, hour, day):
        result = super()._targets(obs, estimate, hour, day)
        self.purge_window = not result[2] and not result[3] and self._hours_to_start(hour, day) <= 3
        return result

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        if not self.purge_window or np.max(temp) < self.comfort[1] - 0.25:
            return plan
        if outside > min(self.comfort[1] - 4, 305) or np.min(temp) < self.comfort[0] + 1:
            return plan
        damper = np.where(temp > self.comfort[1] - 1, 1., self.DAMPER_FLOOR)
        conductance = self.AIR_WK * max_flow * np.sqrt(self.PRESSURE_FLOOR / self.DESIGN_PRESSURE) * damper
        plan.update(run=1, pressure=self.PRESSURE_FLOOR, setpoint=305., recirc=0., damper=damper,
                    supply=np.full(group.size, outside), conductance=conductance)
        return plan


class ZoneRecoveryMixin:
    """During recovery, activate each zone when its own temperature gap calls for it."""
    stagger_cooling = True
    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if engaged and not now:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                             self.BASE_MARGIN, self.MAX_MARGIN)
            gap = np.maximum.reduce([self.comfort[0] + margin - estimate,
                                     estimate - self.comfort[1] + margin, np.zeros_like(estimate)])
            scale = self.lead_scale
            cap = self.LEAD_MAX_HOURS
            if getattr(self, "_long", False):
                scale = np.clip(scale * self.long_ratio, 0.5, 4.)
                cap = self.LONG_LEAD_MAX_HOURS
            lead = np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * gap) * scale,
                           self.LEAD_MIN_HOURS, cap)
            waiting = self._hours_to_start(hour, day) > lead
            low = np.where(waiting, self.comfort[0] - self.SETBACK_COLD, low)
            if self.stagger_cooling:
                high = np.where(waiting, self.comfort[1] + self.SETBACK_WARM, high)
        return low, high, now, engaged


class ZoneStart(ZoneRecoveryMixin, HeatingEconomy):
    pass


class FineSupply(HeatingEconomy):
    """Add intermediate supply temperatures without changing the allowed range."""
    SETPOINTS = np.union1d(HeatingEconomy.SETPOINTS, np.arange(285., 306.))


class WaterResetMixin:
    """Reset water temperature gradually from commanded pump pressure."""
    def reset(self):
        super().reset()
        self.water_target = self.HOT_WATER_ACTIVE

    def _decide(self, obs):
        action = super()._decide(obs)
        if not self.water_slot or len(self.pressure_slot) <= self.na:
            return action
        pressure = action["continuous_action"][self.pressure_slot[-1]]
        high = self._encode("differential_pressure_setpoint", 8., 0., 20.)
        low = self._encode("differential_pressure_setpoint", 3., 0., 20.)
        if self.heat_clock >= 24:
            self.water_target = self.HOT_WATER_IDLE
        elif pressure > high:
            self.water_target = min(self.HOT_WATER_BOOST, self.water_target + 2.)
        elif pressure < low and self.k % 3 == 0:
            self.water_target = max(self.HOT_WATER_IDLE, self.water_target - 1.)
        action["continuous_action"][self.water_slot[0]] = self._encode(
            "supply_water_temperature_setpoint", self.water_target, 310., 350.)
        return action


class WaterTrimRespond(WaterResetMixin, HeatingEconomy):
    pass


class ZoneStartWaterReset(ZoneStart, WaterTrimRespond):
    """Stagger morning heating only and reset hot water from pump demand."""
    stagger_cooling = False


class OriginalHeatReset(ZoneRecoveryMixin, WaterResetMixin, HeatBalanceDispatchPolicy):
    """Per-zone heating start and pump-demand water reset on the original dispatch policy."""
    stagger_cooling = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario")
    parser.add_argument("steps", type=int)
    variants = {v.__name__: v for v in (HeatingEconomy, DemandWater, ShortStandby, FineEconomizer, FinePressure,
                                          DirectionalMargin, ScheduledRecovery, NightPurge, FineSupply, WaterTrimRespond,
                                          FlowPreservingReset, MixedAirReset, ZoneStart, ZoneStartWaterReset,
                                          HeatBalanceDispatchPolicy, OriginalHeatReset)}
    parser.add_argument("policies", choices=variants, nargs="+")
    args = parser.parse_args()
    for name in args.policies:
        row = run(args.scenario, variants[name], args.steps)
        assert row["steps"] == args.steps and row["guarded"] == 0 and row["components"] is not None
        out = RESULTS / "research_results" / args.scenario / str(args.steps)
        out.mkdir(parents=True, exist_ok=True)
        (out / (name + ".json")).write_text(json.dumps(row, indent=2))
        print(args.scenario, name, row["reward"], row["person_degree_hours"], flush=True)
