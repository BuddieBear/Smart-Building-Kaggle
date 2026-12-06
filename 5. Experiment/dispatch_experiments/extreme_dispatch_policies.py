"""Single-change V2Safe experiments. Executed with the parent notebook's definitions."""
class ExtremeFineSupply(TripleCombinedV2Safe):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.standard_grid = (self.grid_p, self.grid_s, self.grid_r, self.previous_setpoint)
        points = np.unique(np.r_[self.SETPOINTS, (self.SETPOINTS[:-1] + self.SETPOINTS[1:]) / 2])
        p, s, r = np.meshgrid(self.PRESSURES, points, self.RECIRCULATIONS, indexing="ij")
        previous = np.empty_like(s)
        previous[:, 0, :] = -np.inf
        previous[:, 1:, :] = s[:, :-1, :]
        self.extreme_grid = p.ravel(), s.ravel(), r.ravel(), previous.ravel()

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        grid = self.extreme_grid if outside <= 273.15 or outside >= 305.15 else self.standard_grid
        self.grid_p, self.grid_s, self.grid_r, self.previous_setpoint = grid
        return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)


class ExtremeReserve(TripleCombinedV2Safe):
    def _targets(self, obs, estimate, hour, day):
        result = super()._targets(obs, estimate, hour, day)
        self.occupied_period = result[2] and self.count_col is not None and obs[self.count_col] > 0
        return result

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if engaged and self.occupied_period and (outside <= 273.15 or outside >= 305.15):
            gain, tie = self.gain[group], self.coupling[group]
            floating = (temp + gain * (load + tie * mass)) / (1 + gain * tie)
            # Recover one extra step of free drift, capped at a quarter kelvin.
            if outside <= 273.15:
                active = (floating < low) & (low >= self.comfort[0])
                low = np.where(active, np.minimum(high, low + np.clip(temp - floating, 0, .25)), low)
            else:
                active = (floating > high) & (high <= self.comfort[1])
                high = np.where(active, np.maximum(low, high - np.clip(floating - temp, 0, .25)), high)
        return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)

class RecoveryReserve(ExtremeReserve):
    """Reserve only for a measured comfort shortfall during post-setback recovery."""
    def _targets(self, obs, estimate, hour, day):
        result = super()._targets(obs, estimate, hour, day)
        elapsed = (hour - self.day_start) % 24
        self.occupied_period = self.occupied_period and self._long and elapsed < 3
        return result

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if np.min(temp) < self.comfort[0] - self.MAX_MARGIN and outside <= 273.15:
            return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        return TripleCombinedV2Safe._dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged)


class LearnedEmptyMorning(TripleCombinedV2Safe):
    """Use observed first arrivals to recognize an unusually empty scheduled morning."""
    def reset(self):
        super().reset()
        self.opening_delays = []
        self.opening_step = None
        self.first_seen = False
        self.previous_open = None
        self.empty_savings_steps = 0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and self.previous_open is False:
            self.opening_step = self.k
            self.first_seen = False
        self.previous_open = now
        if not now or self.opening_step is None or self.count_col is None:
            return low, high, now, engaged
        count = float(obs[self.count_col])
        if not np.isfinite(count):
            return low, high, now, engaged
        delay = self.k - self.opening_step
        if count > 0 and not self.first_seen:
            self.opening_delays = (self.opening_delays + [delay])[-20:]
            self.first_seen = True
        if not engaged or self.first_seen or len(self.opening_delays) < 5:
            return low, high, now, engaged
        if delay < max(self.opening_delays) + 2:
            return low, high, now, engaged
        outside = next((self._kelvin(obs[c], "outside_air_temperature_sensor", 290.)
                        for c in self.outside_col if c is not None), 290.)
        if outside <= 273.15 or outside >= 305.15:
            self.empty_savings_steps += 1
            engaged = False
        return low, high, now, engaged


class PartialDeparture(TripleCombinedV2Safe):
    """Use a partial setback for a well-resolved zone in an otherwise ambiguous crowd departure."""
    def reset(self):
        super().reset()
        self.extra_departures = np.zeros(self.nz, dtype=int)
        self.background = np.zeros(self.nz)
        self.background_steps = 0

    def _sense(self, obs):
        older, previous = self.count_2, self.count_1
        credited = self.stats["departures_credited"]
        super()._sense(obs)
        if self.sense_dead or self.day_off or self.count_1 == 0:
            self.extra_departures.fill(0)
            return
        if older is None or previous is None or self.innovation is None or self.sensitivity is None:
            return
        if len(self.samples) < self.OCC_MIN_SAMPLES:
            return
        difference = -self.innovation / (self.PERSON_W * self.sensitivity * np.median(self.samples))
        signal = difference - np.median(difference)
        for group in self.members:
            if group.size >= 4:
                signal[group] = difference[group] - np.median(difference[group])
        moved = int(older - previous)
        if moved == 0:
            self.background = .94 * self.background + .06 * np.abs(signal)
            self.background_steps += 1
            return
        if moved < 2 or self.background_steps < 24 or self.stats["departures_credited"] != credited:
            return
        # Only a single-person-sized change in a previously quiet zone can count.
        strong = (signal >= .85) & (signal <= 1.15) & (signal > 6 * self.background)
        candidates = (signal > .50)
        if candidates.sum() > moved or np.median(np.abs(signal)) > .12:
            return
        eligible = strong & (self.departures + self.extra_departures < self._capacity())
        self.extra_departures[eligible] += 1

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged and self.leaving and not self.sense_dead and not self.day_off:
            partial = (~self.released) & (self.extra_departures > 0) & (
                self.departures + self.extra_departures >= self._capacity())
            outside = next((self._kelvin(obs[c], "outside_air_temperature_sensor", 290.)
                            for c in self.outside_col if c is not None), 290.)
            if outside <= 273.15:
                low = np.where(partial, self.comfort[0] - .5, low)
            elif outside >= 305.15:
                high = np.where(partial, self.comfort[1] + .5, high)
        return low, high, now, engaged


class HotPressureDispatch(TripleCombinedV2Safe):
    """Compare V2Safe with continuous static-pressure candidates in mechanical cooling."""
    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        args = group, temp, low, high, load, mass, outside, water, max_flow, engaged
        original = super()._dispatch(*args)
        if not original["run"] or outside < 305.15 or outside <= np.max(temp):
            return original
        # When all return air is cooler than outdoors, maximum recirculation saves
        # both chiller work and exhaust fan power for the same delivered air.
        gain, tie = self.gain[group], self.coupling[group]
        removal = np.maximum(0., (temp - high) / gain + load + tie * (mass - high))
        if not removal.any():
            return original
        s = np.arange(285., 305.01, .5)
        gap = high[None, :] - s[:, None]
        capacity = self.AIR_WK * max_flow[None, :] * np.maximum(gap, .001)
        ratio = np.max(removal[None, :] / np.maximum(capacity, .001), axis=1)
        p = self.DESIGN_PRESSURE * np.clip(ratio, 0., 1.)**2
        r = np.full_like(s, self.RECIRCULATION_CAP)
        previous = self.grid_p, self.grid_s, self.grid_r, self.previous_setpoint
        try:
            self.grid_p, self.grid_s = np.maximum(p, self.PRESSURE_FLOOR), s
            self.grid_r, self.previous_setpoint = r, np.full_like(s, -np.inf)
            candidate = super()._dispatch(*args)
        finally:
            self.grid_p, self.grid_s, self.grid_r, self.previous_setpoint = previous
        if not candidate["run"]:
            return original

        return candidate if _operating_cost(self, candidate, temp, outside) < _operating_cost(self, original, temp, outside) else original


def _operating_cost(policy, plan, temp, outside):
    conductance = plan["conductance"]
    air = float(np.sum(conductance))
    recirc = plan["recirc"]
    return_air = float(conductance @ temp) / max(air, 1e-9)
    mixed = recirc * return_air + (1 - recirc) * outside
    fan = air / policy.AIR_WK * plan["pressure"] * (2 - recirc) / policy.FAN_EFFICIENCY
    cooling = air * max(mixed - plan["setpoint"], 0.) / policy.COOLING_COP
    return policy.ELECTRIC_WEIGHT * (fan + cooling) + plan["coil"].sum() + policy.COMFORT_W_PER_K * plan["miss"]


class ColdPressureDispatch(TripleCombinedV2Safe):
    """Try the pressure at which each zone could meet its load at the discharge limit."""
    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        args = group, temp, low, high, load, mass, outside, water, max_flow, engaged
        original = super()._dispatch(*args)
        if not original["run"] or outside > 273.15 or not np.any(original["coil"] > 1.):
            return original
        # At the hottest legal discharge temperature, G*(Tdischarge - Ttarget)
        # is the largest useful room heating power at conductance G.
        heating = (low - temp) / self.gain[group] + self.coupling[group] * (low - mass) - load
        hot = min(self.DISCHARGE_LIMIT, water)
        full = self.AIR_WK * max_flow * np.maximum(hot - low, .01)
        fraction = np.clip(heating / np.maximum(full, .01), 0., 1.)
        p = np.unique(np.maximum(self.PRESSURE_FLOOR, self.DESIGN_PRESSURE * fraction**2))
        previous = self.grid_p, self.grid_s, self.grid_r, self.previous_setpoint
        try:
            self.grid_p, self.grid_s = p, np.full_like(p, 305.)
            self.grid_r = np.full_like(p, self.RECIRCULATION_CAP)
            self.previous_setpoint = np.full_like(p, -np.inf)
            candidate = super()._dispatch(*args)
        finally:
            self.grid_p, self.grid_s, self.grid_r, self.previous_setpoint = previous
        if candidate["run"] and _operating_cost(self, candidate, temp, outside) < _operating_cost(self, original, temp, outside):
            return candidate
        return original


class ExtremePressureDispatch(HotPressureDispatch, ColdPressureDispatch):
    """Apply the pressure comparison in cold heating or hot cooling conditions."""
