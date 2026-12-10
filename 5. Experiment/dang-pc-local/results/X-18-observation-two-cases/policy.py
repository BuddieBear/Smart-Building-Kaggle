"""Heat-Balance Dispatch controller for the Smart Buildings challenge.

Written from scratch against the public simulator equations. Three layers:

1. ZoneObserver   - one heat-balance equation per zone, identified online, used
                    to bridge the one-step-old temperature readings.
2. Dispatch       - for every air handler, enumerate operating points
                    (pressure, supply setpoint, recirculation, or OFF), solve
                    each zone's cheapest damper and coil duty in closed form,
                    and keep the cheapest point in fuel-weighted watts.
3. OccupancySense - attribute each head-count drop to the zone whose temperature
                    shows the matching one-occupant heat step, and release zones
                    that are provably empty.

Only the supplied metadata and current or past observations are used.
"""

import math
import re

import numpy as np


def _natural(text):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


class HeatBalanceDispatchPolicy:
    name = "heat_balance_dispatch"

    # --- plant constants published in the simulator source ---
    AIR_WK = 1.2 * 1006.0            # W/K per m3/s of air
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0   # W/K of water per unit valve at 1 bar
    DISCHARGE_LIMIT = 308.15         # K, hottest air a VAV box may discharge
    DESIGN_PRESSURE = 2000.0         # Pa at which a full damper gives rated flow
    PRESSURE_FLOOR = 200.0
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    COOLING_COP = 3.5
    STEP_SECONDS = 300.0
    PERSON_W = 70.0

    # --- tuning ---
    ELECTRIC_WEIGHT = 1.9            # one W of electricity costs about 1.9 W of gas in reward
    COMFORT_W_PER_K = 30000.0        # reward value of one zone-kelvin outside the band
    ZONE_J_PER_M2K = 3620.0          # room air heat capacity per m2 of floor (3 m ceiling)
    MASS_W_PER_M2K = 8.0             # coupling of room air to slab, furnishings and partitions
    MASS_RATE = 0.022                # share of the air-to-mass gap the mass closes per step
    GAIN_STEP_W_PER_M2 = 8.0         # schedule-driven internal gain step at mode changes
    BASE_MARGIN = 0.06
    MARGIN_SIGMA = 2.5
    MAX_MARGIN = 0.50
    DISTURBANCE_RATE = 0.50
    GAIN_RATE = 0.04
    SETBACK_COLD = 12.0
    SETBACK_WARM = 10.0
    HOT_WATER_ACTIVE = 332.0
    HOT_WATER_IDLE = 310.0
    HOT_WATER_BOOST = 350.0
    EMPTY_CONFIRM_HOURS = 1.0
    LEAD_BASE_HOURS = 0.20
    LEAD_HOURS_PER_K = 0.11
    LEAD_MIN_HOURS = 0.5
    LEAD_MAX_HOURS = 3.0

    PRESSURES = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])

    # --- occupancy sensing ---
    OCC_ENABLED = True
    OCC_ONE = (0.62, 1.50)
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_MIN_SAMPLES = 8
    OCC_SIGNATURE_RANGE = (0.3, 3.0)
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_WARM = 10.0

    # ------------------------------------------------------------------ setup
    def __init__(self, building_meta_data, action_spec=None):
        meta = building_meta_data
        self.meta = meta
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        names = [str(name) for name in meta["observation_field_names"]]
        self.n_obs = len(names)
        self.col = {name: i for i, name in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}

        zone_actions = meta["zone_action_indices"]
        self.zones = sorted(zone_actions, key=_natural)
        self.nz = len(self.zones)
        index_of = {zone: i for i, zone in enumerate(self.zones)}
        self.damper_slot = np.array([zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones])
        self.valve_slot = np.array([zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones])
        self.temp_col = np.array([self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones])
        self.flow_col = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones])

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural)
        self.na = len(self.ahus)
        self.members = []
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        self.outside_col = []
        for a, ahu in enumerate(self.ahus):
            group = np.array([index_of[str(room).replace("room_", "VAV_")] for room in assignments[ahu]
                              if str(room).replace("room_", "VAV_") in index_of], dtype=int)
            self.members.append(group)
            self.zone_ahu[group] = a
            self.outside_col.append(self._find(f"ahs_{ahu}_outside_air_temperature_sensor",
                                               "outside_air_temperature_sensor"))
        self.sat_slot = list(meta["temp_indices"])
        self.pressure_slot = list(meta["pressure_indices"])
        self.recirc_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))
        self.area = self._floor_areas(meta.get("zone_map"))

        # operating-point grid, flattened to one axis
        p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()
        # At fixed pressure and recirculation, every setpoint above mixed-air
        # temperature produces identical supply air. Keep the first such row.
        previous = np.empty_like(s)
        previous[:, 0, :] = -np.inf
        previous[:, 1:, :] = s[:, :-1, :]
        self.previous_setpoint = previous.ravel()
        self.reset()

    def _find(self, exact, suffix):
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _floor_areas(self, zone_map):
        """Floor area in m2 per zone: rooms are the connected interior regions of
        the public zone map, numbered in row-major order of their first cell."""
        fallback = np.full(self.nz, 120.0)
        if zone_map is None:
            return fallback
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback
            interior = grid == 0
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                sizes.append(count)
            if len(sizes) != self.nz:
                return fallback
            out = fallback.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(sizes):
                    out[i] = max(4.0, 0.04 * sizes[number])
            return out
        except Exception:
            return fallback

    def reset(self):
        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)   # K per W per step
        self.gain = self.gain0.copy()
        self.load = np.zeros(n)                       # W of unmodelled heat into each zone
        self.coupling = self.MASS_W_PER_M2K * self.area    # W/K between room air and its thermal mass
        self.mass = None                              # slow thermal-mass temperature
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.03)
        self.seen = None                              # last temperature reading
        self.applied = []                             # recent (G, Ts, q, mode) per step
        self.last_flow = np.full(n, 0.1)
        self.heat_clock = 10 ** 6
        self.boost_until = -1
        self.lead_scale = 1.0
        self.morning_checked = True
        self.hours_in_day = 0.0
        self.innovation = None
        self.sensitivity = None
        # occupancy sensing
        self.count_1 = None
        self.count_2 = None
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)
        self.peak = 0.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.samples = []
        self.stats = {"departures_seen": 0, "departures_credited": 0, "released_zone_steps": 0,
                      "ahu_on_steps": 0, "ahu_off_steps": 0, "shortfall_k": 0.0}

    # ------------------------------------------------------------- decoding
    def _kelvin(self, value, key, default):
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else default

    def _zone_temperatures(self, obs):
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

    def _clock(self, obs):
        hour = (self.day_start + self.k / 12.0) % 24.0
        day = None
        if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
            hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
        if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
            day = int(round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]])
                             % (2 * math.pi)) * 7 / (2 * math.pi))) % 7
        return hour, day

    def _hours_to_start(self, hour, day):
        """Hours until the next scheduled comfort period (Monday is day 0)."""
        if day is None:
            return (self.day_start - hour) % 24.0
        if day <= 4 and hour < self.day_start:
            return self.day_start - hour
        tomorrow = (day + 1) % 7
        if tomorrow <= 4:
            return 24.0 - hour + self.day_start
        return 99.0

    def _encode(self, key, value, low, high):
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        value = np.clip(value, lo, hi)
        return nlo + (value - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    # ------------------------------------------------------------- observer
    def _step_model(self, temperature, record, load):
        conductance, supply, coil = record[0], record[1], record[2]
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load)) / (
            1.0 + self.gain * (conductance + self.coupling))

    def _mode_load(self, mode):
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading):
        """Fold one new (one step old) reading into the zone heat balances."""
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]                 # the action that produced this reading
            total = self._mode_load(record[3])
            predicted = self._step_model(self.seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                # The schedule switched internal gains: learn the step itself.
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total
            self.gain = np.clip(self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive
                                / (drive * drive + 400.0 ** 2), 0.35 * self.gain0, 3.0 * self.gain0)
        self.seen = reading.copy()

    # ----------------------------------------------------- occupancy sensing
    def _capacity(self):
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

    def _sense(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            return
        self.peak = max(self.peak, count)
        if older is None or previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] += int(round(-change))
        if self.innovation is None or self.sensitivity is None:
            return
        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])
        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            low, high = self.OCC_SIGNATURE_RANGE
            if low < best < high and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]
        if change > 0.0 or self.day_off or len(self.samples) < self.OCC_MIN_SAMPLES:
            return
        people = surprise / float(np.median(self.samples))
        if 1.4826 * float(np.median(np.abs(people))) > self.OCC_MAX_SPREAD:
            return
        credit = np.zeros(self.nz, dtype=int)
        for zone in range(self.nz):
            value = float(people[zone])
            if value >= self.OCC_ONE[0]:
                if value <= self.OCC_ONE[1]:
                    credit[zone] = 1
                elif abs(value - round(value)) <= self.OCC_TWO_TOLERANCE:
                    credit[zone] = int(round(value))
                else:
                    return
            elif value > self.OCC_GRAY:
                return
        capacity = self._capacity()
        if int(credit.sum()) != moved or np.any(self.departures + credit > capacity):
            return
        self.departures += credit
        self.stats["departures_credited"] += moved
        self.released |= self.departures >= capacity

    # -------------------------------------------------------------- targets
    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                # Self-tuning start: late zones lengthen tomorrow's lead, early ones shorten it.
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            empty = np.isfinite(count) and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
            if empty:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.stats["released_zone_steps"] += int(gone.sum())
            return low, high, now, True
        wait = self._hours_to_start(hour, day)
        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scale,
                             self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
        if wait <= lead:
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - 3.0)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True
        return idle_low, idle_high, now, False

    # ------------------------------------------------------------- dispatch
    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        """Cheapest operating point for one air handler. Returns a dict of commands."""
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass                       # everything that is not the air handler or coil
        need_low = (low - temp) / gain + tie * low - pull     # W needed to reach the lower limit
        need_high = (high - temp) / gain + tie * high - pull  # W allowed before crossing the upper limit
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
        off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
               "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
               "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
        if cost_off <= 0.0 or not engaged:
            return off
        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        mixed = r * back + (1.0 - r) * outside
        keep = self.previous_setpoint < mixed
        p, s, r, mixed = p[keep], s[keep], r[keep], mixed[keep]
        supply = np.minimum(s, mixed)[:, None]                       # (C, 1)
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]   # (C, Z)
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]
        # heating branch: least air that lets the coil cover the need at the discharge limit
        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        # The pump tops out at 20 bar, so a coil cannot give more than this however much
        # air passes it; air beyond the point where that heat reaches the discharge
        # limit only dilutes it with cold supply air.
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)       # (C, 1)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(nl + g_heat * (lo - supply), 0.0,
                       np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))
        # cooling branch: just enough air at this supply temperature
        cool = least * (supply - hi) > nh
        g_cool = np.where(supply < hi - 0.3, np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
                          np.where(supply < temp[None, :], full, least))
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :]))
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = (self.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1)
                + self.COMFORT_W_PER_K * miss.sum(axis=1))
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {"run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                "coil": coil[best], "miss": float(miss[best].sum())}

    # --------------------------------------------------------------- action
    def get_action(self, obs):
        """Never let one bad step end the episode: on any error repeat the last action."""
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception:
            self.stats["guarded_steps"] = self.stats.get("guarded_steps", 0) + 1
            self.k += 1
            if getattr(self, "last_action", None) is not None:
                return self.last_action
            continuous = np.zeros(self.n_continuous, dtype=np.float32)
            continuous[self.valve_slot] = -1.0
            return {"continuous_action": continuous, "discrete_action": np.ones(self.n_discrete, dtype=np.int32)}

    def _decide(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False
        hour, day = self._clock(obs)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True
        # Bridge the reading delay: replay the action that is still in flight.
        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)
        low, high, now, engaged = self._targets(obs, estimate, hour, day)
        load = self._mode_load(now_flag)
        self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())
        outside = np.array([self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                            for c in self.outside_col])
        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)
        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch(group, estimate[group], low[group], high[group], load[group], mass_now[group],
                                  float(outside[a]), water, max_flow[group], engaged)
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]
        # Hot water: one pump pressure for the hungriest coil, each valve its own share.
        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip(np.max(want) ** 2 * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz)
            self.heat_clock += 1
        delivered = np.minimum(self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
                               conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0))
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)
        if self.water_slot:
            if pressure > 9.0:
                self.boost_until = self.k + 36        # coils near their limit: run the loop hotter
            target = self.HOT_WATER_IDLE
            if self.heat_clock < 24:
                target = self.HOT_WATER_BOOST if self.k < self.boost_until else self.HOT_WATER_ACTIVE
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)
        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {"continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
                "discrete_action": discrete.astype(np.int32)}

    def experiment_diagnostics(self):
        return {**{"occupancy_" + key: value for key, value in self.stats.items()},
                "occupancy_signature": float(np.median(self.samples)) if self.samples else 0.0,
                "occupancy_capacity": self._capacity(), "occupancy_day_disabled": 0.0,
                "occupancy_lead_scale": self.lead_scale}

"""Group change: mornings after a long setback get their own learned lead factor and a 6 h cap."""
import numpy as np


class GroupPolicy(HeatBalanceDispatchPolicy):
    LONG_SETBACK_STEPS = 288          # more than 24 h with nobody in the building
    LONG_LEAD_MAX_HOURS = 6.0         # cap on the pre-heat lead after a long setback (ordinary mornings keep 3 h)

    def reset(self):
        super().reset()
        self._last_occ = -10 ** 9
        self._long = True
        self.long_ratio = 1.0         # extra lead factor learned only from mornings after a long setback

    def _targets(self, obs, estimate, hour, day):
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        if np.isfinite(count) and count > 0.0:
            self._last_occ = self.k
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        if not now:   # the regime of the coming morning is fixed before the comfort period starts
            self._long = self.k - self._last_occ > self.LONG_SETBACK_STEPS
        if not self._long:
            return super()._targets(obs, estimate, hour, day)
        saved_scale, saved_cap = self.lead_scale, self.LEAD_MAX_HOURS
        effective = float(np.clip(saved_scale * self.long_ratio, 0.5, 4.0))
        self.lead_scale, self.LEAD_MAX_HOURS = effective, self.LONG_LEAD_MAX_HOURS
        try:
            return super()._targets(obs, estimate, hour, day)
        finally:
            if self.lead_scale != effective:   # the original rule just graded this morning (x1.3 late, x0.96 on time)
                self.long_ratio = float(np.clip(self.long_ratio * self.lead_scale / effective, 0.25, 8.0))
            self.lead_scale, self.LEAD_MAX_HOURS = saved_scale, saved_cap


class NarrowAfterOpening(GroupPolicy):
    """Keep the baseline recovery margin until one hour after scheduled opening."""
    cold_reduction = 0.5
    warm_reduction = 0.5

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged and (hour - self.day_start) % 24 >= 1:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                             self.BASE_MARGIN, self.MAX_MARGIN)
            low = np.where(low > self.comfort[0], low - margin * self.cold_reduction, low)
            high = np.where(high < self.comfort[1], high + margin * self.warm_reduction, high)
        return low, high, now, engaged


class NarrowColdSide(NarrowAfterOpening):
    warm_reduction = 0.0


class CoolerWater(GroupPolicy):
    """Lower the normal hot-water target by 6 K, retaining the high-demand boost."""
    HOT_WATER_ACTIVE = 326.0


class HeatingEconomy(NarrowColdSide):
    """Relax only the daytime heating margin and use the lower active water target."""
    HOT_WATER_ACTIVE = CoolerWater.HOT_WATER_ACTIVE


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


class ClosingDispatch(FlowPreservingReset):
    """Allow the building to coast into the scheduled setback."""
    closing_steps = 1

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        minutes_left = (self.day_end - hour) % 24 * 60
        if now and engaged and 0 < minutes_left <= 5 * self.closing_steps + 0.01:
            return low, high, now, False
        return low, high, now, engaged


def _solve_ahu_grid(policy, group, temp, low, high, load, mass, outside, water, max_flow, p, s, r, mixed):
    """Evaluate closed-form VAV damper/coil/chiller/comfort objective on a (p, s, r, mixed) grid."""
    gain = policy.gain[group]
    tie = policy.coupling[group]
    pull = load + tie * mass
    need_low = (low - temp) / gain + tie * low - pull
    need_high = (high - temp) / gain + tie * high - pull

    supply = np.minimum(s, mixed)[:, None]
    full = policy.AIR_WK * max_flow[None, :] * np.sqrt(p / policy.DESIGN_PRESSURE)[:, None]
    least = policy.DAMPER_FLOOR * full
    hot = min(policy.DISCHARGE_LIMIT, water)
    lo, hi = low[None, :], high[None, :]
    nl, nh = need_low[None, :], need_high[None, :]

    heat = least * (supply - lo) < nl
    span = np.maximum(hot - lo, 0.5)
    water_cap = policy.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
    useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
    g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
    warm_air = supply > lo + 0.5
    g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
    g_heat = np.where(warm_air, g_warm, g_heat)
    coil = np.clip(nl + g_heat * (lo - supply), 0.0,
                   np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))

    cool = least * (supply - hi) > nh
    g_cool = np.where(supply < hi - 0.3, np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
                      np.where(supply < temp[None, :], full, least))
    conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
    coil = np.where(heat, coil, 0.0)
    after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
        1.0 + gain[None, :] * (conductance + tie[None, :]))
    miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
    air = conductance.sum(axis=1)
    fan = air / policy.AIR_WK * np.maximum(p, policy.PRESSURE_FLOOR) / policy.FAN_EFFICIENCY * (2.0 - r)
    chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / policy.COOLING_COP
    cost = (policy.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1)
            + policy.COMFORT_W_PER_K * miss.sum(axis=1))
    return full, supply, conductance, coil, miss, cost


class TripleCombinedV2Safe(ClosingDispatch):
    """Combines airflow-weighted return air, arrival feedback, 8-point economizer,
    pump-aware boiler reset with heating-only saturation + cold-ambient gates,
    fan-pressure reset, and 5-minute closing coast while preserving full cooling margin.
    """
    RECIRCULATIONS = np.array([0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.0])
    warm_reduction = 0.0

    def reset(self):
        super().reset()
        self._arrival_offset = 0.0
        self._long_morning_open = None
        self._was_now_arrival = False
        self._phys_water_target = self.HOT_WATER_ACTIVE
        self._sat_mean_shortfall = 0.0

    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        if now and not self._was_now_arrival and getattr(self, "_long", False):
            self._long_morning_open = {"arrival": None, "done": False, "steps": 0}
        if not now:
            self._long_morning_open = None
        self._was_now_arrival = now

        m = self._long_morning_open
        if m is not None and not m["done"]:
            m["steps"] += 1
            if m["arrival"] is None and np.isfinite(count) and count > 0.0:
                m["arrival"] = m["steps"]
            ready = float(np.quantile(estimate, 0.25)) >= self.comfort[0] - 0.25
            if m["arrival"] is not None and (ready or m["steps"] >= m["arrival"] + 12):
                err_steps = float(np.clip(m["steps"] - m["arrival"], -12, 12))
                self._arrival_offset = float(np.clip(self._arrival_offset + 0.5 * err_steps / 12.0, -0.5, 0.5))
                m["done"] = True
            elif m["steps"] > 48:
                m["done"] = True

        if not now and getattr(self, "_long", False):
            saved_base = self.LEAD_BASE_HOURS
            self.LEAD_BASE_HOURS = max(0.0, saved_base + self._arrival_offset)
            try:
                low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            finally:
                self.LEAD_BASE_HOURS = saved_base
        else:
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)

        self._sat_mean_shortfall = float(np.mean(np.maximum(low - estimate, 0.0)))
        return low, high, now, engaged

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
        off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
               "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
               "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
        if cost_off <= 0.0 or not engaged:
            return off

        weights = self.last_flow[group]
        back0 = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        mixed0 = r * back0 + (1.0 - r) * outside
        keep = self.previous_setpoint < mixed0
        p, s, r, mixed0 = p[keep], s[keep], r[keep], mixed0[keep]

        # Pass 1: initial candidate flows on previous-step return air
        _, _, cond1, _, _, _ = _solve_ahu_grid(
            self, group, temp, low, high, load, mass, outside, water, max_flow, p, s, r, mixed0
        )
        # Pass 2: re-score using each candidate's own airflow-weighted return air
        air1 = cond1.sum(axis=1)
        back_c = np.divide(cond1 @ temp, air1, out=np.full_like(air1, back0), where=air1 > 1e-9)
        mixed = r * back_c + (1.0 - r) * outside
        full, supply, conductance, coil, miss, cost = _solve_ahu_grid(
            self, group, temp, low, high, load, mass, outside, water, max_flow, p, s, r, mixed
        )

        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        plan = {"run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                "coil": coil[best], "miss": float(miss[best].sum())}
        old = plan["pressure"]
        if old > self.PRESSURE_FLOOR:
            new = max(self.PRESSURE_FLOOR, old * float(np.max(plan["damper"])) ** 2)
            if old - new > 1.0:
                plan["damper"] = np.minimum(1.0, plan["damper"] * np.sqrt(old / new))
                plan["pressure"] = new
        return plan

    def _decide(self, obs):
        action = super()._decide(obs)
        if not self.water_slot or len(self.pressure_slot) <= self.na or not self.applied:
            return action
        cont = action["continuous_action"]
        conductance, supply, heat = self.applied[-1][:3]
        active = (heat > 1.0) & (conductance > 0.0)
        dampers = 0.5 * (cont[self.damper_slot] + 1.0) if len(self.damper_slot) else np.zeros(self.nz)
        heat_damper = float(np.max(np.where(active, dampers, 0.0))) if np.any(active) else 0.0
        pump_p = float(0.5 * (cont[self.pressure_slot[-1]] + 1.0) * 20.0)
        outside_temps = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                         for c in self.outside_col if c is not None]
        min_outside = min(outside_temps) if outside_temps else 290.0

        if self.heat_clock >= 24:
            self._phys_water_target = self.HOT_WATER_IDLE
        elif np.any(active):
            rise = np.maximum(heat[active] / conductance[active],
                              heat[active] / (self.COIL_WK * 2.0))
            req = float(np.clip(np.max(supply[active] + rise) + 2.0, 310.0, 350.0))
            self._phys_water_target = 0.25 * req + 0.75 * self._phys_water_target
        else:
            self._phys_water_target = max(self.HOT_WATER_IDLE, self._phys_water_target - 0.5)

        target = self._phys_water_target
        saturated = (heat_damper >= 0.85) or (pump_p >= 8.0) or (self._sat_mean_shortfall >= 0.25)
        cold_ambient = min_outside < 278.15
        if self.heat_clock < 24 and (saturated or cold_ambient):
            target = max(target, self.HOT_WATER_ACTIVE)
            if pump_p >= 12.0 or self._sat_mean_shortfall >= 0.50:
                target = min(self.HOT_WATER_BOOST, max(target, self.HOT_WATER_ACTIVE + 6.0))

        cont[self.water_slot[0]] = self._encode(
            "supply_water_temperature_setpoint", target, 310.0, 350.0
        )
        return action


import math
import numpy as np


class CleanDriftOccMixin:
    """Zero-EMA-echo linear-trend-cancelled instantaneous load (CleanDrift) occupancy tracker.

    Eliminates HeatBalanceDispatchPolicy._observe()'s 0.50 EMA echo and smooth linear thermal
    drift (5x-40x higher SNR), guards against per-zone HVAC step jumps (|d2_h| or |dCoil| > 75 W),
    calibrates on both morning arrivals and afternoon departures, and supports high-SNR partial credit.
    """
    HVAC_D2_LIMIT = 75.0
    HVAC_DCOIL_LIMIT = 75.0

    def reset(self):
        super().reset()
        n = self.nz
        self.cd_q_prev = None
        self.cd_h_prev1 = None
        self.cd_h_prev2 = None
        self.cd_coil_prev = None
        self.cd_run_prev = None
        self.cd_mode_prev = None
        self.cd_drift = np.zeros(n)
        self.cd_has_drift = np.zeros(n, dtype=bool)
        self.cd_q_cur = None
        self.cd_disturbed = np.ones(n, dtype=bool)
        self.cd_mode_cur = False

    def _observe(self, reading):
        load_before = self.load.copy()
        super()._observe(reading)
        self.cd_q_cur = None
        self.cd_disturbed = np.ones(self.nz, dtype=bool)
        if self.innovation is not None and self.sensitivity is not None and len(self.applied) >= 2:
            rec = self.applied[-2]
            stiff = 1.0 / np.maximum(self.sensitivity, 1e-9)
            q_cur = load_before + self.innovation * stiff
            h_cur = rec[2] + rec[0] * (rec[1] - reading)
            coil_cur = rec[2]
            run_cur = rec[0] > 0.0
            mode_cur = bool(rec[3])

            dist = np.zeros(self.nz, dtype=bool)
            if self.cd_run_prev is not None:
                dist |= (run_cur != self.cd_run_prev)
            if self.cd_mode_prev is not None and mode_cur != self.cd_mode_prev:
                dist[:] = True
                self.cd_has_drift[:] = False
            if self.cd_coil_prev is not None:
                dist |= (np.abs(coil_cur - self.cd_coil_prev) > self.HVAC_DCOIL_LIMIT)
            if self.cd_h_prev1 is not None and self.cd_h_prev2 is not None:
                d2_h = h_cur - (2.0 * self.cd_h_prev1 - self.cd_h_prev2)
                dist |= (np.abs(d2_h) > self.HVAC_D2_LIMIT)
            elif self.cd_h_prev1 is not None:
                dist |= (np.abs(h_cur - self.cd_h_prev1) > self.HVAC_D2_LIMIT)

            self.cd_q_cur = q_cur
            self.cd_disturbed = dist
            self.cd_mode_cur = mode_cur

            self.cd_h_prev2 = self.cd_h_prev1
            self.cd_h_prev1 = h_cur.copy()
            self.cd_coil_prev = coil_cur.copy()
            self.cd_run_prev = run_cur.copy()
            self.cd_mode_prev = mode_cur

    def _ahu_demean_clean(self, raw, clean_mask):
        valid = clean_mask if int(np.sum(clean_mask)) >= 4 else np.ones(self.nz, dtype=bool)
        out = raw - float(np.median(raw[valid]))
        for group in self.members:
            if group.size >= 4:
                g_clean = group[clean_mask[group]]
                ref = g_clean if g_clean.size >= 4 else group
                out[group] = raw[group] - float(np.median(raw[ref]))
        return out

    def _sense(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        q_cur = self.cd_q_cur
        q_prev = self.cd_q_prev
        if q_cur is not None:
            self.cd_q_prev = q_cur.copy()

        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            self.cd_has_drift[:] = False
            return
        self.peak = max(self.peak, count)
        if older is None:
            return

        change = previous - older
        if change == 0.0:
            if q_cur is not None and q_prev is not None:
                clean_upd = ~self.cd_disturbed
                slope = q_cur - q_prev
                first = clean_upd & (~self.cd_has_drift)
                self.cd_drift = np.where(first, slope, self.cd_drift)
                self.cd_has_drift |= first
                upd = clean_upd & self.cd_has_drift & (np.abs(slope - self.cd_drift) < 150.0)
                self.cd_drift = np.where(upd, 0.8 * slope + 0.2 * self.cd_drift, self.cd_drift)
            return

        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] += int(round(-change))

        if q_cur is None or q_prev is None or not self.cd_mode_cur:
            return

        moved = int(round(abs(change)))
        pred_q = q_prev + np.where(self.cd_has_drift, self.cd_drift, 0.0)
        raw = math.copysign(1.0, change) * (q_cur - pred_q) / self.PERSON_W
        clean_mask = (~self.cd_disturbed) & (~self.released)
        surprise = self._ahu_demean_clean(raw, clean_mask)

        # Calibrate 1-person signature on clean single events (both arrivals & departures)
        if moved == 1 and self.nz >= 3 and int(np.sum(clean_mask)) >= 4:
            c_idx = np.flatnonzero(clean_mask)
            c_vals = surprise[c_idx]
            order = np.argsort(c_vals)
            best = float(c_vals[order[-1]])
            second = float(c_vals[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(c_vals)))
            low, high = self.OCC_SIGNATURE_RANGE
            if low < best < high and best > 6.0 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]

        if change > 0.0 or self.day_off or len(self.samples) < 5:
            return

        sig = float(np.median(self.samples))
        people = surprise / sig
        if int(np.sum(clean_mask)) < 4:
            return
        mad = 1.4826 * float(np.median(np.abs(people[clean_mask])))
        if mad > 0.25:
            return

        capacity = self._capacity()
        credit = np.zeros(self.nz, dtype=int)

        # Strategy 1: Exact full match on clean zones
        ambig = False
        for z in range(self.nz):
            if not clean_mask[z]:
                continue
            v = float(people[z])
            if v >= 0.62 and v > 5.0 * mad:
                if v <= 1.45:
                    credit[z] = 1
                elif abs(v - round(v)) <= 0.38:
                    credit[z] = int(round(v))
                else:
                    ambig = True
                    break
            elif v > max(0.42, 4.5 * mad):
                ambig = True
                break
        if ambig or int(credit.sum()) != moved:
            credit[:] = 0

        # Strategy 2: High-SNR partial credit on crystal-clear clean zones
        if int(credit.sum()) == 0 and mad < 0.12:
            cand = np.zeros(self.nz, dtype=int)
            conflict = False
            for z in range(self.nz):
                if not clean_mask[z]:
                    continue
                v = float(people[z])
                if v >= 0.72 and v > 7.5 * mad:
                    if v <= 1.32:
                        cand[z] = 1
                    elif v >= 1.72 and abs(v - round(v)) <= 0.28:
                        cand[z] = int(round(v))
                    else:
                        conflict = True
                        break
                elif v > max(0.45, 5.5 * mad):
                    conflict = True
                    break
            s_cand = int(cand.sum())
            if (not conflict) and 0 < s_cand <= moved:
                credit = cand

        if int(credit.sum()) > 0 and np.all(self.departures + credit <= capacity):
            self.departures += credit
            self.stats["departures_credited"] += int(credit.sum())
            self.released |= (self.departures >= capacity)


class V2Safe_CleanDrift(CleanDriftOccMixin, TripleCombinedV2Safe):
    """TripleCombinedV2Safe + CleanDrift zero-EMA-echo linear-trend occupancy sensing."""


class V2Safe_ObservationGuard(V2Safe_CleanDrift):
    """Release zones only when observed thermal evidence explains the whole headcount drop.

    Uses the same observation and in-memory history available to get_action on
    Kaggle. It never reads per-zone occupancy, reward info, or simulator state.
    """

    def reset(self):
        super().reset()
        self.partial_release_rejected = 0
        self.partial_people_rejected = 0

    def _sense(self, obs):
        old_departures = self.departures.copy()
        old_released = self.released.copy()
        old_credited = int(self.stats["departures_credited"])
        older, previous = self.count_2, self.count_1
        super()._sense(obs)
        credited = int(self.stats["departures_credited"]) - old_credited
        if older is None or previous is None or credited <= 0:
            return
        departed = int(round(max(0.0, float(older) - float(previous))))
        if 0 < credited < departed:
            self.departures[:] = old_departures
            self.released[:] = old_released
            self.stats["departures_credited"] = old_credited
            self.partial_release_rejected += 1
            self.partial_people_rejected += credited

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "partial_release_rejected": self.partial_release_rejected,
                "partial_people_rejected": self.partial_people_rejected}
