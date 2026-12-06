"""Isolated candidates evaluated on the two Fairbanks episodes."""


class FasterColdRamp(TripleCombinedV2Safe):
    """Front-load deep cold recovery inside the existing long-setback window."""

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not now and engaged and self._long:
            wait = self._hours_to_start(hour, day)
            gap = self.comfort[0] - estimate
            # Aim for the lower limit 60 minutes before opening in deeply cold zones.
            # The parent normally distributes heating until 15 minutes before opening.
            ramp = estimate + gap / max(1.0, wait * 12 - 12)
            low = np.where(gap >= 2.0, np.maximum(low, ramp), low)
        return low, high, now, engaged


class ReleasedZoneColdFloor(TripleCombinedV2Safe):
    """Limit the cold setback for inferred-empty zones during occupied operation."""

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged and self.released.any():
            # No room-level ground-truth occupancy is available to the controller.
            low = np.where(self.released, np.maximum(low, self.comfort[0] - 0.25), low)
        return low, high, now, engaged


class BusyReleaseFloor(TripleCombinedV2Safe):
    """Protect zones first marked empty while at least half the day's occupants remain."""

    def reset(self):
        super().reset()
        self.daily_peak_count = 0.0
        self.busy_release = np.zeros(self.nz, dtype=bool)

    def _sense(self, obs):
        was_released = self.released.copy()
        super()._sense(obs)
        count = self.count_1
        if count is None:
            return
        if count == 0 and self.count_2 == 0:
            self.daily_peak_count = 0.0
        self.daily_peak_count = max(self.daily_peak_count, count)
        self.busy_release &= self.released
        if count > 0 and count >= 0.5 * self.daily_peak_count:
            self.busy_release |= self.released & ~was_released

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged:
            low = np.where(self.busy_release, np.maximum(low, self.comfort[0] - 0.25), low)
        return low, high, now, engaged


class UncertainDepartureFloor(TripleCombinedV2Safe):
    """Give the deep setback only to zones whose departures each had an isolated signature."""

    def reset(self):
        super().reset()
        self.uncertain_departure = np.zeros(self.nz, dtype=bool)

    def _sense(self, obs):
        previous_departures = self.departures.copy()
        previous_count, older_count = self.count_1, self.count_2
        super()._sense(obs)
        if self.count_1 == 0 and self.count_2 == 0:
            self.uncertain_departure[:] = False
        credited = self.departures > previous_departures
        if not credited.any():
            return
        # A simultaneous group move or a diffuse thermal signal leaves room identity uncertain.
        if previous_count - older_count == -1 and credited.sum() == 1 and self.nz >= 2:
            raw = -self.innovation / (self.PERSON_W * self.sensitivity)
            signal = raw - np.median(raw)
            for group in self.members:
                if group.size >= 4:
                    signal[group] = raw[group] - np.median(raw[group])
            signature = float(np.median(self.samples))
            peak = float(signal[credited][0])
            other = float(np.max(np.abs(signal[~credited])))
            if 0.8 * signature <= peak <= 1.2 * signature and other < 0.35 * signature:
                return
        self.uncertain_departure |= credited

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged:
            protect = self.released & self.uncertain_departure
            low = np.where(protect, np.maximum(low, self.comfort[0] - 0.25), low)
        return low, high, now, engaged
