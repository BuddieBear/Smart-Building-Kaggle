class ArrivalFeedbackPolicy(GroupPolicy):
    """Adjust long-setback start times from previously observed arrival errors."""

    feedback_enabled = True

    def reset(self):
        super().reset()
        self._arrival_offset = np.zeros(len(self.groups))
        self._arrival_offsets_active = None
        self._morning = None
        self.arrival_log = []

    def _lead_band(self, obs, low, temperature):
        remaining = (self.start_hour - self._hour(obs)) % 24.0
        eligible = (self.step_count - self._last_occupied_step > self.night_lift_long_steps
                    and remaining <= self.LONG_MAX_LEAD_H and self._comfort_day(obs, False))
        if eligible and self._morning is None and self.occupancy_index is not None:
            self._morning = dict(due=self.step_count + round(remaining * 12), arrival=None,
                                 started={}, heat={}, ready_since={}, errors={},
                                 offsets=self._arrival_offset.tolist())
        self._arrival_offsets_active = self._arrival_offset if eligible and self.feedback_enabled else None
        try:
            result = super()._lead_band(obs, low, temperature)
        finally:
            self._arrival_offsets_active = None
        if eligible and self._morning is not None and self._y_started is not None:
            for i in np.flatnonzero(self._y_started):
                self._morning["started"].setdefault(int(i), self.step_count)
        return result

    def _band(self, obs, temperature):
        band = super()._band(obs, temperature)
        m = self._morning
        if m is None:
            return band
        step = self.step_count
        if m["arrival"] is None:
            if self._occupied(obs):
                m["arrival"] = step
            elif step > m["due"] + 48:  # no detected arrival within four hours of opening
                self._morning = None
                return band
        for i in m["started"]:
            if i in m["errors"]:
                continue
            group = self.groups[i]
            if self.history and np.sum(self.history[-1]["reheat"][group]) > 1.0:
                m["heat"].setdefault(i, step - 1)
            ready = np.quantile(temperature[group], 0.25) >= self.comfort_band[0] - 0.25
            if ready:
                m["ready_since"].setdefault(i, step)
            else:
                m["ready_since"].pop(i, None)
            arrival = m["arrival"]
            if arrival is None or (not ready and step < arrival + 12):
                continue
            # Positive means late. Waiting is censored one hour after arrival.
            error = int(np.clip(m["ready_since"].get(i, step) - arrival, -12, 12))
            m["errors"][i] = error
            if self.feedback_enabled:
                self._arrival_offset[i] = np.clip(self._arrival_offset[i] + 0.5 * error / 12,
                                                  -0.5, 0.5)
        if m["arrival"] is not None and len(m["errors"]) == len(m["started"]):
            self.arrival_log.append(m)
            self._morning = None
        return band
