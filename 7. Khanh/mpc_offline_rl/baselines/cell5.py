"""Group change: earlier optimum start after a long setback, only when the original lead cap binds."""

_GROUP_SPH = 12.0  # steps per hour


class GroupPolicy(ApexCrownPolicy):
    LONG_MAX_LEAD_H = 6.0   # lead cap after a long setback (original: y_max_lead_hours = 3.5)
    LONG_SAFETY = 1.0       # safety factor after a long setback (original: y_safety = 0.75)

    def reset(self):
        super().reset()
        self._ll_on = False

    def _long_setback_band(self, obs, low, temperature):
        saved = (self.y_max_lead_hours, self.y_window_hours, self.y_safety)
        self.y_max_lead_hours = max(self.y_max_lead_hours, self.LONG_MAX_LEAD_H)
        self.y_window_hours = max(self.y_window_hours, self.LONG_MAX_LEAD_H)
        self.y_safety = max(self.y_safety, self.LONG_SAFETY)
        try:
            return super()._lead_band(obs, low, temperature)
        finally:
            self.y_max_lead_hours, self.y_window_hours, self.y_safety = saved

    def _lead_band(self, obs, low, temperature):
        long_setback = self.step_count - self._last_occupied_step > self.night_lift_long_steps
        remaining = (self.start_hour - self._hour(obs)) % 24.0
        if not long_setback or remaining > self.LONG_MAX_LEAD_H or not self._comfort_day(obs, False):
            self._ll_on = False
            return super()._lead_band(obs, low, temperature)
        if not self._ll_on:
            out = self._group_outside(obs)
            target = self.comfort_band[0] + float(self.parameters["comfort_margin"]) + self.y_target_margin_K
            cap_old = int(self.y_max_lead_hours * _GROUP_SPH) + 1
            for i, group in enumerate(self.groups):
                if not group.size or not self._ready(i):
                    continue
                if self._y_started is not None and self._y_started[i]:
                    continue
                if self._lead_steps(i, self._gmean(temperature, i), out[i], target, cap_old) >= cap_old:
                    self._ll_on = True  # latched until this morning's window closes
                    break
        if self._ll_on:
            return self._long_setback_band(obs, low, temperature)
        return super()._lead_band(obs, low, temperature)
