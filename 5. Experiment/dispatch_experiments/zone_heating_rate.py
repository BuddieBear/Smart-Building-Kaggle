"""Notebook extension. The base policy and numpy are supplied by the fan-reset notebook."""


class ZoneHeatingRate(FlowPreservingReset):
    """Use measured net warming during recovery to advance or defer each zone."""
    area_prior = False

    def reset(self):
        super().reset()
        self.warming_rate = np.full(self.nz, 1 / self.LEAD_HOURS_PER_K)
        if self.area_prior:
            # Larger rooms with the same terminal heating capacity warm more slowly.
            self.warming_rate *= np.clip(np.sqrt(np.median(self.area) / self.area), 0.67, 1.5)
        self.warming_samples = np.zeros(self.nz, dtype=int)

    def _observe(self, reading):
        if self.seen is not None and len(self.applied) >= 2:
            _, _, heat, occupied_mode, _ = self.applied[-2]
            if not occupied_mode:
                active = (heat > 100.0) & (self.seen < self.comfort[0])
                observed = np.clip(12 * (reading - self.seen), 0.25, 18.0)
                self.warming_rate[active] += 0.2 * (observed[active] - self.warming_rate[active])
                self.warming_samples[active] += 1
        super()._observe(reading)

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now:
            return low, high, now, engaged
        cap = self.LONG_LEAD_MAX_HOURS if self._long else self.LEAD_MAX_HOURS
        wait = self._hours_to_start(hour, day)
        if wait > cap:
            return low, high, now, engaged
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                         self.BASE_MARGIN, self.MAX_MARGIN)
        target = self.comfort[0] + margin
        gap = np.maximum(target - estimate, 0.0)
        confidence = np.minimum(1.0, self.warming_samples / 12)
        if self.area_prior:
            confidence = np.maximum(0.35, confidence)
        scale = np.clip(self.lead_scale * self.long_ratio, 0.5, 4.0) if self._long else self.lead_scale
        nominal = self.LEAD_BASE_HOURS * scale + gap * self.LEAD_HOURS_PER_K * scale
        # Limit the shift while the baseline's building-wide lead adapts.
        correction = np.clip(gap / self.warming_rate - gap * self.LEAD_HOURS_PER_K * scale, -0.5, 0.75)
        lead = np.clip(nominal + confidence * correction, self.LEAD_MIN_HOURS, cap)
        start = (gap > 0) & (wait <= lead)
        waiting = (gap > 0) & ~start
        recovery = estimate + gap / max(1.0, wait * 12.0 - 3.0)
        low = np.where(start, recovery, np.where(waiting, self.comfort[0] - self.SETBACK_COLD, low))
        if start.any() and not engaged:
            self.morning_checked = False
        return low, high, now, bool(engaged or start.any())


class LatestStartRate(ZoneHeatingRate):
    """Delay fast zones and heat in a shorter burst, with arrival-error feedback."""
    def reset(self):
        super().reset()
        self.fast_rate = self.warming_rate.copy()
        self.arrival_allowance = np.zeros((2, self.nz))
        self.previous_comfort = False

    def _observe(self, reading):
        if self.seen is not None and len(self.applied) >= 2:
            _, _, heat, mode, _ = self.applied[-2]
            if not mode:
                moving = (heat > 100.) & (self.seen < self.comfort[0])
                slope = np.clip(12 * (reading - self.seen), 0.25, 18.)
                # Recovery under a gentle target ramp is slower than the rate
                # available near full output. Track faster observations preferentially.
                alpha = np.where(slope > self.fast_rate, 0.25, 0.03)
                self.fast_rate[moving] += alpha[moving] * (slope[moving] - self.fast_rate[moving])
        super()._observe(reading)

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = FlowPreservingReset._targets(self, obs, estimate, hour, day)
        allowance = self.arrival_allowance[int(self._long)]
        if now and not self.previous_comfort:
            miss = self.comfort[0] - estimate
            allowance[:] = np.clip(0.8 * allowance + miss / np.maximum(self.fast_rate, 1.), -0.25, 1.)
        self.previous_comfort = now
        if now:
            return low, high, now, engaged
        wait = self._hours_to_start(hour, day)
        cap = self.LONG_LEAD_MAX_HOURS if self._long else self.LEAD_MAX_HOURS
        if wait > cap:
            return low, high, now, engaged
        target = self.comfort[0] + np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                                           self.BASE_MARGIN, self.MAX_MARGIN)
        gap = np.maximum(target - estimate, 0.)
        if not np.any(gap):
            return low, high, now, engaged
        lead = np.clip(0.20 + gap / self.fast_rate + allowance, self.LEAD_MIN_HOURS, cap)
        start = (gap > 0) & (wait <= lead)
        # Aim to finish two samples before opening; reaching the target late
        # produces a larger heat request on the same equipment.
        recovery = estimate + gap / max(1., wait * 12 - 2.)
        low = np.where(start, recovery, np.where(gap > 0, self.comfort[0] - self.SETBACK_COLD, low))
        if start.any() and not engaged:
            self.morning_checked = False
        return low, high, now, bool(engaged or start.any())


class AreaZoneHeatingRate(ZoneHeatingRate):
    area_prior = True


class StaggeredRate(ZoneHeatingRate):
    """Let ready zones coast; reserve earlier starts for slow, deeply cold rooms."""
    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = FlowPreservingReset._targets(self, obs, estimate, hour, day)
        wait = self._hours_to_start(hour, day)
        cap = self.LONG_LEAD_MAX_HOURS if self._long else self.LEAD_MAX_HOURS
        if now or wait > cap:
            return low, high, now, engaged
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                         self.BASE_MARGIN, self.MAX_MARGIN)
        gap = np.maximum(self.comfort[0] + margin - estimate, 0.)
        scale = np.clip(self.lead_scale * self.long_ratio, 0.5, 4.) if self._long else self.lead_scale
        nominal = (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * gap) * scale
        typical_rate = np.median(self.warming_rate)
        # Small gaps do not justify starting the plant earlier. Rank slow
        # recoveries relative to this building so commanded ramps cannot
        # make every room learn that it needs an early start.
        lag = np.clip(gap * (1/self.warming_rate - 1/typical_rate), -0.5, 0.5)
        lead = np.clip(nominal + lag * np.minimum(gap/3., 1.), self.LEAD_MIN_HOURS, cap)
        start = wait <= lead
        heating = start & (gap > 0.)
        ramp = estimate + gap / max(1., wait * 12 - 3.)
        low = np.where(start, np.where(heating, ramp, low), self.comfort[0] - self.SETBACK_COLD)
        if heating.any() and not engaged:
            self.morning_checked = False
        return low, high, now, bool(engaged or heating.any())


class LongClosureRate(ZoneHeatingRate):
    """Reallocate start time after a long closure using relative recovery times."""
    def _needs_rate_reset(self, gap, group_lead):
        return True

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = FlowPreservingReset._targets(self, obs, estimate, hour, day)
        wait = self._hours_to_start(hour, day)
        if now or not self._long or wait > self.LONG_LEAD_MAX_HOURS:
            return low, high, now, engaged
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                         self.BASE_MARGIN, self.MAX_MARGIN)
        gap = np.maximum(self.comfort[0] + margin - estimate, 0.)
        cool_gap = np.maximum(estimate - self.comfort[1] + margin, 0.)
        if not np.any(gap) or cool_gap.max() > gap.max():
            return low, high, now, engaged
        scale = np.clip(self.lead_scale * self.long_ratio, 0.5, 4.)
        group_lead = np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * gap.max()) * scale,
                             self.LEAD_MIN_HOURS, self.LONG_LEAD_MAX_HOURS)
        if not self._needs_rate_reset(gap, group_lead):
            return low, high, now, engaged
        recovery_time = gap / self.warming_rate
        # Only rooms slower than the upper quartile start early. Faster rooms
        # retain a shorter recovery window while sharing the same air handler.
        reference = np.quantile(recovery_time[gap > 0], 0.75)
        shift = np.clip(recovery_time - reference, -0.75, 0.75)
        lead = np.clip(group_lead + shift, self.LEAD_MIN_HOURS, self.LONG_LEAD_MAX_HOURS)
        start = (gap > 0) & (wait <= lead)
        target = estimate + gap / max(1, wait * 12 - 3)
        low = np.where(gap > 0, np.where(start, target, self.comfort[0] - self.SETBACK_COLD), low)
        if start.any() and not engaged:
            self.morning_checked = False
        return low, high, now, bool(engaged or start.any())


class AtRiskLongClosure(LongClosureRate):
    """Change the schedule only when measured warming cannot meet the original lead."""
    def reset(self):
        super().reset()
        self.recovery_at_risk = False

    def _targets(self, obs, estimate, hour, day):
        if self.now_col is None or obs[self.now_col] > 0.5 or self._hours_to_start(hour, day) > self.LONG_LEAD_MAX_HOURS:
            self.recovery_at_risk = False
        return super()._targets(obs, estimate, hour, day)

    def _needs_rate_reset(self, gap, group_lead):
        trained = self.warming_samples >= 12
        # Require a full 30-minute shortfall beyond the baseline's lead to
        # allow for five-minute sensor noise and uncertainty in recovery rate.
        late = (gap / self.warming_rate) > group_lead + 0.5
        self.recovery_at_risk |= bool(np.any(trained & late))
        return self.recovery_at_risk
