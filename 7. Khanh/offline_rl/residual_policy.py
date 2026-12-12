"""Offline residual controller. This file is embedded in the submission notebook."""

import numpy as np


def occupancy_stage(state, occupied_blocks):
    if state == 'idle':
        return state
    stage = 'arrival' if occupied_blocks <= 2 else ('day' if occupied_blocks <= 12 else 'late')
    return state + '/' + stage


class ResidualPolicy(GroupPolicy):
    """Every 30 minutes select one occupied comfort-margin adjustment in K."""

    BLOCK = 6
    MARGINS = (0.0, -0.15, 0.15)
    POLICY = {}  # Filled by the offline fit when packaging the notebook.

    def reset(self):
        super().reset()
        self.block_ticks = 0
        self.margin_action = 0
        self.behavior = None
        self.last_context = None
        self.occupied_blocks = 0

    def context(self, obs):
        if self.occupancy_index is None or not self._occupied(obs) or not self.outside_obs:
            return 'idle'
        temperature = self._zone_temperatures(obs)
        low, high = self.comfort_band
        outdoor = float(np.mean(self._group_outside(obs)))
        if not np.isfinite(outdoor) or not temperature.size or not np.isfinite(temperature).all():
            return 'idle'
        # Coarse bins let multiple training buildings contribute to each value.
        climate = 'cool' if outdoor < low else 'warm'
        cold = np.mean(np.maximum(low - temperature, 0.0))
        hot = np.mean(np.maximum(temperature - high, 0.0))
        load = 'cold' if cold > max(hot, 0.15) else ('hot' if hot > 0.15 else 'band')
        return climate + '/' + load

    def get_action(self, obs):
        flat = np.asarray(obs, dtype=float).reshape(-1)
        if self.block_ticks % self.BLOCK == 0:
            self.last_context = self.context(flat)
            self.occupied_blocks = 0 if self.last_context == 'idle' else self.occupied_blocks + 1
            if self.last_context == 'idle':
                self.margin_action = 0
            elif self.behavior is None:
                state = occupancy_stage(self.last_context, self.occupied_blocks)
                self.margin_action = self.POLICY.get(state, 0)
            else:
                self.margin_action = self.behavior(self.last_context)
        self.block_ticks += 1
        return super().get_action(obs)

    def _band(self, obs, temperature):
        low, high, now = super()._band(obs, temperature)
        if self.margin_action and now and self._occupied(obs):
            delta = self.MARGINS[self.margin_action]
            # Preserve feasibility even when the upstream recovery band is narrow.
            delta = np.minimum(delta, np.maximum(0.0, (high - low) * 0.5))
            return low + delta, high - delta, now
        return low, high, now
