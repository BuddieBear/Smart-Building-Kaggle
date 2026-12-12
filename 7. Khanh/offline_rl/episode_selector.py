"""One full-episode decision, learned from paired returns on training buildings."""

import numpy as np


def episode_features(base, observation):
    flat = np.asarray(observation, dtype=float).reshape(-1)
    temperatures = [base._temperature(flat, index, 'outside_air_temperature_sensor', np.nan)
                    for index in base.outside_obs if index is not None and np.isfinite(flat[index])]
    outdoor = float(np.median(temperatures)) if temperatures else np.nan
    return {'outdoor_K': outdoor, 'zones_per_ahu': base.n_zones / max(1, base.num_ahus)}


def choose_expert(features, model):
    if not model:
        return 'earlier'
    value = features[model['feature']]
    if not np.isfinite(value):
        return 'earlier'
    return model['left'] if value <= model['threshold'] else model['right']


class EpisodeSelector:
    MODEL = {}

    def __init__(self, building_meta_data, action_spec):
        self.base = GroupPolicy(building_meta_data, action_spec)
        self.metadata = building_meta_data
        self.spec = action_spec
        self.selected = None
        self.controller = None

    def get_action(self, obs):
        if self.controller is None:
            self.selected = choose_expert(episode_features(self.base, obs), self.MODEL)
            self.controller = (HeatBalanceDispatchPolicy(self.metadata, self.spec)
                               if self.selected == 'heat_balance' else self.base)
        return self.controller.get_action(obs)
