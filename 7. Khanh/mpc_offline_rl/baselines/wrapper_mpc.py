"""3. Action-Contract Guarded Submission Server
Author: Rishabh Bafna
"""

def _to_float32(values, shape, low, high, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(array, low, high).astype(np.float32)


def _to_int32(values, shape, low, high, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(np.rint(array), low, high).astype(np.int32)


class SubmissionPolicy(smart_buildings_inference_server.Policy):
    """Official Kaggle SubmissionPolicy wrapper enforcing strict action-space bounds.
    Author: Rishabh Bafna
    """

    def _init_spec(self, action_spec):
        continuous = action_spec["continuous_action"]
        discrete = action_spec["discrete_action"]
        self._c_shape = tuple(continuous.shape)
        self._c_low = np.asarray(continuous.low, dtype=np.float64)
        self._c_high = np.asarray(continuous.high, dtype=np.float64)
        self._d_shape = tuple(discrete.shape)
        self._d_low = np.asarray(discrete.low, dtype=np.float64)
        self._d_high = np.asarray(discrete.high, dtype=np.float64)
        self._safe_action = {
            "continuous_action": _to_float32(
                np.zeros(self._c_shape), self._c_shape, self._c_low, self._c_high, "continuous_action"
            ),
            "discrete_action": _to_int32(
                np.ones(self._d_shape), self._d_shape, self._d_low, self._d_high, "discrete_action"
            ),
        }

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._init_spec(action_spec)
        self._failures = 0
        self._impl = ArrivalFeedbackPolicy(building_meta_data, action_spec)

    def get_action(self, obs):
        try:
            action = self._impl.get_action(obs)
            return {
                "continuous_action": _to_float32(
                    action["continuous_action"], self._c_shape, self._c_low, self._c_high, "continuous_action"
                ),
                "discrete_action": _to_int32(
                    action["discrete_action"], self._d_shape, self._d_low, self._d_high, "discrete_action"
                ),
            }
        except Exception:
            self._failures += 1
            if self._failures == 1:
                traceback.print_exc()
                print("[ApexCrownPolicy] Fallback action engaged for current scenario", flush=True)
            return {
                "continuous_action": self._safe_action["continuous_action"].copy(),
                "discrete_action": self._safe_action["discrete_action"].copy(),
            }


