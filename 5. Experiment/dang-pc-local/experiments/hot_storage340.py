"""Hysteresis for the water setpoint during an eligible nmindui boost."""
import math


def select_water_target(charging, baseline_target, pressure, observed):
    if baseline_target != 350.0 or pressure <= 0.0 or not math.isfinite(observed):
        return charging, baseline_target, "baseline"
    if observed < 340.0:
        charging = True
    elif observed >= 350.0:
        charging = False
    if charging:
        return True, 350.0, "charge"
    return False, 310.0, "release"


if __name__ == "__main__":
    charging = True
    for observed, expected in [(339.9, 350), (340, 350), (349.9, 350), (350, 310),
                               (345, 310), (340, 310), (339.9, 350)]:
        charging, target, _ = select_water_target(charging, 350, 1, observed)
        assert target == expected
    assert select_water_target(False, 332, 1, 330) == (False, 332, "baseline")
    assert select_water_target(False, 350, 0, 330) == (False, 350, "baseline")
    assert select_water_target(False, 350, 1, math.nan) == (False, 350, "baseline")
    print("Verified charge, release, boundaries and baseline fallback")
