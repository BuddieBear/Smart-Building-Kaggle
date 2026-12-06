# 5×6 Training Dataset — Generalization Findings & Physics Reference

> **Purpose:** Quantitative audit of the 30 shipped training scenarios (`6 buildings × 5 weather stations` in `neurips-2026-smart-buildings/smart_buildings/training_set.yaml`), their underlying generator distributions, and the exact reward/simulator physics. Use this alongside [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) to avoid 5×6 overfitting and design controllers that generalize to unseen Kaggle evaluation buildings and climates.
>
> **Created:** 2026-12-06

---

## 1. Exact Simulator Invariants (Safe to Rely On Across All Eval Scenarios)

Out of 206 `config.gin` keys across all 30 scenarios, **185 are 100% constant**:

| Subsystem | Exact Invariants |
| :--- | :--- |
| **AHU (per unit)** | `max_air_flow_rate = 20.0`, `fan_efficiency = 0.9`, `min_static_pressure = 200.0`, `max_recirculation = 0.7`, **cooling-only coil** (`SAT = min(mixed_air, setpoint)`). |
| **SAT inert threshold** | Because `max_recirculation = 0.7` and `min_SAT = 285 K`, with `T_ret ≈ 293 K`, the AHU SAT setpoint is **completely inert whenever `T_out < -6.8 °C`** (31.5% of Fairbanks hours, 3.8% of Denver hours). All heating comes from VAV reheat coils + hot-water loop. |
| **VAV (per zone)** | `vav_max_air_flowrate = 2.0`, `vav_reheat_water_flowrate = 0.108`, `min_damper_setting = 0.1`. |
| **Hot-Water System** | `boiler_heating_rate = 0.5`, `boiler_cooling_rate = 0.1`, `water_pump_efficiency = 0.98`, `supply_water ∈ [310, 350] K`, `diff_pressure ∈ [0, 20]`. |
| **Geometry & Internal Gains** | `control_volume_cm = 20` (`0.04 m²/pixel`), `floor_height_cm = 300.0` (`3.0 m`), `internal_gain_w_per_m2 = 10.0` occupied / `2.0` standby (`0.2×`), `convection_coefficient = 19.1`, `initial_temp = 294.0 K`, `time_step_sec = 300`. |
| **Schedules** | Comfort hours `06:00–19:00` (`[294, 297] K`), eco `[289, 298] K`. Arrivals `06:00–12:00`, departures `13:00–19:00` (`US/Pacific`). |
| **Episode Calendar** | **All 48 weather presets start on Sunday `06:00`** (`30 days = 8640 steps` = 4 full weeks + Sun/Mon = 9 weekend days, 21 weekdays, 4 Monday morning recoveries). Day 0 (Sunday) is always an unoccupied 24-hour window available for online thermal identification before Monday morning. |
| **Reward Normalization** | `max_electricity_rate = 80,000 * N_AHU` W, `max_natural_gas_rate = 205,000 * N_AHU` W, weights `productivity = 0.6`, `energy_cost = 0.2`, `carbon = 0.2`, `productivity_deviation_ref = 5.0 K`. |

---

## 2. Building-by-Building Summary of the 5×6 Dataset

| Bldg | Floors | Footprint (ft) | Zones | AHUs | Occ/Z | Total Area (m²) | Room Area min–med–max (m²) | Core % | Facade `U` (W/m²K) | `C_env` (MJ/m³K) | `C_slab` (kJ/m²K) | `UA` (kW/K) | `Q_occ` (kW) | `ΔT_bal` occ / stb (K) | Max Zone `UA` (W/K) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `B1` | 3 | 373×188 | 39 | 4 | 2 | 5,668 | 59.6 – 133.1 – 345.8 (5.8×) | 12.8% | 1.30 | 1.87 | 96.9 | 2.58 | 56.7 | +22.0 / +4.4 | 154.1 |
| `B2` | 2 | 420×301 | 85 | 9 | 2 | 9,232 | 52.0 – 88.9 – 328.0 (6.3×) | **47.1%** | 1.68 | 0.52 | 43.1 | 2.78 | 92.3 | **+33.2** / +6.6 | 201.9 |
| `B4` | 3 | 430×211 | 54 | 6 | 1 | 7,897 | 39.0 – 138.1 – 361.8 (9.3×) | 14.8% | 1.18 | 0.43 | 70.1 | 3.02 | 79.0 | +26.1 / +5.2 | 212.2 |
| `B5` | 4 | 340×199 | 79 | 8 | 2 | 6,945 | 34.6 – 78.4 – 207.5 (6.0×) | 24.1% | 1.59 | 1.03 | 84.0 | **3.83** | 69.4 | +18.1 / +3.6 | 165.3 |
| `B7` | 2 | 325×218 | 36 | 4 | 1 | 3,481 | 50.9 – 98.0 – 176.4 (3.5×) | 33.3% | **2.08** | **0.40** | **107.0** | 2.54 | 34.8 | **+13.7** / +2.7 | **238.0** |
| `B8` | 2 | 318×198 | 30 | 3 | 2 | 3,083 | 23.6 – 100.4 – 203.0 (8.6×) | 16.7% | 1.49 | 0.96 | **34.4** | 1.61 | 30.8 | +19.1 / +3.8 | 161.4 |

---

## 3. Distribution-Shift & Confounding Traps in the 5×6 Dataset

### Trap 1: Footprint Size & Shape Shift vs. Eval Generator
* `run_floor_generator.py` (`DEFAULT_RANGES`) samples `width=(400, 700)`, `height=(300, 500)`, `min_room_size=(30, 60)`, and multiple building shapes (`rectangle`, `h_shape`, `t_shape`, `u_shape`, `composite`, etc.).
* All 6 shipped training buildings have smaller footprints (`width = 318–430 ft`, `height = 188–301 ft`, `min_room_size = 25–35 ft`) and **100% are `composite`**.
* **Impact:** Eval buildings can have larger rooms (`>400 m²`) served by the **same fixed VAV hardware** (`vav_max_air_flowrate = 2.0`, `vav_reheat_water_flowrate = 0.108`), causing slower slew rates and earlier VAV saturation.

### Trap 2: Severe Building × Climate Confounding in the 5×6 Pairing
* **Extreme cold** (`fairbanks_1` `-42.0 °C`, `fairbanks_2` `-25.6 °C`, `fairbanks_8` `-23.9 °C`) and **extreme heat** (`phoenix_5` `+46.1 °C`, `phoenix_4` `+43.3 °C`, `phoenix_6` `+42.8 °C`) occur **exclusively on `{B1, B2, B8}`**.
* **`B7`** (leakiest + lightest exterior wall: `U = 2.08`, `C_env = 0.40`, `max zone UA = 238 W/K`), **`B4`** (`C_env = 0.43`, `occ=1`), and **`B5`** (4 floors, 79 zones, highest total `UA = 3.83 kW/K`) **never see extreme winter (`< -10.6 °C`) or extreme summer (`> 39.4 °C`)** in the 5×6 set!
* **Missing climate station:** `weather/` ships 8 `minneapolis_*` strips (`-24.4 °C` to `+35.0 °C`), which are **completely absent** from the 5×6 pairing.
* **Action:** Always stress-test on cross-paired extremes (`B7/fairbanks_1`, `B7/phoenix_5`, `B5/fairbanks_1`, `minneapolis_*`) plus synthetic large-footprint/non-composite buildings from `run_floor_generator.py`.

### Trap 3: Missing Latin-Hypercube Material Bins & 7.4× Time-Constant Spread
* The 6 shipped buildings are a subset of an 8-building Latin Hypercube (`building_train_3` and `building_train_6` were removed), leaving **2 missing bins in every material property** (`materials.py`):
  * `exterior_cv_conductivity [0.15..0.55 log]`: missing bins `0` (ultra-tight `U ≈ 1.04–1.15`) and `6`.
  * `exterior_cv_density [350..2400 log]`: missing bins `3` and `6`.
  * `interior_mass_cv_density [10..40 log]`: missing bins `1` and `3`.
  * `interior_wall_cv_conductivity [0.45..0.60 lin]`: missing bins `5` and `7`.
  * `interior_wall_cv_density [110..700 log]`: missing bins `0` and `3`.
* Because properties are drawn **independently**, all four `(U, C)` quadrants exist (e.g., `B7` is leaky + light wall + heavy slab; `B8` is medium wall + ultra-light slab). `C_env / U` spans **7.4×** (`0.194` to `1.443`) and `C_slab` spans **3.1×** (`34.4` to `107.0 kJ/m²K`, up to `4×` in the generator). **No fixed preheat lead-time or setback depth can generalize.**

### Trap 4: Weather Fronts & Large Diurnal Swings
* Single-day mean temperature drops reach **`-14.4 °C/day`** (`fairbanks_1`) and **`-11.6 °C/day`** (`denver_8`).
* Diurnal swings range from `5.1–5.8 °C` (`singapore`) to **`14.2–15.6 °C`** (`denver`), where `33–47%` of hours sit in the `12–21 °C` free-cooling economizer band. Morning-start estimators must use **current `T_out`**, not only yesterday's drift.

---

## 4. High-Leverage Structural Properties to Exploit for Generalization

### 1. Geometry-Pooled Online Physics Identification (`floor_plan` + `zone_map`)
* `building_meta_data` provides `floor_plan`, `zone_map`, `ahu_zone_assignments`, and `num_floors` at `__init__` time (`evaluate.py`).
* Room floor area varies **3.5× to 9.3×** within the same building (`23.6` to `361.8 m²`), and core rooms (zero exterior wall) range from **12.8% (`B1`) to 47.1% (`B2`)**.
* **Key insight:** All `30–85+` zones in a building share the **exact same 3 dominant unknown material scalars** `(U, C_env, C_slab)`, weighted by **known exact geometry** `(area A_z, exterior wall length L_ext,z, shared partition lengths L_ij)`.
* Pooling all zones into a 3-parameter building-level online estimator (initialized on unoccupied Sunday Day 0) gives `30–85×` more data per step than per-zone RLS, avoids overfitting, and directly identifies the worst-case perimeter zone (highest `L_ext,z / A_z` and lowest VAV-power-per-`m²`) for morning start.

### 2. Core-vs-Perimeter Simultaneous Heating & Cooling
* Building-level self-heating offset `ΔT_bal = Q_int / UA` ranges from **`+13.7 K`** (`B7`) to **`+33.2 K`** (`B2`, 47.1% core).
* In deep-core buildings, core zones need **cooling** while perimeter zones on the **same AHU** need **heating**, even below `0 °C`. Controllers must cleanly coordinate AHU SAT + per-zone damper/reheat balance rather than assuming uniform heating/cooling per AHU.

### 3. Exact Reward Scaling: $N_{\text{AHU}} / N_{\text{occ}}(t)$ (Up to 80× Intra-Day Dynamic Range)
From `SetpointEnergyCarbonRegretFunction`:
* Productivity regret is normalized by **current `total_occupancy`**, while energy/carbon is normalized by **`N_AHU`**.
* For deviation `<= 5 K`, 1 K of comfort miss in 1 occupied zone equals:
  $$W_{\text{elec,eq}} \approx 52{,}000 \cdot \frac{N_{\text{AHU}}}{N_{\text{occ}}(t)}\text{ W}, \qquad W_{\text{gas,eq}} \approx 110{,}000 \cdot \frac{N_{\text{AHU}}}{N_{\text{occ}}(t)}\text{ W}$$
  (Beyond `5 K`, the penalty becomes **unbounded quadratic**: `1 + ((d - 5) / 5)^2`.)
* **Consequences:**
  1. **Early arrival leverage:** At `06:05` when `N_occ = 1` zone is occupied, 1 K of miss in that single zone carries **30×–85× the reward penalty** of 1 K miss at midday. Missing morning arrival in even one perimeter zone is far more expensive than extra preheat energy.
  2. **Cross-building scaling:** MPC comfort weight should scale with **`N_AHU / N_occ_zones`**, not be a fixed constant tuned on 6 buildings (especially when OOD buildings draw `num_ahus > ceil(zones/10)`).

### 4. Exact Electricity-to-Gas Marginal Penalty Ratio
Combining hourly TOU electricity (`16/18/20¢` weekday vs `16¢` weekend), hourly carbon (`87.8–104.7 kg/MWh`), and monthly gas price (`$6.69` May to `$9.02` Jan):

| Time / Month | `dr/dP_elec` (per kW, 1-AHU) | `dr/dP_gas` (per kW, 1-AHU) | Ratio `Pe / Pg` |
| :--- | ---: | ---: | ---: |
| Jan Weekday 03:00 (off-peak) | `0.002072` | `0.001143` | **`1.814×`** |
| Jan Weekday 08:00 (mid-peak) | `0.002177` | `0.001102` | `1.976×` |
| Jan Weekday 15:00 (peak) | `0.002253` | `0.001072` | `2.102×` |
| May Weekday 15:00 (peak) | `0.002394` | `0.001017` | **`2.355×`** |
| Jul Weekday 15:00 (peak) | `0.002389` | `0.001019` | `2.345×` |

The exact fuel ratio varies smoothly by ~30% (`1.81×` to `2.36×`) — **always keep comfort weight consistent with the exact normalized denominators** (unlike raw TOU scaling against a fixed comfort weight, which broke cooling in `V3`).
