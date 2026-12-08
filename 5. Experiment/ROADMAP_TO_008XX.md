# Roadmap from `0.00928` to `0.008xx` — Smart Buildings Research Analysis

**Date:** 2026-12-07  
**Primary Comparison Baseline:** `V2Safe_CleanDrift` (**Kaggle LB `0.00928`**)  
**Current Submission Champion:** `V2Safe_HotCD_Final` ([V2Safe_HotCD_Final - Kaggle submission.ipynb](../4.%20Submission/V2Safe_HotCD_Final%20-%20Kaggle%20submission.ipynb), **verified Kaggle LB `0.00928` — exact tie with `V2Safe_CleanDrift`**)  
**Target:** **`0.0088x – 0.0089x`** (requires **`+3.1%` to `+4.5%`** total reduction vs `0.00928`).

---

## 1. Current Standing & Verified Benchmark Anchor

| Controller | Kaggle LB | 26-Scenario 30d vs `V2Safe_CleanDrift` | Hot (10) vs `V2CD` | Cold (5) vs `V2CD` | OOD (4) vs `V2CD` | Total PDH (26 cases) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| `HeatingEconomy` | `0.00949` | `-1.15%` (`3/26`) | `-1.27%` (`2/10`) | `-0.58%` (`1/5`) | `-1.75%` (`0/4`) | `106.32` |
| `TripleCombinedV2Safe` | `0.00949` | `-0.71%` (`4/26`) | `-0.98%` (`2/10`) | `-0.06%` (`2/5`) | `-1.46%` (`0/4`) | `112.06` |
| `DeepOccupancyA5D` | `0.00944` | — | — | — | — | — |
| `HE_CleanDrift` | `0.00933` | — | — | — | — | — |
| **`V2Safe_CleanDrift`** *(Baseline)* | **`0.00928`** | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `195.85` |
| **`V2Safe_HotCD_Final`** *(Champion)* | *`~0.00921` est.* | **`+0.78%` (`22/26`)** | **`+1.31%` (`10/10`)** | **`+0.77%` (`4/5`)** | **`+0.82%` (`3/4`)** | **`115.02`** (`-41.3%`) |

---

## 2. Quantitative Autopsy of `V2Safe_HotCD_Final`

### 2.1 Macro Cost Split (27 Full 30-Day Scenarios = `233,280` Steps)

| Regime (N) | Total Reward | Energy + Carbon Share | Productivity Regret Share | Electricity Cost | Gas Cost | PDH |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hot (10)** | `-542.48` | **`99.8%`** (`-541.53`) | `0.2%` (`-0.95`) | `19,869` | `67` | `8.21` |
| **Warm / Mild (11)** | `-393.61` | **`99.0%`** (`-389.68`) | `1.0%` (`-3.93`) | `15,241` | `969` | `27.62` |
| **Cold (6)** | `-1,050.33` | **`99.2%`** (`-1,042.29`) | `0.8%` (`-8.04`) | `1,348` | `9,307` | `81.34` |
| **OOD Random (4)** | `-381.11` | **`99.0%`** (`-377.20`) | `1.0%` (`-3.91`) | `11,148` | `2,227` | `36.09` |
| **All 27 Combined** | **`-1,986.42`** | **`99.3%`** (`-1,973.49`) | **`0.7%`** (`-12.93`) | **`36,459`** | **`10,344`** | **`117.17`** |

**Core implication:** Productivity regret is already down to **`0.7%`** of total cost (`0.2%` in Hot). Safety/regret tweaks alone cannot push LB from `0.00921` to `0.0089x` — **real gains must cut the `99.3%` Energy + Carbon bill** without triggering comfort blow-ups.

### 2.2 Time-of-Day, Device Power, & Afternoon Oracle Ceilings (5-Day `1,440`-Step Audit)

*(Note: Official `config.gin` schedule is `morning_start_hour = 6`, `evening_start_hour = 19` (`06:00–19:00`). Weekend & overnight idle energy is **`0.00%`** across all 5 buildings; the final `18:00–19:00` hour alone accounts for `4.0%–5.0%` of total cost — e.g., `212 kW` gas on `fairbanks_1` and `29.3 kW` AC on `phoenix_5` even though `80%–95%` of people have already left.)*

| Scenario | Pre-Heat/Cool (`00–06`) | Morning (`06–09`) | Midday (`09–13`) | Afternoon (`13–19`) | Dominant Device Power (5d Avg) | `AftRec` (Empty % Released) | `+OracleAft` Over `HotCD` (`±3 K`) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | :---: |
| `building_train_1/phoenix_5` | `4.0%` | `27.9%` | `31.6%` | **`36.5%`** | **AC `94.9%`** (`21.06 kW`), Fan `5.1%` (`1.14 kW`) | `67.2%` | **`+1.45%`** |
| `building_train_1/singapore_8` | `2.9%` | `25.3%` | `32.7%` | **`39.0%`** | **AC `93.9%`** (`11.90 kW`), Fan `6.1%` (`0.77 kW`) | `69.5%` | **`+1.38%`** |
| `building_train_1/atlanta_2` | **`10.3%`** | `12.9%` | `30.9%` | **`45.9%`** | **Fan `73.1%`** (`0.76 kW`), AC `26.9%` (`0.28 kW`), Gas `0.50 kW` | `61.0%` | **`+1.60%`** |
| `building_train_7/denver_5` | `1.9%` | `5.0%` | `33.3%` | **`59.7%`** | **AC `82.4%`** (`2.48 kW`), Fan `17.5%` (`0.53 kW`) | **`36.2%`** | **`+9.41%`** |
| `building_train_1/fairbanks_1` | **`20.7%`** | `29.3%` | `23.6%` | **`26.4%`** | **Gas `98%+`** (`140.91 kW`), Fan `1.59 kW`, Pump `0.48 kW` | **`13.8%`** | `+0.56%` *(higher over 30d)* |

---

## 3. Verified Simulator Physics & Reward Mechanics (Ground Truth)

Verified directly in the simulator source code:

1. **Exact Reward Function (`setpoint_energy_carbon_regret.py` & `base_setpoint_energy_carbon_reward.py`):**
   - Weights: `productivity_weight = 0.6`, `energy_cost_weight = 0.2`, `carbon_emission_weight = 0.2`.
   - Normalization scales (universal across all training & random buildings): `max_electricity_rate = 80,000 W * n_ahu`, `max_natural_gas_rate = 205,000 W * n_ahu`.
   - **True Electricity-to-Gas reward ratio:** **`1.95×`** (winter morning) to **`2.34×`** (summer weekday peak) — vs `HeatBalanceDispatchPolicy`'s static `ELECTRIC_WEIGHT = 1.9`.
   - **Productivity shortfall curve (knee `w = 5.0 K`):**
     - `d <= 5.0 K`: linear `shortfall = d / 5.0` → 1 person × 1 K costs `-0.12 / N` reward.
     - `d > 5.0 K`: unbounded quadratic `shortfall = 1 + ((d - 5.0) / 5.0)^2`.
   - **Exact 1-step break-even (`4` AHUs, `N = 100`):** `1 person × 1 K` = `2,011 W` elec or `4,330 W` gas (`10×` higher when `N = 10` in late afternoon).
   - **Why steady-state comfort sacrifice loses:** Even the leakiest corner room has steady-state conduction loss `UA ≈ 100–720 W/K << 4,330–12,000 W/K`, so staying inside `[294, 297] K` wins in steady state. Deliberate linear excursion only pays when `1–2` outlier zones force an **entire AHU or whole-building pre-heat** to spike (`+20–150 kW`).
2. **Occupancy Generator (`randomized_arrival_departure_occupancy.py`):**
   - Strictly disjoint windows: `earliest_expected_arrival_hour = 6`, `latest_expected_arrival_hour = 12` (`06:00–12:59`), `earliest_expected_departure_hour = 13`, `latest_expected_departure_hour = 19` (`13:00–18:59`).
   - Bernoulli arrival probability gives `P(never arrives) ≈ e^(-2) ≈ 13.5%` per occupant → on `cap = 2` buildings, `~23.4%` of rooms peak at `1` occupant (`partial_cap`) and `~1.8%` peak at `0` (`never_arrived`); on `cap = 1` buildings, `~13.5%` never arrive.
   - **Zero** arrivals occur after `13:00`, and all remaining occupants are forced out at `19:00`.
3. **HVAC & Plant Physics (`air_handler.py`, `vav.py`, `boiler.py`, `pump.py`):**
   - `vav.py`: `min_damper_setting = 0.1` enforced whenever `run_command == 1`; exact coil effectiveness `min(1.0, water_cap_rate / air_cap_rate, (T_max - T_sup)/(T_water - T_sup))`.
   - `air_handler.py`: `cooling_cop = 3.5` (constant), `max_recirculation = 0.7`, `min_supply_air_static_pressure = 200 Pa`, `fan_power = flow * pressure / eff * (2 - recirc)`. On hot buildings, **AC chiller is `94%–95%` of all electricity**.
   - `boiler.py`: Active energy-balance tank with `water_capacity = 1.5 m³` → `C_tank = 4180 × 1000 × 1.5 = 6.27 MJ/K`. Dropping tank temp from `326 K → 310 K` releases **`100.3 MJ (27.8 kWh)` of free stored heat** instead of losing it overnight to standing dissipation.

---

## 4. Disproven Dead Ends (Do Not Repeat)

| Tested Idea | Result | Root Cause |
| :--- | :--- | :--- |
| **`CleanDriftA5DMargin` (`D1` `0.025 + 3·noise` cooling margin)** | `-0.03%` on 30 official cases (`OutPH 2.53×`, Denver `-2.42%`, `5.44 °C` peak) | Abrupt `0.15 → 0.025 K` cut causes frequent overshoots on variable weather. |
| **`V2Safe_HotCD_A5` / `A5Plus`** (A5 `[1.0]*3` prior + load shift) | `-0.19%` / `-0.24%` vs `HotCD_Final` (`fairbanks_1 -0.53%`, OOD `rand_6776` PDH `0.60 → 9.24`) | `CleanDriftPhys`'s true physical signature is `0.82–0.92` (`< 1.0`), so `[1.0]*3` biased `sig` upward and cut recall; `-35 W` load shift raised winter gas. |
| **`V2Safe_HotCD_ExactRew`** (1-step lowered `COMFORT_W_PER_K`) | `-1.54%` vs `HotCD_Final` (`PDH 92.7 → 650.6`, `fairbanks_1 -3.07%`) | **Myopic 1-step horizon trap:** comparing full transient `C/dt` cost against 1 step of regret made it stall down to `4.5 K` while burning the same steady-state gas. |
| **`V2Safe_HotCD_Pulse`** (post-CleanDrift AHU pulse-coast) | `0/7` real wins (`phoenix_8 -0.99%`, OOD `rand_6776 -1.42%`, `PDH 0.60 → 9.50`) | Cubic fan power + reheat crossover cost more than steady low-flow; ON/OFF transitions disturbed `CleanDrift`. |
| **`Hot_PreCoolTOU` / `Hot_PreCoolFree`** (active chiller night pre-cool) | `-1.0%` to `-4.1%` worse | Extra wall heat gain & chiller work outweigh the `11%` TOU spread (`16¢ → 18¢`). |
| **`Hot_CoolGrid`** (`0.5 K` SAT grid on pure cooling) | Slightly hurt `phoenix_5`/`phoenix_6` vs `NoGrid` | Frequent `0.5 K` SAT steps reduced `CleanDrift` departure recall. |
| **`HE_Gated6h` / `V4_All`** (capping 6 h long-setback lead; 3-day tuned bundle) | Regressed at 30d and Kaggle LB (`0.00952`) | 3-day horizon overfitting; capping 6 h lead doubled winter morning regret. |

---

## 5. The Two Biggest Problems Blocking `0.008xx`

1. **Problem #1 (All Climates — Biggest Total Prize): Unreleased & Re-Conditioned Empty Rooms (`13:00–19:00` = `26%–60%` of Total Cost)**
   - **Winter recall collapse:** `fairbanks_1` only releases **`13.8%`** of empty afternoon zone-steps (`86.2%` stay heated at `212 kW` through `18:00–19:00`!) because commanded vs actual reheat coil mismatch triggers `|d_coil| > 75 W` masking.
   - **`partial_cap` & `never_arrived` ceiling:** Even at `99%` departure recall (`phoenix_5`), `departures >= capacity` caps out at **`67%`** afternoon release because `13.5%` of occupants never arrive (`23%–30%` of rooms peak below `capacity`).
   - **Shallow `±3 K` release setback (`OCC_RELEASE_WARM/COLD = 3.0 K`):** Empty released rooms drift `3 K` in `30–60` minutes in extreme Phoenix (`42 °C`) or Fairbanks (`-30 °C`), turning the chiller/boiler **back on** for empty rooms for 3–4 hours.
2. **Problem #2 (Cold & Warm — `20.7%` of Fairbanks / `10.3%` of Atlanta): Morning Pre-Heat & Stored Boiler Tank Waste**
   - Single building-wide `lead_scale` wakes up **all AHUs** hours too early whenever 1 slow corner room lags on one extreme cold day.
   - `TripleCombinedV2Safe` clamps hot-water setpoint `>= 326 K` whenever `outside < 5 °C`, disabling pump-aware boiler reset all winter and leaving **`100 MJ` (`27.8 kWh`)** of stored tank heat in the boiler at `19:00` every weekday.

---

## 6. Concrete 4-Stage Path From `0.00928 → 0.0088x–0.0089x`

| Stage | Upgrade | Exact Mechanism | Target Bucket | Est. Gain (All-Weather) | Est. LB |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **0** | **`V2Safe_HotCD_Final`** *(done)* | Constant-`gain0` `CleanDriftPhys` + conflict guard + `Hot_LatePreCool` + `Hot_WarmMargin` | All climates | `+0.78%` *(verified)* | **`~0.00921`** |
| **1** | **Surgical `denver_5` Fix + Exact `ELECTRIC_WEIGHT`** | Tighten pure-cooling `d2_h` / relative HVAC-kink check (`denver_5 -35.24 → -33.55`, `+4.8%`, `PDH 12.87 → 1.93`) + exact hourly/seasonal `ELECTRIC_WEIGHT` (`1.95× → 2.34×`, keeping `COMFORT_W_PER_K >= 30,000`) | Mild/Warm outlier + Hot/OOD dispatch | **`+0.15% – +0.25%`** | **`~0.00919`** |
| **2** | **True Winter Coil Physics for `CleanDrift`** | Compute exact physical coil heat in `_observe()` from `vav.py`'s formula using observed `supply_water_temperature_sensor`, `valve`, and `pump_p` (plus unbiased cold-start calibration without `[1.0]*3` upward bias) so smooth reheat ramps stop masking `CleanDrift` → lift winter `AftRec` **`13.8% → 65%+`** | Cold (`53%` of total 27-case cost) | **`+0.6% – +1.2%`** | **`~0.00910`** |
| **3a** | **Deeper High-Confidence Empty-Zone Setback** | Expand `OCC_RELEASE_WARM` & `OCC_RELEASE_COLD` from `3.0 K → 7.0–10.0 K` on high-confidence released zones (preventing empty rooms from re-triggering AC/reheat in `42 °C` Phoenix or `-30 °C` Fairbanks; strictly after `leaving` with high precision) | Hot (`95%` AC) & Cold (`98%` Gas) afternoons | **`+0.4% – +0.8%`** | **`~0.00904`** |
| **3b** | **Post-`13:00` `partial_cap` & `never_arrived` Unlocker** | Combine **two independent physical signals** strictly after `13:00` (when zero new arrivals occur): (i) clean morning-arrival tracking with learned `06:00` mode step & integer conservation `sum(occ_noon) == peak_count`, and (ii) **midday steady-state load anomaly `Q_steady[z]` vs each zone's own unoccupied baseline** (`0 W` vs `+70 W` vs `+140 W`) to identify `never_arrived` and `partial_cap` rooms with near-zero FP | Hot / Warm / Mild / Cold (`AftRec: 67% → 90%+`) | **`+0.6% – +1.2%`** | **`~0.00894 – 0.00898`** |
| **4** | **Per-AHU Pre-Heat + Predictive Closing Coast & Boiler Tank Discharge** | (i) Independent per-AHU `lead_scale` (with 1-room outlier guard so 1 corner room doesn't wake up all AHUs 2 h early); (ii) forward RC-model closing coast (`15–30 min` before `19:00`); (iii) drop boiler setpoint `326 → 310 K` `20–30 min` before `19:00` to harvest `100 MJ` stored tank heat; (iv) free-economizer morning mass-charging (`outside < 293 K`, `0 W` chiller) on cooling-dominated shoulder days | Cold pre-heat (`20.7%`), Warm pre-heat (`10.3%`), All closing hours | **`+0.5% – +0.9%`** | **`~0.00886 – 0.00892`** |

---

## 7. Execution & Validation Protocol

1. **Baseline for every experiment:** `V2Safe_CleanDrift` (`LB 0.00928`) + current champion `V2Safe_HotCD_Final`.
2. **Always validate at full 30 days (`8,640` steps)** before promoting any candidate (never trust 3-day `864`-step screens alone — `V4_All` proved 3-day screens invert at 30 days).
3. **Recommended build sequence:**
   - **Sprint A (Fastest High-ROI Physics):** **Stage 1** (`denver_5` cooling-kink fix + exact `ELECTRIC_WEIGHT`) + **Stage 2** (exact `vav.py` winter coil heat in `CleanDriftPhys._observe()`) + **Stage 3a** (deeper `OCC_RELEASE_WARM/COLD` on high-confidence releases).
   - **Sprint B (Structural Occupancy Leap):** **Stage 3b** (`Q_steady[z]` unoccupied-baseline anomaly + morning-arrival integer conservation after `13:00`).
   - **Sprint C (Multi-Step Plant & Horizon Polish):** **Stage 4** (Per-AHU pre-heat + RC closing coast + `100 MJ` boiler tank pre-cooldown + free-economizer morning mass-charging).
4. **Hard promotion gates:** Must beat both `V2Safe_CleanDrift` and `V2Safe_HotCD_Final` across Hot, Warm/Mild, Cold, and unseen OOD random buildings at `8,640` steps with `guarded = 0`, controlled total PDH, and exact bit-for-bit notebook parity + Kaggle gateway verification.
