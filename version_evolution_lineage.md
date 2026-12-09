# Controller Evolution: Original Baseline → `v2Safe_CleanDrift`

A complete, version-by-version engineering record of every node in the development lineage—covering **what changed**, **why it was changed**, and **verified local & Kaggle Leaderboard (LB) results**.

> **Scoring reminder:** Lower is better (`mean(|total_reward| / 8640)` across 30-day, 5-minute-step episodes). Every percentage improvement (`+X%`) means lower cost/score.

---

## Lineage Map

```mermaid
flowchart LR
    B0["HeatBalanceDispatchPolicy<br/>(Original Baseline)<br/>LB 0.00953"] --> B1["GroupPolicy<br/>(Long Setback Memory)"]
    B1 --> B2["HeatingEconomy<br/>LB 0.00949"]
    B2 --> B3["Fan-reset &<br/>Closing Dispatch"]
    B3 --> V2["TripleCombinedV2 / V2Safe<br/>LB 0.00949"]
    V2 --> V4["CombinedV4 CtrlY (Rejected)<br/>LB 0.00952"]
    V2 --> A5D["A5D (DeepOccupancyA5D)<br/>LB 0.00944"]
    V2 --> CD["v2Safe_CleanDrift<br/>LB 0.00928"]
    CD --> CDA5D["CleanDrift_A5D (Rejected)<br/>30d mean regressed"]
    A5D --> CDA5D
    CD -->|"hot weather improvement"| HCD["HotCD (V2Safe_HotCD_Final)<br/>LB 0.00928"]

    style B3 fill:#7ed957,color:#000
    style V2 fill:#7ed957,color:#000
    style CD fill:#7ed957,color:#000
    style A5D fill:#b8a9f5,color:#000
    style HCD fill:#ffe066,color:#000
    style V4 fill:#c91818,color:#fff
    style CDA5D fill:#c91818,color:#fff
```

---

## Master Scoreboard (Original Baseline → `v2Safe_CleanDrift`)

| Version | Parent | Status | Local 30-Day Result (Matched Benchmark) | Kaggle Public LB | Δ LB vs `HeatingEconomy` |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **0. `HeatBalanceDispatchPolicy`** | — | Baseline | Original starter physics-MPC | `0.00953` | `-0.42%` |
| **1. `GroupPolicy` (Long Setback)** | `HeatBalanceDispatchPolicy` | Kept | Fixed cold Monday morning starts | — | — |
| **2. `HeatingEconomy`** | `GroupPolicy` | Kept | 30-case manifest: `0.00664666` (`PDH 95.23`) | **`0.00949`** | baseline |
| **3a. `FlowPreservingReset` (Fan-reset)** | `HeatingEconomy` | Kept | 30-case manifest: `0.00664127` (`PDH 95.20`) | — | — |
| **3b. `ClosingDispatch(1)`** | `FlowPreservingReset` | Kept | 30-case manifest: `0.00662516` (`PDH 99.02`) | — | — |
| **4. `TripleCombinedV2` / `V2Safe`** | `ClosingDispatch(1)` | Kept | 30-case: `0.00661380` (`PDH 87.13`, 28/30 vs HE)<br/>20 held-out: `+0.326%` (19/20 vs HE) | **`0.00949`** | `0.00%` (tie) |
| **5. ~~`CombinedV4 CtrlY`~~ (`V4_All`)** | `TripleCombinedV2Safe` | **Rejected** | 3-day: `+2.96%` (mirage)<br/>20 held-out 30d: **`-0.021%`**, regret **4× worse** | **`0.00952`** | **`-0.32%` (worse)** |
| **6. `A5D` (`DeepOccupancyA5D`)** | `TripleCombinedV2Safe` | Superseded | Proved occupancy + tight cooling moves LB | **`0.00944`** | **`+0.53%`** |
| **7. `v2Safe_CleanDrift`** | `TripleCombinedV2Safe` | **Breakthrough** | 6-case extreme/OOD 30d: **`+0.917%`** vs HE (6/6)<br/>30-case manifest: **`0.00657904`** (`PDH 181.10`) | **`0.00928`** | **`+2.21%`** |
| **8. ~~`CleanDrift_A5D`~~** | `v2Safe_CleanDrift` + `A5D` | **Rejected** | 3-day hot: `+0.326%` (3/3)<br/>30-case 30d: **`0.00658100`** (worse), OutPH **2.5×** | — | — |
| **9. `HotCD` (`V2Safe_HotCD_Final`)** | `v2Safe_CleanDrift` | Next step | 11-case 30d: **`+1.56%`** vs HE (11/11), lower PDH | **`0.00928`** | **`+2.21%`** |

---

## Detailed Version-by-Version Breakdown

### 0. Original Baseline — `HeatBalanceDispatchPolicy` (`SmartBuildingbynmindui`)
- **Reference:** `4. Submission/heat-balance-dispatch-with-long-setback-memory.ipynb` (base cells from *SmartBuildingbynmindui*, Apache-2.0, v2).
- **How it works:**
  - Pure online physics-MPC (zero offline training / zero RL).
  - Fits a per-zone 2-node thermal model (`air` + `mass`) online using an `alpha = 0.50` EMA innovation update for unmodeled heat `load`.
  - Runs a 1-step grid search over each AHU's `(duct_pressure, supply_air_temp, recirculation)` to minimize `ELECTRIC_WEIGHT * (fan + chiller) + coil + COMFORT_W_PER_K * comfort_miss`.
  - Uses a single adaptive morning pre-heat multiplier (`lead_scale`: `×1.3` after a late morning, `×0.96` after an on-time morning), capped at `3.0 h`.
  - Includes a basic thermal occupancy departure detector that tries to detect when a room empties in the afternoon from the EMA `innovation` and relaxes its comfort band by `3 K`.
- **Result:** Kaggle Public LB **`0.00953`**.

---

### 1. `GroupPolicy` — Long-Setback Memory
- **File:** [heat-balance-dispatch-with-long-setback-memory.ipynb](file:///c:/0.%20My%20files/3.%20Study/A,%20Tr%C3%AAn%20l%E1%BB%9Bp/1,%20H%E1%BB%8Dc%20m%C3%A1y/0.%20Kaggle/4.%20Submission/heat-balance-dispatch-with-long-setback-memory.ipynb)
- **What changed:** Separated morning pre-heat learning for mornings following a **long setback (`> 24 h`, e.g., weekends/holidays)** from normal weekday mornings, giving long-setback mornings their own learned `long_ratio` and raising their pre-heat cap from `3.0 h` to **`6.0 h`**.
- **Why:** With one shared `lead_scale` capped at `3 h`, a cold Monday morning after a 48-hour weekend setback arrived cold, spiking `lead_scale` and causing Tuesday–Friday to over-preheat—while still not giving Monday enough recovery time.
- **Experiment summary:** Eliminated cold-Monday recovery failures without inflating weekday pre-heating. Later ablations (`HE_Gated6h`, `HE_PerAHULead`, `HE_Q90Gated`) proved this `6.0 h` cap is essential—restricting it doubled `fairbanks_1` PDH (`42.6 → 84.4`) and lost `-0.26%` to `-0.40%`.

---

### 2. `HeatingEconomy`
- **File:** [heat-balance-dispatch-heating-economy.ipynb](file:///c:/0.%20My%20files/3.%20Study/A,%20Tr%C3%AAn%20l%E1%BB%9Bp/1,%20H%E1%BB%8Dc%20m%C3%A1y/0.%20Kaggle/4.%20Submission/heat-balance-dispatch-heating-economy.ipynb)
- **What changed (on top of `GroupPolicy`):**
  1. **Halved daytime heating buffer (`NarrowColdSide`):** Starting 1 hour after scheduled opening, halves the cold-side safety buffer (`cold_reduction = 0.5`) while leaving the cooling buffer untouched (`warm_reduction = 0.0`).
  2. **Lower active hot-water target (`CoolerWater`):** Drops the normal active boiler setpoint by `6 K` (`332 K → 326 K`) while keeping the high-demand boost when needed.
- **Why:** Once the building has recovered from morning setback, maintaining a wide cold-side margin and `332 K` water burns unnecessary heating gas and boiler standby losses all day.
- **Experiment summary:**
  - **30-case official manifest (`8,640` steps):** mean score **`0.00664666`**, `880.50` outside person-hours, `95.23` PDH.
  - **Kaggle Public LB:** **`0.00949`** (`+0.42%` over `0.00953`). Became the verified reference baseline for all downstream work.

---

### 3. `Fan-reset` (`FlowPreservingReset`) & `Closing Dispatch` (`ClosingDispatch`)
*(Green node in the blue box on the left of the flowchart)*
- **Files:** [heat-balance-dispatch-fan-pressure-reset.ipynb](file:///c:/0.%20My%20files/3.%20Study/A,%20Tr%C3%AAn%20l%E1%BB%9Bp/1,%20H%E1%BB%8Dc%20m%C3%A1y/0.%20Kaggle/4.%20Submission/heat-balance-dispatch-fan-pressure-reset.ipynb), [Standalone Fan Reset.ipynb](file:///c:/0.%20My%20files/3.%20Study/A,%20Tr%C3%AAn%20l%E1%BB%9Bp/1,%20H%E1%BB%8Dc%20m%C3%A1y/0.%20Kaggle/4.%20Submission/Standalone%20Fan%20Reset.ipynb)
- **What changed:**
  1. **Flow-Preserving Fan-Pressure Reset (`FlowPreservingReset`):** After `HeatingEconomy` chooses an AHU's airflow, lowers duct static pressure toward the `200 Pa` floor until the most-open VAV damper hits `100%`, scaling every damper proportionally by $\sqrt{p_{\text{old}} / p_{\text{new}}}$.
  2. **Five-Minute Closing Coast (`ClosingDispatch(1)`):** During the final 5 minutes before scheduled closing (`day_end`), flips `engaged = False` so the building coasts into unoccupied setback instead of conditioning right up to the boundary.
- **Why:**
  - Fan power scales steeply with duct static pressure; throttling dampers against excess pressure wastes pure electricity. Exact hydraulic rescaling delivers identical zone airflow at strictly lower fan power.
  - Conditioning during the final 5 minutes of the workday mostly heats/cools an about-to-be-empty building, whereas thermal inertia easily bridges 5 minutes.
- **Experiment summary (30-case official 30-day manifest, `8,640` steps):**
  - `FlowPreservingReset`: **`0.00664127`** (`879.50` OutPH, `95.20` PDH) — exact hydraulic win with slightly better comfort.
  - `ClosingDispatch(1)`: **`0.00662516`** (`854.50` OutPH, `99.02` PDH) — further reduction in energy cost.

---

### 4. `TripleCombinedV2` / `TripleCombinedV2Safe`
*(Green node in the gray box)*
- **File:** [TripleCombinedV2Safe.ipynb](file:///c:/0.%20My%20files/3.%20Study/A,%20Tr%C3%AAn%20l%E1%BB%9Bp/1,%20H%E1%BB%8Dc%20m%C3%A1y/0.%20Kaggle/4.%20Submission/TripleCombinedV2Safe.ipynb)
- **What changed (combining 5 dispatch lines on top of `ClosingDispatch(1)`):**
  1. **8-point economizer grid (`RECIRCULATIONS`):** Expanded recirculation choices from 4 points (`0.70, 0.50, 0.25, 0.00`) to 8 points (`0.70` down to `0.00` in `0.10` steps), paired with mixed-air pruning (`previous_setpoint < mixed`) for speed.
  2. **Two-pass airflow-weighted return air (`AirflowArrival`):** Scores each `(p, s, r)` candidate using that candidate's own damper/airflow-weighted return-air temperature rather than the previous step's flow weights.
  3. **Long-setback arrival feedback (`AirflowArrival`):** Adjusts post-long-setback morning pre-heat based on observed occupant arrival vs zone readiness.
  4. **Saturation-gated physics boiler reset (`SatPhysicsWater`):** Caps boiler pump target at `4 bar` with a `< 5 °C` cold-ambient floor, and masks damper-saturation boiler boosts strictly to active heating zones (`(heat > 1.0) & (conductance > 0.0)`).
  5. **Safety fixes from `TripleCombined` v1 → `V2` → `V2Safe`:**
     - Fixed v1's cooling-damper boiler bug (summer cooling dampers `>= 0.85` falsely boosted the boiler, raising `phoenix_8` gas `0.26 → 1.01`).
     - Fixed v1's `8 bar` winter pump electricity spike.
     - Reverted `V2`'s warm-side margin relaxation (`warm_reduction = 0.20 → 0.0`) after it spiked OOD cooling regret (`rand_1171/atlanta_2` PDH jumped to `1.22–1.64`).
- **Experiment summary:**
  - **30-case official manifest (`8,640` steps):** **`0.00661380`**, `868.08` OutPH, **`87.13` PDH** (beat `HeatingEconomy` and `FanReset` **28/30**, beat `ClosingDispatch` **22/30**).
  - **20 held-out 30-day validation scenarios:** **`+0.326%`** vs `HeatingEconomy` (90% CI `[+0.216%, +0.448%]`, **19/20** wins, lower regret `-3.55` vs `-4.59`).
  - **Kaggle Public LB:** **`0.00949`** (tie at 5 decimal places with `HeatingEconomy` — `+0.33%` was below LB rounding / OOD noise, but `V2Safe` proved rock-solid and became the clean parent for all subsequent branches).

---

### 5. ~~`CombinedV4 CtrlY`~~ (`TripleCombinedV4` / `V4_All`) — **Rejected**
*(Red struck-through node above `TripleCombinedV2`)*
- **File:** [TripleCombinedV4 - Kaggle submission.ipynb](file:///c:/0.%20My%20files/3.%20Study/A,%20Tr%C3%AAn%20l%E1%BB%9Bp/1,%20H%E1%BB%8Dc%20m%C3%A1y/0.%20Kaggle/4.%20Submission/TripleCombinedV4%20-%20Kaggle%20submission.ipynb)
- **What changed (ported `CtrlW/X/Y` ideas onto `TripleCombinedV2Safe`):**
  - `CtrlY` per-AHU-group RLS optimum start (`Y_SAFETY = 0.75`, group-mean `T_g`) + deep setback (`SETBACK_COLD = 30 K` / `~262 K`).
  - Per-zone earned margin relaxation (`EARNED_RELAX_MAX = 0.04 K`).
  - `V4_FineGrid` (analytic fan pressure + `0.5 K` SAT / `5%` economizer + zero-flow pump off), `V4_QuadComfort` (`miss + 2*miss^2`), `1.001×` pump head, and fast empty confirmation.
- **Why it was tried:** Looked like a massive leap on 3-day (`864`-step) screening benchmarks (`+2.96%` vs `HeatingEconomy`).
- **Why it failed (Experiment summary):**
  - **Classic 3-day horizon overfit:** 3-day runs missed weekends, Monday recoveries, and multi-week RLS/margin drift.
  - **20 held-out 30-day scenarios:** Flipped from `+2.96%` to **`-0.021%`** (worse than `HeatingEconomy`), **quadrupling total regret** (`-4.59 → -18.06`) and **nearly quadrupling PDH** (`29.19 → 111.42`). Major blowups on leaky shoulder climates (`atlanta_8` **`-9.78%`**, `denver_3` **`-4.75%`**) because `CtrlY`'s group-mean `T_g` under-predicted cold perimeter zones and earned margin relaxation shaved safety buffers.
  - **Kaggle Public LB:** **`0.00952`** (**`-0.32%` WORSE** than `0.00949`).
- **Lesson learned:** Never evaluate morning-start, setback, or margin-shaving changes on 3-day runs; always validate on full 30-day (`8,640`-step) held-out scenarios.

---

### 6. `A5D` (`DeepOccupancyA5D`)
*(Purple node below `TripleCombinedV2`)*
- **File:** [heat-economy-a5d.ipynb](file:///c:/0.%20My%20files/3.%20Study/A,%20Tr%C3%AAn%20l%E1%BB%9Bp/1,%20H%E1%BB%8Dc%20m%C3%A1y/0.%20Kaggle/4.%20Submission/heat-economy-a5d.ipynb)
- **What changed (on top of `TripleCombinedV2Safe`):**
  1. **Deep OccupancySense (`A5`):**
     - Lowers `OCC_MIN_SAMPLES` from `5` to `3` with a `[1.0, 1.0, 1.0]` stabilizing median prior.
     - Adds greedy multi-person departure attribution (`credit`) across eligible rooms with margin/residual conflict checks.
     - **EMA echo subtraction:** Immediately subtracts `(1 - DISTURBANCE_RATE) * sig * PERSON_W * credit` from `self.load` after crediting a departure so the `alpha = 0.50` EMA doesn't echo into the next step.
     - **Afternoon re-arrival recovery:** If a single person arrives after departures begin (`change == +1` while `self.leaving`), attributes them back to a departed zone (`departures[z] -= 1`) instead of shutting off occupancy sensing for the rest of the day (`day_off = True`).
  2. **Noise-gated cooling margin (`D1`):** Tightens the occupied cooling target buffer from `BASE_MARGIN + MARGIN_SIGMA * noise` to `clip(0.025 + 3.0 * noise, 0.025, MAX_MARGIN)` on calm rooms.
- **Why:** Conditioning empty rooms costs 100% energy for 0% comfort benefit (the simulator only penalizes comfort in occupied zones). Improving departure attribution and tightening cooling margins directly attacked occupied-hour energy waste.
- **Experiment summary:**
  - **Kaggle Public LB:** **`0.00944`** (**`+0.53%`** over `HeatingEconomy` & `TripleCombinedV2Safe` `0.00949`) — our **first confirmed LB breakthrough** past `0.00949`.
  - *(Follow-up screen: `HotDirectionalMargin` on top of `A5D` worsened 3-day score `0.008953 → 0.008964` with higher PDH, rejected.)*

---

### 7. `v2Safe_CleanDrift` — **Major Breakthrough**
*(Green node in the red box)*
- **File:** [V2Safe_CleanDrift.ipynb](file:///c:/0.%20My%20files/3.%20Study/A,%20Tr%C3%AAn%20l%E1%BB%9Bp/1,%20H%E1%BB%8Dc%20m%C3%A1y/0.%20Kaggle/4.%20Submission/V2Safe_CleanDrift.ipynb)
- **What changed (replacing the occupancy sensor on `TripleCombinedV2Safe` with `CleanDriftOccMixin`):**
  1. **Zero-EMA-echo instantaneous load (`q_cur`):** Instead of reading `HeatBalanceDispatchPolicy`'s lagging `alpha = 0.50` EMA `innovation` (which creates a `0.50×` echo and `2×` thermal drift bias), reconstructs the instantaneous step load directly (`q_cur = load_before + innovation / sensitivity`).
  2. **Linear trend cancellation (`cd_drift`):** Tracks each zone's smooth thermal drift slope (`q_cur - q_prev`) **only on quiet steps (`change == 0`)** and subtracts it when a person leaves (`q_cur - (q_prev + cd_drift)`). This boosted departure **SNR by 5×–40×** (`fairbanks_1: 18.8 → 88.8`, `phoenix_5: 18.6 → 294.2`, OOD `rand_1457: 4.9 → 194.3`).
  3. **Per-zone HVAC step-jump guard:** Masks out zones undergoing AHU on/off toggles, mode switches, or sharp HVAC power/coil jumps (`|d2_h| > 75 W` or `|dCoil| > 75 W`) so plant transients aren't mistaken for human departures.
  4. **Dual calibration + high-SNR partial credit:** Calibrates the 1-person heat signature (`~70 W`) on both morning arrivals and afternoon departures, and adds a strict high-SNR partial-credit pass (`mad < 0.12`) when a subset of simultaneous departures is crystal-clear.
- **Why:** Oracle probing (`Oracle_LeftToday_3K`) revealed `+1.7%` to `+5.1%` of untapped headroom in afternoon empty-room conditioning, and diagnostics showed the baseline EMA observer was throwing away most of the `70 W/person` signal to smooth thermal drift and EMA echo.
- **Experiment summary:**
  - **6-scenario Extreme + Stability 30-day (`8,640`-step) benchmark:**
    - Score **`0.018924`** — **`+0.917%`** vs `HeatingEconomy` (**6/6 wins**), **`+0.377%`** vs `TripleCombinedV2Safe` (**5/6 wins**), total regret `-9.37` (better than `HE` `-9.89`).
    - Strongest on hot cooling (`phoenix_5` **`+2.00%`** vs `HE`), mild/shoulder (`denver_3` **`+1.61%`**, `atlanta_8` **`+1.36%`**), and unseen OOD cold (`rand_1457/fairbanks_8` **`+1.25%`**); only soft spot was `fairbanks_1` (`-0.37%` vs `V2Safe`, `+0.41%` vs `HE`) from 5 false-positive releases.
  - **30-case official manifest (`8,640` steps):** mean score **`0.00657904`** (`955.67` OutPH, `181.10` PDH).
  - **Kaggle Public LB:** **`0.00928`** (**`-0.00021` = `+2.21%` improvement** over `0.00949`!). *(Sibling `HE_CleanDrift` scored **`0.00933`**, `+1.69%`, confirming both `CleanDrift` and `V2Safe`'s synergy on LB.)*

---

### 8. ~~`CleanDrift_A5D`~~ (`CleanDriftA5DMargin`) — **Rejected**
*(Red struck-through node below `v2Safe_CleanDrift`, merging `v2Safe_CleanDrift` + `A5D`)*
- **Runner / Results:** [cleandrift_a5d.py](file:///c:/0.%20My%20files/3.%20Study/A,%20Tr%C3%AAn%20l%E1%BB%9Bp/1,%20H%E1%BB%8Dc%20m%C3%A1y/0.%20Kaggle/5.%20Experiment/dispatch_experiments/cleandrift_a5d.py), `5. Experiment/dispatch_experiments/cleandrift_a5d_month/`
- **What changed:** Kept `v2Safe_CleanDrift`'s exact occupancy decisions and dispatch logic, and transplanted `A5D`'s tight occupied cooling margin formula (`D1`: `clip(0.025 + 3.0 * noise, 0.025, MAX_MARGIN)`).
- **Why it was tried:** Since `A5D` moved the LB to `0.00944` and `v2Safe_CleanDrift` jumped to `0.00928`, combining `D1`'s tighter cooling margin with `CleanDrift` looked like a clean additive win—and in 3-day (`864`-step) hot screening (`phoenix_4/5/6`) it won 3/3 (`0.008698 → 0.008670`, `+0.326%`).
- **Why it failed (Full 30-day 30-case official manifest, `8,640` steps):**

| Weather | Mean Score (`CleanDrift` → `CleanDrift_A5D`) | Outside Person-Hours | Person-Degree-Hours | Peak Excursion (°C) |
| :--- | :---: | :---: | :---: | :---: |
| `atlanta` | `0.00415879 → 0.00415150` | `100.4 → 548.3` | `6.63 → 12.31` | `1.73 → 1.76` |
| `denver` | `0.00328859 → 0.00336833` **(worse)** | `217.6 → 439.3` | `18.42 → 49.50` | `1.99 → 5.44` |
| `fairbanks` | `0.01357099 → 0.01357031` | `459.4 → 613.8` | `87.60 → 88.44` | `4.79 → 4.79` |
| `phoenix` | `0.00643404 → 0.00639916` | `155.9 → 412.8` | `61.11 → 56.27` | `5.06 → 5.08` |
| `singapore` | `0.00544280 → 0.00541573` | `22.3 → 407.8` | `7.34 → 4.50` | `1.97 → 0.45` |
| **All 30** | **`0.00657904 → 0.00658100` (WORSE)** | **`955.7 → 2422.0` (2.5×)** | **`181.10 → 211.02`** | **`5.06 → 5.44`** |

- **Verdict:** Even though it nudged 24/30 individual cases slightly lower, the tight cooling margin caused **2.5× more occupied time outside the band** and triggered a **`5.44 °C` excursion** on `building_train_7/denver_5` (crossing the `5.0 K` quadratic penalty cliff), making the overall 30-case mean **worse**. **Rejected.**

---

### 9. Where the Lineage Goes Next — `HotCD` (`V2Safe_HotCD_Final`)
*(Yellow node above `v2Safe_CleanDrift` labeled "hot weather improvement")*
- **File:** [V2Safe_HotCD_Final - Kaggle submission.ipynb](file:///c:/0.%20My%20files/3.%20Study/A,%20Tr%C3%AAn%20l%E1%BB%9Bp/1,%20H%E1%BB%8Dc%20m%C3%A1y/0.%20Kaggle/3.%20Our%20Solutions/V2Safe_HotCD_Final%20-%20Kaggle%20submission.ipynb)
- **What changed:** Built on `v2Safe_CleanDrift` to fix its remaining edge-case false positives and add dedicated hot-weather physics:
  1. **Constant-`gain0` physical observer (`CleanDriftPhys`):** Fixes large-room adaptive `self.gain` shrinkage that inflated single departures into double-credits (cutting 85-room `phoenix_6` PDH `5.58 → 1.87`).
  2. **Conservation-of-people conflict guard:** Prevents disturbed zones from leaking false credits to clean zones (fixing `atlanta_8` PDH `5.68 → 1.48` and `minneapolis_1` `22.94 → 2.14`).
  3. **Hot-weather physics (`HotOptNoGridMixin`):** Pure-cooling `200 W` `d2_h` CleanDrift allowance, `Hot_LatePreCool` (delay hot-night pre-cool start to `wait <= 0.42 h`), and capped per-zone earned cooling relaxation (`Hot_WarmMargin`).
- **Result:** Undefeated **11/11** full 30-day sweep (**`+1.56%`** vs `HeatingEconomy`, **`+1.03%`** vs `V2Safe`, **`+0.55%`** ahead of `v2Safe_CleanDrift` on the 6-case panel with lower PDH and `-15.4%` lower regret); matched **`0.00928`** on Kaggle Public LB.
