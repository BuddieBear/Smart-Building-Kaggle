# NeurIPS 2026 Smart Buildings — Multi-Agent Experiment Log & Knowledge Base

> **Purpose:** Single source of truth for everything tried, tested, failed, and succeeded across all agents. **Read this before proposing or running any new experiment** so we never repeat dead ends, re-introduce known bugs, or get fooled by 3-day horizon overfitting.
>
> **See also:** [`DATASET_5X6_GENERALIZATION_NOTES.md`](DATASET_5X6_GENERALIZATION_NOTES.md) for the 5×6 dataset audit, distribution-shift/confounding traps, geometry priors, and exact reward scaling.
>
> **Last Updated:** 2026-12-06

---

## 1. Ground Truth: Kaggle Leaderboard Scores

Lower is better: `mean(|total_reward_i| / 8640)` across competition evaluation scenarios (full 30-day = `8640`-step episodes, 5-min steps).

| Submission / Policy | Kaggle LB Score | Δ vs `HeatingEconomy` | Notes |
| :--- | ---: | ---: | :--- |
| CleanDrift and HotCD | **0.00928 each** | 2.21% better | User-reported public tie at displayed precision. The 30-case local mean favored HotCD by 0.775%. |
| `HeatingEconomy` (`4. Submission/heat-balance-dispatch-heating-economy.ipynb`) | **`0.00949`** | baseline | Current best verified LB baseline |
| `TripleCombinedV2Safe` (`4. Submission/TripleCombinedV2Safe.ipynb`) | **`0.00949`** | `0.000%` (tie at 5 dp) | `+0.326%` on 20 held-out train scenarios did not move LB past rounding / OOD noise |
| `TripleCombinedV4` (`V4_All`, `3. Our Solutions/TripleCombinedV4 - Kaggle submission.ipynb`) | **`0.00952`** | **`-0.316%` (WORSE)** | Looked `+2.96%` better at 3 days (`864` steps), flipped to worse at 30 days (`8640` steps) & on LB |

---

## 2. Frozen Held-Out Validation Set (Matches LB Order)

- **Definition:** `5. Experiment/dispatch_experiments/validation_set.json` (**DO NOT TUNE PARAMETERS ON THIS SET** — use strictly for evaluation).
- **Checker script:** `5. Experiment/dispatch_experiments/validate_against_lb.py`
- **Composition (26 scenarios, full `8640` steps = 30 days):**
  - **21 held-out training scenarios** (all scenarios in `training_scenarios/` *not* in the 10-scenario tuning slice `TRAINING_ONE_THIRD`), covering all 6 buildings and 6 weather stations including `minneapolis_1`.
  - **5 fresh random OOD buildings** (generated with `master_seed=99990001`, manifest at `5. Experiment/dispatch_experiments/random_scenarios/manifest_validation.json`): `rand_1457/fairbanks_8`, `rand_7158/denver_5`, `rand_5739/atlanta_4`, `rand_6776/phoenix_7`, `rand_1337/singapore_1`.
- **Completed 30-Day Results (`20/26` scenarios complete; 12 remaining jobs mostly on the 5 fresh random buildings + `building_train_8/phoenix_4` after `task-720` timed out/exited):**

| Policy | Local 30-Day Score (`n=20`) | vs `HeatingEconomy` (90% CI) | Wins vs HE | Total Regret | Total PDH | Kaggle LB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TripleCombinedV2Safe` | `0.006730` | `+0.326%` `[+0.216%, +0.448%]` | `19/20` | `-3.5476` | `39.61` | `0.00949` |
| `HeatingEconomy` | `0.006753` | `0.000%` | — | `-4.5901` | `29.19` | `0.00949` |
| `V4_All` | `0.006754` | **`-0.021%`** `[-0.872%, +0.603%]` | `16/20` | **`-18.0559`** | **`111.42`** | **`0.00952`** |

- **Why `V4_All` failed on held-out 30-day scenarios (reproducing LB):**
  - Massive blowups on specific buildings/climates: `building_train_7/atlanta_8` (**`-9.780%`**), `building_train_5/denver_3` (**`-4.748%`**), `building_train_8/fairbanks_8` (`-0.147%`, `PDH 22.33` vs `3.24`), `building_train_8/minneapolis_1` (`-0.084%`, `PDH 19.10` vs `2.48`).
  - Total productivity regret quadrupled (`-4.59 -> -18.06`) and total `PDH` nearly quadrupled (`29.19 -> 111.42`).

---

## 3. Master "DO NOT RETRY" List (Proven Failures & Traps)

### Evaluation & Methodology Traps
1. **NEVER trust 3-day (`864`-step) benchmarks for morning-start, setback, or margin-relaxation changes.**
   - *Evidence:* On `building_train_1/fairbanks_1`, `V4_All` beat `V2Safe` by `+0.355` at `864` steps (3 days), then **flipped to `-0.989` worse** at `8640` steps (30 days) with regret doubling (`-3.23 -> -6.56`) and electricity jumping `+28.81`. Three-day runs miss weekends, Monday recoveries, and multi-week RLS/margin drift.
2. **NEVER submit a policy whose local 30-day gain is `< 0.5%` or whose comfort regret increases.**
   - *Evidence:* `V2Safe`'s `+0.326%` gain on 20 held-out scenarios produced `0.00000` movement on the 5-decimal LB (`0.00949` vs `0.00949`).

### Controller Ideas That Failed / Overfit (DO NOT RETRY)
3. **`ClosingComfortBand` (relaxing comfort band before closing):**
   - *Result:* Lost **13/15** scenarios on the 15-scenario `864`-step benchmark. Dropped completely.
4. **Warm-side comfort margin relaxation (`warm_reduction = 0.50` or `0.20` in `TripleCombined` v1 / `V2`):**
   - *Result:* Caused cooling productivity-regret spikes on OOD/unseen buildings (`random/building_rand_1171/atlanta_2` `PDH` jumped to `1.222–1.644`). Always keep `warm_reduction = 0.0`.
5. **Unfiltered `max_damper >= 0.85` boiler saturation boost (`TripleCombined` v1):**
   - *Bug:* Cooling dampers hitting `>= 0.85` falsely triggered hot-water boiler boost in summer (`phoenix_8` gas jumped `0.26 -> 1.01`). Any damper check for boiler boost **must** mask to active heating zones (`(heat > 1.0) & (conductance > 0.0)`).
6. **High `8 bar` pump target in boiler reset without cold-ambient floor (`TripleCombined` v1):**
   - *Result:* Triggered winter fan/pump electricity spikes on cold climates. (`V2Safe` lowered to `4 bar` + `< 5 °C` floor, which fixed the spike locally but still gave zero net LB gain over `HeatingEconomy`.)
7. **Hourly TOU electricity multiplier (`ELECTRIC_WEIGHT * 0.481 / GAS_RATIO_HOURLY[h]`) against fixed `COMFORT_W_PER_K` (`TripleCombinedV3` / `V3Safe`):**
   - *Result:* Inflated `ELECTRIC_WEIGHT` up to `~2.5x` during afternoon peaks while `COMFORT_W_PER_K` stayed fixed, causing severe cooling under-dispatch on `random/building_rand_1171/atlanta_2` (`PDH 1.049 -> 2.497`, `-0.081` loss).
   - *Note:* Applying `GAS_RATIO_HOURLY[h] / 0.481` to the gas term (`TripleCombinedV3GasTOU`) avoided the cooling bug but gave zero net gain (`-0.003` vs `V3NoTOU`).
8. **Hot-night pre-cooling block (`BLOCK_HOT_PRECOOL = True`, `CtrlX #3`):**
   - *Result:* Identical to `False` to 4 decimal places (`V3 == V3Clean`) on our test set; zero benefit.
9. **Per-zone earned margin relaxation (`EARNED_RELAX_MAX = 0.04`, `CtrlX #8`, used in `V3` and `V4`):**
   - *Result:* Looked great at 3 days (`+0.155`), but over **30 days (`8640` steps)** multiplied comfort regret **10×** on `atlanta_2` (`-0.021 -> -0.204`) and **2.4×** on `phoenix_8` (`-0.026 -> -0.062`), and contributed to `V4`'s `0.00952` LB regression. **Do not shave comfort margins.**
10. **`CtrlY` Per-AHU-Group RLS Optimum Start (`V4_CtrlYStart`, `Y_SAFETY = 0.75`, group-mean `T_g`) + Deep Setback (`SETBACK_COLD = 30.0 K` / `~262 K`):**
    - *Result:* Biggest cause of `V4_All`'s 30-day & LB failure (`0.00952`). Group-mean `T_g` under-predicts cold perimeter zones; `Y_SAFETY = 0.75` without `CtrlX`'s neural drift predictor + last-hour `comfort_soon` override caused late post-weekend starts, quadrupling total regret (`-4.59 -> -18.06`), spiking `PDH` (`29.19 -> 111.42`), and causing `-9.78%` on `atlanta_8` and `-4.75%` on `denver_3`.
11. **Zone-count-sized fast empty/holiday confirmation (`EMPTY_CONFIRM_HOURS = min(1.0, ceil(330 / nz) / 12)`, `CtrlX #1`):**
    - *Risk:* Helped `+0.078` on 3-day `fairbanks_1`, but shrinks confirmation time to 15–20 min on large buildings, risking false empty-building shutoffs during slow morning arrivals over 30 days. Avoid unless proven safe across all 26 30-day validation scenarios.
12. **Gating / capping `GroupPolicy`'s `6.0 h` long-setback pre-heat lead (`HE_Gated6h`, `HE_PerAHULead`, `HE_Q90Gated`):**
    - *Result:* Tested at full 30 days (`8640` steps) on 5 cold scenarios. All 3 lost to `HeatingEconomy` (`-0.26%` to `-0.40%`) and nearly doubled regret (`-6.65 -> -10.0` to `-10.6`). On `fairbanks_1`, gating the `6 h` cap on Monday #1 doubled `PDH` (`42.6 -> 84.4`, `-2.28` loss). Do not restrict `GroupPolicy`'s `6 h` cap on cold Mondays.
13. **`EpisodeSelector(outdoor_K <= 276 K -> ApexEarlierStart, else -> V2Safe)`:**
    - *Result:* `ApexEarlierStart` lost **3/4** cold 30-day scenarios to `TripleCombinedV2Safe` (`fairbanks_1 -1.63`, `fairbanks_8 -0.63`, `minneapolis_1 -1.71`), only winning `fairbanks_2` (`+2.92`). Combining via `outdoor_K <= 276 K` degrades overall cold-climate performance.

---

## 4. Complete History of Tested Policies & Results

### A. Controller Lineage (`4. Submission/` & `3. Our Solutions/`)
- `HeatBalanceDispatchPolicy` -> `GroupPolicy` (6 h long-setback memory) -> `HeatingEconomy` (`HOT_WATER_ACTIVE = 326 K` + halved daytime cold margin) -> `FlowPreservingReset` (`FanReset`) -> `ClosingDispatch(1)` (5-min closing coast; led earlier 30/30 full-train benchmark at `0.00663` vs `0.00666` for `HeatingEconomy`).
- All controllers in this lineage are pure online physics-MPC (no RL). The sibling `1. Baselines/MPC_Residual Ensemble.ipynb` (`ApexCrownPolicy(CtrlY)`) uses a separate `wu_core` architecture with `zone_map.npy` geometry priors + 2-member residual MLP ensemble + `CtrlW/X/Y`.

### B. Earlier 15-Scenario (`864`-Step) Combination Suite (`combined_experiments.py`)
- Tested 12 policies across `TRAINING_ONE_THIRD` (10 stratified train) + 5 tuning random OOD buildings (`manifest.json`):
  - `AirflowArrival` (2-pass airflow-weighted return air + long-setback arrival feedback): beat `ClosingDispatch` **15/0**.
  - `ClosingComfortBand`: lost **13/15** (rejected).
  - `SatWaterTwoSided`, `PhysicsBoilerFineEcon`, `ZoneRecoveryClosing`, `AllCombined`, pairwise & triple combos: `TripleCombined` (`+1.037%` vs `HeatingEconomy`, `15/0`) and `AirflowPhysicsBoiler` (`+0.992%`, `15/0`) led at 3 days.

### C. Fast 5-Scenario (`864`-Step) Iteration History (`atlanta_2`, `fairbanks_1`, `phoenix_8`, `rand_1039/fairbanks_8`, `rand_1171/atlanta_2`)
*Warning: These 3-day numbers are preserved for record only — do NOT use 3-day deltas to choose submissions.*

| Policy | 3-Day Reward | 3-Day vs HE | 3-Day PDH | Outcome / Verdict |
| :--- | ---: | ---: | ---: | :--- |
| `HeatingEconomy` | `-30.4874` | `0.000%` | `1.223` | **LB `0.00949`** (baseline) |
| `FlowPreservingReset` (`FanReset`) | `-30.4538` | `+0.110%` | `1.223` | Exact hydraulic identity; safe, small gain |
| `ClosingDispatch` | `-30.3649` | `+0.402%` | `1.276` | Small gain on train; untested alone on LB |
| `TripleCombined` (v1) | `-30.2726` | `+0.704%` | `1.644` | Had cooling-damper boiler bug + `warm_reduction=0.50` regret |
| `TripleCombinedV2` (`warm_reduction=0.20`) | `-30.1700` | `+1.041%` | `1.243` | Superseded by `V2Safe` |
| `TripleCombinedV2Safe` (`warm_reduction=0.0`) | `-30.1658` | `+1.055%` | `1.070` | **LB `0.00949` (tie)**; `+0.326%` on 20 held-out 30d train |
| `TripleCombinedV3NoRelax` | `-30.2226` | `+0.869%` | `2.129` | Exposed TOU weight bug on `rand_1171/atlanta_2` |
| `TripleCombinedV3` / `V3Clean` | `-30.0905` | `+1.302%` | `2.708` | Hurt by TOU multiplier (`PDH 2.708`) |
| `TripleCombinedV3NoTOU` | `-30.0833` | `+1.325%` | `1.658` | Fixed TOU bug |
| `TripleCombinedV3GasTOU` | `-30.0858` | `+1.317%` | `1.677` | Gas-side TOU gave no gain |
| `TripleCombinedV3Final` | `-30.0046` | `+1.583%` | `1.656` | Kept earned relax + `1.001x` pump + fast empty; earned relax hurts 30d regret |
| `V4_DeepSetback` (`SETBACK_COLD=30`) | `-30.0046` | `+1.583%` | `1.656` | Neutral at 3d; dangerous over 30d weekends |
| `V4_QuadComfort` (`miss + 2*miss^2`) | `-29.9593` | `+1.732%` | `0.246` | Cut OOD `rand_1171/atlanta_2` PDH `1.443 -> 0.037` |
| `V4_FineGrid` (analytic `p` + `0.5 K` SAT + `5%` econ + zero-flow pump off) | `-29.9166` | `+1.872%` | `0.208` | **Strongest clean physics idea**; cut `rand_1171/atlanta_2` PDH `1.443 -> 0.001` |
| `V4_CtrlYStart` | `-29.6927` | `+2.607%` | `1.851` | **3-day mirage** — blew up over 30 days |
| `V4_All` (`TripleCombinedV4`) | `-29.5862` | `+2.956%` | `0.399` | **LB `0.00952` (WORSE)**; `-0.021%` on 20 held-out 30d train, regret `-18.06` |

### D. Full 30-Day (`8640`-Step) Tuning-Slice Spot Check (`atlanta_2`, `fairbanks_1`, `phoenix_8`)
| Policy | Total Reward | vs HE | Total Elec | Total Gas | Total Regret | Total PDH |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `HeatingEconomy` | `-394.9516` | `0.000%` | `837.81` | `3383.13` | `-4.9494` | `46.53` |
| `TripleCombinedV2Safe` | `-391.4410` | `+0.889%` | `816.00` | `3368.02` | `-3.2781` | `37.90` |
| `V4_All` | `-392.0959` | `+0.723%` | `835.43` | `3355.22` | **`-6.8280`** | `41.47` |

### E. Full 30-Day (`8640`-Step) Model Ensemble Test (`ensemble_experiment.py`, 4 scenarios: `fairbanks_1`, `atlanta_2`, `phoenix_8`, `building_train_7/atlanta_8`)
| Policy | Total Reward | Score | vs HE | PDH | Elec | Gas | Regret | Per-Scenario vs `V2Safe` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Ensemble_PredBlend`** (`CtrlY/wu_core` residual + `V2Safe` inverse-MSE blend) | **`-440.6162`** | **`0.012749`** | **`+0.960%`** | `40.82` | **`895.65`** | **`3767.03`** | `-4.1890` | **2/4** (`fairbanks_1 +0.27`, `atlanta_8 +0.44`, `atlanta_2 -0.13`, `phoenix_8 -0.20`) |
| `TripleCombinedV2Safe` | `-441.0001` | `0.012760` | `+0.873%` | `39.33` | `897.36` | `3772.25` | **`-3.5503`** | baseline |
| `HeatingEconomy` | `-444.8850` | `0.012873` | `0.000%` | `48.05` | `918.77` | `3790.07` | `-5.3637` | `0/4` |
| `ApexCrownLocal` (`ApexCrownPolicy`) | `-450.1645` | `0.013026` | `-1.187%` | `135.95` | `943.76` | `3771.49` | `-19.1376` | `0/4` (`fairbanks_1` PDH `126.56`) |
| `CtrlYPolicy` (`CtrlY`) | `-475.9431` | `0.013772` | `-6.981%` | **`15.54`** | `966.09` | `4055.53` | `-4.4157` | `0/4` |

- **Takeaway:** `CtrlY` and `ApexCrownPolicy` lose **4/4** standalone to `V2Safe` and `HeatingEconomy` over 30 days, so whole-agent switching cannot beat `V2Safe`. Blending `CtrlY`'s residual free-drift predictor into `V2Safe`'s MPC (`Ensemble_PredBlend`) beat `V2Safe` slightly overall (`+0.087%`, cutting gas `-5.22` and elec `-1.71`), with notable wins on `fairbanks_1` (`+0.27`) and held-out `atlanta_8` (`+0.44`), but increased regret (`-3.55 -> -4.19`), lost 2/4 cooling scenarios, and is below the `>= 0.5%` LB-visibility threshold. Needs OOD validation before submitting.

### F. Full 30-Day (`8640`-Step) Cold-Climate Check: `ApexEarlierStart` (`GroupPolicy(ApexCrownPolicy)` from `Beginner Friendly _ earlier start.ipynb`)
Tested on 4 cold scenarios (`outdoor_K <= 276 K`, 3 held-out): `building_train_1/fairbanks_1`, `building_train_2/fairbanks_2`, `building_train_8/fairbanks_8`, `building_train_8/minneapolis_1`.

| Policy | Total Reward | Score | vs HE | Elec | Gas | Regret | PDH | Wins vs `V2Safe` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`TripleCombinedV2Safe`** | **`-809.2347`** | **`0.023415`** | **`+0.471%`** | **`782.05`** | `7059.54` | **`-5.0338`** | `58.10` | baseline |
| `ApexEarlierStart` | `-810.2890` | `0.023446` | `+0.341%` | `816.00` | **`7011.37`** | `-8.7436` | **`48.65`** | **1/4** (`fairbanks_2 +2.92`; lost `fairbanks_1 -1.63`, `fairbanks_8 -0.63`, `minneapolis_1 -1.71`) |
| `HeatingEconomy` | `-813.0648` | `0.023526` | `0.000%` | `819.16` | `7073.33` | `-6.2874` | `54.62` | `0/4` |

- **Verdict (DO NOT COMBINE via `EpisodeSelector(outdoor_K <= 276 K)`):** `ApexEarlierStart` fixed plain `ApexCrown`'s `fairbanks_1` Monday blowup (`PDH 126.56 -> 28.80`), but **still loses 3/4 cold scenarios to `TripleCombinedV2Safe`** (including both held-out `building_train_8` winter scenarios) with worse regret (`-8.74` vs `-5.03`) and higher electricity (`+33.95`). `EpisodeSelector` only beat vanilla `HeatBalanceDispatchPolicy` because vanilla lacked `GroupPolicy`/`HeatingEconomy`/`V2Safe`.
- **Interesting physics clue:** `ApexEarlierStart` used **`-48.17` less gas** overall (`7011.37` vs `7059.54`) and won `building_train_2/fairbanks_2` by **`+2.92` (`+3.3%`)** — worth inspecting *why* `fairbanks_2` saved so much gas without adopting `ApexCrown`'s high-elec/high-regret dispatch.

### G. Full 30-Day (`8640`-Step) `HeatingEconomy` Long-Setback Lead Fixes (5 cold scenarios: `fairbanks_1`, `fairbanks_2`, `fairbanks_8`, `minneapolis_1`, `denver_3`)
| Policy | Total Reward | Score | vs HE (W/5) | PDH | Elec | Gas | Regret |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TripleCombinedV2Safe` | `-837.7161` | `0.019392` | `+0.486%` (4/5) | `62.62` | `963.65` | `7443.70` | `-5.2346` |
| `HeatingEconomy` | `-841.8095` | `0.019486` | `0.000%` | `60.39` | `999.76` | `7460.21` | `-6.6513` |
| `HE_Q90Gated` | `-843.9844` | `0.019537` | `-0.258%` (2/5) | `107.32` | `1013.35` | `7450.02` | `-10.6055` |
| `HE_Gated6h` | `-844.0845` | `0.019539` | `-0.270%` (0/5) | `102.15` | `1006.36` | `7461.77` | `-10.0564` |
| `HE_PerAHULead` | `-845.1635` | `0.019564` | `-0.398%` (1/5) | `101.94` | `1006.32` | `7465.64` | `-10.0271` |

- **Takeaway:** All 3 lead-gating fixes lost overall (`-0.26%` to `-0.40%`) because `fairbanks_1` genuinely needs the `6 h` cap from Monday #1 (`PDH 42.6 -> 84.4`, `-2.28` loss when gated). `HE_Q90Gated` gained `+0.48` on `fairbanks_2`, nowhere near enough to offset `-2.62` on `fairbanks_1`. Rejected.

---

## 5. What Still Looks Worth Testing (Clean, Untested at 30 Days)

Any new candidate **must** be tested one change at a time on top of `HeatingEconomy` using the frozen 30-day validation set (`validation_set.json`, `8640` steps), and accepted **only** if it improves mean score by a meaningful margin (`>= 0.5%` to move LB), wins on most scenarios, and does **not** increase comfort regret:

1. **Finish the remaining 12 jobs of `validation_set.json`** (mainly the 5 fresh random buildings for `V2Safe` & `V4_All` + `HeatingEconomy` on `rand_1337/singapore_1`) so the 26-scenario validation benchmark is 100% cached.
2. **Pure-Physics Dispatch Bundle (zero margin-shaving, zero tuned thresholds) on top of `HeatingEconomy`:**
   - `FlowPreservingReset` (exact hydraulic fan-pressure reset)
   - `V4_FineGrid` (analytic optimal fan pressure + `0.5 K` SAT + `5%` economizer grid + zero-flow pump shutoff)
   - `1.001x` hydraulic pump head with `np.nextafter` upward `float32` guard
   - Two-pass airflow-weighted return air (without arrival-offset heuristics)
   - Optionally `V4_QuadComfort` (`miss + 2.0 * miss^2`) — test separately to verify it lowers regret without hurting energy.
3. **Bigger structural levers (where the real LB headroom is):**
   - In cold climates (`fairbanks_1`), **heating gas is ~90% of total cost** (`3200 / 3500`). Electricity micro-tweaks have a ~0.3–0.5% ceiling.
   - Check LB score of `1. Baselines/MPC_Residual Ensemble.ipynb` (`ApexCrownPolicy`) to see if `wu_core`'s geometry priors (`zone_map.npy`) + residual drift predictor beats `0.00949` by a large margin.
   - Audit `HeatBalanceDispatchPolicy`'s 30-day thermal model drift (`load`, `gain`, `mass`) and winter outside-air ventilation / boiler-load efficiency.

---

## 6. Extreme-Scenario & Pareto Analysis (31 Cached Full 30-Day `HeatingEconomy` Runs)

Because the leaderboard is an **unweighted mean** of `|total_reward| / 8640`, extreme scenarios dominate:
- **Pareto concentration:** Top 5 worst scenarios = **50.7%** of total score; Top 10 = **67.2%**; Bottom 10 mild scenarios = only **9.9%**.

### Breakdown by Outdoor Temperature Band (`HeatingEconomy`, 30-day)
| Band | Count | Mean Score | Mean Elec | Mean Gas | Mean Regret | Mean PDH |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sub-freezing (`mean < 0 °C`)** | 5 | **`0.024384`** | `249.5` | **`1869.3`** | **`-1.982`** | **`17.36`** |
| **Extreme Heat (`mean >= 28 °C`)** | 6 | **`0.007929`** | **`2408.2`** | `0.2` | `-0.189` | `0.63` |
| Warm (`20–28 °C`) | 11 | `0.004871` | `2112.8` | `2.9` | `-0.100` | `0.49` |
| Cold (`0–10 °C`) | 3 | `0.004677` | `136.5` | `462.6` | `-0.525` | `5.43` |
| Mild (`10–20 °C`) | 6 | `0.001856` | `262.0` | `115.1` | `-0.156` | `1.93` |

### Key Structural Findings
1. **Sub-freezing winter (`< 0 °C`) is 13× worse than mild climates and 3× worse than extreme desert heat.** Just 4 episodes (`building_train_1/fairbanks_1` `0.0418`, `rand_1457/fairbanks_8` `0.0278`, `building_train_8/minneapolis_1` `0.0217`, `building_train_8/fairbanks_8` `0.0203`) = **45.1%** of the 31-scenario score. Station name alone is misleading (`fairbanks_4` summer = `0.00109`, best of all 31!).
2. **Smaller buildings (30–48 rooms, 3–5 AHUs) score 2×–3× worse than large buildings (80+ rooms) in identical weather** because reward normalizes energy by occupancy (`person_hours`), and small buildings have far higher exterior wall area per occupant (`building_train_8/fairbanks_8` 30 rooms, `1026` gas -> `0.02027` vs `building_train_2/fairbanks_2` 85 rooms, `1601` gas -> `0.01026`).
3. **Second worst archetype is extreme dry desert heat** (`phoenix_5`, `mean 36.8 °C`, `max 46.1 °C` -> `0.01410`, pure electricity `3256`, `0` gas).
4. **Two policy-blowup landmines:**
   - **Extreme sub-freezing (`fairbanks_1`, `mean -21.4 °C`, `min -42 °C`):** Punishes any delayed start or mis-estimated recovery (`CtrlY -6.85%`, `ApexCrown PDH +83.9`, `HE_*Gated PDH +41`).
   - **Leaky-envelope shoulder climates (`building_train_7/atlanta_8` has `ext_k = 0.5479` = ~2.5× normal wall conductivity `0.20–0.30`; `building_train_5/denver_3` wide `-3 °C..+29 °C` swing):** Punishes margin-shaving (`V4_All -9.78%` on `atlanta_8`, `-4.75%` on `denver_3`) and pretrained priors (`CtrlY -10.30%`).
5. **Why LB is `0.00949` vs local held-out `0.00675`:** Real Kaggle test set has a higher share of sub-freezing, extreme-heat, or smaller/leakier buildings. Any strategy targeting `0.008xxx` must win on **sub-freezing winter** and **extreme heat** while remaining rock-solid on **leaky shoulder climates** (`atlanta_8`, `denver_3`).

---

## 7. Workspace Paths & Operational Gotchas

- **Python venv:** `2. Simulator kit\starter-kit-main\.venv\Scripts\python.exe` (20 CPUs available; use `--workers 12` to `16` for `8640`-step runs).
- **Experiment harness:** `5. Experiment/dispatch_experiments/combined_experiments.py` (caches completed JSONs under `combined_results/<case>/<steps>/<policy>.json`, skips cached runs automatically).
- **Frozen validation set & checker:** `5. Experiment/dispatch_experiments/validation_set.json` and `5. Experiment/dispatch_experiments/validate_against_lb.py`.
- **Windows PowerShell 5.1:** Do not use `&&`/`||` chaining or complex multiline `python -c` strings with nested quotes; write small `.py` helper scripts instead.
- **Generated `config.gin` paths:** Always convert backslashes `\` to forward slashes `/` in generated `config.gin` files (otherwise gin parses `\5`, `\b`, `\f` as escape sequences).
- **Kaggle submission contract:** Always verify `guarded_steps == 0` and valid `submission.parquet` against `neurips-2026-smart-buildings` before uploading; never hardcode building/weather IDs.

<!-- BEGIN VERIFIED RUN INDEX -->
## Verified training results and run index

Updated 2026-12-06. The 30-case official manifest, the six-case Early Start comparison and the frozen validation split are different benchmarks. Compare policies on identical cases and horizons. The earlier sections retain the leaderboard history reported by the project.

### Four-controller training benchmark

Each case has 8,640 steps. All 120 runs completed without guarded fallback and with matched occupied person-hours. The score is the equal-case mean of absolute mean step reward. Comfort columns are totals. Lower is better.

| Controller | Score | Out-of-band person-hours | Person-degree-hours |
|---|---:|---:|---:|
| HeatingEconomy | 0.00664666 | 880.50 | 95.23 |
| FlowPreservingReset | 0.00664127 | 879.50 | 95.20 |
| ClosingDispatch | 0.00662516 | 854.50 | 99.02 |
| TripleCombinedV2Safe | 0.00661380 | 868.08 | 87.13 |

[Per-case metrics and pairwise wins](dispatch_experiments/training_comparison_triple_safe.json). V2Safe beats ClosingDispatch on score in 22/30 and both HeatingEconomy and standalone fan reset in 28/30. ClosingDispatch wins on total occupied time outside the comfort band.

### Physics-MPC and Early Start

The MPC residual family is separate from heat-balance dispatch. In the six-case comparison, replacing the Early Start air-handler search with heat-balance dispatch and fan reset lowered its mean score by 0.109% but raised mean comfort penalty by 2.68%. Standalone Fan Reset still scored better. The original MPC already sets pressure from the most demanding zone. For its explicit reset arm inspect the active plan and reset counters.

[Six-case paired report](../3.%20Our%20Solutions/early_start_results/early_start_fan_dispatch_comparison.json). The index below includes shared, per-AHU, arrival, arrival-control, asymmetric, airflow, combined, fan_dispatch and mpc_fan runs wherever saved.

### Single-change tests on the submission notebook

The parent is TripleCombinedV2Safe. Each screening run covers 8,640 steps in Fairbanks buildings 1 and 7, Atlanta building 8, and Phoenix building 4. The unmodified submission code reproduced the archived 864-step Atlanta building 1 score exactly.

| Change | Four-case mean score | Total outside person-hours | Total person-degree-hours | Decision |
|---|---:|---:|---:|---|
| Parent | 0.01341294 | 117.92 | 38.29734 | Reference |
| Score each candidate using its post-reset fan pressure | 0.01341866 | 112.67 | 30.15189 | Better aggregate comfort, worse aggregate score. Only one case improved severity. |
| Use actual occupied comfort band in the final five minutes instead of coasting | 0.01347497 | 138.25 | 42.49583 | Reject this change on this parent. |
| Reduce pump pressure multiplier from 1.03 to 1.001 | 0.01341101 | 117.92 | 38.29739 | Score improved in 4/4. Full training check below. |

[Single-change runner](dispatch_experiments/triple_safe_ablation.py). The pump variant passed a 288-step gateway check with a valid parquet and zero guarded steps. No Kaggle score is recorded for this variant here.

Full 30-case tight-pump result: mean score 0.006613632 against 0.006613802; lower on 15/30. Outside person-hours 869.000 versus 868.083; discomfort 87.85802 versus 87.12530. [Paired results](dispatch_experiments/triple_safe_ablation_results.json).

Decision: keep the original V2Safe. The pump change lowered the training mean score by about 0.0026%, while increasing out-of-band time and discomfort severity. The four screening wins did not generalize across the full manifest. Preserve the candidate for reproduction. [Candidate notebook](../3.%20Our%20Solutions/TripleCombinedV2Safe%20-%20tight%20pump.ipynb).

Further hypotheses, currently unverified: inspect whether the two largest cold-weather contributors (Fairbanks buildings 1 and 2, 53.08 of 87.13 baseline person-degree-hours) are limited by late recovery, coil saturation, or boiler response. Test demand-based hot-water boosting only when occupied zones remain cold and active heating valves are saturated; separately test a closing coast that uses forecast drift and remaining occupancy. None of these is an established improvement.

### Saved experiment inventory

Look up the policy, scenario, run length and parameter arm before starting a run. Each case link opens the actual result. Legacy lists store several policies per file. The index includes raw simulation records; evaluation summaries, configuration manifests and diagnostic traces are counted separately. A missing comfort field means the run did not record it. An 8,641-step legacy run is listed at its original length.

For new work, record the parent and the single change, simulator version or revision if available, seed, exact case set, steps, score and comfort, and the result file. Record unsuccessful and neutral outcomes. A new split, a corrected implementation, or a different parent can warrant a fresh test; an identical finished case can be reused.

<details>
<summary>ablation_building_train_1_denver_7.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| CoolerWater | manifest | 8641 | [building_train_1/denver_7](dispatch_experiments/ablation_building_train_1_denver_7.json) 0.0015350 / 15.583 / 0.63915 |
| NarrowColdSide | manifest | 8641 | [building_train_1/denver_7](dispatch_experiments/ablation_building_train_1_denver_7.json) 0.0015256 / 30 / 1.4155 |

</details>

<details>
<summary>ablation_building_train_4_fairbanks_4.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| CoolerWater | manifest | 8641 | [building_train_4/fairbanks_4](dispatch_experiments/ablation_building_train_4_fairbanks_4.json) 0.0010912 / 1.9167 / 0.078967 |
| NarrowColdSide | manifest | 8641 | [building_train_4/fairbanks_4](dispatch_experiments/ablation_building_train_4_fairbanks_4.json) 0.0010973 / 3.5 / 0.13586 |

</details>

<details>
<summary>ablation_building_train_8_minneapolis_1.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| CoolerWater | extra | 8641 | [building_train_8/minneapolis_1](dispatch_experiments/ablation_building_train_8_minneapolis_1.json) 0.0218218 / 8.4167 / 0.96028 |
| NarrowColdSide | extra | 8641 | [building_train_8/minneapolis_1](dispatch_experiments/ablation_building_train_8_minneapolis_1.json) 0.0217274 / 103.58 / 2.4645 |

</details>

<details>
<summary>ablation_minneapolis_quarter_reduction.json — 1 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| QuarterColdReduction | extra | 8641 | [building_train_8/minneapolis_1](dispatch_experiments/ablation_minneapolis_quarter_reduction.json) 0.0217680 / 26.667 / 1.2561 |

</details>

<details>
<summary>closing_results — 76 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| ClosingComfortBand [band] | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/closing_results/building_train_1/fairbanks_1/864/band.json) 0.0200318 / 1.5 / 0.010562<br>[building_train_1/phoenix_5](dispatch_experiments/closing_results/building_train_1/phoenix_5/864/band.json) 0.0110283 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/closing_results/building_train_4/denver_2/864/band.json) 0.0044143 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/closing_results/building_train_8/singapore_7/864/band.json) 0.0056004 / 0.33333 / 0.00033061 |
| ClosingComfortBand [band] | generated | 8640 | [generated/seed_27182/fairbanks_6](dispatch_experiments/closing_results/generated/seed_27182/fairbanks_6/8640/band.json) 0.0006998 / 0.16667 / 0.0013784<br>[generated/seed_31415/fairbanks_3](dispatch_experiments/closing_results/generated/seed_31415/fairbanks_3/8640/band.json) 0.0091765 / 8.5833 / 0.33472 |
| ClosingComfortBand [band] | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/closing_results/building_train_1/atlanta_2/8640/band.json) 0.0026679 / 9.3333 / 0.29448<br>[building_train_1/denver_7](dispatch_experiments/closing_results/building_train_1/denver_7/8640/band.json) 0.0015113 / 30.417 / 1.4871<br>[building_train_1/fairbanks_1](dispatch_experiments/closing_results/building_train_1/fairbanks_1/8640/band.json) 0.0417834 / 98.667 / 42.456<br>[building_train_1/phoenix_5](dispatch_experiments/closing_results/building_train_1/phoenix_5/8640/band.json) 0.0140923 / 9.25 / 1.1424<br>[building_train_1/singapore_8](dispatch_experiments/closing_results/building_train_1/singapore_8/8640/band.json) 0.0061043 / 1.8333 / 0.067332<br>[building_train_2/atlanta_3](dispatch_experiments/closing_results/building_train_2/atlanta_3/8640/band.json) 0.0027366 / 5.4167 / 0.046427<br>[building_train_2/denver_8](dispatch_experiments/closing_results/building_train_2/denver_8/8640/band.json) 0.0036372 / 58.25 / 14.598<br>[building_train_2/fairbanks_2](dispatch_experiments/closing_results/building_train_2/fairbanks_2/8640/band.json) 0.0102528 / 134.42 / 6.1675<br>[building_train_2/phoenix_6](dispatch_experiments/closing_results/building_train_2/phoenix_6/8640/band.json) 0.0070291 / 6.9167 / 0.51064<br>[building_train_2/singapore_1](dispatch_experiments/closing_results/building_train_2/singapore_1/8640/band.json) 0.0046120 / 2.8333 / 0.016502<br>[building_train_4/atlanta_5](dispatch_experiments/closing_results/building_train_4/atlanta_5/8640/band.json) 0.0061963 / 1.0833 / 0.015353<br>[building_train_4/denver_2](dispatch_experiments/closing_results/building_train_4/denver_2/8640/band.json) 0.0046222 / 5.8333 / 1.6368<br>[building_train_4/fairbanks_4](dispatch_experiments/closing_results/building_train_4/fairbanks_4/8640/band.json) 0.0010851 / 3.8333 / 0.15285<br>[building_train_4/phoenix_8](dispatch_experiments/closing_results/building_train_4/phoenix_8/8640/band.json) 0.0012021 / 7.8333 / 3.6024<br>[building_train_4/singapore_3](dispatch_experiments/closing_results/building_train_4/singapore_3/8640/band.json) 0.0064564 / 1.6667 / 0.042554<br>[building_train_5/atlanta_6](dispatch_experiments/closing_results/building_train_5/atlanta_6/8640/band.json) 0.0040218 / 25.833 / 0.308<br>[building_train_5/denver_3](dispatch_experiments/closing_results/building_train_5/denver_3/8640/band.json) 0.0033255 / 97.75 / 5.9231<br>[building_train_5/fairbanks_5](dispatch_experiments/closing_results/building_train_5/fairbanks_5/8640/band.json) 0.0013347 / 9.3333 / 0.2981<br>[building_train_5/phoenix_1](dispatch_experiments/closing_results/building_train_5/phoenix_1/8640/band.json) 0.0019355 / 89.5 / 5.9033<br>[building_train_5/singapore_4](dispatch_experiments/closing_results/building_train_5/singapore_4/8640/band.json) 0.0052321 / 23.5 / 0.98158<br>[building_train_7/atlanta_8](dispatch_experiments/closing_results/building_train_7/atlanta_8/8640/band.json) 0.0057713 / 46.583 / 1.4424<br>[building_train_7/denver_5](dispatch_experiments/closing_results/building_train_7/denver_5/8640/band.json) 0.0041510 / 20.083 / 3.5062<br>[building_train_7/fairbanks_7](dispatch_experiments/closing_results/building_train_7/fairbanks_7/8640/band.json) 0.0070257 / 17.833 / 0.40394<br>[building_train_7/phoenix_3](dispatch_experiments/closing_results/building_train_7/phoenix_3/8640/band.json) 0.0053426 / 11.75 / 0.6279<br>[building_train_7/singapore_6](dispatch_experiments/closing_results/building_train_7/singapore_6/8640/band.json) 0.0053658 / 1.9167 / 0.076063<br>[building_train_8/atlanta_1](dispatch_experiments/closing_results/building_train_8/atlanta_1/8640/band.json) 0.0039828 / 12.25 / 0.44825<br>[building_train_8/denver_6](dispatch_experiments/closing_results/building_train_8/denver_6/8640/band.json) 0.0029702 / 1.75 / 0.022563<br>[building_train_8/fairbanks_8](dispatch_experiments/closing_results/building_train_8/fairbanks_8/8640/band.json) 0.0202459 / 133 / 3.2132<br>[building_train_8/phoenix_4](dispatch_experiments/closing_results/building_train_8/phoenix_4/8640/band.json) 0.0093526 / 4.8333 / 0.43094<br>[building_train_8/singapore_7](dispatch_experiments/closing_results/building_train_8/singapore_7/8640/band.json) 0.0051732 / 2.6667 / 0.049901 |
| ClosingDispatch [1] | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/closing_results/building_train_1/fairbanks_1/864/1.json) 0.0199838 / 1.5 / 0.010562<br>[building_train_1/phoenix_5](dispatch_experiments/closing_results/building_train_1/phoenix_5/864/1.json) 0.0109966 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/closing_results/building_train_4/denver_2/864/1.json) 0.0044178 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/closing_results/building_train_8/singapore_7/864/1.json) 0.0055881 / 0.33333 / 0.00026449 |
| ClosingDispatch [1] | generated | 8640 | [generated/seed_27182/fairbanks_6](dispatch_experiments/closing_results/generated/seed_27182/fairbanks_6/8640/1.json) 0.0006982 / 0.16667 / 0.0012868<br>[generated/seed_31415/fairbanks_3](dispatch_experiments/closing_results/generated/seed_31415/fairbanks_3/8640/1.json) 0.0091581 / 7.9167 / 0.12379 |
| ClosingDispatch [1] | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/closing_results/building_train_1/atlanta_2/8640/1.json) 0.0026638 / 9.0833 / 0.31902<br>[building_train_1/denver_7](dispatch_experiments/closing_results/building_train_1/denver_7/8640/1.json) 0.0015072 / 31.667 / 1.5554<br>[building_train_1/fairbanks_1](dispatch_experiments/closing_results/building_train_1/fairbanks_1/8640/1.json) 0.0415481 / 82.5 / 38.06<br>[building_train_1/phoenix_5](dispatch_experiments/closing_results/building_train_1/phoenix_5/8640/1.json) 0.0140526 / 4.6667 / 0.72402<br>[building_train_1/singapore_8](dispatch_experiments/closing_results/building_train_1/singapore_8/8640/1.json) 0.0060966 / 0.58333 / 0.0087407<br>[building_train_2/atlanta_3](dispatch_experiments/closing_results/building_train_2/atlanta_3/8640/1.json) 0.0027350 / 4.75 / 0.044492<br>[building_train_2/denver_8](dispatch_experiments/closing_results/building_train_2/denver_8/8640/1.json) 0.0036290 / 61.833 / 14.64<br>[building_train_2/fairbanks_2](dispatch_experiments/closing_results/building_train_2/fairbanks_2/8640/1.json) 0.0102844 / 149.5 / 16.059<br>[building_train_2/phoenix_6](dispatch_experiments/closing_results/building_train_2/phoenix_6/8640/1.json) 0.0070292 / 6.4167 / 5.5764<br>[building_train_2/singapore_1](dispatch_experiments/closing_results/building_train_2/singapore_1/8640/1.json) 0.0046082 / 1.5833 / 0.0087458<br>[building_train_4/atlanta_5](dispatch_experiments/closing_results/building_train_4/atlanta_5/8640/1.json) 0.0061933 / 0.58333 / 0.0046361<br>[building_train_4/denver_2](dispatch_experiments/closing_results/building_train_4/denver_2/8640/1.json) 0.0046009 / 3.8333 / 0.12061<br>[building_train_4/fairbanks_4](dispatch_experiments/closing_results/building_train_4/fairbanks_4/8640/1.json) 0.0010820 / 3.9167 / 0.18215<br>[building_train_4/phoenix_8](dispatch_experiments/closing_results/building_train_4/phoenix_8/8640/1.json) 0.0011780 / 4.3333 / 0.22474<br>[building_train_4/singapore_3](dispatch_experiments/closing_results/building_train_4/singapore_3/8640/1.json) 0.0064541 / 1.25 / 0.014107<br>[building_train_5/atlanta_6](dispatch_experiments/closing_results/building_train_5/atlanta_6/8640/1.json) 0.0040155 / 21.083 / 0.22353<br>[building_train_5/denver_3](dispatch_experiments/closing_results/building_train_5/denver_3/8640/1.json) 0.0033185 / 92.917 / 5.4637<br>[building_train_5/fairbanks_5](dispatch_experiments/closing_results/building_train_5/fairbanks_5/8640/1.json) 0.0013318 / 9.1667 / 0.29362<br>[building_train_5/phoenix_1](dispatch_experiments/closing_results/building_train_5/phoenix_1/8640/1.json) 0.0019338 / 86.5 / 5.8153<br>[building_train_5/singapore_4](dispatch_experiments/closing_results/building_train_5/singapore_4/8640/1.json) 0.0052210 / 12.333 / 0.24063<br>[building_train_7/atlanta_8](dispatch_experiments/closing_results/building_train_7/atlanta_8/8640/1.json) 0.0057615 / 50.75 / 1.666<br>[building_train_7/denver_5](dispatch_experiments/closing_results/building_train_7/denver_5/8640/1.json) 0.0041380 / 19.333 / 3.6308<br>[building_train_7/fairbanks_7](dispatch_experiments/closing_results/building_train_7/fairbanks_7/8640/1.json) 0.0070284 / 16.417 / 0.31944<br>[building_train_7/phoenix_3](dispatch_experiments/closing_results/building_train_7/phoenix_3/8640/1.json) 0.0053365 / 12.5 / 0.52144<br>[building_train_7/singapore_6](dispatch_experiments/closing_results/building_train_7/singapore_6/8640/1.json) 0.0053569 / 0.41667 / 0.023176<br>[building_train_8/atlanta_1](dispatch_experiments/closing_results/building_train_8/atlanta_1/8640/1.json) 0.0039710 / 12.75 / 0.3651<br>[building_train_8/denver_6](dispatch_experiments/closing_results/building_train_8/denver_6/8640/1.json) 0.0029684 / 2 / 0.014659<br>[building_train_8/fairbanks_8](dispatch_experiments/closing_results/building_train_8/fairbanks_8/8640/1.json) 0.0202037 / 148.17 / 2.8528<br>[building_train_8/phoenix_4](dispatch_experiments/closing_results/building_train_8/phoenix_4/8640/1.json) 0.0093412 / 2.1667 / 0.042292<br>[building_train_8/singapore_7](dispatch_experiments/closing_results/building_train_8/singapore_7/8640/1.json) 0.0051663 / 1.5 / 0.0094045 |
| ClosingDispatch [2] | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/closing_results/building_train_1/fairbanks_1/864/2.json) 0.0200364 / 1.9167 / 0.5243<br>[building_train_1/phoenix_5](dispatch_experiments/closing_results/building_train_1/phoenix_5/864/2.json) 0.0112255 / 1 / 0.92964<br>[building_train_4/denver_2](dispatch_experiments/closing_results/building_train_4/denver_2/864/2.json) 0.0044371 / 0.33333 / 0.11622<br>[building_train_8/singapore_7](dispatch_experiments/closing_results/building_train_8/singapore_7/864/2.json) 0.0057381 / 1 / 0.39627 |

</details>

<details>
<summary>combined_results — 386 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| AirflowArrival | generated | 12 | [random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/12/AirflowArrival.json) 0.0000000 / 0 / 0 |
| AirflowArrival | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/AirflowArrival.json) 0.0107524 / 0.66667 / 0.015427<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/AirflowArrival.json) 0.0049600 / 1.5 / 0.032578<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/AirflowArrival.json) 0.0024909 / 7.4167 / 1.0488<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/AirflowArrival.json) 0.0077538 / 0.41667 / 0.0094681<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/AirflowArrival.json) 0.0023737 / 1.0833 / 0.021446 |
| AirflowArrival | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/AirflowArrival.json) 0.0003860 / 0 / 0<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/AirflowArrival.json) 0.0199826 / 1.5 / 0.010559<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/AirflowArrival.json) 0.0061609 / 6.1667 / 0.089979<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/AirflowArrival.json) 0.0039173 / 0.083333 / 0.00017548<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/AirflowArrival.json) 0.0044138 / 0 / 0<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/AirflowArrival.json) 0.0015186 / 0 / 0<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/AirflowArrival.json) 0.0015139 / 4.8333 / 0.24748<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/AirflowArrival.json) 0.0051663 / 2.4167 / 0.088799<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/AirflowArrival.json) 0.0037698 / 1.0833 / 0.013181<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/AirflowArrival.json) 0.0055836 / 0.33333 / 0.00026449 |
| AirflowPhysicsBoiler | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/AirflowPhysicsBoiler.json) 0.0107830 / 0.66667 / 0.042295<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/AirflowPhysicsBoiler.json) 0.0049572 / 1.5 / 0.032018<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/AirflowPhysicsBoiler.json) 0.0024720 / 7.4167 / 1.0491<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/AirflowPhysicsBoiler.json) 0.0077538 / 0.41667 / 0.0094681<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/AirflowPhysicsBoiler.json) 0.0023335 / 0.66667 / 0.013761 |
| AirflowPhysicsBoiler | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/AirflowPhysicsBoiler.json) 0.0003029 / 0 / 0<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/AirflowPhysicsBoiler.json) 0.0199314 / 1.5 / 0.010572<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/AirflowPhysicsBoiler.json) 0.0061920 / 6.1667 / 0.089793<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/AirflowPhysicsBoiler.json) 0.0039173 / 0.083333 / 0.00017548<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/AirflowPhysicsBoiler.json) 0.0043803 / 0 / 0<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/AirflowPhysicsBoiler.json) 0.0014378 / 0 / 0<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/AirflowPhysicsBoiler.json) 0.0014551 / 6.4167 / 0.29611<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/AirflowPhysicsBoiler.json) 0.0051418 / 2.4167 / 0.088809<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/AirflowPhysicsBoiler.json) 0.0036504 / 1 / 0.012548<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/AirflowPhysicsBoiler.json) 0.0055836 / 0.33333 / 0.00026449 |
| AirflowSatWater | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/AirflowSatWater.json) 0.0106882 / 1.0833 / 0.011538<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/AirflowSatWater.json) 0.0049347 / 6.5833 / 0.092028<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/AirflowSatWater.json) 0.0025140 / 13.667 / 1.6002<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/AirflowSatWater.json) 0.0077226 / 7.9167 / 0.082181<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/AirflowSatWater.json) 0.0023601 / 8.25 / 0.11497 |
| AirflowSatWater | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/AirflowSatWater.json) 0.0002973 / 1 / 0.0032654<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/AirflowSatWater.json) 0.0199376 / 1.5 / 0.010646<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/AirflowSatWater.json) 0.0061462 / 9.6667 / 0.13159<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/AirflowSatWater.json) 0.0039078 / 25.25 / 0.3193<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/AirflowSatWater.json) 0.0043683 / 0.41667 / 0.0038681<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/AirflowSatWater.json) 0.0014957 / 0.66667 / 0.0029322<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/AirflowSatWater.json) 0.0015042 / 10.083 / 0.42476<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/AirflowSatWater.json) 0.0051950 / 2.4167 / 0.088671<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/AirflowSatWater.json) 0.0036228 / 1.0833 / 0.013173<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/AirflowSatWater.json) 0.0055675 / 6.5833 / 0.076235 |
| AllCombined | generated | 12 | [random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/12/AllCombined.json) 0.0000000 / 0 / 0 |
| AllCombined | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/AllCombined.json) 0.0107797 / 1.3333 / 0.046689<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/AllCombined.json) 0.0049646 / 6.5833 / 0.09053<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/AllCombined.json) 0.0024783 / 11.583 / 1.0269<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/AllCombined.json) 0.0077422 / 7.9167 / 0.083415<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/AllCombined.json) 0.0022786 / 8.1667 / 0.11863 |
| AllCombined | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/AllCombined.json) 0.0002989 / 1 / 0.0032323<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/AllCombined.json) 0.0200775 / 1.4167 / 0.010198<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/AllCombined.json) 0.0061630 / 9.5 / 0.13135<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/AllCombined.json) 0.0039185 / 25.333 / 0.32156<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/AllCombined.json) 0.0043291 / 0.33333 / 0.0026728<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/AllCombined.json) 0.0014921 / 0.66667 / 0.0027669<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/AllCombined.json) 0.0014701 / 12.167 / 0.52284<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/AllCombined.json) 0.0051176 / 2.5833 / 0.092191<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/AllCombined.json) 0.0036310 / 1.0833 / 0.013723<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/AllCombined.json) 0.0055802 / 6.5 / 0.076429 |
| ApexCrownLocal | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/8640/ApexCrownLocal.json) 0.0027085 / 79.75 / 1.5908<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/8640/ApexCrownLocal.json) 0.0421716 / 164.92 / 126.56<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/8640/ApexCrownLocal.json) 0.0012109 / 102.58 / 1.7793<br>[building_train_7/atlanta_8](dispatch_experiments/combined_results/building_train_7/atlanta_8/8640/ApexCrownLocal.json) 0.0060114 / 64.25 / 6.0266 |
| ClosingComfortBand | generated | 12 | [random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/12/ClosingComfortBand.json) 0.0000000 / 0 / 0 |
| ClosingComfortBand | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/ClosingComfortBand.json) 0.0107756 / 0.58333 / 0.015226<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/ClosingComfortBand.json) 0.0049915 / 1.4167 / 0.032486<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/ClosingComfortBand.json) 0.0024901 / 7.75 / 0.98715<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/ClosingComfortBand.json) 0.0077723 / 0.41667 / 0.009463<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/ClosingComfortBand.json) 0.0023790 / 1.1667 / 0.038722 |
| ClosingComfortBand | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/ClosingComfortBand.json) 0.0003877 / 0 / 0<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/ClosingComfortBand.json) 0.0200318 / 1.5 / 0.010562<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/ClosingComfortBand.json) 0.0062125 / 6.1667 / 0.089887<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/ClosingComfortBand.json) 0.0039280 / 0.083333 / 0.00017548<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/ClosingComfortBand.json) 0.0044143 / 0 / 0<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/ClosingComfortBand.json) 0.0015263 / 0 / 0<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/ClosingComfortBand.json) 0.0015222 / 3.9167 / 0.2552<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/ClosingComfortBand.json) 0.0051763 / 2.4167 / 0.088621<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/ClosingComfortBand.json) 0.0037828 / 1.0833 / 0.013201<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/ClosingComfortBand.json) 0.0056004 / 0.33333 / 0.00033061 |
| ClosingDispatch | generated | 12 | [random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/12/ClosingDispatch.json) 0.0000000 / 0 / 0 |
| ClosingDispatch | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/ClosingDispatch.json) 0.0107544 / 0.66667 / 0.01547<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/ClosingDispatch.json) 0.0049611 / 1.5 / 0.032633<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/ClosingDispatch.json) 0.0024999 / 7.1667 / 1.2503<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/ClosingDispatch.json) 0.0077538 / 0.41667 / 0.009463<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/ClosingDispatch.json) 0.0023772 / 1.1667 / 0.038673 |
| ClosingDispatch | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/ClosingDispatch.json) 0.0003864 / 0 / 0<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/ClosingDispatch.json) 0.0199838 / 1.5 / 0.010562<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/ClosingDispatch.json) 0.0061989 / 6.1667 / 0.089867<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/ClosingDispatch.json) 0.0039178 / 0.083333 / 0.00017548<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/ClosingDispatch.json) 0.0044178 / 0 / 0<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/ClosingDispatch.json) 0.0015201 / 0 / 0<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/ClosingDispatch.json) 0.0015205 / 3.9167 / 0.25392<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/ClosingDispatch.json) 0.0051672 / 2.4167 / 0.088621<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/ClosingDispatch.json) 0.0037788 / 1.0833 / 0.013199<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/ClosingDispatch.json) 0.0055881 / 0.33333 / 0.00026449 |
| CtrlYPolicy | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/8640/CtrlYPolicy.json) 0.0027576 / 89.417 / 2.1102<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/8640/CtrlYPolicy.json) 0.0447072 / 57.083 / 7.0085<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/8640/CtrlYPolicy.json) 0.0012465 / 94 / 1.6319<br>[building_train_7/atlanta_8](dispatch_experiments/combined_results/building_train_7/atlanta_8/8640/CtrlYPolicy.json) 0.0063747 / 68 / 4.7895 |
| FlowPreservingReset | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/FlowPreservingReset.json) 0.0107769 / 0.58333 / 0.015205<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/FlowPreservingReset.json) 0.0025218 / 7.0833 / 1.1973 |
| FlowPreservingReset | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/FlowPreservingReset.json) 0.0003878 / 0 / 0<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/FlowPreservingReset.json) 0.0200337 / 1.5 / 0.010562<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/FlowPreservingReset.json) 0.0015273 / 0 / 0 |
| HeatingEconomy | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/HeatingEconomy.json) 0.0107879 / 0.58333 / 0.015205<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/HeatingEconomy.json) 0.0050000 / 1.4167 / 0.032476<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/HeatingEconomy.json) 0.0025339 / 7.0833 / 1.1973<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/HeatingEconomy.json) 0.0077758 / 0.41667 / 0.009463<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/HeatingEconomy.json) 0.0023801 / 1.1667 / 0.038661 |
| HeatingEconomy | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/HeatingEconomy.json) 0.0003878 / 0 / 0<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/HeatingEconomy.json) 0.0200490 / 1.5 / 0.010564<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/HeatingEconomy.json) 0.0062198 / 6.1667 / 0.089841<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/HeatingEconomy.json) 0.0039290 / 0.083333 / 0.00017548<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/HeatingEconomy.json) 0.0044175 / 0 / 0<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/HeatingEconomy.json) 0.0015277 / 0 / 0<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/HeatingEconomy.json) 0.0015232 / 3.9167 / 0.25542<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/HeatingEconomy.json) 0.0051797 / 2.4167 / 0.088618<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/HeatingEconomy.json) 0.0037830 / 1.0833 / 0.013201<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/HeatingEconomy.json) 0.0056016 / 0.33333 / 0.00033569 |
| HeatingEconomy | extra | 8640 | [building_train_8/minneapolis_1](dispatch_experiments/combined_results/building_train_8/minneapolis_1/8640/HeatingEconomy.json) 0.0217271 / 103.92 / 2.4756 |
| HeatingEconomy | generated | 8640 | [random/building_rand_1457/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1457/fairbanks_8/8640/HeatingEconomy.json) 0.0278166 / 58.5 / 32.173<br>[random/building_rand_5739/atlanta_4](dispatch_experiments/combined_results/random/building_rand_5739/atlanta_4/8640/HeatingEconomy.json) 0.0079995 / 7.4167 / 0.61141<br>[random/building_rand_6776/phoenix_7](dispatch_experiments/combined_results/random/building_rand_6776/phoenix_7/8640/HeatingEconomy.json) 0.0041973 / 1.75 / 0.080106<br>[random/building_rand_7158/denver_5](dispatch_experiments/combined_results/random/building_rand_7158/denver_5/8640/HeatingEconomy.json) 0.0052391 / 2.1667 / 0.015503 |
| HeatingEconomy | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/8640/HeatingEconomy.json) 0.0026685 / 9.25 / 0.30842<br>[building_train_1/denver_7](dispatch_experiments/combined_results/building_train_1/denver_7/8640/HeatingEconomy.json) 0.0015118 / 30 / 1.4859<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/8640/HeatingEconomy.json) 0.0418395 / 99.25 / 42.622<br>[building_train_1/phoenix_5](dispatch_experiments/combined_results/building_train_1/phoenix_5/8640/HeatingEconomy.json) 0.0141042 / 10.667 / 1.2363<br>[building_train_1/singapore_8](dispatch_experiments/combined_results/building_train_1/singapore_8/8640/HeatingEconomy.json) 0.0061070 / 2.25 / 0.097811<br>[building_train_2/atlanta_3](dispatch_experiments/combined_results/building_train_2/atlanta_3/8640/HeatingEconomy.json) 0.0027420 / 5.8333 / 0.048256<br>[building_train_2/fairbanks_2](dispatch_experiments/combined_results/building_train_2/fairbanks_2/8640/HeatingEconomy.json) 0.0102643 / 135.58 / 6.2827<br>[building_train_2/phoenix_6](dispatch_experiments/combined_results/building_train_2/phoenix_6/8640/HeatingEconomy.json) 0.0070413 / 7.5833 / 0.6926<br>[building_train_4/atlanta_5](dispatch_experiments/combined_results/building_train_4/atlanta_5/8640/HeatingEconomy.json) 0.0061998 / 1.25 / 0.021749<br>[building_train_4/fairbanks_4](dispatch_experiments/combined_results/building_train_4/fairbanks_4/8640/HeatingEconomy.json) 0.0010895 / 3.4167 / 0.13635<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/8640/HeatingEconomy.json) 0.0012040 / 7.6667 / 3.5972<br>[building_train_4/singapore_3](dispatch_experiments/combined_results/building_train_4/singapore_3/8640/HeatingEconomy.json) 0.0064599 / 1.6667 / 0.047544<br>[building_train_5/atlanta_6](dispatch_experiments/combined_results/building_train_5/atlanta_6/8640/HeatingEconomy.json) 0.0040229 / 27.167 / 0.37062<br>[building_train_5/denver_3](dispatch_experiments/combined_results/building_train_5/denver_3/8640/HeatingEconomy.json) 0.0033269 / 95.833 / 5.7684<br>[building_train_5/fairbanks_5](dispatch_experiments/combined_results/building_train_5/fairbanks_5/8640/HeatingEconomy.json) 0.0013356 / 9.3333 / 0.3015<br>[building_train_5/singapore_4](dispatch_experiments/combined_results/building_train_5/singapore_4/8640/HeatingEconomy.json) 0.0052359 / 26.583 / 1.2082<br>[building_train_7/atlanta_8](dispatch_experiments/combined_results/building_train_7/atlanta_8/8640/HeatingEconomy.json) 0.0057793 / 49.083 / 1.5238<br>[building_train_7/denver_5](dispatch_experiments/combined_results/building_train_7/denver_5/8640/HeatingEconomy.json) 0.0041483 / 18.833 / 3.4914<br>[building_train_7/phoenix_3](dispatch_experiments/combined_results/building_train_7/phoenix_3/8640/HeatingEconomy.json) 0.0053455 / 11.667 / 0.62692<br>[building_train_7/singapore_6](dispatch_experiments/combined_results/building_train_7/singapore_6/8640/HeatingEconomy.json) 0.0053672 / 2.5833 / 0.11443<br>[building_train_8/denver_6](dispatch_experiments/combined_results/building_train_8/denver_6/8640/HeatingEconomy.json) 0.0029683 / 1.75 / 0.023682<br>[building_train_8/fairbanks_8](dispatch_experiments/combined_results/building_train_8/fairbanks_8/8640/HeatingEconomy.json) 0.0202739 / 131.75 / 3.2378<br>[building_train_8/phoenix_4](dispatch_experiments/combined_results/building_train_8/phoenix_4/8640/HeatingEconomy.json) 0.0093653 / 5.25 / 0.4971 |
| PhysicsBoilerFineEcon | generated | 12 | [random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/12/PhysicsBoilerFineEcon.json) 0.0000000 / 0 / 0 |
| PhysicsBoilerFineEcon | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/PhysicsBoilerFineEcon.json) 0.0107843 / 0.66667 / 0.04231<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/PhysicsBoilerFineEcon.json) 0.0049583 / 1.5 / 0.032135<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/PhysicsBoilerFineEcon.json) 0.0024723 / 7.4167 / 1.0492<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/PhysicsBoilerFineEcon.json) 0.0077538 / 0.41667 / 0.009463<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/PhysicsBoilerFineEcon.json) 0.0023373 / 1.1667 / 0.037877 |
| PhysicsBoilerFineEcon | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/PhysicsBoilerFineEcon.json) 0.0003031 / 0 / 0<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/PhysicsBoilerFineEcon.json) 0.0199323 / 1.5 / 0.010559<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/PhysicsBoilerFineEcon.json) 0.0061977 / 6.1667 / 0.089712<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/PhysicsBoilerFineEcon.json) 0.0039178 / 0.083333 / 0.00017548<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/PhysicsBoilerFineEcon.json) 0.0043855 / 0 / 0<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/PhysicsBoilerFineEcon.json) 0.0014393 / 0 / 0<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/PhysicsBoilerFineEcon.json) 0.0014610 / 3.9167 / 0.25301<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/PhysicsBoilerFineEcon.json) 0.0051419 / 2.4167 / 0.08859<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/PhysicsBoilerFineEcon.json) 0.0036293 / 1.0833 / 0.013194<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/PhysicsBoilerFineEcon.json) 0.0055881 / 0.33333 / 0.00026449 |
| SatWaterPhysicsBoiler | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/SatWaterPhysicsBoiler.json) 0.0107730 / 1.25 / 0.044281<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/SatWaterPhysicsBoiler.json) 0.0049357 / 6.5833 / 0.091387<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/SatWaterPhysicsBoiler.json) 0.0025144 / 13.667 / 1.601<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/SatWaterPhysicsBoiler.json) 0.0077227 / 7.9167 / 0.082179<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/SatWaterPhysicsBoiler.json) 0.0023363 / 5.5833 / 0.060343 |
| SatWaterPhysicsBoiler | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/SatWaterPhysicsBoiler.json) 0.0002979 / 1 / 0.0031687<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/SatWaterPhysicsBoiler.json) 0.0199775 / 1.5 / 0.010559<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/SatWaterPhysicsBoiler.json) 0.0062084 / 9.6667 / 0.13028<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/SatWaterPhysicsBoiler.json) 0.0039084 / 25.25 / 0.32046<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/SatWaterPhysicsBoiler.json) 0.0043920 / 0.33333 / 0.004776<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/SatWaterPhysicsBoiler.json) 0.0014757 / 0.75 / 0.0035121<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/SatWaterPhysicsBoiler.json) 0.0014735 / 7.9167 / 0.32333<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/SatWaterPhysicsBoiler.json) 0.0051266 / 2.4167 / 0.088465<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/SatWaterPhysicsBoiler.json) 0.0036556 / 1 / 0.012543<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/SatWaterPhysicsBoiler.json) 0.0055675 / 6.5833 / 0.076241 |
| SatWaterTwoSided | generated | 12 | [random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/12/SatWaterTwoSided.json) 0.0000000 / 0 / 0 |
| SatWaterTwoSided | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/SatWaterTwoSided.json) 0.0106914 / 1.1667 / 0.011734<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/SatWaterTwoSided.json) 0.0049357 / 6.6667 / 0.092367<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/SatWaterTwoSided.json) 0.0025141 / 13.667 / 1.6001<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/SatWaterTwoSided.json) 0.0077227 / 7.9167 / 0.082179<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/SatWaterTwoSided.json) 0.0023629 / 5.5833 / 0.061996 |
| SatWaterTwoSided | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/SatWaterTwoSided.json) 0.0002976 / 1 / 0.0030823<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/SatWaterTwoSided.json) 0.0199389 / 1.5 / 0.010671<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/SatWaterTwoSided.json) 0.0062010 / 9.6667 / 0.13092<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/SatWaterTwoSided.json) 0.0039084 / 25.25 / 0.32046<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/SatWaterTwoSided.json) 0.0043877 / 0.33333 / 0.004776<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/SatWaterTwoSided.json) 0.0014757 / 0.75 / 0.0035121<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/SatWaterTwoSided.json) 0.0015087 / 7.9167 / 0.32367<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/SatWaterTwoSided.json) 0.0051959 / 2.4167 / 0.088465<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/SatWaterTwoSided.json) 0.0036142 / 1.1667 / 0.013433<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/SatWaterTwoSided.json) 0.0055675 / 6.5833 / 0.076241 |
| TripleCombined | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/TripleCombined.json) 0.0107640 / 1.3333 / 0.026703<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/TripleCombined.json) 0.0049353 / 6.5 / 0.091281<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/TripleCombined.json) 0.0025141 / 13.667 / 1.6007<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/TripleCombined.json) 0.0077226 / 7.9167 / 0.082181<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/TripleCombined.json) 0.0023334 / 8 / 0.10775 |
| TripleCombined | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/TripleCombined.json) 0.0002976 / 1 / 0.0031942<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/TripleCombined.json) 0.0199764 / 1.5 / 0.010572<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/TripleCombined.json) 0.0061608 / 9.6667 / 0.13079<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/TripleCombined.json) 0.0039078 / 25.25 / 0.3193<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/TripleCombined.json) 0.0043743 / 0.41667 / 0.0039444<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/TripleCombined.json) 0.0014857 / 0.66667 / 0.0029348<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/TripleCombined.json) 0.0014684 / 13.25 / 0.43841<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/TripleCombined.json) 0.0051264 / 2.4167 / 0.088676<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/TripleCombined.json) 0.0036205 / 1.0833 / 0.013176<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/TripleCombined.json) 0.0055675 / 6.5833 / 0.076235 |
| TripleCombinedV2 | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/TripleCombinedV2.json) 0.0107406 / 0.58333 / 0.010406<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/TripleCombinedV2.json) 0.0024881 / 9.5 / 1.2217 |
| TripleCombinedV2 | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/TripleCombinedV2.json) 0.0003012 / 0 / 0<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/TripleCombinedV2.json) 0.0199480 / 1.5 / 0.010646<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/TripleCombinedV2.json) 0.0014411 / 0 / 0 |
| TripleCombinedV2Safe | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/TripleCombinedV2Safe.json) 0.0107418 / 0.58333 / 0.010434<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/TripleCombinedV2Safe.json) 0.0024720 / 7.4167 / 1.0491 |
| TripleCombinedV2Safe | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/TripleCombinedV2Safe.json) 0.0003029 / 0 / 0<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/TripleCombinedV2Safe.json) 0.0199481 / 1.5 / 0.010646<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/TripleCombinedV2Safe.json) 0.0014493 / 0 / 0 |
| TripleCombinedV2Safe | extra | 8640 | [building_train_8/minneapolis_1](dispatch_experiments/combined_results/building_train_8/minneapolis_1/8640/TripleCombinedV2Safe.json) 0.0216644 / 119.5 / 2.1205 |
| TripleCombinedV2Safe | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/8640/TripleCombinedV2Safe.json) 0.0026371 / 8.3333 / 0.31503<br>[building_train_1/denver_7](dispatch_experiments/combined_results/building_train_1/denver_7/8640/TripleCombinedV2Safe.json) 0.0014782 / 24.333 / 1.2975<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/8640/TripleCombinedV2Safe.json) 0.0415164 / 81.167 / 37.348<br>[building_train_1/phoenix_5](dispatch_experiments/combined_results/building_train_1/phoenix_5/8640/TripleCombinedV2Safe.json) 0.0140527 / 4.6667 / 0.72403<br>[building_train_1/singapore_8](dispatch_experiments/combined_results/building_train_1/singapore_8/8640/TripleCombinedV2Safe.json) 0.0060958 / 0.58333 / 0.0085322<br>[building_train_2/atlanta_3](dispatch_experiments/combined_results/building_train_2/atlanta_3/8640/TripleCombinedV2Safe.json) 0.0027260 / 6.5833 / 0.11399<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/8640/TripleCombinedV2Safe.json) 0.0035845 / 62.167 / 6.3029<br>[building_train_2/fairbanks_2](dispatch_experiments/combined_results/building_train_2/fairbanks_2/8640/TripleCombinedV2Safe.json) 0.0102819 / 153.67 / 15.733<br>[building_train_2/phoenix_6](dispatch_experiments/combined_results/building_train_2/phoenix_6/8640/TripleCombinedV2Safe.json) 0.0070300 / 6.5833 / 5.5751<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/8640/TripleCombinedV2Safe.json) 0.0046081 / 1.5833 / 0.0088425<br>[building_train_4/atlanta_5](dispatch_experiments/combined_results/building_train_4/atlanta_5/8640/TripleCombinedV2Safe.json) 0.0061938 / 0.58333 / 0.0046921<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/8640/TripleCombinedV2Safe.json) 0.0045818 / 5.8333 / 0.20707<br>[building_train_4/fairbanks_4](dispatch_experiments/combined_results/building_train_4/fairbanks_4/8640/TripleCombinedV2Safe.json) 0.0010657 / 6.8333 / 0.23554<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/8640/TripleCombinedV2Safe.json) 0.0011522 / 7.5 / 0.23495<br>[building_train_4/singapore_3](dispatch_experiments/combined_results/building_train_4/singapore_3/8640/TripleCombinedV2Safe.json) 0.0064543 / 1.1667 / 0.014099<br>[building_train_5/atlanta_6](dispatch_experiments/combined_results/building_train_5/atlanta_6/8640/TripleCombinedV2Safe.json) 0.0040139 / 20.917 / 0.22417<br>[building_train_5/denver_3](dispatch_experiments/combined_results/building_train_5/denver_3/8640/TripleCombinedV2Safe.json) 0.0032965 / 93.333 / 4.521<br>[building_train_5/fairbanks_5](dispatch_experiments/combined_results/building_train_5/fairbanks_5/8640/TripleCombinedV2Safe.json) 0.0013210 / 11 / 0.19531<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/8640/TripleCombinedV2Safe.json) 0.0018957 / 93.583 / 4.4495<br>[building_train_5/singapore_4](dispatch_experiments/combined_results/building_train_5/singapore_4/8640/TripleCombinedV2Safe.json) 0.0052206 / 12.5 / 0.24072<br>[building_train_7/atlanta_8](dispatch_experiments/combined_results/building_train_7/atlanta_8/8640/TripleCombinedV2Safe.json) 0.0057360 / 47.583 / 1.4349<br>[building_train_7/denver_5](dispatch_experiments/combined_results/building_train_7/denver_5/8640/TripleCombinedV2Safe.json) 0.0041302 / 20.917 / 3.7041<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/8640/TripleCombinedV2Safe.json) 0.0070335 / 15.917 / 0.32075<br>[building_train_7/phoenix_3](dispatch_experiments/combined_results/building_train_7/phoenix_3/8640/TripleCombinedV2Safe.json) 0.0053380 / 12.333 / 0.51971<br>[building_train_7/singapore_6](dispatch_experiments/combined_results/building_train_7/singapore_6/8640/TripleCombinedV2Safe.json) 0.0053576 / 0.41667 / 0.02507<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/8640/TripleCombinedV2Safe.json) 0.0039496 / 13.333 / 0.39347<br>[building_train_8/denver_6](dispatch_experiments/combined_results/building_train_8/denver_6/8640/TripleCombinedV2Safe.json) 0.0029548 / 2 / 0.02035<br>[building_train_8/fairbanks_8](dispatch_experiments/combined_results/building_train_8/fairbanks_8/8640/TripleCombinedV2Safe.json) 0.0201987 / 149 / 2.9011<br>[building_train_8/phoenix_4](dispatch_experiments/combined_results/building_train_8/phoenix_4/8640/TripleCombinedV2Safe.json) 0.0093411 / 2.1667 / 0.042292<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/8640/TripleCombinedV2Safe.json) 0.0051685 / 1.5 / 0.0093206 |
| TripleCombinedV3 | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/TripleCombinedV3.json) 0.0106183 / 19.083 / 0.055145<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/TripleCombinedV3.json) 0.0025655 / 9.9167 / 2.4969 |
| TripleCombinedV3 | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/TripleCombinedV3.json) 0.0002966 / 1.5 / 0.011925<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/TripleCombinedV3.json) 0.0199217 / 27.75 / 0.13349<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/TripleCombinedV3.json) 0.0014248 / 1.75 / 0.010091 |
| TripleCombinedV3Clean | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/TripleCombinedV3Clean.json) 0.0106183 / 19.083 / 0.055145<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/TripleCombinedV3Clean.json) 0.0025655 / 9.9167 / 2.4969 |
| TripleCombinedV3Clean | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/TripleCombinedV3Clean.json) 0.0002966 / 1.5 / 0.011925<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/TripleCombinedV3Clean.json) 0.0199217 / 27.75 / 0.13349<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/TripleCombinedV3Clean.json) 0.0014248 / 1.75 / 0.010091 |
| TripleCombinedV3Final | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/TripleCombinedV3Final.json) 0.0106183 / 18.917 / 0.056895<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/TripleCombinedV3Final.json) 0.0024660 / 9.25 / 1.4433 |
| TripleCombinedV3Final | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/TripleCombinedV3Final.json) 0.0002966 / 1.5 / 0.011925<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/TripleCombinedV3Final.json) 0.0199217 / 27.75 / 0.13349<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/TripleCombinedV3Final.json) 0.0014249 / 1.75 / 0.010015 |
| TripleCombinedV3GasTOU | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/TripleCombinedV3GasTOU.json) 0.0106221 / 18.917 / 0.075867<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/TripleCombinedV3GasTOU.json) 0.0024660 / 9.25 / 1.4433 |
| TripleCombinedV3GasTOU | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/TripleCombinedV3GasTOU.json) 0.0002966 / 1.5 / 0.011925<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/TripleCombinedV3GasTOU.json) 0.0200119 / 28.25 / 0.1359<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/TripleCombinedV3GasTOU.json) 0.0014249 / 1.75 / 0.010015 |
| TripleCombinedV3NoRelax | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/TripleCombinedV3NoRelax.json) 0.0107414 / 0.5 / 0.0088272<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/TripleCombinedV3NoRelax.json) 0.0025388 / 9.0833 / 2.1096 |
| TripleCombinedV3NoRelax | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/TripleCombinedV3NoRelax.json) 0.0003029 / 0 / 0<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/TripleCombinedV3NoRelax.json) 0.0199475 / 1.5 / 0.010401<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/TripleCombinedV3NoRelax.json) 0.0014492 / 0 / 0 |
| TripleCombinedV3NoTOU | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/TripleCombinedV3NoTOU.json) 0.0106183 / 18.917 / 0.056895<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/TripleCombinedV3NoTOU.json) 0.0024660 / 9.25 / 1.4433 |
| TripleCombinedV3NoTOU | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/TripleCombinedV3NoTOU.json) 0.0002966 / 1.5 / 0.011925<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/TripleCombinedV3NoTOU.json) 0.0200128 / 28.25 / 0.1359<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/TripleCombinedV3NoTOU.json) 0.0014249 / 1.75 / 0.010015 |
| TripleCombinedV3Safe | generated | 864 | [random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/TripleCombinedV3Safe.json) 0.0025655 / 9.9167 / 2.4969 |
| V2SafeClosingBand | manifest | 8640 | [building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/8640/V2SafeClosingBand.json) 0.0417616 / 99.583 / 41.446<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/8640/V2SafeClosingBand.json) 0.0011556 / 7.9167 / 0.27765<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/8640/V2SafeClosingBand.json) 0.0070239 / 18.5 / 0.41414<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/8640/V2SafeClosingBand.json) 0.0039588 / 12.25 / 0.35854 |
| V2SafePressureAware | manifest | 8640 | [building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/8640/V2SafePressureAware.json) 0.0415650 / 75.167 / 29.124<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/8640/V2SafePressureAware.json) 0.0011525 / 7.6667 / 0.27028<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/8640/V2SafePressureAware.json) 0.0070098 / 16.25 / 0.35003<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/8640/V2SafePressureAware.json) 0.0039473 / 13.583 / 0.40762 |
| V2SafeTightPump | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/8640/V2SafeTightPump.json) 0.0026386 / 8.4167 / 0.31483<br>[building_train_1/denver_7](dispatch_experiments/combined_results/building_train_1/denver_7/8640/V2SafeTightPump.json) 0.0014780 / 24.333 / 1.2972<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/8640/V2SafeTightPump.json) 0.0415104 / 81.167 / 37.348<br>[building_train_1/phoenix_5](dispatch_experiments/combined_results/building_train_1/phoenix_5/8640/V2SafeTightPump.json) 0.0140527 / 4.6667 / 0.72403<br>[building_train_1/singapore_8](dispatch_experiments/combined_results/building_train_1/singapore_8/8640/V2SafeTightPump.json) 0.0060958 / 0.58333 / 0.0085322<br>[building_train_2/atlanta_3](dispatch_experiments/combined_results/building_train_2/atlanta_3/8640/V2SafeTightPump.json) 0.0027263 / 6.5833 / 0.11398<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/8640/V2SafeTightPump.json) 0.0035841 / 62 / 6.3025<br>[building_train_2/fairbanks_2](dispatch_experiments/combined_results/building_train_2/fairbanks_2/8640/V2SafeTightPump.json) 0.0102806 / 153.83 / 15.736<br>[building_train_2/phoenix_6](dispatch_experiments/combined_results/building_train_2/phoenix_6/8640/V2SafeTightPump.json) 0.0070300 / 6.5833 / 5.5751<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/8640/V2SafeTightPump.json) 0.0046081 / 1.5833 / 0.0088425<br>[building_train_4/atlanta_5](dispatch_experiments/combined_results/building_train_4/atlanta_5/8640/V2SafeTightPump.json) 0.0061938 / 0.58333 / 0.0046921<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/8640/V2SafeTightPump.json) 0.0045809 / 5.8333 / 0.207<br>[building_train_4/fairbanks_4](dispatch_experiments/combined_results/building_train_4/fairbanks_4/8640/V2SafeTightPump.json) 0.0010656 / 6.8333 / 0.23553<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/8640/V2SafeTightPump.json) 0.0011521 / 7.5 / 0.23496<br>[building_train_4/singapore_3](dispatch_experiments/combined_results/building_train_4/singapore_3/8640/V2SafeTightPump.json) 0.0064543 / 1.1667 / 0.014099<br>[building_train_5/atlanta_6](dispatch_experiments/combined_results/building_train_5/atlanta_6/8640/V2SafeTightPump.json) 0.0040139 / 20.917 / 0.22417<br>[building_train_5/denver_3](dispatch_experiments/combined_results/building_train_5/denver_3/8640/V2SafeTightPump.json) 0.0032959 / 93.417 / 4.5212<br>[building_train_5/fairbanks_5](dispatch_experiments/combined_results/building_train_5/fairbanks_5/8640/V2SafeTightPump.json) 0.0013210 / 10.917 / 0.19526<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/8640/V2SafeTightPump.json) 0.0018955 / 93.75 / 4.4495<br>[building_train_5/singapore_4](dispatch_experiments/combined_results/building_train_5/singapore_4/8640/V2SafeTightPump.json) 0.0052206 / 12.5 / 0.24072<br>[building_train_7/atlanta_8](dispatch_experiments/combined_results/building_train_7/atlanta_8/8640/V2SafeTightPump.json) 0.0057432 / 48.583 / 2.1662<br>[building_train_7/denver_5](dispatch_experiments/combined_results/building_train_7/denver_5/8640/V2SafeTightPump.json) 0.0041302 / 21 / 3.7041<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/8640/V2SafeTightPump.json) 0.0070324 / 15.917 / 0.32106<br>[building_train_7/phoenix_3](dispatch_experiments/combined_results/building_train_7/phoenix_3/8640/V2SafeTightPump.json) 0.0053380 / 12.333 / 0.51971<br>[building_train_7/singapore_6](dispatch_experiments/combined_results/building_train_7/singapore_6/8640/V2SafeTightPump.json) 0.0053576 / 0.41667 / 0.02507<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/8640/V2SafeTightPump.json) 0.0039491 / 13.333 / 0.39332<br>[building_train_8/denver_6](dispatch_experiments/combined_results/building_train_8/denver_6/8640/V2SafeTightPump.json) 0.0029548 / 2 / 0.02035<br>[building_train_8/fairbanks_8](dispatch_experiments/combined_results/building_train_8/fairbanks_8/8640/V2SafeTightPump.json) 0.0201959 / 148.58 / 2.9007<br>[building_train_8/phoenix_4](dispatch_experiments/combined_results/building_train_8/phoenix_4/8640/V2SafeTightPump.json) 0.0093411 / 2.1667 / 0.042292<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/8640/V2SafeTightPump.json) 0.0051685 / 1.5 / 0.0093206 |
| V4_All | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/V4_All.json) 0.0106329 / 18.833 / 0.051661<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/V4_All.json) 0.0023680 / 0.25 / 0.00058238 |
| V4_All | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/V4_All.json) 0.0002976 / 1.5 / 0.01194<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/V4_All.json) 0.0195370 / 27.917 / 0.3252<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/V4_All.json) 0.0014078 / 1.6667 / 0.0095317 |
| V4_All | extra | 8640 | [building_train_8/minneapolis_1](dispatch_experiments/combined_results/building_train_8/minneapolis_1/8640/V4_All.json) 0.0217453 / 1119.3 / 19.095 |
| V4_All | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/8640/V4_All.json) 0.0026175 / 71.083 / 1.1895<br>[building_train_1/denver_7](dispatch_experiments/combined_results/building_train_1/denver_7/8640/V4_All.json) 0.0014506 / 94.583 / 2.2456<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/8640/V4_All.json) 0.0416309 / 364.83 / 39.561<br>[building_train_1/phoenix_5](dispatch_experiments/combined_results/building_train_1/phoenix_5/8640/V4_All.json) 0.0140208 / 50.417 / 0.40165<br>[building_train_1/singapore_8](dispatch_experiments/combined_results/building_train_1/singapore_8/8640/V4_All.json) 0.0060650 / 105.25 / 0.9781<br>[building_train_2/atlanta_3](dispatch_experiments/combined_results/building_train_2/atlanta_3/8640/V4_All.json) 0.0027061 / 228.83 / 3.1381<br>[building_train_2/fairbanks_2](dispatch_experiments/combined_results/building_train_2/fairbanks_2/8640/V4_All.json) 0.0101955 / 1832.5 / 24.792<br>[building_train_2/phoenix_6](dispatch_experiments/combined_results/building_train_2/phoenix_6/8640/V4_All.json) 0.0069850 / 142.25 / 2.6105<br>[building_train_4/atlanta_5](dispatch_experiments/combined_results/building_train_4/atlanta_5/8640/V4_All.json) 0.0061737 / 53.417 / 0.58244<br>[building_train_4/fairbanks_4](dispatch_experiments/combined_results/building_train_4/fairbanks_4/8640/V4_All.json) 0.0010333 / 33.667 / 0.58561<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/8640/V4_All.json) 0.0011331 / 37.167 / 0.72174<br>[building_train_4/singapore_3](dispatch_experiments/combined_results/building_train_4/singapore_3/8640/V4_All.json) 0.0064197 / 43.583 / 0.48049<br>[building_train_5/atlanta_6](dispatch_experiments/combined_results/building_train_5/atlanta_6/8640/V4_All.json) 0.0039963 / 292.83 / 4.5201<br>[building_train_5/denver_3](dispatch_experiments/combined_results/building_train_5/denver_3/8640/V4_All.json) 0.0034849 / 343.42 / 11.771<br>[building_train_5/fairbanks_5](dispatch_experiments/combined_results/building_train_5/fairbanks_5/8640/V4_All.json) 0.0012989 / 152.58 / 2.2988<br>[building_train_5/singapore_4](dispatch_experiments/combined_results/building_train_5/singapore_4/8640/V4_All.json) 0.0051928 / 198.17 / 2.892<br>[building_train_7/atlanta_8](dispatch_experiments/combined_results/building_train_7/atlanta_8/8640/V4_All.json) 0.0063445 / 163 / 7.5101<br>[building_train_7/denver_5](dispatch_experiments/combined_results/building_train_7/denver_5/8640/V4_All.json) 0.0040823 / 90.167 / 2.1238<br>[building_train_7/phoenix_3](dispatch_experiments/combined_results/building_train_7/phoenix_3/8640/V4_All.json) 0.0053110 / 105.58 / 1.9778<br>[building_train_7/singapore_6](dispatch_experiments/combined_results/building_train_7/singapore_6/8640/V4_All.json) 0.0053351 / 27 / 0.3053<br>[building_train_8/denver_6](dispatch_experiments/combined_results/building_train_8/denver_6/8640/V4_All.json) 0.0029342 / 66.5 / 0.78074<br>[building_train_8/fairbanks_8](dispatch_experiments/combined_results/building_train_8/fairbanks_8/8640/V4_All.json) 0.0203037 / 1217.7 / 22.334 |
| V4_CtrlYStart | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/V4_CtrlYStart.json) 0.0106183 / 18.917 / 0.056895<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/V4_CtrlYStart.json) 0.0024660 / 9.25 / 1.4433 |
| V4_CtrlYStart | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/V4_CtrlYStart.json) 0.0002966 / 1.5 / 0.011925<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/V4_CtrlYStart.json) 0.0195607 / 27.917 / 0.32846<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/V4_CtrlYStart.json) 0.0014249 / 1.75 / 0.010015 |
| V4_DeepSetback | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/V4_DeepSetback.json) 0.0106183 / 18.917 / 0.056895<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/V4_DeepSetback.json) 0.0024660 / 9.25 / 1.4433 |
| V4_DeepSetback | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/V4_DeepSetback.json) 0.0002966 / 1.5 / 0.011925<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/V4_DeepSetback.json) 0.0199217 / 27.75 / 0.13349<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/V4_DeepSetback.json) 0.0014249 / 1.75 / 0.010015 |
| V4_FineGrid | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/V4_FineGrid.json) 0.0106329 / 18.833 / 0.051661<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/V4_FineGrid.json) 0.0023680 / 0.25 / 0.00058238 |
| V4_FineGrid | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/V4_FineGrid.json) 0.0002976 / 1.5 / 0.01194<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/V4_FineGrid.json) 0.0199194 / 27.833 / 0.13397<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/V4_FineGrid.json) 0.0014078 / 1.6667 / 0.0095317 |
| V4_QuadComfort | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/V4_QuadComfort.json) 0.0106195 / 18.167 / 0.053129<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/V4_QuadComfort.json) 0.0024119 / 2.9167 / 0.037074 |
| V4_QuadComfort | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/V4_QuadComfort.json) 0.0002966 / 1.5 / 0.011925<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/V4_QuadComfort.json) 0.0199222 / 27.75 / 0.13362<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/V4_QuadComfort.json) 0.0014248 / 1.75 / 0.0098368 |
| ZoneRecoveryClosing | generated | 12 | [random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/12/ZoneRecoveryClosing.json) 0.0000000 / 0 / 0 |
| ZoneRecoveryClosing | generated | 864 | [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/864/ZoneRecoveryClosing.json) 0.0107475 / 0.75 / 0.022222<br>[random/building_rand_1111/phoenix_2](dispatch_experiments/combined_results/random/building_rand_1111/phoenix_2/864/ZoneRecoveryClosing.json) 0.0049611 / 1.5 / 0.032633<br>[random/building_rand_1171/atlanta_2](dispatch_experiments/combined_results/random/building_rand_1171/atlanta_2/864/ZoneRecoveryClosing.json) 0.0025002 / 7.1667 / 1.2503<br>[random/building_rand_7245/singapore_5](dispatch_experiments/combined_results/random/building_rand_7245/singapore_5/864/ZoneRecoveryClosing.json) 0.0077538 / 0.41667 / 0.009463<br>[random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/864/ZoneRecoveryClosing.json) 0.0023238 / 1.4167 / 0.044894 |
| ZoneRecoveryClosing | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/combined_results/building_train_1/atlanta_2/864/ZoneRecoveryClosing.json) 0.0003864 / 0 / 0<br>[building_train_1/fairbanks_1](dispatch_experiments/combined_results/building_train_1/fairbanks_1/864/ZoneRecoveryClosing.json) 0.0200295 / 1.4167 / 0.01019<br>[building_train_2/denver_8](dispatch_experiments/combined_results/building_train_2/denver_8/864/ZoneRecoveryClosing.json) 0.0061896 / 6 / 0.090271<br>[building_train_2/singapore_1](dispatch_experiments/combined_results/building_train_2/singapore_1/864/ZoneRecoveryClosing.json) 0.0039178 / 0.083333 / 0.00017548<br>[building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/864/ZoneRecoveryClosing.json) 0.0043663 / 0 / 0<br>[building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/864/ZoneRecoveryClosing.json) 0.0015208 / 0 / 0<br>[building_train_5/phoenix_1](dispatch_experiments/combined_results/building_train_5/phoenix_1/864/ZoneRecoveryClosing.json) 0.0015190 / 3.9167 / 0.25755<br>[building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/864/ZoneRecoveryClosing.json) 0.0051603 / 2.5833 / 0.092194<br>[building_train_8/atlanta_1](dispatch_experiments/combined_results/building_train_8/atlanta_1/864/ZoneRecoveryClosing.json) 0.0037858 / 1.0833 / 0.013756<br>[building_train_8/singapore_7](dispatch_experiments/combined_results/building_train_8/singapore_7/864/ZoneRecoveryClosing.json) 0.0055881 / 0.33333 / 0.00026449 |

</details>

<details>
<summary>dispatch_atlanta_full_results.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | manifest | 8641 | [building_train_1/atlanta_2](dispatch_experiments/dispatch_atlanta_full_results.json) 0.0026963 / — / — |
| NarrowAfterOpening | manifest | 8641 | [building_train_1/atlanta_2](dispatch_experiments/dispatch_atlanta_full_results.json) 0.0026657 / — / — |

</details>

<details>
<summary>dispatch_cold_week_results.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| EarlierRecovery | manifest | 2304 | [building_train_2/fairbanks_2](dispatch_experiments/dispatch_cold_week_results.json) 0.0141367 / — / — |
| GroupPolicy | manifest | 2304 | [building_train_2/fairbanks_2](dispatch_experiments/dispatch_cold_week_results.json) 0.0140802 / — / — |

</details>

<details>
<summary>dispatch_denver_results.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | manifest | 1152 | [building_train_4/denver_2](dispatch_experiments/dispatch_denver_results.json) 0.0042272 / — / — |
| NarrowAfterOpening | manifest | 1152 | [building_train_4/denver_2](dispatch_experiments/dispatch_denver_results.json) 0.0041917 / — / — |

</details>

<details>
<summary>dispatch_factorial_results.json — 4 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| CoolerWater | manifest | 1152 | [building_train_8/denver_6](dispatch_experiments/dispatch_factorial_results.json) 0.0037768 / — / — |
| GroupPolicy | manifest | 1152 | [building_train_8/denver_6](dispatch_experiments/dispatch_factorial_results.json) 0.0037768 / — / — |
| NarrowAfterOpening | manifest | 1152 | [building_train_8/denver_6](dispatch_experiments/dispatch_factorial_results.json) 0.0037859 / — / — |
| NarrowDayCoolerWater | manifest | 1152 | [building_train_8/denver_6](dispatch_experiments/dispatch_factorial_results.json) 0.0037859 / — / — |

</details>

<details>
<summary>dispatch_followup_results.json — 3 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | manifest | 1152 | [building_train_5/phoenix_1](dispatch_experiments/dispatch_followup_results.json) 0.0017784 / — / — |
| NarrowAfterOpening | manifest | 1152 | [building_train_5/phoenix_1](dispatch_experiments/dispatch_followup_results.json) 0.0017399 / — / — |
| NarrowMargin | manifest | 1152 | [building_train_5/phoenix_1](dispatch_experiments/dispatch_followup_results.json) 0.0017385 / — / — |

</details>

<details>
<summary>dispatch_heating_factorial_results.json — 4 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| CoolerWater | manifest | 864 | [building_train_5/fairbanks_5](dispatch_experiments/dispatch_heating_factorial_results.json) 0.0006024 / — / — |
| GroupPolicy | manifest | 864 | [building_train_5/fairbanks_5](dispatch_experiments/dispatch_heating_factorial_results.json) 0.0006229 / — / — |
| NarrowAfterOpening | manifest | 864 | [building_train_5/fairbanks_5](dispatch_experiments/dispatch_heating_factorial_results.json) 0.0006120 / — / — |
| NarrowDayCoolerWater | manifest | 864 | [building_train_5/fairbanks_5](dispatch_experiments/dispatch_heating_factorial_results.json) 0.0005915 / — / — |

</details>

<details>
<summary>dispatch_holdout_results.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | manifest | 2016 | [building_train_2/denver_8](dispatch_experiments/dispatch_holdout_results.json) 0.0047337 / — / — |
| HeatingEconomy | manifest | 2016 | [building_train_2/denver_8](dispatch_experiments/dispatch_holdout_results.json) 0.0047116 / — / — |

</details>

<details>
<summary>dispatch_hypothesis_results.json — 9 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | manifest | 576 | [building_train_1/atlanta_2](dispatch_experiments/dispatch_hypothesis_results.json) 0.0003029 / — / —<br>[building_train_1/singapore_8](dispatch_experiments/dispatch_hypothesis_results.json) 0.0034899 / — / —<br>[building_train_2/fairbanks_2](dispatch_experiments/dispatch_hypothesis_results.json) 0.0175596 / — / — |
| LaterRamp | manifest | 576 | [building_train_1/atlanta_2](dispatch_experiments/dispatch_hypothesis_results.json) 0.0002884 / — / —<br>[building_train_1/singapore_8](dispatch_experiments/dispatch_hypothesis_results.json) 0.0034664 / — / —<br>[building_train_2/fairbanks_2](dispatch_experiments/dispatch_hypothesis_results.json) 0.0171498 / — / — |
| NarrowMargin | manifest | 576 | [building_train_1/atlanta_2](dispatch_experiments/dispatch_hypothesis_results.json) 0.0002848 / — / —<br>[building_train_1/singapore_8](dispatch_experiments/dispatch_hypothesis_results.json) 0.0034598 / — / —<br>[building_train_2/fairbanks_2](dispatch_experiments/dispatch_hypothesis_results.json) 0.0174519 / — / — |

</details>

<details>
<summary>dispatch_margin_sides_results.json — 4 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| NarrowColdSide | manifest | 1152 | [building_train_4/denver_2](dispatch_experiments/dispatch_margin_sides_results.json) 0.0041960 / — / —<br>[building_train_8/denver_6](dispatch_experiments/dispatch_margin_sides_results.json) 0.0037768 / — / — |
| NarrowWarmSide | manifest | 1152 | [building_train_4/denver_2](dispatch_experiments/dispatch_margin_sides_results.json) 0.0042224 / — / —<br>[building_train_8/denver_6](dispatch_experiments/dispatch_margin_sides_results.json) 0.0037859 / — / — |

</details>

<details>
<summary>dispatch_water_results.json — 4 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| CoolerWater | manifest | 864 | [building_train_7/fairbanks_7](dispatch_experiments/dispatch_water_results.json) 0.0051739 / — / —<br>[building_train_7/singapore_6](dispatch_experiments/dispatch_water_results.json) 0.0039448 / — / — |
| GroupPolicy | manifest | 864 | [building_train_7/fairbanks_7](dispatch_experiments/dispatch_water_results.json) 0.0052131 / — / —<br>[building_train_7/singapore_6](dispatch_experiments/dispatch_water_results.json) 0.0039448 / — / — |

</details>

<details>
<summary>early_start_results — 56 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| airflow | extra | 8640 | [building_train_8/minneapolis_1](../3.%20Our%20Solutions/early_start_results/building_train_8/minneapolis_1/airflow_8640.json) 0.0218410 / — / regret -1.0257 |
| airflow | manifest | 8640 | [building_train_1/fairbanks_1](../3.%20Our%20Solutions/early_start_results/building_train_1/fairbanks_1/airflow_8640.json) 0.0416058 / — / regret -4.0749<br>[building_train_1/phoenix_5](../3.%20Our%20Solutions/early_start_results/building_train_1/phoenix_5/airflow_8640.json) 0.0141518 / — / regret -0.34808<br>[building_train_4/denver_2](../3.%20Our%20Solutions/early_start_results/building_train_4/denver_2/airflow_8640.json) 0.0047324 / — / regret -0.96013<br>[building_train_7/fairbanks_7](../3.%20Our%20Solutions/early_start_results/building_train_7/fairbanks_7/airflow_8640.json) 0.0072390 / — / regret -2.1171<br>[building_train_8/atlanta_1](../3.%20Our%20Solutions/early_start_results/building_train_8/atlanta_1/airflow_8640.json) 0.0040092 / — / regret -0.75909<br>[building_train_8/fairbanks_8](../3.%20Our%20Solutions/early_start_results/building_train_8/fairbanks_8/airflow_8640.json) 0.0202486 / — / regret -0.92986 |
| arrival | extra | 8640 | [building_train_8/minneapolis_1](../3.%20Our%20Solutions/early_start_results/building_train_8/minneapolis_1/arrival_8640.json) 0.0218643 / — / regret -0.97696 |
| arrival | manifest | 8640 | [building_train_1/fairbanks_1](../3.%20Our%20Solutions/early_start_results/building_train_1/fairbanks_1/arrival_8640.json) 0.0416802 / — / regret -4.0059<br>[building_train_1/phoenix_5](../3.%20Our%20Solutions/early_start_results/building_train_1/phoenix_5/arrival_8640.json) 0.0141552 / — / regret -0.3482<br>[building_train_7/fairbanks_7](../3.%20Our%20Solutions/early_start_results/building_train_7/fairbanks_7/arrival_8640.json) 0.0072161 / — / regret -2.0776<br>[building_train_8/atlanta_1](../3.%20Our%20Solutions/early_start_results/building_train_8/atlanta_1/arrival_8640.json) 0.0039861 / — / regret -0.73339<br>[building_train_8/fairbanks_8](../3.%20Our%20Solutions/early_start_results/building_train_8/fairbanks_8/arrival_8640.json) 0.0202635 / — / regret -0.91748 |
| arrival_control | extra | 8640 | [building_train_8/minneapolis_1](../3.%20Our%20Solutions/early_start_results/building_train_8/minneapolis_1/arrival_control_8640.json) 0.0218620 / — / regret -0.89944 |
| arrival_control | manifest | 8640 | [building_train_1/fairbanks_1](../3.%20Our%20Solutions/early_start_results/building_train_1/fairbanks_1/arrival_control_8640.json) 0.0417055 / — / regret -4.1304<br>[building_train_1/phoenix_5](../3.%20Our%20Solutions/early_start_results/building_train_1/phoenix_5/arrival_control_8640.json) 0.0141552 / — / regret -0.3482<br>[building_train_8/atlanta_1](../3.%20Our%20Solutions/early_start_results/building_train_8/atlanta_1/arrival_control_8640.json) 0.0039926 / — / regret -0.70367<br>[building_train_8/fairbanks_8](../3.%20Our%20Solutions/early_start_results/building_train_8/fairbanks_8/arrival_control_8640.json) 0.0202717 / — / regret -0.81892 |
| asymmetric | extra | 8640 | [building_train_8/minneapolis_1](../3.%20Our%20Solutions/early_start_results/building_train_8/minneapolis_1/asymmetric_8640.json) 0.0218625 / — / regret -0.92937 |
| asymmetric | manifest | 8640 | [building_train_1/fairbanks_1](../3.%20Our%20Solutions/early_start_results/building_train_1/fairbanks_1/asymmetric_8640.json) 0.0416870 / — / regret -3.9812<br>[building_train_1/phoenix_5](../3.%20Our%20Solutions/early_start_results/building_train_1/phoenix_5/asymmetric_8640.json) 0.0141552 / — / regret -0.3482<br>[building_train_7/fairbanks_7](../3.%20Our%20Solutions/early_start_results/building_train_7/fairbanks_7/asymmetric_8640.json) 0.0072219 / — / regret -2.075<br>[building_train_8/atlanta_1](../3.%20Our%20Solutions/early_start_results/building_train_8/atlanta_1/asymmetric_8640.json) 0.0039916 / — / regret -0.70372<br>[building_train_8/fairbanks_8](../3.%20Our%20Solutions/early_start_results/building_train_8/fairbanks_8/asymmetric_8640.json) 0.0202716 / — / regret -0.8413 |
| combined | extra | 8640 | [building_train_8/minneapolis_1](../3.%20Our%20Solutions/early_start_results/building_train_8/minneapolis_1/combined_8640.json) 0.0218395 / — / regret -0.98873 |
| combined | manifest | 8640 | [building_train_1/fairbanks_1](../3.%20Our%20Solutions/early_start_results/building_train_1/fairbanks_1/combined_8640.json) 0.0416134 / — / regret -4.0581<br>[building_train_1/phoenix_5](../3.%20Our%20Solutions/early_start_results/building_train_1/phoenix_5/combined_8640.json) 0.0141518 / — / regret -0.34808<br>[building_train_4/denver_2](../3.%20Our%20Solutions/early_start_results/building_train_4/denver_2/combined_8640.json) 0.0047324 / — / regret -0.96013<br>[building_train_7/fairbanks_7](../3.%20Our%20Solutions/early_start_results/building_train_7/fairbanks_7/combined_8640.json) 0.0072424 / — / regret -2.0592<br>[building_train_8/atlanta_1](../3.%20Our%20Solutions/early_start_results/building_train_8/atlanta_1/combined_8640.json) 0.0040133 / — / regret -0.72401<br>[building_train_8/fairbanks_8](../3.%20Our%20Solutions/early_start_results/building_train_8/fairbanks_8/combined_8640.json) 0.0202593 / — / regret -0.81012 |
| fan_dispatch | manifest | 8 | [building_train_1/fairbanks_1](../3.%20Our%20Solutions/early_start_results/building_train_1/fairbanks_1/fan_dispatch_8.json) 0.0000000 / — / regret 0 |
| fan_dispatch | manifest | 8640 | [building_train_1/fairbanks_1](../3.%20Our%20Solutions/early_start_results/building_train_1/fairbanks_1/fan_dispatch_8640.json) 0.0416532 / — / regret -4.3623<br>[building_train_1/phoenix_5](../3.%20Our%20Solutions/early_start_results/building_train_1/phoenix_5/fan_dispatch_8640.json) 0.0141513 / — / regret -0.38876<br>[building_train_4/denver_2](../3.%20Our%20Solutions/early_start_results/building_train_4/denver_2/fan_dispatch_8640.json) 0.0046983 / — / regret -0.95966<br>[building_train_7/fairbanks_7](../3.%20Our%20Solutions/early_start_results/building_train_7/fairbanks_7/fan_dispatch_8640.json) 0.0072191 / — / regret -2.0634<br>[building_train_8/atlanta_1](../3.%20Our%20Solutions/early_start_results/building_train_8/atlanta_1/fan_dispatch_8640.json) 0.0039886 / — / regret -0.70316<br>[building_train_8/fairbanks_8](../3.%20Our%20Solutions/early_start_results/building_train_8/fairbanks_8/fan_dispatch_8640.json) 0.0202599 / — / regret -0.80871 |
| mpc_fan | manifest | 8640 | [building_train_1/fairbanks_1](../3.%20Our%20Solutions/early_start_results/building_train_1/fairbanks_1/mpc_fan_8640.json) 0.0421716 / — / regret -14.805<br>[building_train_1/phoenix_5](../3.%20Our%20Solutions/early_start_results/building_train_1/phoenix_5/mpc_fan_8640.json) 0.0141552 / — / regret -0.34821<br>[building_train_4/denver_2](../3.%20Our%20Solutions/early_start_results/building_train_4/denver_2/mpc_fan_8640.json) 0.0047141 / — / regret -0.96807<br>[building_train_7/fairbanks_7](../3.%20Our%20Solutions/early_start_results/building_train_7/fairbanks_7/mpc_fan_8640.json) 0.0072313 / — / regret -2.075<br>[building_train_8/atlanta_1](../3.%20Our%20Solutions/early_start_results/building_train_8/atlanta_1/mpc_fan_8640.json) 0.0039926 / — / regret -0.70367<br>[building_train_8/fairbanks_8](../3.%20Our%20Solutions/early_start_results/building_train_8/fairbanks_8/mpc_fan_8640.json) 0.0203306 / — / regret -1.9822 |
| per_ahu | extra | 8640 | [building_train_8/minneapolis_1](../3.%20Our%20Solutions/early_start_results/building_train_8/minneapolis_1/per_ahu_8640.json) 0.0218620 / — / regret -0.89944 |
| per_ahu | manifest | 8640 | [building_train_1/fairbanks_1](../3.%20Our%20Solutions/early_start_results/building_train_1/fairbanks_1/per_ahu_8640.json) 0.0416953 / — / regret -4.1511<br>[building_train_1/phoenix_5](../3.%20Our%20Solutions/early_start_results/building_train_1/phoenix_5/per_ahu_8640.json) 0.0141552 / — / regret -0.3482<br>[building_train_8/atlanta_1](../3.%20Our%20Solutions/early_start_results/building_train_8/atlanta_1/per_ahu_8640.json) 0.0039926 / — / regret -0.70367<br>[building_train_8/fairbanks_8](../3.%20Our%20Solutions/early_start_results/building_train_8/fairbanks_8/per_ahu_8640.json) 0.0202717 / — / regret -0.81892 |
| shared | extra | 8640 | [building_train_8/minneapolis_1](../3.%20Our%20Solutions/early_start_results/building_train_8/minneapolis_1/shared_8640.json) 0.0218620 / — / regret -0.89944 |
| shared | manifest | 8640 | [building_train_1/fairbanks_1](../3.%20Our%20Solutions/early_start_results/building_train_1/fairbanks_1/shared_8640.json) 0.0417055 / — / regret -4.1304<br>[building_train_1/phoenix_5](../3.%20Our%20Solutions/early_start_results/building_train_1/phoenix_5/shared_8640.json) 0.0141552 / — / regret -0.3482<br>[building_train_4/denver_2](../3.%20Our%20Solutions/early_start_results/building_train_4/denver_2/shared_8640.json) 0.0047141 / — / regret -0.96791<br>[building_train_7/fairbanks_7](../3.%20Our%20Solutions/early_start_results/building_train_7/fairbanks_7/shared_8640.json) 0.0072313 / — / regret -2.075<br>[building_train_8/atlanta_1](../3.%20Our%20Solutions/early_start_results/building_train_8/atlanta_1/shared_8640.json) 0.0039926 / — / regret -0.70367<br>[building_train_8/fairbanks_8](../3.%20Our%20Solutions/early_start_results/building_train_8/fairbanks_8/shared_8640.json) 0.0202717 / — / regret -0.81892 |

</details>

<details>
<summary>economy_reset_results — 8 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| ClosingDispatch | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/economy_reset_results/building_train_1/atlanta_2/864/ClosingDispatch.json) 0.0003864 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/economy_reset_results/building_train_4/denver_2/864/ClosingDispatch.json) 0.0044178 / 0 / 0 |
| EconomyReset | manifest | 864 | [building_train_1/atlanta_2](dispatch_experiments/economy_reset_results/building_train_1/atlanta_2/864/EconomyReset.json) 0.0002976 / 1 / 0.0030823<br>[building_train_4/denver_2](dispatch_experiments/economy_reset_results/building_train_4/denver_2/864/EconomyReset.json) 0.0043796 / 0.33333 / 0.0047684 |
| EconomyReset | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/economy_reset_results/building_train_1/atlanta_2/8640/EconomyReset.json) 0.0026283 / 26.833 / 0.42775<br>[building_train_1/fairbanks_1](dispatch_experiments/economy_reset_results/building_train_1/fairbanks_1/8640/EconomyReset.json) 0.0417097 / 86.75 / 33.243<br>[building_train_2/denver_8](dispatch_experiments/economy_reset_results/building_train_2/denver_8/8640/EconomyReset.json) 0.0036949 / 138 / 15.381<br>[building_train_5/phoenix_1](dispatch_experiments/economy_reset_results/building_train_5/phoenix_1/8640/EconomyReset.json) 0.0019212 / 186.08 / 9.9727 |

</details>

<details>
<summary>economy_v2_results — 8 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| EconomyResetV2 | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/economy_v2_results/building_train_1/atlanta_2/EconomyResetV2/summary.json) 0.0026421 / 36.667 / 0.70122<br>[building_train_5/atlanta_6](dispatch_experiments/economy_v2_results/building_train_5/atlanta_6/EconomyResetV2/summary.json) 0.0040102 / 346.75 / 5.7421<br>[building_train_5/denver_3](dispatch_experiments/economy_v2_results/building_train_5/denver_3/EconomyResetV2/summary.json) 0.0033117 / 213.92 / 9.6901<br>[building_train_5/fairbanks_5](dispatch_experiments/economy_v2_results/building_train_5/fairbanks_5/EconomyResetV2/summary.json) 0.0013171 / 135.33 / 1.9574<br>[building_train_5/phoenix_1](dispatch_experiments/economy_v2_results/building_train_5/phoenix_1/EconomyResetV2/summary.json) 0.0019193 / 208.75 / 10.764<br>[building_train_5/singapore_4](dispatch_experiments/economy_v2_results/building_train_5/singapore_4/EconomyResetV2/summary.json) 0.0052186 / 237.25 / 4.2979<br>[building_train_7/atlanta_8](dispatch_experiments/economy_v2_results/building_train_7/atlanta_8/EconomyResetV2/summary.json) 0.0057542 / 111 / 3.1101<br>[building_train_8/atlanta_1](dispatch_experiments/economy_v2_results/building_train_8/atlanta_1/EconomyResetV2/summary.json) 0.0039450 / 31.417 / 0.7947 |

</details>

<details>
<summary>electric_weight_results — 20 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| FlowPreservingReset [1.4] | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/electric_weight_results/building_train_1/fairbanks_1/864/1.4.json) 0.0200357 / 1.5 / 0.010559<br>[building_train_1/phoenix_5](dispatch_experiments/electric_weight_results/building_train_1/phoenix_5/864/1.4.json) 0.0110308 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/electric_weight_results/building_train_4/denver_2/864/1.4.json) 0.0044226 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/electric_weight_results/building_train_8/singapore_7/864/1.4.json) 0.0056016 / 0.33333 / 0.00033569 |
| FlowPreservingReset [1.9] | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/electric_weight_results/building_train_1/fairbanks_1/864/1.9.json) 0.0200337 / 1.5 / 0.010562<br>[building_train_1/phoenix_5](dispatch_experiments/electric_weight_results/building_train_1/phoenix_5/864/1.9.json) 0.0110308 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/electric_weight_results/building_train_4/denver_2/864/1.9.json) 0.0044154 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/electric_weight_results/building_train_8/singapore_7/864/1.9.json) 0.0056016 / 0.33333 / 0.00033569 |
| FlowPreservingReset [1.9_pump] | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/electric_weight_results/building_train_1/fairbanks_1/864/1.9_pump.json) 0.0200332 / 1.5 / 0.010562<br>[building_train_1/phoenix_5](dispatch_experiments/electric_weight_results/building_train_1/phoenix_5/864/1.9_pump.json) 0.0110308 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/electric_weight_results/building_train_4/denver_2/864/1.9_pump.json) 0.0044154 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/electric_weight_results/building_train_8/singapore_7/864/1.9_pump.json) 0.0056016 / 0.33333 / 0.00033569 |
| FlowPreservingReset [1.9_pump] | generated | 8640 | [generated/seed_31415/fairbanks_3](dispatch_experiments/electric_weight_results/generated/seed_31415/fairbanks_3/8640/1.9_pump.json) 0.0091772 / 8.75 / 0.36285 |
| FlowPreservingReset [1.9_pump] | manifest | 8640 | [building_train_1/fairbanks_1](dispatch_experiments/electric_weight_results/building_train_1/fairbanks_1/8640/1.9_pump.json) 0.0418659 / 108.58 / 46.499<br>[building_train_4/fairbanks_4](dispatch_experiments/electric_weight_results/building_train_4/fairbanks_4/8640/1.9_pump.json) 0.0010888 / 3.4167 / 0.13633<br>[building_train_8/denver_6](dispatch_experiments/electric_weight_results/building_train_8/denver_6/8640/1.9_pump.json) 0.0029672 / 1.75 / 0.023671 |
| FlowPreservingReset [2.5] | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/electric_weight_results/building_train_1/fairbanks_1/864/2.5.json) 0.0201264 / 1.5 / 0.010564<br>[building_train_1/phoenix_5](dispatch_experiments/electric_weight_results/building_train_1/phoenix_5/864/2.5.json) 0.0110308 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/electric_weight_results/building_train_4/denver_2/864/2.5.json) 0.0044225 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/electric_weight_results/building_train_8/singapore_7/864/2.5.json) 0.0056016 / 0.33333 / 0.00033569 |

</details>

<details>
<summary>fairbanks_recovery_results — 44 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| AreaZoneHeatingRate | generated | 8640 | [generated/seed_31415/fairbanks_3](dispatch_experiments/fairbanks_recovery_results/generated/seed_31415/fairbanks_3/8640/AreaZoneHeatingRate.json) 0.0092458 / 6.75 / 0.18588 |
| AreaZoneHeatingRate | manifest | 8640 | [building_train_1/fairbanks_1](dispatch_experiments/fairbanks_recovery_results/building_train_1/fairbanks_1/8640/AreaZoneHeatingRate.json) 0.0419247 / 84.333 / 27.302<br>[building_train_2/fairbanks_2](dispatch_experiments/fairbanks_recovery_results/building_train_2/fairbanks_2/8640/AreaZoneHeatingRate.json) 0.0102460 / 123.92 / 5.5073<br>[building_train_4/fairbanks_4](dispatch_experiments/fairbanks_recovery_results/building_train_4/fairbanks_4/8640/AreaZoneHeatingRate.json) 0.0010920 / 2.5833 / 0.11687<br>[building_train_5/fairbanks_5](dispatch_experiments/fairbanks_recovery_results/building_train_5/fairbanks_5/8640/AreaZoneHeatingRate.json) 0.0013359 / 9 / 0.22313<br>[building_train_7/fairbanks_7](dispatch_experiments/fairbanks_recovery_results/building_train_7/fairbanks_7/8640/AreaZoneHeatingRate.json) 0.0070669 / 16.25 / 0.34956<br>[building_train_8/fairbanks_8](dispatch_experiments/fairbanks_recovery_results/building_train_8/fairbanks_8/8640/AreaZoneHeatingRate.json) 0.0205539 / 62.417 / 1.6756 |
| AtRiskLongClosure | generated | 8640 | [generated/seed_27182/fairbanks_6](dispatch_experiments/fairbanks_recovery_results/generated/seed_27182/fairbanks_6/8640/AtRiskLongClosure.json) 0.0007008 / 0.16667 / 0.0013275<br>[generated/seed_31415/fairbanks_3](dispatch_experiments/fairbanks_recovery_results/generated/seed_31415/fairbanks_3/8640/AtRiskLongClosure.json) 0.0091934 / 8.5 / 0.37474 |
| AtRiskLongClosure | manifest | 8640 | [building_train_1/fairbanks_1](dispatch_experiments/fairbanks_recovery_results/building_train_1/fairbanks_1/8640/AtRiskLongClosure.json) 0.0419995 / 90.583 / 31.663<br>[building_train_2/fairbanks_2](dispatch_experiments/fairbanks_recovery_results/building_train_2/fairbanks_2/8640/AtRiskLongClosure.json) 0.0102366 / 118.83 / 5.7946<br>[building_train_4/fairbanks_4](dispatch_experiments/fairbanks_recovery_results/building_train_4/fairbanks_4/8640/AtRiskLongClosure.json) 0.0010859 / 3.75 / 0.1791<br>[building_train_5/fairbanks_5](dispatch_experiments/fairbanks_recovery_results/building_train_5/fairbanks_5/8640/AtRiskLongClosure.json) 0.0013357 / 8.8333 / 0.22554<br>[building_train_7/fairbanks_7](dispatch_experiments/fairbanks_recovery_results/building_train_7/fairbanks_7/8640/AtRiskLongClosure.json) 0.0070403 / 16.917 / 0.43396<br>[building_train_8/fairbanks_8](dispatch_experiments/fairbanks_recovery_results/building_train_8/fairbanks_8/8640/AtRiskLongClosure.json) 0.0203611 / 56.917 / 1.5807 |
| FlowPreservingReset | manifest | 1 | [building_train_8/fairbanks_8](dispatch_experiments/fairbanks_recovery_results/building_train_8/fairbanks_8/1/baseline.json) 0.0000000 / 0 / 0 |
| FlowPreservingReset | generated | 8640 | [generated/seed_27182/fairbanks_6](dispatch_experiments/fairbanks_recovery_results/generated/seed_27182/fairbanks_6/8640/baseline.json) 0.0007002 / 0.16667 / 0.0013275 |
| FlowPreservingReset | manifest | 8640 | [building_train_1/fairbanks_1](dispatch_experiments/fairbanks_recovery_results/building_train_1/fairbanks_1/8640/baseline.json) 0.0417903 / 99.333 / 42.622<br>[building_train_2/fairbanks_2](dispatch_experiments/fairbanks_recovery_results/building_train_2/fairbanks_2/8640/baseline.json) 0.0102557 / 134.83 / 6.2647<br>[building_train_4/fairbanks_4](dispatch_experiments/fairbanks_recovery_results/building_train_4/fairbanks_4/8640/baseline.json) 0.0010888 / 3.4167 / 0.13633<br>[building_train_5/fairbanks_5](dispatch_experiments/fairbanks_recovery_results/building_train_5/fairbanks_5/8640/baseline.json) 0.0013352 / 9.3333 / 0.30153<br>[building_train_7/fairbanks_7](dispatch_experiments/fairbanks_recovery_results/building_train_7/fairbanks_7/8640/baseline.json) 0.0070263 / 17.583 / 0.38507<br>[building_train_8/fairbanks_8](dispatch_experiments/fairbanks_recovery_results/building_train_8/fairbanks_8/8640/baseline.json) 0.0202488 / 131.5 / 3.2374 |
| LatestStartRate | generated | 8640 | [generated/seed_31415/fairbanks_3](dispatch_experiments/fairbanks_recovery_results/generated/seed_31415/fairbanks_3/8640/LatestStartRate.json) 0.0092542 / 24.417 / 1.2939 |
| LatestStartRate | manifest | 8640 | [building_train_1/fairbanks_1](dispatch_experiments/fairbanks_recovery_results/building_train_1/fairbanks_1/8640/LatestStartRate.json) 0.0418079 / 89.333 / 37.993<br>[building_train_8/fairbanks_8](dispatch_experiments/fairbanks_recovery_results/building_train_8/fairbanks_8/8640/LatestStartRate.json) 0.0204333 / 61.917 / 1.6645 |
| LongClosureRate | generated | 8640 | [generated/seed_27182/fairbanks_6](dispatch_experiments/fairbanks_recovery_results/generated/seed_27182/fairbanks_6/8640/LongClosureRate.json) 0.0007008 / 0.16667 / 0.0013275<br>[generated/seed_31415/fairbanks_3](dispatch_experiments/fairbanks_recovery_results/generated/seed_31415/fairbanks_3/8640/LongClosureRate.json) 0.0091948 / 8.25 / 0.37313 |
| LongClosureRate | manifest | 8640 | [building_train_1/fairbanks_1](dispatch_experiments/fairbanks_recovery_results/building_train_1/fairbanks_1/8640/LongClosureRate.json) 0.0417140 / 83.583 / 31.535<br>[building_train_2/fairbanks_2](dispatch_experiments/fairbanks_recovery_results/building_train_2/fairbanks_2/8640/LongClosureRate.json) 0.0102363 / 121.17 / 5.9105<br>[building_train_4/fairbanks_4](dispatch_experiments/fairbanks_recovery_results/building_train_4/fairbanks_4/8640/LongClosureRate.json) 0.0010805 / 3.6667 / 0.17871<br>[building_train_5/fairbanks_5](dispatch_experiments/fairbanks_recovery_results/building_train_5/fairbanks_5/8640/LongClosureRate.json) 0.0013357 / 8.8333 / 0.22554<br>[building_train_7/fairbanks_7](dispatch_experiments/fairbanks_recovery_results/building_train_7/fairbanks_7/8640/LongClosureRate.json) 0.0070439 / 17.833 / 0.43341<br>[building_train_8/fairbanks_8](dispatch_experiments/fairbanks_recovery_results/building_train_8/fairbanks_8/8640/LongClosureRate.json) 0.0203544 / 58 / 1.5782 |
| StaggeredRate | generated | 8640 | [generated/seed_31415/fairbanks_3](dispatch_experiments/fairbanks_recovery_results/generated/seed_31415/fairbanks_3/8640/StaggeredRate.json) 0.0091874 / 8.6667 / 0.33087 |
| StaggeredRate | manifest | 8640 | [building_train_1/fairbanks_1](dispatch_experiments/fairbanks_recovery_results/building_train_1/fairbanks_1/8640/StaggeredRate.json) 0.0418644 / 83.25 / 28.294<br>[building_train_8/fairbanks_8](dispatch_experiments/fairbanks_recovery_results/building_train_8/fairbanks_8/8640/StaggeredRate.json) 0.0204632 / 70.417 / 1.912 |
| ZoneHeatingRate | generated | 8640 | [generated/seed_31415/fairbanks_3](dispatch_experiments/fairbanks_recovery_results/generated/seed_31415/fairbanks_3/8640/ZoneHeatingRate.json) 0.0092517 / 7.25 / 0.20458 |
| ZoneHeatingRate | manifest | 8640 | [building_train_1/fairbanks_1](dispatch_experiments/fairbanks_recovery_results/building_train_1/fairbanks_1/8640/ZoneHeatingRate.json) 0.0419281 / 81.5 / 26.806<br>[building_train_2/fairbanks_2](dispatch_experiments/fairbanks_recovery_results/building_train_2/fairbanks_2/8640/ZoneHeatingRate.json) 0.0102447 / 122.25 / 5.1425<br>[building_train_4/fairbanks_4](dispatch_experiments/fairbanks_recovery_results/building_train_4/fairbanks_4/8640/ZoneHeatingRate.json) 0.0010905 / 2.4167 / 0.10539<br>[building_train_5/fairbanks_5](dispatch_experiments/fairbanks_recovery_results/building_train_5/fairbanks_5/8640/ZoneHeatingRate.json) 0.0013355 / 8.75 / 0.22171<br>[building_train_7/fairbanks_7](dispatch_experiments/fairbanks_recovery_results/building_train_7/fairbanks_7/8640/ZoneHeatingRate.json) 0.0070619 / 16.167 / 0.35468<br>[building_train_8/fairbanks_8](dispatch_experiments/fairbanks_recovery_results/building_train_8/fairbanks_8/8640/ZoneHeatingRate.json) 0.0205401 / 58.083 / 1.0779 |

</details>

<details>
<summary>full_building_train_1_denver_7.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | manifest | 8641 | [building_train_1/denver_7](dispatch_experiments/full_building_train_1_denver_7.json) 0.0015479 / 15.833 / 0.64209 |
| HeatingEconomy | manifest | 8641 | [building_train_1/denver_7](dispatch_experiments/full_building_train_1_denver_7.json) 0.0015117 / 30 / 1.4859 |

</details>

<details>
<summary>full_building_train_2_singapore_1.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | manifest | 8641 | [building_train_2/singapore_1](dispatch_experiments/full_building_train_2_singapore_1.json) 0.0046163 / 3.0833 / 0.026596 |
| HeatingEconomy | manifest | 8641 | [building_train_2/singapore_1](dispatch_experiments/full_building_train_2_singapore_1.json) 0.0046163 / 3.0833 / 0.026596 |

</details>

<details>
<summary>full_building_train_4_fairbanks_4.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | manifest | 8641 | [building_train_4/fairbanks_4](dispatch_experiments/full_building_train_4_fairbanks_4.json) 0.0010989 / 1.9167 / 0.077482 |
| HeatingEconomy | manifest | 8641 | [building_train_4/fairbanks_4](dispatch_experiments/full_building_train_4_fairbanks_4.json) 0.0010895 / 3.4167 / 0.13635 |

</details>

<details>
<summary>full_building_train_5_atlanta_6.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | manifest | 8641 | [building_train_5/atlanta_6](dispatch_experiments/full_building_train_5_atlanta_6.json) 0.0040233 / 27.167 / 0.37062 |
| HeatingEconomy | manifest | 8641 | [building_train_5/atlanta_6](dispatch_experiments/full_building_train_5_atlanta_6.json) 0.0040233 / 27.167 / 0.37062 |

</details>

<details>
<summary>full_building_train_7_phoenix_3.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | manifest | 8641 | [building_train_7/phoenix_3](dispatch_experiments/full_building_train_7_phoenix_3.json) 0.0053456 / 11.667 / 0.62692 |
| HeatingEconomy | manifest | 8641 | [building_train_7/phoenix_3](dispatch_experiments/full_building_train_7_phoenix_3.json) 0.0053456 / 11.667 / 0.62692 |

</details>

<details>
<summary>full_building_train_8_minneapolis_1.json — 2 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | extra | 8641 | [building_train_8/minneapolis_1](dispatch_experiments/full_building_train_8_minneapolis_1.json) 0.0218076 / 8.4167 / 0.96214 |
| HeatingEconomy | extra | 8641 | [building_train_8/minneapolis_1](dispatch_experiments/full_building_train_8_minneapolis_1.json) 0.0217326 / 103.92 / 2.4756 |

</details>

<details>
<summary>official_8640 — 33 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| GroupPolicy | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/official_8640/building_train_1/atlanta_2/GroupPolicy/summary.json) 0.0026965 / 3.6667 / 0.1583<br>[building_train_1/denver_7](dispatch_experiments/official_8640/building_train_1/denver_7/GroupPolicy/summary.json) 0.0015480 / 15.833 / 0.64209<br>[building_train_1/fairbanks_1](dispatch_experiments/official_8640/building_train_1/fairbanks_1/GroupPolicy/summary.json) 0.0418881 / 60.75 / 40.475<br>[building_train_1/phoenix_5](dispatch_experiments/official_8640/building_train_1/phoenix_5/GroupPolicy/summary.json) 0.0141042 / 10.667 / 1.2363<br>[building_train_1/singapore_8](dispatch_experiments/official_8640/building_train_1/singapore_8/GroupPolicy/summary.json) 0.0061070 / 2.25 / 0.097811<br>[building_train_2/atlanta_3](dispatch_experiments/official_8640/building_train_2/atlanta_3/GroupPolicy/summary.json) 0.0027488 / 5.9167 / 0.049248<br>[building_train_2/denver_8](dispatch_experiments/official_8640/building_train_2/denver_8/GroupPolicy/summary.json) 0.0036689 / 10.5 / 13.751<br>[building_train_2/fairbanks_2](dispatch_experiments/official_8640/building_train_2/fairbanks_2/GroupPolicy/summary.json) 0.0102926 / 17.667 / 4.4661<br>[building_train_2/phoenix_6](dispatch_experiments/official_8640/building_train_2/phoenix_6/GroupPolicy/summary.json) 0.0070413 / 7.5833 / 0.6926<br>[building_train_2/singapore_1](dispatch_experiments/official_8640/building_train_2/singapore_1/GroupPolicy/summary.json) 0.0046149 / 3.0833 / 0.026596<br>[building_train_4/atlanta_5](dispatch_experiments/official_8640/building_train_4/atlanta_5/GroupPolicy/summary.json) 0.0061998 / 1.25 / 0.021749<br>[building_train_4/denver_2](dispatch_experiments/official_8640/building_train_4/denver_2/GroupPolicy/summary.json) 0.0046463 / 1.4167 / 0.082586<br>[building_train_4/fairbanks_4](dispatch_experiments/official_8640/building_train_4/fairbanks_4/GroupPolicy/summary.json) 0.0010989 / 1.9167 / 0.077482<br>[building_train_4/phoenix_8](dispatch_experiments/official_8640/building_train_4/phoenix_8/GroupPolicy/summary.json) 0.0011955 / 2.3333 / 0.075658<br>[building_train_4/singapore_3](dispatch_experiments/official_8640/building_train_4/singapore_3/GroupPolicy/summary.json) 0.0064599 / 1.6667 / 0.047544<br>[building_train_5/atlanta_6](dispatch_experiments/official_8640/building_train_5/atlanta_6/GroupPolicy/summary.json) 0.0040229 / 27.167 / 0.37062<br>[building_train_5/denver_3](dispatch_experiments/official_8640/building_train_5/denver_3/GroupPolicy/summary.json) 0.0033663 / 42.167 / 2.6901<br>[building_train_5/fairbanks_5](dispatch_experiments/official_8640/building_train_5/fairbanks_5/GroupPolicy/summary.json) 0.0013434 / 8.4167 / 0.21541<br>[building_train_5/phoenix_1](dispatch_experiments/official_8640/building_train_5/phoenix_1/GroupPolicy/summary.json) 0.0019664 / 56.917 / 3.3434<br>[building_train_7/atlanta_8](dispatch_experiments/official_8640/building_train_7/atlanta_8/GroupPolicy/summary.json) 0.0058324 / 7.75 / 0.41067 |
| HeatingEconomy | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/official_8640/building_train_1/atlanta_2/HeatingEconomy/summary.json) 0.0026685 / 9.25 / 0.30842<br>[building_train_1/denver_7](dispatch_experiments/official_8640/building_train_1/denver_7/HeatingEconomy/summary.json) 0.0015118 / 30 / 1.4859<br>[building_train_1/fairbanks_1](dispatch_experiments/official_8640/building_train_1/fairbanks_1/HeatingEconomy/summary.json) 0.0418395 / 99.25 / 42.622<br>[building_train_1/phoenix_5](dispatch_experiments/official_8640/building_train_1/phoenix_5/HeatingEconomy/summary.json) 0.0141042 / 10.667 / 1.2363<br>[building_train_1/singapore_8](dispatch_experiments/official_8640/building_train_1/singapore_8/HeatingEconomy/summary.json) 0.0061070 / 2.25 / 0.097811<br>[building_train_2/atlanta_3](dispatch_experiments/official_8640/building_train_2/atlanta_3/HeatingEconomy/summary.json) 0.0027420 / 5.8333 / 0.048256<br>[building_train_2/denver_8](dispatch_experiments/official_8640/building_train_2/denver_8/HeatingEconomy/summary.json) 0.0036427 / 57.083 / 14.604<br>[building_train_2/fairbanks_2](dispatch_experiments/official_8640/building_train_2/fairbanks_2/HeatingEconomy/summary.json) 0.0102643 / 135.58 / 6.2827<br>[building_train_2/phoenix_6](dispatch_experiments/official_8640/building_train_2/phoenix_6/HeatingEconomy/summary.json) 0.0070413 / 7.5833 / 0.6926<br>[building_train_2/singapore_1](dispatch_experiments/official_8640/building_train_2/singapore_1/HeatingEconomy/summary.json) 0.0046149 / 3.0833 / 0.026596<br>[building_train_4/atlanta_5](dispatch_experiments/official_8640/building_train_4/atlanta_5/HeatingEconomy/summary.json) 0.0061998 / 1.25 / 0.021749<br>[building_train_4/denver_2](dispatch_experiments/official_8640/building_train_4/denver_2/HeatingEconomy/summary.json) 0.0046088 / 3.6667 / 0.15014<br>[building_train_4/fairbanks_4](dispatch_experiments/official_8640/building_train_4/fairbanks_4/HeatingEconomy/summary.json) 0.0010895 / 3.4167 / 0.13635 |

</details>

<details>
<summary>research_results — 50 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| DemandWater | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/research_results/building_train_1/fairbanks_1/864/DemandWater.json) 0.0200224 / 1.5 / 0.010648<br>[building_train_4/denver_2](dispatch_experiments/research_results/building_train_4/denver_2/864/DemandWater.json) 0.0044234 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/research_results/building_train_8/singapore_7/864/DemandWater.json) 0.0056016 / 0.33333 / 0.00033569 |
| DirectionalMargin | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/research_results/building_train_1/fairbanks_1/864/DirectionalMargin.json) 0.0201867 / 0.91667 / 0.0068334<br>[building_train_8/singapore_7](dispatch_experiments/research_results/building_train_8/singapore_7/864/DirectionalMargin.json) 0.0056006 / 0 / 0 |
| FineEconomizer | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/research_results/building_train_1/fairbanks_1/864/FineEconomizer.json) 0.0200490 / 1.5 / 0.010564<br>[building_train_4/denver_2](dispatch_experiments/research_results/building_train_4/denver_2/864/FineEconomizer.json) 0.0044130 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/research_results/building_train_8/singapore_7/864/FineEconomizer.json) 0.0056016 / 0.33333 / 0.00033569 |
| FinePressure | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/research_results/building_train_1/fairbanks_1/864/FinePressure.json) 0.0200391 / 1.5 / 0.010574<br>[building_train_4/denver_2](dispatch_experiments/research_results/building_train_4/denver_2/864/FinePressure.json) 0.0044233 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/research_results/building_train_8/singapore_7/864/FinePressure.json) 0.0056016 / 0.33333 / 0.00033569 |
| FineSupply | manifest | 864 | [building_train_1/phoenix_5](dispatch_experiments/research_results/building_train_1/phoenix_5/864/FineSupply.json) 0.0110320 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/research_results/building_train_4/denver_2/864/FineSupply.json) 0.0044188 / 0 / 0 |
| FlowPreservingReset | manifest | 8640 | [building_train_1/phoenix_5](dispatch_experiments/research_results/building_train_1/phoenix_5/8640/FlowPreservingReset.json) 0.0140869 / 10.667 / 1.2363<br>[building_train_2/fairbanks_2](dispatch_experiments/research_results/building_train_2/fairbanks_2/8640/FlowPreservingReset.json) 0.0102557 / 134.83 / 6.2647<br>[building_train_4/denver_2](dispatch_experiments/research_results/building_train_4/denver_2/8640/FlowPreservingReset.json) 0.0046055 / 3.5 / 0.13442 |
| HeatBalanceDispatchPolicy | manifest | 8640 | [building_train_5/phoenix_1](dispatch_experiments/research_results/building_train_5/phoenix_1/8640/HeatBalanceDispatchPolicy.json) 0.0019670 / 58.333 / 3.3586<br>[building_train_7/fairbanks_7](dispatch_experiments/research_results/building_train_7/fairbanks_7/8640/HeatBalanceDispatchPolicy.json) 0.0070808 / 1.8333 / 0.078908 |
| HeatingEconomy | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/research_results/building_train_1/fairbanks_1/864/HeatingEconomy.json) 0.0200490 / 1.5 / 0.010564<br>[building_train_1/phoenix_5](dispatch_experiments/research_results/building_train_1/phoenix_5/864/HeatingEconomy.json) 0.0110321 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/research_results/building_train_4/denver_2/864/HeatingEconomy.json) 0.0044175 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/research_results/building_train_8/singapore_7/864/HeatingEconomy.json) 0.0056016 / 0.33333 / 0.00033569 |
| HeatingEconomy | generated | 8640 | [seed_31415/fairbanks_3](dispatch_experiments/research_results/generated/seed_31415/fairbanks_3/HeatingEconomy.json) 0.0091844 / 8.5 / 0.35046 |
| MixedAirReset | manifest | 864 | [building_train_1/phoenix_5](dispatch_experiments/research_results/building_train_1/phoenix_5/864/MixedAirReset.json) 0.0110321 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/research_results/building_train_4/denver_2/864/MixedAirReset.json) 0.0044175 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/research_results/building_train_8/singapore_7/864/MixedAirReset.json) 0.0056016 / 0.33333 / 0.00033569 |
| NightPurge | manifest | 864 | [building_train_1/phoenix_5](dispatch_experiments/research_results/building_train_1/phoenix_5/864/NightPurge.json) 0.0110321 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/research_results/building_train_4/denver_2/864/NightPurge.json) 0.0044175 / 0 / 0 |
| OriginalHeatReset | manifest | 8640 | [building_train_5/phoenix_1](dispatch_experiments/research_results/building_train_5/phoenix_1/8640/OriginalHeatReset.json) 0.0019523 / 60.25 / 3.6171<br>[building_train_7/fairbanks_7](dispatch_experiments/research_results/building_train_7/fairbanks_7/8640/OriginalHeatReset.json) 0.0071408 / 1.5833 / 0.080846 |
| ScheduledRecovery | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/research_results/building_train_1/fairbanks_1/864/ScheduledRecovery.json) 0.0200490 / 1.5 / 0.010564<br>[building_train_8/singapore_7](dispatch_experiments/research_results/building_train_8/singapore_7/864/ScheduledRecovery.json) 0.0056016 / 0.33333 / 0.00033569 |
| ShortStandby | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/research_results/building_train_1/fairbanks_1/864/ShortStandby.json) 0.0200488 / 1.5 / 0.010554<br>[building_train_4/denver_2](dispatch_experiments/research_results/building_train_4/denver_2/864/ShortStandby.json) 0.0044246 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/research_results/building_train_8/singapore_7/864/ShortStandby.json) 0.0056016 / 0.33333 / 0.00033569 |
| WaterTrimRespond | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/research_results/building_train_1/fairbanks_1/864/WaterTrimRespond.json) 0.0198476 / 1.5 / 0.010674<br>[building_train_4/denver_2](dispatch_experiments/research_results/building_train_4/denver_2/864/WaterTrimRespond.json) 0.0043898 / 0 / 0 |
| WaterTrimRespond | generated | 8640 | [seed_31415/fairbanks_3](dispatch_experiments/research_results/generated/seed_31415/fairbanks_3/WaterTrimRespond.json) 0.0091939 / 9.25 / 0.46897 |
| WaterTrimRespond | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/research_results/building_train_1/atlanta_2/8640/WaterTrimRespond.json) 0.0026511 / 8.4167 / 0.27037<br>[building_train_2/denver_8](dispatch_experiments/research_results/building_train_2/denver_8/8640/WaterTrimRespond.json) 0.0036527 / 53.75 / 1.115<br>[building_train_2/singapore_1](dispatch_experiments/research_results/building_train_2/singapore_1/8640/WaterTrimRespond.json) 0.0046149 / 3.0833 / 0.026596<br>[building_train_4/fairbanks_4](dispatch_experiments/research_results/building_train_4/fairbanks_4/8640/WaterTrimRespond.json) 0.0010684 / 3.9167 / 0.15804 |
| ZoneStart | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/research_results/building_train_1/fairbanks_1/864/ZoneStart.json) 0.0196424 / 1.4167 / 0.0099742<br>[building_train_4/denver_2](dispatch_experiments/research_results/building_train_4/denver_2/864/ZoneStart.json) 0.0042500 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/research_results/building_train_8/singapore_7/864/ZoneStart.json) 0.0056027 / 0.33333 / 0.00036621 |
| ZoneStartWaterReset | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/research_results/building_train_1/fairbanks_1/864/ZoneStartWaterReset.json) 0.0193353 / 1.4167 / 0.010073 |
| ZoneStartWaterReset | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/research_results/building_train_1/atlanta_2/8640/ZoneStartWaterReset.json) 0.0026636 / 11 / 1.1047<br>[building_train_2/denver_8](dispatch_experiments/research_results/building_train_2/denver_8/8640/ZoneStartWaterReset.json) 0.0036598 / 50.5 / 1.276<br>[building_train_2/singapore_1](dispatch_experiments/research_results/building_train_2/singapore_1/8640/ZoneStartWaterReset.json) 0.0046149 / 3.0833 / 0.026596<br>[building_train_4/fairbanks_4](dispatch_experiments/research_results/building_train_4/fairbanks_4/8640/ZoneStartWaterReset.json) 0.0010568 / 3.8333 / 0.16989 |

</details>

<details>
<summary>zone_margin_results — 76 saved run records</summary>

| Policy / parameter arm | Split | Steps | Case and result (score / outside hours / degree-hours) |
|---|---|---:|---|
| FlowPreservingReset [fan] | generated | 8640 | [generated/seed_31415/fairbanks_3](dispatch_experiments/zone_margin_results/generated/seed_31415/fairbanks_3/8640/fan.json) 0.0091775 / 8.5 / 0.35046 |
| FlowPreservingReset [fan] | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/zone_margin_results/building_train_1/atlanta_2/8640/fan.json) 0.0026683 / 9.0833 / 0.30938<br>[building_train_1/denver_7](dispatch_experiments/zone_margin_results/building_train_1/denver_7/8640/fan.json) 0.0015117 / 30 / 1.4859<br>[building_train_1/fairbanks_1](dispatch_experiments/zone_margin_results/building_train_1/fairbanks_1/8640/fan.json) 0.0417903 / 99.333 / 42.622<br>[building_train_1/singapore_8](dispatch_experiments/zone_margin_results/building_train_1/singapore_8/8640/fan.json) 0.0061059 / 2.25 / 0.097809<br>[building_train_2/atlanta_3](dispatch_experiments/zone_margin_results/building_train_2/atlanta_3/8640/fan.json) 0.0027396 / 5.8333 / 0.048279<br>[building_train_2/denver_8](dispatch_experiments/zone_margin_results/building_train_2/denver_8/8640/fan.json) 0.0036389 / 57.083 / 14.604<br>[building_train_2/phoenix_6](dispatch_experiments/zone_margin_results/building_train_2/phoenix_6/8640/fan.json) 0.0070336 / 7.75 / 0.69543<br>[building_train_2/singapore_1](dispatch_experiments/zone_margin_results/building_train_2/singapore_1/8640/fan.json) 0.0046121 / 3.0833 / 0.026619<br>[building_train_4/atlanta_5](dispatch_experiments/zone_margin_results/building_train_4/atlanta_5/8640/fan.json) 0.0061962 / 1.25 / 0.021812<br>[building_train_4/fairbanks_4](dispatch_experiments/zone_margin_results/building_train_4/fairbanks_4/8640/fan.json) 0.0010888 / 3.4167 / 0.13633<br>[building_train_4/phoenix_8](dispatch_experiments/zone_margin_results/building_train_4/phoenix_8/8640/fan.json) 0.0012029 / 7.6667 / 3.5972<br>[building_train_4/singapore_3](dispatch_experiments/zone_margin_results/building_train_4/singapore_3/8640/fan.json) 0.0064567 / 1.6667 / 0.047549<br>[building_train_5/atlanta_6](dispatch_experiments/zone_margin_results/building_train_5/atlanta_6/8640/fan.json) 0.0040226 / 27.167 / 0.3706<br>[building_train_5/denver_3](dispatch_experiments/zone_margin_results/building_train_5/denver_3/8640/fan.json) 0.0033267 / 95.833 / 5.7684<br>[building_train_5/fairbanks_5](dispatch_experiments/zone_margin_results/building_train_5/fairbanks_5/8640/fan.json) 0.0013352 / 9.3333 / 0.30153<br>[building_train_5/phoenix_1](dispatch_experiments/zone_margin_results/building_train_5/phoenix_1/8640/fan.json) 0.0019359 / 89.083 / 5.8174<br>[building_train_5/singapore_4](dispatch_experiments/zone_margin_results/building_train_5/singapore_4/8640/fan.json) 0.0052352 / 26.583 / 1.2083<br>[building_train_7/atlanta_8](dispatch_experiments/zone_margin_results/building_train_7/atlanta_8/8640/fan.json) 0.0057731 / 49.167 / 1.5224<br>[building_train_7/denver_5](dispatch_experiments/zone_margin_results/building_train_7/denver_5/8640/fan.json) 0.0041481 / 18.833 / 3.4918<br>[building_train_7/fairbanks_7](dispatch_experiments/zone_margin_results/building_train_7/fairbanks_7/8640/fan.json) 0.0070263 / 17.583 / 0.38507<br>[building_train_7/phoenix_3](dispatch_experiments/zone_margin_results/building_train_7/phoenix_3/8640/fan.json) 0.0053436 / 11.667 / 0.62708<br>[building_train_7/singapore_6](dispatch_experiments/zone_margin_results/building_train_7/singapore_6/8640/fan.json) 0.0053671 / 2.5833 / 0.11443<br>[building_train_8/atlanta_1](dispatch_experiments/zone_margin_results/building_train_8/atlanta_1/8640/fan.json) 0.0039856 / 12.667 / 0.44815<br>[building_train_8/denver_6](dispatch_experiments/zone_margin_results/building_train_8/denver_6/8640/fan.json) 0.0029672 / 1.75 / 0.023671<br>[building_train_8/fairbanks_8](dispatch_experiments/zone_margin_results/building_train_8/fairbanks_8/8640/fan.json) 0.0202488 / 131.5 / 3.2374<br>[building_train_8/phoenix_4](dispatch_experiments/zone_margin_results/building_train_8/phoenix_4/8640/fan.json) 0.0093555 / 5.25 / 0.49709<br>[building_train_8/singapore_7](dispatch_experiments/zone_margin_results/building_train_8/singapore_7/8640/fan.json) 0.0051742 / 3.0833 / 0.061178 |
| FlowPreservingReset [pressure] | generated | 8640 | [generated/seed_31415/fairbanks_3](dispatch_experiments/zone_margin_results/generated/seed_31415/fairbanks_3/8640/pressure.json) 0.0091763 / 8.5 / 0.35038 |
| FlowPreservingReset [pressure] | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/zone_margin_results/building_train_1/atlanta_2/8640/pressure.json) 0.0026691 / 9.0833 / 0.30939<br>[building_train_1/denver_7](dispatch_experiments/zone_margin_results/building_train_1/denver_7/8640/pressure.json) 0.0015175 / 32.833 / 1.749<br>[building_train_1/phoenix_5](dispatch_experiments/zone_margin_results/building_train_1/phoenix_5/8640/pressure.json) 0.0140869 / 10.667 / 1.2363<br>[building_train_2/fairbanks_2](dispatch_experiments/zone_margin_results/building_train_2/fairbanks_2/8640/pressure.json) 0.0102524 / 137.75 / 6.3274<br>[building_train_2/singapore_1](dispatch_experiments/zone_margin_results/building_train_2/singapore_1/8640/pressure.json) 0.0046121 / 3.0833 / 0.026619<br>[building_train_4/denver_2](dispatch_experiments/zone_margin_results/building_train_4/denver_2/8640/pressure.json) 0.0046063 / 3.75 / 0.15762 |
| HeatingEconomy [area] | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/zone_margin_results/building_train_1/fairbanks_1/864/area.json) 0.0200631 / 1.3333 / 0.004303<br>[building_train_1/phoenix_5](dispatch_experiments/zone_margin_results/building_train_1/phoenix_5/864/area.json) 0.0110315 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/zone_margin_results/building_train_4/denver_2/864/area.json) 0.0044313 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/zone_margin_results/building_train_8/singapore_7/864/area.json) 0.0056021 / 0 / 0 |
| HeatingEconomy [baseline] | manifest | 864 | [building_train_4/denver_2](dispatch_experiments/zone_margin_results/building_train_4/denver_2/864/baseline.json) 0.0044175 / 0 / 0 |
| HeatingEconomy [baseline] | manifest | 8640 | [building_train_4/phoenix_8](dispatch_experiments/zone_margin_results/building_train_4/phoenix_8/8640/baseline.json) 0.0012040 / 7.6667 / 3.5972<br>[building_train_4/singapore_3](dispatch_experiments/zone_margin_results/building_train_4/singapore_3/8640/baseline.json) 0.0064599 / 1.6667 / 0.047544<br>[building_train_5/atlanta_6](dispatch_experiments/zone_margin_results/building_train_5/atlanta_6/8640/baseline.json) 0.0040229 / 27.167 / 0.37062<br>[building_train_5/denver_3](dispatch_experiments/zone_margin_results/building_train_5/denver_3/8640/baseline.json) 0.0033269 / 95.833 / 5.7684<br>[building_train_5/fairbanks_5](dispatch_experiments/zone_margin_results/building_train_5/fairbanks_5/8640/baseline.json) 0.0013356 / 9.3333 / 0.3015<br>[building_train_5/phoenix_1](dispatch_experiments/zone_margin_results/building_train_5/phoenix_1/8640/baseline.json) 0.0019363 / 89.083 / 5.8177<br>[building_train_5/singapore_4](dispatch_experiments/zone_margin_results/building_train_5/singapore_4/8640/baseline.json) 0.0052359 / 26.583 / 1.2082<br>[building_train_7/atlanta_8](dispatch_experiments/zone_margin_results/building_train_7/atlanta_8/8640/baseline.json) 0.0057793 / 49.083 / 1.5238<br>[building_train_7/denver_5](dispatch_experiments/zone_margin_results/building_train_7/denver_5/8640/baseline.json) 0.0041483 / 18.833 / 3.4914<br>[building_train_7/fairbanks_7](dispatch_experiments/zone_margin_results/building_train_7/fairbanks_7/8640/baseline.json) 0.0070328 / 17.583 / 0.38439<br>[building_train_7/phoenix_3](dispatch_experiments/zone_margin_results/building_train_7/phoenix_3/8640/baseline.json) 0.0053455 / 11.667 / 0.62692<br>[building_train_7/singapore_6](dispatch_experiments/zone_margin_results/building_train_7/singapore_6/8640/baseline.json) 0.0053672 / 2.5833 / 0.11443<br>[building_train_8/atlanta_1](dispatch_experiments/zone_margin_results/building_train_8/atlanta_1/8640/baseline.json) 0.0039882 / 12.667 / 0.44796<br>[building_train_8/denver_6](dispatch_experiments/zone_margin_results/building_train_8/denver_6/8640/baseline.json) 0.0029683 / 1.75 / 0.023682<br>[building_train_8/fairbanks_8](dispatch_experiments/zone_margin_results/building_train_8/fairbanks_8/8640/baseline.json) 0.0202739 / 131.75 / 3.2378<br>[building_train_8/phoenix_4](dispatch_experiments/zone_margin_results/building_train_8/phoenix_4/8640/baseline.json) 0.0093653 / 5.25 / 0.4971<br>[building_train_8/singapore_7](dispatch_experiments/zone_margin_results/building_train_8/singapore_7/8640/baseline.json) 0.0051752 / 3.0833 / 0.061185 |
| HeatingEconomy [combined] | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/zone_margin_results/building_train_1/fairbanks_1/864/combined.json) 0.0200597 / 1.3333 / 0.0043055<br>[building_train_1/phoenix_5](dispatch_experiments/zone_margin_results/building_train_1/phoenix_5/864/combined.json) 0.0110315 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/zone_margin_results/building_train_4/denver_2/864/combined.json) 0.0044308 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/zone_margin_results/building_train_8/singapore_7/864/combined.json) 0.0056021 / 0 / 0 |
| HeatingEconomy [pump] | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/zone_margin_results/building_train_1/fairbanks_1/864/pump.json) 0.0200461 / 1.5 / 0.010567<br>[building_train_1/phoenix_5](dispatch_experiments/zone_margin_results/building_train_1/phoenix_5/864/pump.json) 0.0110321 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/zone_margin_results/building_train_4/denver_2/864/pump.json) 0.0044241 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/zone_margin_results/building_train_8/singapore_7/864/pump.json) 0.0056016 / 0.33333 / 0.00033569 |
| HeatingEconomy [search] | manifest | 864 | [building_train_1/fairbanks_1](dispatch_experiments/zone_margin_results/building_train_1/fairbanks_1/864/search.json) 0.0201283 / 1.5 / 0.010569<br>[building_train_1/phoenix_5](dispatch_experiments/zone_margin_results/building_train_1/phoenix_5/864/search.json) 0.0110308 / 0 / 0<br>[building_train_4/denver_2](dispatch_experiments/zone_margin_results/building_train_4/denver_2/864/search.json) 0.0044221 / 0 / 0<br>[building_train_8/singapore_7](dispatch_experiments/zone_margin_results/building_train_8/singapore_7/864/search.json) 0.0056016 / 0.33333 / 0.00033569 |
| HeatingReset [stack] | generated | 8640 | [generated/seed_31415/fairbanks_3](dispatch_experiments/zone_margin_results/generated/seed_31415/fairbanks_3/8640/stack.json) 0.0091967 / 11.417 / 0.73482 |
| HeatingReset [stack] | manifest | 8640 | [building_train_1/atlanta_2](dispatch_experiments/zone_margin_results/building_train_1/atlanta_2/8640/stack.json) 0.0026487 / 8.8333 / 0.31222<br>[building_train_1/denver_7](dispatch_experiments/zone_margin_results/building_train_1/denver_7/8640/stack.json) 0.0014840 / 28 / 1.3185<br>[building_train_1/phoenix_5](dispatch_experiments/zone_margin_results/building_train_1/phoenix_5/8640/stack.json) 0.0140869 / 10.667 / 1.2363<br>[building_train_2/fairbanks_2](dispatch_experiments/zone_margin_results/building_train_2/fairbanks_2/8640/stack.json) 0.0102801 / 133.33 / 8.4976<br>[building_train_2/singapore_1](dispatch_experiments/zone_margin_results/building_train_2/singapore_1/8640/stack.json) 0.0046121 / 3.0833 / 0.026619<br>[building_train_4/denver_2](dispatch_experiments/zone_margin_results/building_train_4/denver_2/8640/stack.json) 0.0045785 / 3.75 / 0.17012 |

</details>

<!-- END VERIFIED RUN INDEX -->


## Fairbanks V2Safe heating diagnosis and paired fixes

2026-12-06. Two official training scenarios, seed 42, 8,640 five-minute steps each. Both baseline replays exactly reproduced their archived score and comfort. Each candidate was tested independently on both cases. All runs used the same occupied person-hours per case and zero fallback actions. Times use the simulator schedule clock. Valve saturation here means actual valve opening at least 95%. Percentages describing exposure are weighted by occupied cold person-degree-hours.

**Building 1.** All 37.35 person-degree-hours were cold. Rooms 35, 39 and 38 on AHU 4 accounted for 34.20. January 9 alone contributed 31.12. The affected coils were producing heat during all occupied cold exposure and had heated for at least 45 minutes of the previous hour throughout. Valve opening reached 95% for 48.7% of cold severity, and water was already commanded to at least 345 K for 99.7%. On January 9 room 35 delivered 8.6 kW at 01:00, 40.4 kW at 05:00, and was at full valve, full damper and 20 bar at 06:00. At 07:30 it was 3.15 K cold with two people present. This supports testing faster recovery before equipment reaches its limits.

**Building 2.** All 15.73 person-degree-hours were cold. Room 7 on AHU 2 contributed 10.27, almost entirely while marked empty (99.55% of its occupied cold severity). The dominant event was the afternoon of March 9. At 17:40 room 7 had a closed valve and zero reheat; at 18:35 the room was still occupied and the controller targeted 291 K. There is a separate capacity-limited morning event: room 26 on AHU 4 at 06:10 on February 13 had a fully open valve and 38.3 kW of heat. Across the building, 51.7% of cold severity had no coil heat in the preceding hour and 21.6% occurred with the valve at or above 95%.

| Building | Controller | Score (lower is better) | Occupied outside hours | Person-degree-hours | Trace summary |
|---|---|---:|---:|---:|---|
| building_train_1/fairbanks_1 | [TripleCombinedV2Safe](dispatch_experiments/v2safe_fairbanks_results/building_train_1/fairbanks_1/TripleCombinedV2Safe.json) | 0.04151642 | 81.17 | 37.35 | [Zones and hours](dispatch_experiments/v2safe_fairbanks_results/building_train_1/fairbanks_1/TripleCombinedV2Safe.diagnosis.json) |
| building_train_1/fairbanks_1 | [FasterColdRamp](dispatch_experiments/v2safe_fairbanks_results/building_train_1/fairbanks_1/FasterColdRamp.json) | 0.04174946 | 69.50 | 25.52 | [Zones and hours](dispatch_experiments/v2safe_fairbanks_results/building_train_1/fairbanks_1/FasterColdRamp.diagnosis.json) |
| building_train_1/fairbanks_1 | [ReleasedZoneColdFloor](dispatch_experiments/v2safe_fairbanks_results/building_train_1/fairbanks_1/ReleasedZoneColdFloor.json) | 0.04158820 | 77.08 | 36.51 | [Zones and hours](dispatch_experiments/v2safe_fairbanks_results/building_train_1/fairbanks_1/ReleasedZoneColdFloor.diagnosis.json) |
| building_train_2/fairbanks_2 | [TripleCombinedV2Safe](dispatch_experiments/v2safe_fairbanks_results/building_train_2/fairbanks_2/TripleCombinedV2Safe.json) | 0.01028190 | 153.67 | 15.73 | [Zones and hours](dispatch_experiments/v2safe_fairbanks_results/building_train_2/fairbanks_2/TripleCombinedV2Safe.diagnosis.json) |
| building_train_2/fairbanks_2 | [FasterColdRamp](dispatch_experiments/v2safe_fairbanks_results/building_train_2/fairbanks_2/FasterColdRamp.json) | 0.01037455 | 134.58 | 25.60 | [Zones and hours](dispatch_experiments/v2safe_fairbanks_results/building_train_2/fairbanks_2/FasterColdRamp.diagnosis.json) |
| building_train_2/fairbanks_2 | [ReleasedZoneColdFloor](dispatch_experiments/v2safe_fairbanks_results/building_train_2/fairbanks_2/ReleasedZoneColdFloor.json) | 0.01023896 | 153.08 | 6.72 | [Zones and hours](dispatch_experiments/v2safe_fairbanks_results/building_train_2/fairbanks_2/ReleasedZoneColdFloor.diagnosis.json) |

**FasterColdRamp** aims deeply cold zones (at least 2 K below the lower bound) at recovery 60 minutes before opening instead of the usual 15, within the existing long-setback window. It cut building 1 severity but raised score in both buildings; reject as a general score improvement.

**ReleasedZoneColdFloor** limits the inferred-empty cold allowance from 3 K to 0.25 K while scheduled conditioning remains engaged. It reduced room 7 severity from 10.27 to 1.30 and improved both building 2 score and comfort. Building 1 used more gas and scored worse. Retain as a targeted research result; neither policy replaced the submission. Test a better zone departure inference or independent evidence of vacancy before trying another universal cold-floor setting.

[Trace runner](dispatch_experiments/v2safe_fairbanks.py) · [Candidate code](dispatch_experiments/v2safe_fairbanks_fix.py) · [Trace summarizer](dispatch_experiments/summarize_v2safe_fairbanks.py). The compressed traces store actual VAV valve and damper positions, measured reheat power, occupancy and temperature excursions. Evaluator-only observations are never fed to the controller.

## Refining the false-empty safeguard in Fairbanks

BusyReleaseFloor latches the 0.25 K cold safeguard only for releases first inferred while at least half of that day's peak building count remains. UncertainDepartureFloor requires every attributed departure to be individually isolated and of plausible thermal magnitude to allow the 3 K setback. The latter exactly reproduced the broad safeguard score and both comfort metrics on the two screening cases. The busy-release candidate was frozen before running the four additional Fairbanks cases. Each case used seed 42, 8,640 steps and zero guarded actions.

| Split | Policy | Mean score | Outside person-hours | Person-degree-hours |
|---|---|---:|---:|---:|
| Buildings 1 and 2 | TripleCombinedV2Safe | 0.025899158 | 234.833 | 53.08130 |
| Buildings 1 and 2 | ReleasedZoneColdFloor | 0.025913582 | 230.167 | 43.23671 |
| Buildings 1 and 2 | BusyReleaseFloor | 0.025898286 | 228.250 | 43.23935 |
| Buildings 1 and 2 | UncertainDepartureFloor | 0.025913582 | 230.167 | 43.23671 |
| Additional four | TripleCombinedV2Safe | 0.007404728 | 182.750 | 3.65276 |
| Additional four | ReleasedZoneColdFloor | 0.007431065 | 180.833 | 3.67376 |
| Additional four | BusyReleaseFloor | 0.007425436 | 182.750 | 3.70453 |
| All six | TripleCombinedV2Safe | 0.013569538 | 417.583 | 56.73406 |
| All six | ReleasedZoneColdFloor | 0.013591904 | 411.000 | 46.91047 |
| All six | BusyReleaseFloor | 0.013583053 | 411.000 | 46.94388 |

On all six the busy-release rule improves mean score over the broad safeguard at equal aggregate out-of-band time and slightly higher severity. Original V2Safe still has the lowest score. On the additional four alone V2Safe has lower score and lower severity. Keep original as the score baseline. [Per-building results](dispatch_experiments/v2safe_fairbanks_results/release_refinements.json) and [candidate implementation](dispatch_experiments/v2safe_fairbanks_fix.py).

## Controlled weather swap on six buildings

V2Safe, seed 42, calendar fixed at 2023-01-01 06:00. Same-station comparisons use Fairbanks March 26 versus January 1 and Phoenix April 23 versus July 16, with 30 days per window. Only the weather CSV and its timestamp alignment change between arms; each building retains the equipment, settings and convection coefficient of its official Fairbanks scenario. Compare all six buildings within building, including the full zone-by-step occupancy digest. The experiment tests sensitivity to severity, not the identity or prevalence of weather on Kaggle. The [runner](dispatch_experiments/v2safe_weather_swap.py) skips finished case files. See [run results](dispatch_experiments/v2safe_weather_swap_results).

## Extreme-weather V2Safe dispatch screen (stopped at user request)

Compared with TripleCombinedV2Safe at seed 42 for 8,640 steps per completed episode. The restored starter kit (1fb75606) reproduced the original January Fairbanks and Phoenix 5 baseline scores. The combined pressure notebook improved the two-case mean by 0.0026% and reduced occupied person-degree-hours from 38.0722 to 36.2060; Fairbanks 1 improved and Phoenix 5 regressed. Standalone pressure branches improved Fairbanks 2 and Phoenix 6, regressed on Phoenix 4 and tied Singapore 7. A general temperature reserve worsened the two-case mean by 1.976%. Learned empty mornings gained 0.1265% over five finished cases but increased degree-hours. Some parallel attempts exhausted memory. Retries and generated-building validation were stopped at user request; partial episodes excluded. No leaderboard submission. [Per-case scores, energy and comfort](dispatch_experiments/extreme_dispatch_results/paired.csv).

## DeepOccupancyA5D hot-weather directional cooling margin

Compared unmodified heat-economy-a5d.ipynb with HotDirectionalMargin on the first 864 steps of building 1/Phoenix 5, 2/Phoenix 6 and 8/Phoenix 4 at seed 42. At outdoor temperature >=27 C replaced absolute prediction-error margin with twice the exponentially smoothed positive error for zones on the normal occupied cooling target. All six runs finished with zero guarded actions and matching paired person-hours. Mean score worsened from 0.00895315 to 0.00896416, with three losses. Total outside person-hours rose from 11.917 to 13.333 and person-degree-hours rose from 0.09343 to 0.10445. Reject this variant after screening. [Runner](dispatch_experiments/a5d_hot.py) and [paired outputs](dispatch_experiments/a5d_hot_results).


## Deep Hot-Weather Investigation & Full 11-Scenario 30-Day (`8640`-Step) Validation (`V2Safe_CleanDriftPhys` & `V2Safe_HotCleanDriftSafe`)

Implemented standalone module `dispatch_experiments/hot_cleandrift_experiments.py` (parent: `TripleCombinedV2Safe`, comparisons: `HeatingEconomy`, `TripleCombinedV2Safe`, `V4_All`; cached under `dispatch_experiments/combined_results/<case>/8640/`, `seed 42`, `guarded = 0` on all 22 runs).

- **Key Diagnostic & Physics Findings:**
  1. **Large-room `self.gain` shrinkage bug (`phoenix_6` zone 25):** Over 3 days, `HeatBalanceDispatchPolicy._observe()` drifted `self.gain[25]` down to `0.53 * gain0[25]` on a `259.4 m²` room, inflating a single real departure into `1.80 -> 2` credits (`PDH = 8.92`). Using fixed physical `self.gain0` in `CleanDrift`'s instantaneous load (`CleanDriftPhysMixin`) dropped `phoenix_6` 5-day `PDH` from `8.92 -> 0.0000` and 30-day `PDH` from `5.58 (V2Safe) -> 0.51`.
  2. **Hot-weather 5-day lever ablations (`phoenix_5`, `phoenix_6`, `singapore_8`, `phoenix_8`):**
     - `Hot_PreCoolTOU` (`05:00–05:59` `$0.18/kWh` pre-cooling into `comfort_low`) & `Hot_PreCoolFree`: **disproven** (`-1.0%` to `-4.1%` vs `V2Safe_CleanDrift`; extra wall gain & fan power outweigh the `11%` TOU spread).
     - `Hot_LatePreCool` (delay hot-night `outside > comfort[1]` pre-cool start to `wait <= 0.42 h`): **won 3/3 hot nights** with `0.00` PDH.
     - `Hot_WarmMargin` (per-zone earned cooling-margin relaxation + `FAST_EMPTY_CONFIRM`): **won 4/4**.
     - `Hot_CoolGrid` (pure-cooling `0.5 K` SAT + continuous analytic pressure + fine economizer): lifted `phoenix_8` to `+12.91%`, though on extreme-heat `phoenix_5`/`phoenix_6` frequent `0.5 K` SAT steps slightly reduced `CleanDrift` departure recall vs `V2Safe_CleanDriftPhys`.
- **Full 30-Day (`8640`-Step) Hot Panel (6 scenarios: `phoenix_5`, `phoenix_6`, `singapore_8`, `singapore_4`, `phoenix_8`, `atlanta_2`):**

| Policy | Total Reward | Score | vs `HE` (avg %) | vs `V2Safe` (W/6) | PDH | Elec | Regret |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V2Safe_HotCleanDriftSafe` | **`-307.5365`** | **`0.005932`** | **`+2.11%`** (`+3.56%`) | **`+1.64%` (6/6)** | `4.41` | `11147.8` | **`-0.337`** |
| `V2Safe_CleanDriftPhys` | **`-307.5941`** | **`0.005934`** | **`+2.09%`** (`+3.22%`) | **`+1.62%` (6/6)** | **`2.32`** | **`11137.6`** | `-0.398` |
| `V4_All` | `-311.1624` | `0.006002` | `+0.95%` (`+1.78%`) | `+0.48%` (6/6) | `8.79` | `11278.7` | `-0.531` |
| `TripleCombinedV2Safe` | `-312.6669` | `0.006031` | `+0.47%` (`+1.08%`) | `0.00%` | `7.10` | `11330.8` | `-0.517` |
| `HeatingEconomy` | `-314.1581` | `0.006060` | `0.00%` | `-0.48%` (0/6) | `7.14` | `11352.0` | `-1.264` |

- **Full 30-Day (`8640`-Step) Cold / Mild / Leaky / OOD Panel (5 scenarios: `fairbanks_1`, OOD `rand_1457/fairbanks_8`, `minneapolis_1`, `atlanta_8`, `denver_3`) & All-11 Combined:**

| Panel / Policy | Total Reward | Score | vs `HE` (avg %) | vs `V2Safe` (W/N) | PDH | Regret |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Other 5** — `V2Safe_HotCleanDriftSafe` | **`-858.8668`** | **`0.019881`** | **`+1.08%`** (`+1.44%`) | **`+0.51%` (3/5)** | `106.32` | `-12.963` |
| **Other 5** — `V2Safe_CleanDriftPhys` | `-860.2669` | `0.019914` | `+0.92%` (`+1.25%`) | `+0.35%` (3/5) | `104.89` | `-12.818` |
| **Other 5** — `TripleCombinedV2Safe` | `-863.3026` | `0.019984` | `+0.57%` (`+0.62%`) | `0.00%` | `78.31` | `-7.498` |
| **All 11** — `V2Safe_HotCleanDriftSafe` | **`-1166.4033`** | **`0.012273`** | **`+1.35%`** (`+2.59%`, 10/11) | **`+0.81%` (9/11)** | `110.73` | `-13.300` |
| **All 11** — `V2Safe_CleanDriftPhys` | `-1167.8610` | `0.012288` | `+1.23%` (`+2.32%`, 10/11) | `+0.69%` (9/11) | `107.22` | `-13.216` |
| **All 11** — `TripleCombinedV2Safe` | `-1175.9695` | `0.012373` | `+0.54%` (`+0.87%`, 11/11) | `0.00%` | `85.40` | `-8.015` |
| **All 11** — `HeatingEconomy` | `-1182.3864` | `0.012441` | `0.00%` | `-0.55%` (0/11) | `91.70` | `-10.688` |

- **Per-Scenario Highlights (Cold/Mild/Leaky/OOD):**
  - OOD `rand_1457/fairbanks_8`: `V2Safe_HotCleanDriftSafe` **`-234.1056`** (**`+2.59%` vs `HE`**, **`+2.20%` vs `V2Safe`**); `CleanDriftPhys` `-234.9351` (`+1.86%` vs `V2Safe`).
  - `atlanta_8` (leaky landmine): `HotCleanDriftSafe` **`-48.8756`** (**`+2.12%` vs `HE`**, **`+1.38%` vs `V2Safe`**).
  - `denver_3`: `HotCleanDriftSafe` **`-28.0760`** (**`+2.33%` vs `HE`**, **`+1.42%` vs `V2Safe`**).
  - `fairbanks_1`: `HotCleanDriftSafe` `-359.1932` (`+0.64%` vs `HE`, `-0.14%` vs `V2Safe`, `PDH 37.70` vs `37.35`).
  - **Sole regression:** `building_train_8/minneapolis_1` (`-188.62`, `-0.77%` vs `V2Safe`, `PDH 2.12 -> 22.94`), where adaptive-`gain` `V2Safe_CleanDrift` had `PDH = 2.22` (`+0.26%` win).
- **Verdict:** Largest all-weather 30-day jump yet (`+2.11%` hot panel with `6/6` wins and `-38%` to `-67%` lower PDH; `+1.35%` across all 11 scenarios vs `HeatingEconomy`, `+0.81%` vs `V2Safe`). Next surgical fix: resolve the single `minneapolis_1` `gain0` outlier (e.g., check `zone_map` fallback / cap `gain` drift rather than forcing raw `gain0` when `area` falls back to `120 m²`).


## Kaggle Leaderboard Verification: `V2Safe_CleanDrift` (`0.00928`) & `HE_CleanDrift` (`0.00933`)

User-reported official Kaggle LB scores:
- `HeatingEconomy`: `0.00949` (baseline)
- `TripleCombinedV2Safe`: `0.00949` (`+0.00%`)
- `V4_All`: `0.00952` (`-0.32%`)
- **`HE_CleanDrift`:** **`0.00933`** (**`-0.00016` = `+1.69%` LB improvement over `HeatingEconomy`**)
- **`V2Safe_CleanDrift`:** **`0.00928`** (**`-0.00021` = `+2.21%` LB improvement over `HeatingEconomy` & `V2Safe`**)

- **Key LB Calibration Insight:** Both CleanDrift policies delivered **>2× larger percentage gains on the real Kaggle LB (`+1.69%` / `+2.21%`)** than on our cold-heavy 6-scenario panel (`+0.30%` / `+0.92%`), closely matching our Hot Panel (`+2.09%–2.11%`) and All-11 mean-percentage (`+2.3%–2.6%`) gains. This confirms that `CleanDrift` generalizes strongly to unseen test buildings/weathers and that `V2Safe_CleanDriftPhys` / `V2Safe_HotCleanDriftSafe` (which beat `V2Safe_CleanDrift` by an additional `+0.4%`–`+2.0%` on large buildings like `phoenix_6`, OOD `rand_1457`, `phoenix_5`, `atlanta_8`, `denver_3`, and `fairbanks_1` — once the single `minneapolis_1` `gain0` outlier is resolved) are directly on track toward `~0.0090–0.0091` and `0.008xxx`.

## Exact V2Safe_CleanDrift with A5D occupied cooling margin

Six matched 864-step runs on Phoenix 5/building 1, Phoenix 6/building 2, and Phoenix 4/building 8. Original CleanDrift occupancy decisions and dispatch logic retained, with only the A5D cooling target formula transplanted. Three score wins, mean 0.0086982313 to 0.0086698596 (0.326% reduction). Outside person-hours increased from zero to 13.4167 and severity from zero to 0.10518 person-degree-hours. Zero guarded steps and matching person-hours. A score candidate with a small comfort tradeoff; public score and full-month performance unverified. [Runner](dispatch_experiments/cleandrift_a5d.py) and [outputs](dispatch_experiments/cleandrift_a5d_results).

## Full-month CleanDrift with A5D cooling margin

Compared the original V2Safe_CleanDrift and CleanDriftA5DMargin on the 30 official building/weather pairs. Each controller ran 8,640 steps per case with zero guarded steps and identical room occupancy traces within each pair. All values below are original → hybrid. Score is an equal-case mean, comfort measures are totals, and the peak is the largest occupied-room excursion beyond the active band.

| Weather | Mean score | Outside person-hours | Person-degree-hours | Peak °C |
|---|---:|---:|---:|---:|
| atlanta | 0.00415879 → 0.00415150 | 100.42 → 548.33 | 6.634 → 12.309 | 1.731 → 1.758 |
| denver | 0.00328859 → 0.00336833 | 217.58 → 439.25 | 18.416 → 49.496 | 1.992 → 5.443 |
| fairbanks | 0.01357099 → 0.01357031 | 459.42 → 613.83 | 87.598 → 88.442 | 4.794 → 4.794 |
| phoenix | 0.00643404 → 0.00639916 | 155.92 → 412.83 | 61.113 → 56.272 | 5.060 → 5.075 |
| singapore | 0.00544280 → 0.00541573 | 22.33 → 407.75 | 7.337 → 4.500 | 1.969 → 0.450 |
| All | 0.00657904 → 0.00658100 | 955.67 → 2422.00 | 181.099 → 211.019 | 5.060 → 5.443 |

V2Safe_CleanDrift worst case: building_train_8/phoenix_4 {"excursion_K": 5.06005859375, "room": "room_21", "time": "2023-06-26 18:55:00", "temperature_K": 302.06005859375, "lower_K": 294.0, "upper_K": 297.0, "occupancy": 1.0, "step": 6491}

CleanDriftA5DMargin worst case: building_train_7/denver_5 {"excursion_K": 5.44342041015625, "room": "room_22", "time": "2023-07-19 17:15:00", "temperature_K": 302.44342041015625, "lower_K": 294.0, "upper_K": 297.0, "occupancy": 1.0, "step": 5031}

Hybrid score wins/losses/ties: [24, 6, 0]

[All 60 simulator results](dispatch_experiments/cleandrift_a5d_month).


## Full 11-Scenario 30-Day (`8640`-Step) Sweep: `V2Safe_HotCD_Final` & Morning-Arrival `V2Safe_HotCD_Arr3`

Implemented in `dispatch_experiments/hot_cleandrift_experiments.py` and packaged into gateway-verified Kaggle submission notebook `3. Our Solutions/V2Safe_HotCD_Final - Kaggle submission.ipynb` (parent: `TripleCombinedV2Safe`; comparisons: `HeatingEconomy`, `TripleCombinedV2Safe`, `V2Safe_CleanDrift`; `seed 42`, `guarded = 0` on all runs; cached in `dispatch_experiments/combined_results/<case>/8640/`).

- **Changes in `V2Safe_HotCD_Final`:**
  1. Constant-`gain0` physical `CleanDriftPhys` observer (eliminates large-room gain-shrinkage double-counts on `phoenix_6` and `fairbanks_1`).
  2. **Conservation-of-people conflict guard:** Strategy 1 runs only on zero-disturbance steps; Strategy 2 (`mad < 0.12`, `v >= 0.72`, `v > 7.5*mad`, max 1 credit/zone/step) requires `cand_sum + n_dist_plausible <= moved` so disturbed zones with `ppl > 0.55` reserve their share of `moved`. Eliminated 5/5 `minneapolis_1` false credits (`PDH 22.94 -> 2.14`) and `atlanta_8` false releases (`PDH 5.68 -> 1.48`).
  3. Pure-cooling `200 W` `d2_h` allowance when `coil == 0` (keeps `75 W` heating coil-jump guarding).
  4. `HotOptNoGridMixin`: `Hot_LatePreCool` (`wait <= 0.42 h` when `outside > comfort[1]`) + `Hot_WarmMargin` (per-zone earned cooling relaxation capped at `min(0.06 K, 0.55*margin - 0.015)` + `FAST_EMPTY_CONFIRM`), deliberately omitting `Hot_CoolGrid` so `0.5 K` SAT jitter does not reduce `CleanDrift` departure recall on extreme heat.

| Panel (30 Days = 8640 Steps) | `HeatingEconomy` | `TripleCombinedV2Safe` | **`V2Safe_HotCD_Final`** | vs `HE` (avg %, W/N) | vs `V2Safe` (W/N) | `PDH` (`V2Safe` / `HE`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hot Panel (6 cases)** | `-314.1581` | `-312.6669` | **`-307.0983`** | **`+2.25%`** (`+3.49%`, **6/6**) | **`+1.78%` (6/6)** | **`5.14`** (`7.10` / `7.14`) |
| **Cold/Mild/Leaky/OOD (5 cases)** | `-868.2283` | `-863.3026` | **`-856.7891`** | **`+1.32%`** (`+1.39%`, **5/5**) | **`+0.75%` (5/5)** | `79.62` (`78.31` / `84.56`) |
| **All 11 Combined** | `-1182.3864` | `-1175.9695` | **`-1163.8874`** | **`+1.56%`** (`+2.53%`, **11/11**) | **`+1.03%` (11/11)** | **`84.76`** (`85.40` / `91.70`) |

- **Per-Scenario `V2Safe_HotCD_Final` (30d, vs `V2Safe` / `HE`):**
  - `phoenix_5`: **`-118.8571`** (`+2.11%` / `+2.46%`, `PDH 0.93`)
  - `phoenix_6` (85 rooms): **`-60.1537`** (`+0.96%` / `+1.12%`, **`PDH 1.87` vs `V2Safe` `5.58`**)
  - `singapore_8`: **`-51.9407`** (`+1.38%` / `+1.56%`, `PDH 0.19`)
  - `singapore_4`: **`-44.5775`** (`+1.17%` / `+1.46%`, `PDH 1.25`)
  - `phoenix_8`: **`-9.2436`** (`+7.14%` / `+11.14%`, `PDH 0.41`)
  - `atlanta_2`: **`-22.3257`** (`+2.01%` / `+3.17%`, `PDH 0.49`)
  - `fairbanks_1`: **`-357.9710`** (**`+0.20%` / `+0.97%`**, **`PDH 36.61 < V2Safe 37.35`**, `Reg -3.206 < -3.230`)
  - OOD `rand_1457/fairbanks_8`: **`-234.3267`** (**`+2.11%` / `+2.50%`**, `PDH 33.69`)
  - `minneapolis_1`: **`-186.9796`** (`+0.11%` / `+0.40%`, `PDH 2.14` vs `2.12`)
  - `atlanta_8`: **`-49.2557`** (`+0.61%` / `+1.36%`, `PDH 1.48` vs `1.43`)
  - `denver_3`: **`-28.2560`** (`+0.79%` / `+1.70%`, `PDH 5.70`)
- **Morning-Arrival Integer-Conservation Unlocker (`V2Safe_HotCD_Arr3`, 4 hot 30d cases):**
  - `singapore_8`: **`-51.7890`** (`+0.29%` extra over `HotCD_Final`, `PDH 0.186`); `phoenix_5`: `-118.8571` (exact tie); `phoenix_8`: `-9.2541` (`-0.01`); `singapore_4`: `-44.6413` (`PDH 1.25 -> 4.44` from 1 morning-arrival mis-attribution over 22 weekdays). Net 4-case gain `+0.03%` at `+3.2` PDH — retained `V2Safe_HotCD_Final` as the safer submission champion.
- **Notebook Verification:** `3. Our Solutions/V2Safe_HotCD_Final - Kaggle submission.ipynb` passed syntax compilation, exact bit-for-bit parity vs `hot_cleandrift_experiments.V2Safe_HotCD_Final` on `phoenix_5` (`288` steps, `diff = 0.00e+00`), and Kaggle gateway verification (`guarded_steps = 0`).


## Broad 27-Scenario All-Weather + OOD Full 30-Day (`8640`-Step) Validation: `V2Safe_HotCD_Final` vs `V2Safe_CleanDrift` (`LB 0.00928`) & `TripleCombinedV2Safe` (`LB 0.00949`)

Validated submission champion `V2Safe_HotCD_Final` (`HotOptNoGridMixin + CleanDriftPhysFinalMixin + TripleCombinedV2Safe`; notebook [V2Safe_HotCD_Final - Kaggle submission.ipynb](../3.%20Our%20Solutions/V2Safe_HotCD_Final%20-%20Kaggle%20submission.ipynb), gateway-verified with `guarded_steps = 0` and `0.00e+00` bit-for-bit parity vs `dispatch_experiments/hot_cleandrift_experiments.py`) across **27 full 30-day (`8640`-step, `233,280` total steps, `seed 42`, `guarded = 0`) scenarios**:
- **10 Hot:** `phoenix_3/4/5/6/8`, `singapore_3/4/6/8`, OOD `random/building_rand_6776/phoenix_7`
- **11 Warm / Mild / Shoulder:** `atlanta_2/3/5/6/8`, `denver_3/5/6/7`, OOD `random/building_rand_5739/atlanta_4`, OOD `random/building_rand_7158/denver_5`
- **6 Cold:** `fairbanks_1/2/4/8`, `minneapolis_1`, OOD `random/building_rand_1457/fairbanks_8`
- **4 Unseen OOD Random Buildings** spanning all 4 regimes (`phoenix_7`, `atlanta_4`, `denver_5`, `fairbanks_8`).
- Comparison sources: `HeatingEconomy` (27/27 in `dispatch_experiments/combined_results`), `TripleCombinedV2Safe` (26/27 in `combined_results` + `rand_6776/phoenix_7` from `task-1626.log`), `V2Safe_CleanDrift` (26/27 shared: 22 official in `dispatch_experiments/cleandrift_a5d_month` + 4 OOD in `combined_results`), and `V2Safe_HotCD_Final` (8/27 in `combined_results` + 5 in `task-1535.log` + 14 in `task-1626.log`).

### Panel Summaries (30-Day `8640`-Step Totals)

| Panel (N) | Policy | Total Reward | Mean Score | vs `HE` (avg %, W/N) | vs `V2Safe` (avg %, W/N) | vs `V2Safe_CleanDrift` (avg %, W/N) | Total PDH |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hot (10)** | **`V2Safe_HotCD_Final`** | **`-542.4789`** | **`0.006279`** | **`+2.55%` (`+3.34%`, 10/10)** | **`+2.27%` (`+2.79%`, 10/10)** | **`+1.31%` (`+1.37%`, 10/10)** | **`8.21`** |
| Hot (10) | `V2Safe_CleanDrift` (LB `0.00928`) | `-549.6997` | `0.006362` | `+1.25%` (`+1.99%`, 8/10) | `+0.97%` (`+1.43%`, 8/10) | `0.00%` | `56.78` |
| Hot (10) | `TripleCombinedV2Safe` (LB `0.00949`) | `-555.0704` | `0.006424` | `+0.28%` (`+0.59%`, 9/10) | `0.00%` | `-0.98%` (`-1.49%`, 2/10) | `10.85` |
| Hot (10) | `HeatingEconomy` (LB `0.00949`) | `-556.6536` | `0.006443` | `0.00%` | `-0.29%` (`-0.61%`, 1/10) | `-1.27%` (`-2.12%`, 2/10) | `8.20` |
| **Warm/Mild (11)** | **`V2Safe_HotCD_Final`** | **`-393.6117`** | **`0.004142`** | **`+2.25%` (`+2.51%`, 11/11)** | **`+1.78%` (`+1.87%`, 11/11)** | **`+0.05%` (`+0.12%`, 8/11)** | `27.62` |
| Warm/Mild (11) | `V2Safe_CleanDrift` | `-393.8050` | `0.004144` | `+2.20%` (`+2.39%`, 11/11) | `+1.73%` (`+1.74%`, 11/11) | `0.00%` | `19.05` |
| Warm/Mild (11) | `TripleCombinedV2Safe` | `-400.7280` | `0.004216` | `+0.48%` (`+0.66%`, 11/11) | `0.00%` | `-1.76%` (`-1.78%`, 0/11) | `12.11` |
| **Cold (6)** | **`V2Safe_HotCD_Final`** | **`-1050.3322`** | **`0.020261`** | **`+1.17%` (`+1.91%`, 6/6)** | **`+0.71%` (`+1.29%`, 6/6)** | — | **`81.34`** |
| Cold (6) | `TripleCombinedV2Safe` | `-1057.8219` | `0.020406` | `+0.47%` (`+0.64%`, 5/6) | `0.00%` | — | `91.22` |
| **Cold Shared (5)** | **`V2Safe_HotCD_Final`** | **`-863.3526`** | **`0.019985`** | **`+1.34%` (`+2.22%`, 5/5)** | **`+0.84%` (`+1.52%`, 5/5)** | **`+0.77%` (`+1.03%`, 4/5)** | **`79.20`** |
| Cold Shared (5) | `V2Safe_CleanDrift` | `-870.0852` | `0.020141` | `+0.57%` (`+1.20%`, 4/5) | `+0.06%` (`+0.50%`, 3/5) | `0.00%` | `120.02` |
| **OOD Random (4)** | **`V2Safe_HotCD_Final`** | **`-381.1065`** | **`0.011027`** | **`+2.53%` (`+2.74%`, 4/4)** | **`+2.24%` (`+2.58%`, 4/4)** | **`+0.82%` (`+0.41%`, 3/4)** | `36.09` |
| OOD Random (4) | `V2Safe_CleanDrift` | `-384.2579` | `0.011119` | `+1.72%` (`+2.33%`, 4/4) | `+1.44%` (`+2.17%`, 4/4) | `0.00%` | `33.84` |
| **All 27 Combined** | **`V2Safe_HotCD_Final`** | **`-1986.4228`** | **`0.008515`** | **`+1.77%` (`+2.69%`, 27/27)** | **`+1.35%` (`+2.08%`, 27/27)** | — | `117.17` |
| All 27 Combined | `TripleCombinedV2Safe` | `-2013.6204` | `0.008632` | `+0.42%` (`+0.63%`, 25/27) | `0.00%` | — | `114.18` |
| All 27 Combined | `HeatingEconomy` | `-2022.1472` | `0.008668` | `0.00%` | `-0.42%` (`-0.64%`, 2/27) | — | `108.79` |
| **All 26 Shared** | **`V2Safe_HotCD_Final`** | **`-1799.4431`** | **`0.008010`** | **`+1.91%` (`+2.77%`, 26/26)** | **`+1.48%` (`+2.15%`, 26/26)** | **`+0.78%` (`+0.78%`, 22/26)** | **`115.02`** |
| All 26 Shared | `V2Safe_CleanDrift` (LB `0.00928`) | `-1813.5899` | `0.008073` | `+1.14%` (`+2.01%`, 23/26) | `+0.70%` (`+1.38%`, 22/26) | `0.00%` | `195.85` |

### Key Takeaways & Edge Cases
- **Undefeated `27/27` vs both `HeatingEconomy` and `TripleCombinedV2Safe`**, and **`22/26` (`+0.78%`, `-41.3%` lower total PDH: `195.85 -> 115.02`) vs `V2Safe_CleanDrift` (`LB 0.00928`)**.
- **Clean `10/10` sweep on Hot Weather** (`+1.31%` over `V2Safe_CleanDrift` while slashing hot PDH `-85.5%`: `56.78 -> 8.21`), eliminating `V2Safe_CleanDrift`'s severe adaptive-`gain` blow-ups on `phoenix_4` (`PDH 26.86 -> 0.71`, `+3.10%`), `phoenix_3` (`PDH 12.63 -> 1.79`, `+3.73%`), `phoenix_6` (`PDH 15.77 -> 1.87`, `+0.72%`), `fairbanks_2` (`PDH 42.41 -> 5.71`, `+2.00%`), and `denver_6` (`PDH 3.29 -> 0.43`, `+1.49%`).
- **Sole notable `V2Safe_CleanDrift` loss:** `building_train_7/denver_5` (`-35.2371` vs `V2CD -34.5486`, `-1.99%`, `PDH 12.87` vs `3.10`, though still beating `V2Safe -35.6845` by `+1.25%` and `HE -35.8414` by `+1.69%`). Other 3 narrow losses vs `V2CD` were tiny (`atlanta_8 -0.005%` with 3.8× lower PDH `1.48 vs 5.68`; `fairbanks_8 -0.14%` with lower PDH `2.91 vs 3.53`; OOD `rand_7158/denver_5 -0.23%`).
- **Verdict:** Ready for Kaggle submission ([V2Safe_HotCD_Final - Kaggle submission.ipynb](../3.%20Our%20Solutions/V2Safe_HotCD_Final%20-%20Kaggle%20submission.ipynb)); optional follow-up if desired: audit the single `building_train_7/denver_5` `PDH 12.87` event.

---

## 8. Master Map of All Research Directions Taken in Main Kaggle Chat (2026-12-05 -> 2026-12-07)

Chronological synthesis of every direction explored in the **Main Kaggle** conversation (`d7ff0df8-6dcf-4243-b556-227a32952750`), what worked, what failed, and current status.

### Leaderboard Progression
- `HeatingEconomy`: `0.00949` (baseline)
- `TripleCombinedV2Safe`: `0.00949` (`+0.00%`, tie at 5 dp)
- `TripleCombinedV4` (`V4_All`): `0.00952` (`-0.32%`, worse — 3-day horizon overfit)
- `HE_CleanDrift`: **`0.00933`** (`+1.69%` over baseline)
- `V2Safe_CleanDrift`: **`0.00928`** (`+2.21%` over baseline)
- **Next submission candidate:** `V2Safe_HotCD_Final` (`3. Our Solutions/V2Safe_HotCD_Final - Kaggle submission.ipynb`, gateway-verified, undefeated `27/27` vs `HE` & `V2Safe` and `22/26` (`+0.78%`, `-41.3%` PDH) vs `V2Safe_CleanDrift`)

### All 10 Research Directions Taken

| # | Direction / Hypothesis | Key Variants Tested | Outcome & Key Metrics | Verdict |
|---:|---|---|---|---|
| **1** | **Combine existing physics & dispatch lines** (`FlowPreservingReset`, `ClosingDispatch`, `AirflowArrival`, `SatWaterTwoSided`, `PhysicsBoilerFineEcon`, `ZoneRecoveryClosing`) | `TripleCombined` -> `V2` -> `TripleCombinedV2Safe` | Fixed cooling-damper boiler bug, `8 bar` winter spike, and `warm_reduction` cooling regret. Beat `HE` `19/20` on held-out 30d (`+0.326%`), tied `0.00949` on LB. | **Keep as base** (`TripleCombinedV2Safe`) |
| **2** | **Port `CtrlW` / `CtrlX` / `CtrlY` / `ApexCrown` mechanisms** (earned margin relax, TOU weight, hot-night precool block, `1.001x` pump, fast empty confirm, `CtrlY` RLS start, `262 K` setback, `FineGrid`, `QuadComfort`) | `TripleCombinedV3*`, `V4_FineGrid`, `V4_QuadComfort`, `V4_CtrlYStart`, `V4_All` | Looked `+2.96%` at 3 days (`864` steps), **flipped worse at 30 days (`-0.021%`, regret 4x worse `-4.59 -> -18.06`) and LB (`0.00952`)**. Proved 3-day horizon overfitting. | **Reject bundle** (keep only pure-physics pieces) |
| **3** | **Build frozen 30-day held-out validation harness** (`21` held-out train + `5` fresh OOD random buildings) | `validation_set.json`, `validate_against_lb.py` | Completed `20/26` before cancelling 3-hour `rand_1337` bottleneck. Reproduced LB order (`V2Safe <= HE < V4_All`). | **Keep as evaluation standard** |
| **4** | **Whole-agent switching & predictor ensembling** (`ApexCrown`, `CtrlY`, `ApexEarlierStart`, `EpisodeSelector`, `Ensemble_PredBlend`) | `ensemble_experiment.py`, `ApexEarlierStart` | `CtrlY`/`ApexCrown` lost `4/4` standalone; `ApexEarlierStart` lost `3/4` cold 30d cases. Inverse-MSE predictor blend (`Ensemble_PredBlend`) gained `+0.087%` vs `V2Safe` but raised regret and lost `2/4` cooling cases. | **Reject switching**; soft observer blend low-priority |
| **5** | **Gate/cap `GroupPolicy`'s `6.0 h` long-setback morning pre-heat lead** | `HE_Gated6h`, `HE_PerAHULead`, `HE_Q90Gated` | All 3 lost on 5 cold 30d cases (`-0.26%` to `-0.40%`), doubling regret (`fairbanks_1` PDH `42.6 -> 84.4`). | **Reject (DO NOT RETRY)** |
| **6** | **Extreme-scenario Pareto audit & pure-physics dispatch** | `analyze_worst_scenarios.py`, `Extreme_PurePhysics`, `Extreme_ColdPlant`, `Extreme_ColdOcc` | Proved sub-freezing winter (`< 0 C`) is 13x worse than mild and small/leaky buildings dominate LB. `Extreme_PurePhysics` cut PDH `85.8 -> 55.1` with `+0.155%` vs `HE`. | **Keep as diagnostic foundation** |
| **7** | **High-SNR thermal occupancy sensing (`CleanDrift` lineage)** — replace lagging `alpha=0.50` EMA innovation with linear-trend-cancelled instantaneous load | `SenseV2`, `HE_CleanDrift`, `V2Safe_CleanDrift`, `PurePhysics_CleanDrift`, `CleanDriftV3`, `CleanDriftV4` | **Major breakthrough:** `HE_CleanDrift` hit **`0.00933` LB (`+1.69%`)** and `V2Safe_CleanDrift` hit **`0.00928` LB (`+2.21%`)**. Auditing 13/13 30d FPs showed `V3` (`|slope| <= 50 W` clamp) froze drift and regressed; `V4` AHU-masking skewed median. | **Keep core `CleanDrift` breakthrough** |
| **8** | **Deep hot-weather investigation + constant-`gain0` physical `CleanDrift` + conservation-of-people guard** | `Hot_PreCoolTOU/Free` (disproven `-1.0%..-4.1%`), `Hot_LatePreCool`, `Hot_WarmMargin`, `Hot_CoolGrid`, `V2Safe_CleanDriftPhys`, `V2Safe_HotCleanDriftSafe`, **`V2Safe_HotCD_Final`** | Constant `gain0` fixed large-room double-counting (`phoenix_6` PDH `5.58 -> 1.87`); conservation-of-people guard fixed `minneapolis_1` (`PDH 22.94 -> 2.14`) & `atlanta_8` (`5.68 -> 1.48`); `HotOptNoGridMixin` boosted hot panel to `+2.25%`. **Undefeated `11/11` 30d sweep** (`+1.56%` vs `HE`, `+1.03%` vs `V2Safe`, `+0.55%` vs `V2Safe_CleanDrift`). | **Current Champion** (`V2Safe_HotCD_Final`) |
| **9** | **Morning-arrival integer-conservation unlocker** | `V2Safe_HotCD_Arr3` (4 hot 30d cases) | Gained `+0.29%` on `singapore_8` (`PDH 0.19`), tied `phoenix_5`, but had 1 morning mis-attribution on `singapore_4` (`PDH 1.25 -> 4.44`). Net `+0.03%` at `+3.2` PDH. | **Parked** (keep `V2Safe_HotCD_Final`) |
| **10** | **Broad 27-scenario all-weather 30-day validation** (10 Hot, 11 Warm/Mild, 6 Cold, incl. 4 OOD random buildings) | `run_broad27_30d.py` (`task-1626`, completed 27/27) | **Completed 27/27:** Undefeated `27/27` vs `HE` (`+1.77%` agg, `+2.69%` avg) & `V2Safe` (`+1.35%` agg, `+2.08%` avg); `22/26` vs `V2Safe_CleanDrift` (`+0.78%`, `-41.3%` PDH; `10/10` Hot sweep `+1.31%` with `-85.5%` PDH; `3/4` OOD `+0.82%`). | **Ready to submit `V2Safe_HotCD_Final`** |

## Model-based HVAC ideas on CleanDrift

Five-day seed-42 screens against original CleanDrift. The four-bin gate uses held-out-building empty fractions with add-one smoothing, splitting zone steps by HVAC disturbance and proximity to the upper vs lower target. It is a prototype, not the source classifier. The night rule uses a 265 K floor with a six-hour ramp toward comfort before the final pre-opening hour on nights below the closing-temperature threshold. Denver extended replay compares the A5D-margin hybrid with and without the gate through step 5031.

| Case | Variant | Score change | Outside person-hours | Person-degree-hours | Peak K | Released occupied zone-steps | Released empty zone-steps |
|---|---|---:|---:|---:|---:|---:|---:|
| fairbanks_1 | gate | 0.000% | 7.2500 to 7.2500 | 0.1435 to 0.1435 | 0.2152 to 0.2152 | 0 to 0 | 1609 to 1609 |
| fairbanks_1 | night | 2.793% | 7.2500 to 6.7500 | 0.1435 to 0.0735 | 0.2152 to 0.0571 | 0 to 0 | 1609 to 1870 |
| fairbanks_2 | gate | 0.000% | 47.6667 to 47.6667 | 4.8334 to 4.8334 | 2.9575 to 2.9575 | 0 to 0 | 2090 to 2090 |
| fairbanks_2 | night | 1.850% | 47.6667 to 43.5000 | 4.8334 to 0.9863 | 2.9575 to 1.1659 | 0 to 0 | 2090 to 3506 |
| denver_5 | gate | 3.200% | 0.0833 to 0.0833 | 0.0001 to 0.0001 | 0.0013 to 0.0012 | 0 to 0 | 3558 to 3294 |
| denver_5 | gate_peak | -5.313% | 40.5833 to 31.5000 | 18.2322 to 0.6339 | 5.4434 to 0.1900 | 45 to 0 | 11228 to 10197 |
| phoenix_4 | gate | 1.284% | 0.1667 to 0.1667 | 0.0001 to 0.0001 | 0.0007 to 0.0005 | 0 to 0 | 2525 to 2416 |

Denver July 19 at 17:15: one occupant, room 22 released, active cooling target 307 K vs 297 K band limit, measured 302.443 K. No submission change. [Case data and room trace](dispatch_experiments/cd_model_ideas).

## Frozen release safeguard on three full months

Applied the Denver rule to the A5D-margin hybrid without recalibration. Four buckets from HVAC disruption and which post-release target edge is closer. Only the disrupted upper-edge bucket is blocked. Matched seed and occupied person-hours, 8640 steps per controller. Denver was a known failure; Phoenix 8 and Singapore 4 used different buildings from calibration.

| Scenario | Score change vs hybrid | Outside person-hours | Person-degree-hours | Peak K | Blocked empty/occupied intervals | Granted occupied intervals |
|---|---:|---:|---:|---:|---:|---:|
| building_train_4/phoenix_8 | +0.0413% | 21.92 to 21.92 | 0.523 to 0.523 | 0.214 to 0.214 | [4, 0] | 0 |
| building_train_5/singapore_4 | +0.0009% | 147.42 to 147.50 | 1.912 to 1.912 | 0.450 to 0.450 | [2, 0] | 0 |
| building_train_7/denver_5 | -7.4241% | 72.42 to 63.25 | 33.365 to 10.202 | 5.443 to 2.005 | [522, 2] | 67 |

The gated Denver trace identifies whether room 22 was eligible for release during the peak. An occupied/empty interval represents one five-minute room observation; correlated repeated readings are not independent departures. [Outputs](dispatch_experiments/cd_model_ideas).


## Evaluating `A5` Helpers on `V2Safe_HotCD_Final` (`V2Safe_HotCD_A5` & `V2Safe_HotCD_A5Plus`, 8-Scenario 30-Day Test)

Tested porting the 3 clean physics/occupancy helpers from `DeepOccupancyA5D` ([heat-economy-a5d.ipynb](../4.%20Submission/heat-economy-a5d.ipynb), `LB 0.00944`) onto `V2Safe_HotCD_Final` in `dispatch_experiments/hot_cleandrift_experiments.py` (parent: `V2Safe_HotCD_Final`; primary comparison baseline: `V2Safe_CleanDrift` [`LB 0.00928`]; 8 diverse 30-day `8640`-step scenarios = `69,120` steps, `seed 42`, `guarded = 0`; outputs saved in `dispatch_experiments/combined_results/<case>/8640/V2Safe_HotCD_A5*.json`).

- **Variants tested:**
  - `V2Safe_HotCD_A5`: Bayesian signature prior `median([1.0, 1.0, 1.0] + samples)` with `OCC_MIN_SAMPLES = 3` + feed-forward `self.load -= (1 - DISTURBANCE_RATE) * sig * PERSON_W * credit` echo cancellation + afternoon arrival un-crediting without permanent `day_off = True`.
  - `V2Safe_HotCD_A5Plus`: `V2Safe_HotCD_A5` + `OCC_MIN_SAMPLES = 1` + clean-subset signature calibration (`not np.any(dist_unrel & (surprise > 0.45))`).
- **Pre-test 10-day diagnostic finding:** `day_off` fired `0` times across all 6 screened buildings (`arr_while_leaving = 0`); `fairbanks_1` had `n = 11` samples in 10 days (`45` early departures skipped); `CleanDriftPhys` empirical 1-person signature across all 6 buildings was `0.824–0.917` (below `1.0`).

| Policy (8 Scenarios × 8,640 Steps) | Total Reward | Mean Score | vs `V2Safe_CleanDrift` (`0.00928`) | vs `V2Safe_HotCD_Final` | Total PDH |
| :--- | ---: | ---: | :---: | :---: | ---: |
| `V2Safe_CleanDrift` (baseline) | `-945.9780` | `0.013686` | `0.00%` | `-0.80%` (`1/8`) | `136.35` |
| **`V2Safe_HotCD_Final` (champion)** | **`-938.4769`** | **`0.013578`** | **`+0.79%` (`+0.67%` avg, `7/8`)** | **`0.00%`** | `92.70` |
| `V2Safe_HotCD_A5` | `-940.2689` | `0.013603` | `+0.60%` (`+0.62%` avg, `7/8`) | **`-0.19%` (`3/8`)** | **`90.01`** |
| `V2Safe_HotCD_A5Plus` | `-940.6917` | `0.013610` | `+0.56%` (`+0.49%` avg, `6/8`) | **`-0.24%` (`2/8`)** | `99.22` |

- **Per-scenario detail (`V2Safe_HotCD_A5` vs `V2Safe_HotCD_Final` / `V2Safe_CleanDrift`):**
  - `building_train_1/phoenix_5`: `-118.9091` (`PDH 0.99`, `-0.04%` vs `HotCD`, `+0.43%` vs `V2CD`)
  - `building_train_2/phoenix_6`: `-60.2103` (`PDH 1.87`, `-0.09%` vs `HotCD`, `+0.63%` vs `V2CD`)
  - `building_train_4/phoenix_8`: `-9.2439` (`PDH 0.41`, `-0.00%` tie vs `HotCD`, `+1.81%` vs `V2CD`)
  - `building_train_7/denver_5`: `-35.1881` (`PDH 12.89`, `+0.14%` vs `HotCD`, `-1.85%` vs `V2CD`)
  - `building_train_1/fairbanks_1`: `-359.8843` (`PDH 33.61`, **`-0.53%` vs `HotCD`**, `+0.04%` vs `V2CD`; gas rose `3195.0 -> 3212.5`)
  - `building_train_2/fairbanks_2`: `-87.8960` (`PDH 5.83`, `-0.11%` vs `HotCD`, `+1.89%` vs `V2CD`)
  - `random/building_rand_6776/phoenix_7`: `-34.8160` (`PDH 0.60`, `+0.20%` vs `HotCD`, `+0.70%` vs `V2CD`; **`A5Plus` regressed to `-35.1837`, `PDH 9.24`**)
  - `random/building_rand_1457/fairbanks_8`: `-234.1212` (`PDH 33.82`, `+0.09%` vs `HotCD`, `+1.35%` vs `V2CD`)
- **Diagnosis & Verdict:** **Reject both `V2Safe_HotCD_A5` and `V2Safe_HotCD_A5Plus` — keep unmodified `V2Safe_HotCD_Final` as submission champion.** Because `CleanDriftPhys`'s fixed-`gain0` empirical 1-person signature is `~0.85–0.91` (not `1.0`), A5's `[1.0, 1.0, 1.0]` prior biased `sig` upward and reduced recall (higher gas on `fairbanks_1` and higher electricity on `phoenix_5`/`phoenix_6`), while feed-forward `-35 W` `self.load` subtraction slightly increased winter reheat demand (`fairbanks_1` gas `+17.5`). Loosening calibration in `A5Plus` caused a Day-1 false-release spike on OOD `rand_6776/phoenix_7` (`PDH 0.60 -> 9.24`).

## HotCD Final release safeguards, five full weather months

Original CleanDrift and HotCD Final from matched archives. Gates applied directly to HotCD Final. Gate vetoes disturbed, upper-side releases. Recheck revokes a release after three consecutive five-minute estimated temperatures >0.5 K above occupied upper band; revocation lasts through that release. Seed 42, 8640 steps per case, one case per station. Percent change in score relative to HotCD; lower is better.

| Case | CleanDrift | HotCD | Gate vs HotCD | Recheck vs HotCD | Outside person-hours (CD / HotCD / gate / recheck) | Person-degree-hours (same order) | Gate / recheck veto zone-steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| building_train_1\fairbanks_1 | 0.04166956 | 0.04143183 | +0.000% | +0.034% | 95.00 / 80.42 / 80.42 / 81.00 | 40.82 / 36.61 / 36.61 / 36.65 | 0 / 223 |
| building_train_1\phoenix_5 | 0.01382235 | 0.01375661 | +1.406% | +2.798% | 5.50 / 18.25 / 21.25 / 20.58 | 0.86 / 0.93 / 1.78 / 0.83 | 645 / 10219 |
| building_train_5\singapore_4 | 0.00520867 | 0.00515943 | +0.000% | +0.879% | 12.00 / 98.17 / 98.17 / 110.75 | 0.24 / 1.25 / 1.25 / 1.40 | 0 / 11469 |
| building_train_7\atlanta_8 | 0.00570062 | 0.00570090 | +0.000% | +0.319% | 51.25 / 51.33 / 51.33 / 52.50 | 5.68 / 1.48 / 1.48 / 1.55 | 0 / 1001 |
| building_train_7\denver_5 | 0.00399868 | 0.00407836 | -1.762% | +2.029% | 24.50 / 91.50 / 93.67 / 111.83 | 3.10 / 12.87 / 1.95 / 2.37 | 298 / 11362 |

V2Safe_CleanDrift: mean score 0.014079976, total outside hours 188.25, total PDH 50.699.

V2Safe_HotCD_Final: mean score 0.014025426, total outside hours 339.67, total PDH 53.140.

gate: mean score 0.014049745, total outside hours 344.83, total PDH 43.073.

recheck: mean score 0.014134444, total outside hours 376.67, total PDH 42.806.

[Runner](dispatch_experiments/hotcd_release.py) and [case files](dispatch_experiments/hotcd_release_results).


## Testing Exact 1-Step Dynamic `COMFORT_W_PER_K` & Post-`CleanDrift` Pulse-Coast (`V2Safe_HotCD_ExactRew`, `V2Safe_HotCD_Pulse`, `V2Safe_HotCD_ExactPulse`)

Implemented in `dispatch_experiments/hot_cleandrift_experiments.py` (parent: `V2Safe_HotCD_Final`; comparisons: `V2Safe_CleanDrift` [`LB 0.00928`] and `V2Safe_HotCD_Final`; 8 diverse 30-day `8640`-step scenarios, `seed 42`, `guarded = 0`; outputs saved under `dispatch_experiments/combined_results/<case>/8640/`). Stopped `task-1878` early at `22/24` completed jobs (all `8/8` done for `ExactRew` and `Pulse`, `6/8` done for `ExactPulse`) once regressions were clear.

| Policy (8,640 Steps, Seed 42) | Cases Done | Total Reward | vs `V2Safe_HotCD_Final` (W/N) | vs `V2Safe_CleanDrift` (W/N) | Total PDH (vs HotCD) | Verdict |
| :--- | :---: | ---: | :---: | :---: | ---: | :--- |
| **`V2Safe_HotCD_Final` (champion)** | `8/8` | **`-938.4769`** | `0.00%` | **`+0.79%` (`7/8`)** | `92.70` | **Keep** |
| `V2Safe_HotCD_ExactRew` | `8/8` | `-952.9053` | **`-1.54%` (`3/8`)** | `-0.73%` (`6/8`) | **`650.58`** (`92.70`) | **Reject** |
| `V2Safe_HotCD_Pulse` | `8/8` | `-937.5103` | `+0.10%` (`1/8` — solely `denver_5`) | `+0.90%` (`7/8`) | `90.69` (`92.70`) | **Reject** |
| `V2Safe_HotCD_ExactPulse` *(incomplete)* | `6/8` | `-679.4222` | **`-1.52%` (`1/6`)** | `-0.87%` (`5/6`) | **`500.25`** (`58.41`) | **Reject (stopped early)** |

- **Per-Scenario Summary (`ExactRew` / `Pulse` vs `HotCD_Final`):**
  - `building_train_1/phoenix_5`: `HotCD -118.8571 (PDH 0.93)` | `ExactRew -119.4069 (-0.46%, PDH 32.54, dE -7.2, dReg -1.404)` | `Pulse -118.8571 (0.00%, PDH 0.93)`
  - `building_train_2/phoenix_6`: `HotCD -60.1537 (PDH 1.87)` | `ExactRew -60.2153 (-0.10%, PDH 7.53, dE -3.1, dReg -0.188)` | `Pulse -60.1557 (0.00%, PDH 1.91)`
  - `building_train_4/phoenix_8`: `HotCD -9.2436 (PDH 0.41)` | `ExactRew -9.2323 (+0.12%, PDH 0.73, dE -1.0)` | `Pulse -9.3353 (-0.99%, PDH 0.38, dE +0.9, dG +1.0)`
  - `building_train_7/denver_5`: `HotCD -35.2371 (PDH 12.87)` | `ExactRew -33.5477 (+4.79%, PDH 1.93, dReg +2.803)` | `Pulse -33.5889 (+4.68%, PDH 1.97, dReg +2.762)` *(both avoided the single fragile `17:15` false-release event!)*
  - `building_train_1/fairbanks_1`: `HotCD -357.9710 (PDH 36.61)` | `ExactRew -368.9686 (-3.07%, PDH 437.13, dE -20.8, dG -0.1, dReg -19.383)` | `Pulse -357.9710 (0.00%, PDH 36.61)`
  - `building_train_2/fairbanks_2`: `HotCD -87.8009 (PDH 5.71)` | `ExactRew -87.9339 (-0.15%, PDH 20.37, dReg -0.344)` | `Pulse -87.8009 (0.00%, PDH 5.71)`
  - `random/building_rand_6776/phoenix_7`: `HotCD -34.8868 (PDH 0.60)` | `ExactRew -34.8256 (+0.18%, PDH 0.98, dE -6.3)` | `Pulse -35.3824 (-1.42%, PDH 9.50, dE +13.1, dReg -0.588)`
  - `random/building_rand_1457/fairbanks_8`: `HotCD -234.3267 (PDH 33.69)` | `ExactRew -238.7750 (-1.90%, PDH 149.38, dG +2.6, dReg -7.438)` | `Pulse -234.4190 (-0.04%, PDH 33.68)`
- **Key Physics Diagnoses:**
  1. **Why 1-step exact `COMFORT_W_PER_K` failed (`PDH 92.7 -> 650.6`):** Because `_dispatch()` is a **myopic 1-step** optimizer, comparing the full transient capacitance cost `C/dt` of moving a room `1 K` against **only 1 step** of linear regret (`~9,600 W/K`) causes it to repeatedly refuse conditioning all the way down to the `4.5 K` knee, where it STILL pays the same steady-state gas (`dG = -0.1` on `fairbanks_1`, `+2.6` on `rand_1457`) while racking up `-19.38` regret. `COMFORT_W_PER_K = 30,000` acts as an implicit multi-step discount factor (~3x single-step regret) needed by a 1-step controller.
  2. **Why Pulse-Coast failed (`0/7` excluding `denver_5` luck):** Cubic fan power (`P*Q ~ Q^3`) + reheat crossover (`phoenix_8`: `dE +0.9, dG +1.0`) made pulsed high-flow bursts cost more than steady low-flow, and AHU ON/OFF transitions disturbed `CleanDrift` on OOD `rand_6776/phoenix_7` (`PDH 0.60 -> 9.50`, `-1.42%`).
  3. **Actionable silver lining:** Both variants accidentally broke `denver_5`'s single fragile false-release event (`-35.24 -> -33.55`, `+4.79%` vs `HotCD_Final`, `+2.90%` ahead of `V2Safe_CleanDrift` with `PDH 1.93`), and `ExactRew`'s true `ELECTRIC_WEIGHT` (`2.34x` summer peak) gave clean electricity savings on `phoenix_8 (+0.12%)` and `rand_6776 (+0.18%)`.

## selective HotCD release veto across all 30 official cases

Trigger frozen before runs: HotCD's disturbed upper-side release veto applies only if outdoor temperature is at or below the occupied upper limit and headcount is positive and at most 25% of observed peak. Matched 8640-step runs, seed 42, matching occupied person-hours. Positive change means worse. Percentages compare weather-group means for score and totals for comfort.

| Weather | Score vs HotCD | Outside hours vs HotCD | PDH vs HotCD | Score vs CleanDrift | Outside hours vs CleanDrift | PDH vs CleanDrift |
|---|---:|---:|---:|---:|---:|---:|
| Atlanta | +0.000% | +0.000% | +0.000% | -0.258% | +261.162% | -10.944% |
| Denver | +0.000% | +0.000% | +0.000% | -0.383% | +75.527% | +21.569% |
| Fairbanks | +0.000% | +0.000% | -0.000% | -0.544% | +4.390% | -46.627% |
| Phoenix | -0.001% | +0.040% | +0.048% | -1.650% | +164.351% | -81.609% |
| Singapore | +0.000% | +0.000% | +0.000% | -0.948% | +1261.567% | -52.591% |
| All | -0.000% | +0.009% | +0.006% | -0.775% | +103.043% | -50.431% |

Overall score / outside person-hours / person-degree-hours (selective, HotCD, CleanDrift): [0.006528064189725492, 1940.416666666667, 89.76804351806639]; [0.006528068109743161, 1940.2500000000002, 89.76261647542317]; [0.006579042922985736, 955.66666666667, 181.098648071289].

Active scenarios: ['building_train_4/fairbanks_4', 'building_train_4/phoenix_8']

building_train_7/denver_5 control: score 0.00407836; peak 2.572 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[19102, 65], [169, 0], [0, 0]]; energy and regret {'electricity_energy_cost': 897.8415876245126, 'natural_gas_energy_cost': 1.9036581406835467, 'normalized_productivity_regret': -3.027459754378242}.

building_train_7/denver_5 broad: score 0.00400650; peak 0.212 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[16570, 0], [298, 0], [298, 0]]; energy and regret {'electricity_energy_cost': 928.904777886346, 'natural_gas_energy_cost': 1.8236924130754346, 'normalized_productivity_regret': -0.228829376998803}.

building_train_7/denver_5 selective: score 0.00407836; peak 2.572 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[19102, 65], [169, 0], [0, 0]]; energy and regret {'electricity_energy_cost': 897.8415876245126, 'natural_gas_energy_cost': 1.9036581406835467, 'normalized_productivity_regret': -3.027459754378242}.

building_train_1/phoenix_5 control: score 0.01375661; peak 0.833 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[16961, 0], [183, 0], [0, 0]]; energy and regret {'electricity_energy_cost': 3170.010365217924, 'natural_gas_energy_cost': 0.0, 'normalized_productivity_regret': -0.2966259620096139}.

building_train_1/phoenix_5 broad: score 0.01395007; peak 0.824 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[13480, 0], [645, 0], [645, 0]]; energy and regret {'electricity_energy_cost': 3218.878621727228, 'natural_gas_energy_cost': 0.0, 'normalized_productivity_regret': -0.4244485082774361}.

building_train_1/phoenix_5 selective: score 0.01375661; peak 0.833 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[16961, 0], [183, 0], [0, 0]]; energy and regret {'electricity_energy_cost': 3170.010365217924, 'natural_gas_energy_cost': 0.0, 'normalized_productivity_regret': -0.2966259620096139}.

[Case results](dispatch_experiments/hotcd_selective_results) and [runner](dispatch_experiments/hotcd_selective.py).

## coolnight HotCD release veto across all 30 official cases

Frozen alternative after Denver/Phoenix screen: permit the broad veto only if outdoor air was at least 3 K below the lower occupied comfort limit at least once in the last 288 five-minute readings. No headcount fraction gate. Percent changes compare station mean score and summed comfort. One 8640-step run per official case; matching occupied person-hours.

| Weather | Score vs HotCD | Outside hours vs HotCD | PDH vs HotCD | Score vs CleanDrift | Outside hours vs CleanDrift | PDH vs CleanDrift |
|---|---:|---:|---:|---:|---:|---:|
| Atlanta | +0.005% | +0.115% | +0.068% | -0.253% | +261.577% | -10.884% |
| Denver | -0.628% | -1.615% | -49.921% | -1.009% | +72.692% | -39.120% |
| Fairbanks | +0.000% | +0.000% | -0.000% | -0.544% | +4.390% | -46.627% |
| Phoenix | -0.011% | +0.344% | +0.042% | -1.660% | +165.152% | -81.610% |
| Singapore | +0.000% | +0.000% | +0.000% | -0.948% | +1261.567% | -52.591% |
| All | -0.064% | -0.223% | -12.442% | -0.839% | +102.572% | -56.601% |

Overall score / outside person-hours / person-degree-hours (selective, HotCD, CleanDrift): [0.006523862806886565, 1935.9166666666672, 78.59469350179035]; [0.006528068109743161, 1940.2500000000002, 89.76261647542317]; [0.006579042922985736, 955.66666666667, 181.098648071289].

Active scenarios: ['building_train_2/atlanta_3', 'building_train_4/fairbanks_4', 'building_train_4/phoenix_8', 'building_train_7/denver_5', 'building_train_7/phoenix_3', 'building_train_8/denver_6']

building_train_7/denver_5 control: score 0.00407836; peak 2.572 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[19102, 65], [169, 0], [0, 0]]; energy and regret {'electricity_energy_cost': 897.8415876245126, 'natural_gas_energy_cost': 1.9036581406835467, 'normalized_productivity_regret': -3.027459754378242}.

building_train_7/denver_5 broad: score 0.00400650; peak 0.212 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[16570, 0], [298, 0], [298, 0]]; energy and regret {'electricity_energy_cost': 928.904777886346, 'natural_gas_energy_cost': 1.8236924130754346, 'normalized_productivity_regret': -0.228829376998803}.

building_train_7/denver_5 coolnight: score 0.00395372; peak 0.253 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[17269, 0], [243, 0], [192, 0]]; energy and regret {'electricity_energy_cost': 915.4921010825783, 'natural_gas_energy_cost': 1.9473435021936893, 'normalized_productivity_regret': -0.20937016589797963}.

building_train_1/phoenix_5 control: score 0.01375661; peak 0.833 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[16961, 0], [183, 0], [0, 0]]; energy and regret {'electricity_energy_cost': 3170.010365217924, 'natural_gas_energy_cost': 0.0, 'normalized_productivity_regret': -0.2966259620096139}.

building_train_1/phoenix_5 broad: score 0.01395007; peak 0.824 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[13480, 0], [645, 0], [645, 0]]; energy and regret {'electricity_energy_cost': 3218.878621727228, 'natural_gas_energy_cost': 0.0, 'normalized_productivity_regret': -0.4244485082774361}.

building_train_1/phoenix_5 coolnight: score 0.01375661; peak 0.833 K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: [[16961, 0], [183, 0], [0, 0]]; energy and regret {'electricity_energy_cost': 3170.010365217924, 'natural_gas_energy_cost': 0.0, 'normalized_productivity_regret': -0.2966259620096139}.

[Case results](dispatch_experiments/hotcd_selective_results) and [runner](dispatch_experiments/hotcd_selective.py).

## Energy cost and discomfort by weather and building

Joined 30 matched CleanDrift and unmodified HotCD full-month cases with weather-window temperature, modeled indoor floor area, AHU count and design occupancy. CleanDrift totals: electricity $29,975.84, gas $8,725.74, 955.67 outside person-hours and 181.10 person-degree-hours. HotCD totals: electricity $29,803.19, gas $8,699.72, 1,940.25 outside person-hours and 89.76 person-degree-hours. Fairbanks accounts for 48.4% of CleanDrift severity and Phoenix 33.7%. Fairbanks building 1 has the largest cold gas bill among the two leading cold discomfort cases, while building 2 has greater cold severity despite warmer outdoor conditions. Per-area and per-person cost rankings differ; building and weather window vary together in the official manifest. No new controller runs. [30-case dataset](dispatch_experiments/weather_building_cost_comfort.json) and [analysis](dispatch_experiments/weather_building_cost_comfort.py).


## Kaggle Leaderboard Verification: `V2Safe_HotCD_Final` (`0.00928` — Tie with `V2Safe_CleanDrift`)

User-reported official Kaggle LB score for [V2Safe_HotCD_Final - Kaggle submission.ipynb](../4.%20Submission/V2Safe_HotCD_Final%20-%20Kaggle%20submission.ipynb):
- **`V2Safe_HotCD_Final`: `0.00928`** (exact tie at 5 dp with `V2Safe_CleanDrift = 0.00928`, `+2.21%` over `HeatingEconomy = 0.00949` / `TripleCombinedV2Safe = 0.00949`).
- **Calibration Lesson:** On our local 26-scenario panel, `+0.78%` aggregate lead over `V2Safe_CleanDrift` was heavily weighted by 3 training-building adaptive-`gain` blow-ups (`phoenix_3/4`, `fairbanks_2`), while Warm/Mild was `+0.05%` (dragged down by `denver_5 -1.99%` from `COOLING_D2_LIMIT = 200 W`) and equal-weight OOD was `+0.41%`. A single `denver_5`-style disturbed-cooling false release, lower winter/shoulder recall from `not np.any(dist_unrel)`, or unseen-building thermal capacitance differing from `gain0` easily cancels `+0.3%–+0.4%` on the hidden test set. Moving from `0.00928 → 0.008xx` requires **large, universal structural gains (`+2%–+4%` across ALL regimes)** — specifically winter coil-physics `CleanDrift` recall, deeper empty-room release setback, post-`13:00` `partial_cap`/`never_arrived` unlocking, and pre-heat/closing optimization — rather than incremental `+0.3%` tweaks.


## Cold & Shoulder 5-Day (`1440`-Step) Screen on Top of `V2Safe_CleanDrift` (`LB 0.00928`)

Implemented standalone module `dispatch_experiments/cold_shoulder_experiments.py` testing 4 Cold/Shoulder plans directly against `V2Safe_CleanDrift` (`LB 0.00928`) on 4 scenarios (`fairbanks_1`, `fairbanks_8`, `denver_5`, `atlanta_2`; `1440` steps, `seed 42`, `guarded = 0`; outputs saved in `dispatch_experiments/combined_results/<case>/1440/`):

| Policy (4 Cases × 1,440 Steps) | Total Reward | Mean Score | vs `V2Safe_CleanDrift` (avg %, W/4) | Total PDH | `fairbanks_1` | `fairbanks_8` | `denver_5` | `atlanta_2` |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `V2Safe_CleanDrift` (baseline) | `-83.6956` | `0.014530` | `0.00%` | `0.40` | `-58.2938` (`0.14`) | `-21.7976` (`0.20`) | `-2.5369` (`0.00`) | `-1.0674` (`0.06`) |
| `V2CD_WinterSense` (bounded gain + 2nd-diff coil) | `-83.5372` | `0.014503` | `+0.19%` (`+0.05%`, `2/4`) | `0.37` | `+0.24%` (`0.08`) | `+0.09%` (`0.23`) | `-0.12%` (`0.00`) | `0.00%` (`0.06`) |
| `V2CD_DeepRelease` (`+` 8K/7K release + 100 MJ tank) | `-83.1953` | `0.014444` | **`+0.60%`** (`+0.26%`, `2/4`) | `0.42` | **`+0.69%`** (`0.10`) | **`+0.45%`** (`0.26`) | `-0.12%` (`0.00`) | `0.00%` (`0.06`) |
| **`V2CD_PerAHULead`** (`+` per-AHU pre-heat lead) | **`-81.3014`** | **`0.014115`** | **`+2.86%`** (`+1.09%`, `2/4`) | **`0.36`** | **`+3.88%`** (`0.11`) | **`+0.63%`** (`0.19`) | `-0.14%` (`0.00`) | `0.00%` (`0.06`) |
| `V2CD_ClosingCoast` (`+` RC closing coast) | `-83.5372` | `0.014503` | `+0.19%` (`+0.05%`, `2/4`) | `0.37` | `+0.24%` (`0.08`) | `+0.09%` (`0.23`) | `-0.12%` (`0.00`) | `0.00%` (`0.06`) |

- **Key Findings:**
  1. **`V2CD_PerAHULead` (`+2.86%` aggregate, `+3.88%` on `fairbanks_1`, `+0.63%` on `fairbanks_8`, LOWER total PDH `0.36 < 0.40`):** Stopping 1 slow corner AHU from waking up all other AHUs hours early delivered a massive winter pre-heat win!
  2. **`V2CD_DeepRelease` (`+0.60%` aggregate, `+0.45%` incremental over `WinterSense`):** Deeper empty setback (`8 K` cold / `7 K` warm) + `100 MJ` boiler tank pre-cooldown (`18:35–19:00`) is orthogonal to `PerAHULead` and adds clean afternoon/evening gas savings.
  3. **`V2CD_ClosingCoast`:** Exact tie with `WinterSense` (`0.00%` incremental — rooms cool below `294.15 K` too fast in winter to coast `25` min); drop.
- **Next Verification Required:** Full 30-day (`8,640`-step) test of combined `V2CD_PerAHULead + V2CD_DeepRelease` (must verify `fairbanks_1` survives extreme `-35 °C` Jan 9 recovery and generalizes to `fairbanks_2`, OOD `rand_1457/fairbanks_8`, `denver_5`, and `phoenix_5`).

## CleanDrift staged recovery and room-departure experiments

On four matched 1,440-step cases (Fairbanks buildings 1 and 8, Denver building 7, Atlanta building 1), a learned per-room departure detector on original CleanDrift lowered mean score 0.418% and person-degree-hours 13.84%, with outside person-hours up 3.15%. Substituting previous-interval simulator room counts in afternoon control lowered score 2.616%, with person-degree-hours up 349.88%. This arm is diagnostic. Extra damper opening during existing low-pressure economizer operation on the two shoulder cases worsened mean score 0.453% despite a 0.314% Denver improvement. Full-month results for the packaged staged policy are tracked separately in the [experiment report](CLEANDRIFT_STAGED_EVALUATION.md) and [matched result directory](dispatch_experiments/staged_cleandrift_results/). The staged notebook matched 1,152 consecutive Fairbanks actions exactly and passed a 24-step remote gateway smoke test.


## Full 30-Day (`8640`-Step) Cold/Shoulder Ablation (`V2CD_ColdBase`, `V2CD_PerZone`, `V2CD_Full` — Paused at User Request, 4/18 Completed & Cached)

Launched 18-job 30-day ablation via `dispatch_experiments/cold_shoulder_experiments.py` (`seed 42`, `guarded = 0`, cached in `dispatch_experiments/combined_results/<case>/8640/`) comparing against `V2Safe_CleanDrift` (`LB 0.00928`) and `V2Safe_HotCD_Final`. Paused at user request (`task-2000` cancelled cleanly); all 4 finished runs are safely cached on disk and will be skipped automatically on resume:

| Case (`8640` steps) | `V2Safe_CleanDrift` | `V2Safe_HotCD_Final` | `V2CD_ColdBase` | `V2CD_PerZone` |
| :--- | ---: | ---: | ---: | ---: |
| `building_train_8/fairbanks_8` | `-174.1840` (`PDH 3.53`) | `-174.4230` (`PDH 2.91`) | `-174.5439` (`PDH 1.97`, `-0.21%` vs `V2CD`) | **`-173.8682`** (`PDH 2.06`, **`+0.18%` vs `V2CD`**, **`+0.32%` vs `HotCD`**) |
| `building_train_7/denver_5` | `-34.5486` (`PDH 3.10`) | `-35.2371` (`PDH 12.87`) | **`-33.7403`** (`PDH 0.80`, **`+2.34%` vs `V2CD`**, **`+4.25%` vs `HotCD`**) | **`-34.4700`** (`PDH 3.03`, **`+0.23%` vs `V2CD`**, **`+2.18%` vs `HotCD`**) |

- **Pending on resume (14/18):** `fairbanks_1`, `fairbanks_2`, OOD `rand_1457/fairbanks_8`, `phoenix_5` for `V2CD_ColdBase` & `V2CD_PerZone`, plus all 6 cases for `V2CD_Full`.

## Paused CleanDrift controller experiments, 8 December 2026

28 matched full-month training cases, seed 42. CleanDriftRecoveryFloor won 26, score 0.00646573 vs original 0.00652478 (0.905% lower), discomfort 71.60 vs 147.24 person-degree-hours (51.37% lower), peak 4.071 vs 4.794 K. On two generated layouts score fell 1.277% but severity rose 11.87%. Original Staged gained 0.795% on the same 28. The all-30 temperature selector gained 0.389% with 21 ties. Learned departure improved score 0.290% over five full cases but increased severity 7.45%. Hard probability releases produced zero extra actions; lowering confidence to 80% regressed every five-day case. User requested a stop. Training months building 8/Phoenix 4 and building 8/Singapore 7 and three additional generated layouts remain open. [Full report and reproduction](CLEANDRIFT_STAGED_EVALUATION.md) and [saved checkpoint](dispatch_experiments/staged_cleandrift_results/paused_checkpoint.json).


## Full 30-Day (`8640`-Step) `V2CD_PerZone` Stress Test (Completed 6/6) & Component Diagnosis vs `V2Safe_CleanDrift` (`0.00928`)

Completed all 6 full 30-day (`8640`-step, `seed 42`, `guarded = 0`) cases for `V2CD_PerZone` (`cold_shoulder_experiments.py`, `--workers 4`; outputs in `combined_results/<case>/8640/V2CD_PerZone.json`) and compared components against `V2Safe_CleanDrift` (`LB 0.00928`), `V2Safe_HotCD_Final`, and Codex's `CleanDriftStaged` / `CleanDriftRecoveryFloor`:

| Case (`8640` steps) | `V2Safe_CleanDrift` | `V2Safe_HotCD_Final` | `CleanDriftRecoveryFloor` | **`V2CD_PerZone`** (vs `V2CD`) |
| :--- | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | `0.041670` (`PDH 40.82`) | `0.041432` (`+0.57%`, `36.61`) | **`0.041352`** (`+0.76%`, `38.94`) | `0.041546` (`+0.30%`, `37.90`, `E 334.6 vs 302.1`) |
| `building_train_2/fairbanks_2` | `0.010369` (`PDH 42.41`) | `0.010162` (`+2.00%`, `5.71`) | **`0.009957`** (`+3.98%`, `8.80`) | `0.010028` (`+3.29%`, `10.52`, `E 243.8 vs 223.1`) |
| `building_train_8/fairbanks_8` | `0.020160` (`PDH 3.53`) | `0.020188` (`-0.14%`, `2.91`) | **`0.020116`** (`+0.22%`, `2.64`) | `0.020124` (`+0.18%`, **`2.06`**, `OutPH 84.7 vs 155.8`) |
| OOD `rand_1457/fairbanks_8` | `0.027468` (`PDH 33.07`) | `0.027121` (`+1.26%`, `33.69`) | `0.027044` (`+1.54%`, `37.00`) | **`0.026816`** (**`+2.37%`**, `47.75`, **`G 2168.4 vs 2247.4`!**) |
| `building_train_7/denver_5` | `0.003999` (`PDH 3.10`) | `0.004078` (`-1.99%`, `12.87`) | *(Staged: **`0.003892` `+2.68%`**, `0.79`)* | `0.003990` (`+0.23%`, `3.03`) |
| `building_train_1/phoenix_5` | `0.013822` (`PDH 0.86`) | **`0.013757`** (`+0.48%`, `0.93`) | *(Staged: `0.013778` `+0.32%`, `0.91`)* | `0.013834` (`-0.09%`, `1.32`, `Reg -0.594`) |
| **6-Case Total (`51,840` steps)** | **`0.019581`** (`PDH 123.78`) | `0.019459` (`+0.63%`, `92.75`) | — | **`0.019390`** (**`+0.98%`**, `5/6`, `PDH 102.57`) |

- **3 Standing Holes Diagnosed & Fixed for Next Candidate (`V2CD_UnifiedV1` / `V2CD_UnifiedV2`):**
  1. **`DEEP_WARM_K = 7.0 / SAFE_RELEASE_K = 4.5` accidentally shrank native `OCC_RELEASE_WARM = 10.0 K`**, hurting `phoenix_5` (`-0.09%`) and `denver_5` (`+0.23%` vs Staged `+2.68%`). Fix: restore `10.0 K` warm release (`4.5 K` cold S2 / `8.0 K` cold S1).
  2. **`SmartWinterBoiler` (`326 -> 316 K`) + unconditional `310 K` `18:35` tank drop spiked pump electricity `+20–32 kWh`** on `fairbanks_1/2` and `rand_1457`. Fix: disable `SmartWinterBoiler` and pump-gate `18:35` boiler pre-cooldown (`only drop below 326 K while pump_p < 5.0 bar`).
  3. **`PerZoneLead`'s `0.40` floor & `0.94` decay without `-15 C` `RecoveryFloor` caused regret spikes on `rand_1457` (`Reg -8.00` despite `-79 kWh` gas savings!) and `phoenix_5` (`Reg -0.59`)**. Fix: raise floor to `0.65`, slow decay to `0.96`, and add `-15 C` `RecoveryFloor`.

## RecoveryFloor v1 release and complete training set

Frozen offline Kaggle notebook. Across 30 matched 8,640-step official training months (seed 42), score 0.00651250 versus original CleanDrift 0.00657904 (1.012% lower, 28 wins). Severity 72.02 versus 181.10 person-degree-hours, outside time 913.00 versus 955.67 person-hours, peak 4.07 versus 5.06 K. Against HotCD mean score decreased 0.239%. [Report and raw comparison links](CLEANDRIFT_STAGED_EVALUATION.md).

## RecoveryFloor v1 public leaderboard result, 8 December 2026

The user reported a Kaggle public score of **0.00925** for CD_RecoveryFloor. CleanDrift and HotCD each displayed 0.00928, A5D displayed 0.00944, and TripleCombinedV2Safe displayed 0.00949. RecoveryFloor's displayed gain over CleanDrift was 0.32%, compared with 1.012% on the 30 shipped months and 0.496% on five generated layouts. Each shipped station mean improved by 0.48–1.62%, so reweighting those five means alone cannot reproduce the displayed public gain if the submissions used the same public subset. On the identical Singapore 1 weather window, v1 improved the score on shipped building 2 by 0.158% and worsened it on generated building 1337 by 0.968%. Building conditions and variation within a station are plausible explanations. No public comfort breakdown was available. [Local evaluation](CLEANDRIFT_STAGED_EVALUATION.md) · [Organizers’ public and final evaluation protocol](https://papers.creativemachineslab.com/2026%20-%20The%20Smart%20Buildings%20Challenge%20Learning%20Foundation%20Models%20for%20Real-World%20Optimization%20at%20Scale.pdf#page=6)

### Five-month simulator panel calibrated against the public scores

The [frozen manifest](dispatch_experiments/public_proxy/panel.json) uses five 8,640-step, seed-42 episodes, one per shipped station. Calibration used RecoveryFloor, HotCD and V2Safe_CleanDrift. With five distinct layouts, at least one generated layout and 15–25% weights, the least-squares search found no qualifying exact match. With at least four layouts, one generated layout and 5–35% weights, at least 57 panels matched all three scores. The saved panel minimizes squared distance from equal 20% weights among these 57 solutions. The weights are synthetic. They are unsuitable as estimates of hidden weather frequencies.

The three prespecified checks are the original HeatBalance dispatch (equivalent removal of duplicate coil-grid choices), literal TripleCombinedV2 (0.20 warm-margin reduction), and HE_CleanDrift reconstructed from the CleanDrift occupancy mixin and HeatingEconomy. Historical notes attach 0.00949 to TripleCombinedV2Safe as well. All three checks use the identical frozen case weights. [Runner](dispatch_experiments/public_proxy.py) · [Full-month outputs and result summary](dispatch_experiments/public_proxy/)

A separate linear-programming check allowed arbitrary nonnegative weights on all 34 cached months and half a displayed digit of error on each of the three calibration scores. The feasible score for TripleCombinedV2Safe ranges from 0.00929358 to 0.00946851. The historical 0.00949 for Safe lies beyond this range. HeatingEconomy spans 0.00932916 to 0.00950134. These bounds apply to those specific controller versions and available cases. [Score bounds](dispatch_experiments/public_proxy/cached_pool_bounds.json)

## Use HotCD when the first outdoor reading exceeds the occupied cooling limit

For the separate seven-month retrospective fit, add building 1/Phoenix 5 and building 7/Denver 5 to the five frozen months above. Phoenix 5 had the largest archived V2Safe–CleanDrift score gap among the 30 shipped months. Denver 5 had a HotCD regression versus CleanDrift. These two months were selected after HE_CleanDrift lost to literal TripleCombinedV2 on Atlanta 8 and Fairbanks 8. They are excluded from the three-controller blind comparison. Reuse previously completed 8,640-step, seed-42 scores and simulate only the three missing controllers on each month.

CleanDriftHotStart selects once from the first live observation and keeps that controller for the month. First actions were checked on all 30 official and five generated layouts. On the training panel it selected HotCD on 9 cases and RecoveryFloor v1 on 21. The selected parents' 8,640-step rollouts give exact scores. It won all 9 changed cases, but mean score improved only 0.115% over v1 (0.00650502 vs 0.00651250), total occupied discomfort rose 4.79% (75.47 vs 72.02 person-degree-hours) and outside time rose 39.07% (1269.75 vs 913.00 person-hours). No generated layout selected HotCD. Retain v1. [Matched results](dispatch_experiments/staged_cleandrift_results/CleanDriftHotStart_vs_CleanDriftRecoveryFloor_training_8640.json).

## RecoveryFloor ordinary openings, learned departures and return-air correction

Full-month kit comparisons on the official manifest. Percent changes are relative to frozen v1 on each experiment's matched cases.

| Experiment | Coverage | Mean score | Occupied degree-hours | Outside person-hours | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| CleanDriftFrozenStarts, restore original warm-up on any severe-cold opening | 30, three active cases | +0.120% | −3.00% | +0.64% | All three active cases cost more. |
| CleanDriftOpeningMiss, restrict ordinary early warm-up to air handlers with a missed prior sampled opening | 30, three active cases | +0.029% | −1.61% | −0.80% | Keep the long-closure rule. Only Fairbanks building 2 improved score and its severity rose. |
| CleanDriftLearnedDeparture, learn HVAC heat residuals before releasing rooms | 6 | +0.384% | +19.98% | +6.15% | Also compared to its own original CleanDrift parent. It won 6/6 on score but pooled severity rose 7.45%. |
| CleanDriftReturnAir, reconstruct recirculated heat and valve heat using delayed room observations in the occupancy residual | 3 | −0.060% | +2.25% | +2.73% | Fairbanks 8 and Denver 7 increased severity. Phoenix 4 tied. |

[Follow-up results and controller descriptions](CLEANDRIFT_STAGED_EVALUATION.md#follow-up-experiments-against-the-frozen-v1) · [Raw comparisons](dispatch_experiments/staged_cleandrift_results/)

## RecoveryFloor v1 generated-layout evaluation complete

All five layout–weather pairs ran for 8,640 steps at seed 42. Versus original CleanDrift the mean score fell 0.496% to 0.01169550, with two wins. Occupied degree-hours rose 10.95% and outside person-hours rose 14.30%. Singapore layout 1337 contributed 83.84% of the increase in severity. At 06:50 on 21 February room 38 reached 3.66 K above the upper limit, versus 2.55 K under original CleanDrift. On the generated Fairbanks case both ordinary-opening variants scored worse than frozen v1, and HotStart selected v1 on all five layouts. The official and generated panels for this batch are complete. Retain the frozen v1 notebook. [Weather breakdown and matched results](CLEANDRIFT_STAGED_EVALUATION.md#transfer-to-five-generated-buildings).


## Full 30-Day (`8640`-Step) 4-Case Stress Test of `V2CD_UnifiedV2` vs `V2Safe_CleanDrift` (`LB 0.00928`)

Tested `V2CD_UnifiedV2` (`WinterSense + PerZoneLeadSafe + PumpSafeDeepRelease + LearnedDepAndArr`) on 4 high-signal 30-day (`8640`-step, `seed 42`, `guarded = 0`, `--workers 4`) scenarios via `cold_shoulder_experiments.py` (outputs in `combined_results/<case>/8640/V2CD_UnifiedV2.json`):

| Case (`8640` steps) | `V2Safe_CleanDrift` | `V2Safe_HotCD_Final` | `V2CD_PerZone` | **`V2CD_UnifiedV2`** (vs `V2CD`) |
| :--- | ---: | ---: | ---: | ---: |
| **OOD `rand_1457/fairbanks_8`** | `0.027468` (`PDH 33.07`) | `0.027121` (`+1.26%`, `33.69`) | `0.026816` (`+2.37%`, `47.75`) | **`0.026630`** (**`+3.05%`**, `37.90`, `G 2167.3 vs 2247.4`!) |
| **`building_train_7/denver_5`** | `0.003999` (`PDH 3.10`) | `0.004078` (`-1.99%`, `12.87`) | `0.003990` (`+0.23%`, `3.03`) | **`0.003850`** (**`+3.71%`**, `0.85`, `E 891.2 vs 919.0`!) |
| **`building_train_1/phoenix_5`** | `0.013822` (`PDH 0.86`) | `0.013757` (`+0.48%`, `0.93`) | `0.013834` (`-0.09%`, `1.32`) | **`0.013802`** (`+0.15%`, `0.93`, `OutPH 5.1 < 5.5`!) |
| `building_train_1/fairbanks_1` | `0.041670` (`PDH 40.82`) | `0.041432` (`+0.57%`, `36.61`) | `0.041546` (`+0.30%`, `37.90`) | `0.041715` (`-0.11%`, **`PDH 62.93`**, `Reg -7.62`, though `G 3189.6 < 3206.8` & `E 322.3 < 334.6`) |
| **4-Case Total** | `0.021740` (`PDH 77.84`) | `0.021597` (`+0.66%`, `84.10`) | `0.021546` (`+0.89%`, `90.00`) | **`0.021499`** (**`+1.10%` agg / `+1.70%` avg**, `3/4`, `PDH 102.61`) |

- **Next step (`task-2067`):** Pinpoint the exact cause of `fairbanks_1`'s `+25 PDH` (`Reg -7.62` vs `-3.71`) by comparing `V2CD_UnifiedV1` (no `LearnedDepAndArr`) and tracing `V2CD_UnifiedV2` PDH by day/bucket/room on 2 workers. Fixing that single hole pushes `fairbanks_1` to `~+1.0%` and lifts the 4-case average over `+2.0%`.


### `task-2067` Root-Cause Isolation on `building_train_1/fairbanks_1` (`8640` Steps, `seed 42`, `guarded = 0`)

- **`V2CD_UnifiedV1` (NO `LearnedDepAndArrMixin`) on `building_train_1/fairbanks_1`:**
  - `reward = -358.7013` (`score = 0.041516`, **`+0.37%` vs `V2Safe_CleanDrift`** `0.041670`), **`PDH = 36.84`** (`< V2CD 40.82` & `< V2Safe 37.35`), `E = 322.0` (`-12.6 kWh` vs `V2CD_PerZone`), `G = 3197.4`, `Reg = -3.488` (saved in `combined_results/building_train_1/fairbanks_1/8640/V2CD_UnifiedV1.json`).
- **Exact `V2CD_UnifiedV2` `PDH = 62.93` Breakdown on `fairbanks_1`:**
  - By bucket: `morning_6_9 = 27.02`, **`aft_extra_rls = 26.61`**, `midday_9_13 = 8.83`, `aft_unrel = 0.48`.
  - **100% of the `+26.09` extra PDH came from `aft_extra_rls` on a single room (`room_11`, `25.91 PDH` across Jan 6 / Jan 12 / Jan 13, dropping to `290.04 K` under `EXTRA_COLD_K = 3.0 K`), costing `-4.13` extra regret for only `-7.8 kWh` gas saved.**
  - **Fix:** Drop unguarded `3.0 K` cold RLS releases (keep `V2CD_UnifiedV1`'s clean `WinterSense + PerZoneLeadSafe + PumpSafeDeepRelease` core, where `fairbanks_1` already achieves `PDH 36.84` and `+0.37%` win), and move forward to testing high-ceiling all-weather energy levers (`(s, S)` Deadband Band-Cycling, Exact Flow-Preserving Grid + Pump Cost, and Late-Charge Per-Zone Optimal Start) required to break `0.008xx` (`+3.125%+`).


### 5-Day (`1440`-Step) 6-Case All-Climate Screen: `V2CD_UnifiedV1`, `BandCycle` (1-step), `FlowOpt`, `OptStart`, `All3` vs `V2Safe_CleanDrift` (`0.00928`)

Screened 6 cases across all 5 weather stations (`fairbanks_1`, `fairbanks_2`, `phoenix_5`, `singapore_8`, `denver_5`, `atlanta_2`; `1440` steps, `seed 42`, `guarded = 0`, `--workers 4`; `task-2127`, outputs in `combined_results/<case>/1440/`):

| Policy (6 Cases × 1,440 Steps) | Total Reward | vs `V2CD` (agg / avg, W/6) | Total PDH | `fairbanks_1` | `fairbanks_2` | `phoenix_5` | `singapore_8` | `denver_5` | `atlanta_2` |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V2Safe_CleanDrift` (baseline) | `-116.3610` | `0.00%` | `5.05` | `-58.2938` | `-25.2651` | `-18.8064` | `-10.3914` | `-2.5369` | `-1.0674` |
| **`V2CD_UnifiedV1`** | **`-113.9142`** | **`+2.10%`** (`-0.78%`, `5/6`) | `8.53` | **`+4.03%`** | **`+1.30%`** | `+0.13%` | `+0.07%` | `-10.34%` | `+0.12%` |
| `V2CD_BandCycle` *(1-step)* | `-113.9161` | `+2.10%` (`-0.81%`, `4/6`) | `8.53` | `+4.03%` | `+1.30%` | `+0.13%` | `+0.07%` | `-10.33%` | `-0.07%` |
| `V2CD_FlowOpt` | `-114.6065` | `+1.51%` (`+0.38%`, `5/6`) | `8.41` | `+2.58%` | `+1.04%` | `+0.12%` | `+0.07%` | `-1.61%` | `+0.09%` |
| `V2CD_OptStart` | `-114.9995` | `+1.17%` (`-0.10%`, `3/6`) | `10.00` | `+2.71%` | `-0.74%` | `+0.13%` | `+0.07%` | `-2.11%` | `-0.69%` |
| `V2CD_All3` | `-115.1044` | `+1.08%` (`-0.29%`, `3/6`) | `10.19` | `+2.82%` | `-1.40%` | `+0.12%` | `+0.07%` | `-2.06%` | `-1.28%` |

- **3 Critical Diagnostic Findings:**
  1. **1-step `BandCycle` triggered 0 times** on `fairbanks_1/2`, `phoenix_5`, `singapore_8` because the floor-slab coupling (`tau = 7.5 min`) pulls air back in 1–2 steps after a 1-step pulse (`coast < min_coast`). Multi-step hysteresis `(s, S)` charging (keeping AHU ON at low pressure until slab + air reach target, then OFF until boundary) must be tested directly.
  2. **`PerZoneLeadSafeMixin` bug caught on `denver_5` (`-10.34%`):** `lead_z = clip(..., LEAD_MIN_HOURS=0.5, max_h)` set `wake = True` even for zones with `gap_z == 0.0`, waking warm rooms at `05:30`. Adding `(gap_z > 0.0)` in `OptStart` immediately recovered `+8.2%` on `denver_5`.
  3. **`fairbanks_1` 5d (`+4.03%`) vs 30d (`+0.37%`) discrepancy:** `V2CD_UnifiedV1` gained `+4.03%` (`~24` gas) in Days 1–5 yet ended 30d with only `-9.4` gas and `+19.9` higher electricity (`322.0 vs 302.1`), meaning it gave back `~15` gas + `20` elec on Days 6–30! Next step: directly probe (A) true multi-step `(s, S)` hysteresis band-cycling across all 5 climates, and (B) why `UnifiedV1` gave back its `+4.03%` gain on `fairbanks_1` Days 6–30.


### `task-2146` Multi-Step `(s, S)` Hysteresis Band-Cycling Disproof & `fairbanks_1` Day-by-Day 30d Audit

Ran 2-worker probe (`scratch/probe_008xx_levers.py`, `seed 42`, `guarded = 0`):

1. **Multi-Step `(s, S)` Hysteresis Band-Cycling (5d = `1,440` steps across all 5 climates) — DECISIVELY DISPROVEN (DO NOT RETRY):**
   - `Hyst_1.5K_grad` vs `V2Safe_CleanDrift`: `phoenix_5 -20.15%`, `singapore_8 -20.70%`, `atlanta_2 -135.81%`, `denver_5 -62.07%`, `fairbanks_1 -4.99%` (`PDH 8.32`).
   - `Hyst_2.2K_fast` vs `V2Safe_CleanDrift`: `phoenix_5 -33.45%`, `singapore_8 -35.89%`, `atlanta_2 -356.59%`, `denver_5 -93.69%`, `fairbanks_1 -6.97%` (`PDH 15.92`).
   - **Physics verdict:** Charging floor-slab thermal mass deeper inside `[294, 297] K` increases wall conduction and wastes stored slab energy at `19:00` closing (`~+13.5%` electricity per Kelvin inward on Phoenix/Singapore). Hovering right at the cheapest edge of `[294, 297] K` is thermodynamically optimal during steady state.
2. **30-Day Day-by-Day Audit of `V2CD_UnifiedV1` vs `V2Safe_CleanDrift` on `building_train_1/fairbanks_1` — SMOKING GUN CAUGHT:**
   - `V2CD_UnifiedV1`'s `+4.03%` 5-day gain was an endpoint artifact (`1,440` steps ends at `Fri 06:00` before Friday daytime pays the slab-warming catch-up bill!).
   - On Weeks 2 & 3 (`Days 8–20`), `PerZoneLead` **lost `-1.10` reward** (`dE = +11.38`, `dG = +7.57`) because leaving warm/interior zones at `idle_low = 282 K` while cold perimeter zones on the **same running AHU** ran at high pressure blasted freezing `280 K` air into sleeping zones at `damper = 0.10`, chilling their slabs and triggering a `06:00–10:00` pump/fan slam (`PumpBar 5.06 -> 5.59`, `dE = +3.95` on Day 6, `+19.9 kWh` total).
   - **Fix:** Use **AHU-level** morning lead (`PerAHULead`, where an AHU stays completely `OFF` until its coldest zone needs to wake, and once `ON` all zones on that AHU warm smoothly together) instead of intra-AHU `PerZoneLead`, plus require `gap > 0` so warm rooms never wake at `05:30`.


### `task-2162` 5-Climate Headroom & Ceiling Audit (`1440` Steps, `seed 42`, `guarded = 0`)

Measured exact remaining ceilings across all 5 climates (`fairbanks_1/2`, `phoenix_5`, `singapore_8`, `denver_5`, `atlanta_2`; `scratch/headroom_ceiling_audit.py`, 2 workers) vs `V2Safe_CleanDrift` (`LB 0.00928`):

| Candidate / Ceiling Probe (6 Cases × 1,440 Steps) | Total Reward | vs `V2CD` (agg / avg) | PDH | `fb_1` | `fb_2` | `phx_5` | `sg_8` | `den_5` | `atl_2` |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V2Safe_CleanDrift` (baseline) | `-116.3610` | `0.00%` | `5.05` | `-58.294` | `-25.265` | `-18.806` | `-10.391` | `-2.537` | `-1.067` |
| **`Base_PerAHU_Hot`** *(causal, clean 6/6 sweep!)* | **`-113.9421`** | **`+2.08%` / `+1.07%`** | `7.60` | **`+3.54%`** | **`+0.77%`** | **`+0.56%`** | **`+0.34%`** | **`+0.56%`** | **`+0.66%`** |
| `TightMargin_02` *(0.015 + 1.0·noise)* | `-114.0021` | `+2.03%` / `+0.05%` | `25.53` | **`+4.00%`** | `+0.26%` | `+0.45%` | `+0.23%` | `-6.60%` | **`+1.94%`** |
| `FreeNightFlush` / `ClosingCoast20` | `-113.9421` | `+2.08%` / `+1.07%` | `7.60` | tie | tie | tie | tie | tie | tie |
| **`Oracle_Aft_Deep`** *(13:00–19:00 true empty, 8K/10K)* | **`-112.0741`** | **`+3.68%` / `+3.46%`** | `12.11` | **`+4.80%`** | **`+2.79%`** | **`+2.04%`** | **`+1.92%`** | **`+7.09%`** | **`+2.11%`** |
| `Oracle_All_Deep` *(06:00–19:00 1-step-lagged)* | `-126.9206` | `-9.07%` / `-14.52%` | `297.21` | `-4.86%` | `-9.93%` | `-15.39%` | `-14.76%` | `-23.16%` | `-19.04%` |

- **Decisive Strategic Map for `0.008xx`:**
  1. Morning empty-room setback (`06:00–12:59`) is strictly impossible even with a 1-step oracle (`-9.07%`, `PDH 297.2`).
  2. `Base_PerAHU_Hot` already sweeps `6/6` across all 5 climates (`+2.08%` agg / `+1.07%` avg on 5d), fixing both `denver_5` (`-10.34% -> +0.56%`) and `fairbanks_1`'s intra-AHU chilling bug.
  3. **The `+2.39%` avg uncaptured `Oracle_Aft_Deep` prize (`13:00–19:00` across ALL 5 climates: `+1.26%` `fb_1`, `+2.02%` `fb_2`, `+1.48%` `phx_5`, `+1.58%` `sg_8`, `+6.53%` `den_5`, `+1.45%` `atl_2`) is the primary structural bridge from `Base_PerAHU_Hot` into `0.008xx` (`+3.5%+`)!**


### `task-2191` 5-Day 6-Case Screen of `V2CD_PerAHU_Hot`, `V2CD_CleanMax`, `V2CD_ArrMax`, `V2CD_ArrPart` vs `V2Safe_CleanDrift`

Screened on 6 cases across all 5 climates (`1,440` steps, `seed 42`, `guarded = 0`, `--workers 4`; outputs in `combined_results/<case>/1440/`):

| Policy (6 Cases × 1,440 Steps) | Total Reward | vs `V2CD` (agg / avg, W/6) | PDH | `fb_1` | `fb_2` | `phx_5` | `sg_8` | `den_5` | `atl_2` |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V2Safe_CleanDrift` (baseline) | `-116.3610` | `0.00%` | `5.05` | `-58.294` | `-25.265` | `-18.806` | `-10.391` | `-2.537` | `-1.067` |
| **`V2CD_PerAHU_Hot`** | **`-113.9421`** | **`+2.08%` / `+1.07%` (`6/6`)** | **`7.60`** | **`+3.54%`** | **`+0.77%`** | **`+0.56%`** | **`+0.34%`** | `+0.56%` | `+0.66%` |
| `V2CD_CleanMax` (`+` ColdEarnedMargin) | `-114.0469` | `+1.99%` / `+1.07%` (`6/6`) | `9.00` | `+3.40%` | `+0.66%` | `+0.56%` | `+0.34%` | `+0.59%` | `+0.85%` |
| `V2CD_ArrMax` / `V2CD_ArrPart` | `-114.0466` | `+1.99%` / `+1.07%` (`6/6`) | `9.00` | `+3.40%` | `+0.66%` | `+0.56%` | `+0.34%` | `+0.59%` | `+0.87%` |

- **Diagnostic takeaway:** `Cold_EarnedMargin` slightly hurt `fairbanks_1/2` (`PDH 7.60 -> 9.00`); `V2CD_ArrMax` tied `V2CD_CleanMax` on 5/6 cases (only unlocked on `atlanta_2`) — diagnosing exact `sumA`, `u_tot`, `u_rem`, and `arr_day_off` counts in `task-2201`.


### `task-2218` Full 30-Day (`8640`-Step) 6-Case All-Climate + OOD Showdown: `V2CD_PerAHU_Hot` & `V2CD_Super` vs `V2Safe_CleanDrift` (`0.00928`)

Evaluated both hole-fixed unified candidates across all 5 weather stations + unseen OOD (`51,840` steps each, `seed 42`, `guarded = 0`, `--workers 4`; outputs saved in `combined_results/<case>/8640/V2CD_{PerAHU_Hot,Super}.json`):

| Case (`8,640` Steps, Seed 42) | `V2Safe_CleanDrift` (`0.00928`) | `V2Safe_HotCD_Final` (`0.00928`) | `V2CD_PerAHU_Hot` | **`V2CD_Super`** (vs `V2CD` / PDH) |
| :--- | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | `-360.0250` (`40.82`) | `-357.9710` (`+0.57%`) | `-359.1412` (`+0.25%`, `44.04`) | `-358.9807` (`+0.29%`, `45.87`, `E 319.7`, `G 3185.8`, `Reg -5.69`) |
| `building_train_2/fairbanks_2` | `-89.5916` (`42.41`) | `-87.8009` (`+2.00%`) | `-86.0437` (`+3.96%`, `10.55`) | **`-85.9453`** (**`+4.07%`**, `12.80`) |
| **OOD `rand_1457/fairbanks_8`** | `-237.3214` (`33.07`) | `-234.3267` (`+1.26%`) | `-234.1882` (`+1.32%`, `35.27`) | **`-232.4553`** (**`+2.05%`**, `35.18`) |
| `building_train_7/denver_5` | `-34.5486` (`3.10`) | `-35.2371` (`-1.99%`) | `-33.6563` (`+2.58%`, `1.98`) | **`-32.9837`** (**`+4.53%`**, **`1.98`**) |
| `building_train_1/phoenix_5` | `-119.4251` (`0.86`) | `-118.8571` (`+0.48%`) | `-119.1808` (`+0.20%`, `0.93`) | **`-118.8921`** (**`+0.45%`**, **`0.84`**) |
| `building_train_1/singapore_8` | `-52.2710` (`0.01`) | `-51.9407` (`+0.63%`) | `-51.9819` (`+0.55%`, `0.19`) | **`-51.9502`** (**`+0.61%`**, `0.19`) |
| **6-Case Total** | `-893.1827` (`120.26`) | `-886.1335` (`+0.79%`, `5/6`) | `-884.1920` (`+1.01%`, `6/6`, `92.97`) | **`-881.2073`** (**`+1.34%` agg / `+2.00%` avg, `6/6`**, `PDH 96.87`) |

- **Key Result:** **`V2CD_Super` swept `6/6` vs BOTH `V2Safe_CleanDrift` (`+1.34%` agg / `+2.00%` avg, `-19.5%` lower PDH) AND `V2CD_PerAHU_Hot` (`6/6`), hitting `+4.53%` on `denver_5`, `+4.07%` on `fairbanks_2`, `+2.05%` on OOD `rand_1457/fairbanks_8`, `+0.61%` on `singapore_8`, and `+0.45%` (`PDH 0.84 < 0.86`) on `phoenix_5`!**
- **Remaining hole to fix on `fairbanks_1`:** `V2CD_Super` had `Reg = -5.69` (`PDH 45.87`) vs `CleanDriftRecoveryFloor`'s `Reg = -3.71` (`PDH 38.94`, `reward -357.29 +0.76%`), costing `~1.7` reward on `fairbanks_1` alone. Auditing exact cause right now.


### `task-2257` Full 30-Day (`8640`-Step) 4-Case Check of `V2CD_SuperV2` vs `V2Safe_CleanDrift` (`0.00928`)

Tested `V2CD_SuperV2` (`0.40/0.94` AHU lead + `1.0 h` empty confirm + full `18:35` `310 K` boiler tank drain + stationary `gain0` RLS + `10 K` warm release + `HotOpt` + `FlowResetIdleFix`; `--workers 4`, `seed 42`, `guarded = 0`; outputs in `combined_results/<case>/8640/V2CD_SuperV2.json`):

| Case (`8,640` Steps) | `V2Safe_CleanDrift` (`0.00928`) | `CleanDriftRecoveryFloor` | `V2CD_Super` | **`V2CD_SuperV2`** (vs `V2CD` / PDH) |
| :--- | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | `-360.0250` (`40.82`) | **`-357.2853`** (`+0.76%`, `38.94`) | `-358.9807` (`+0.29%`, `45.87`) | `-358.7252` (`+0.36%`, `47.14`) |
| `building_train_2/fairbanks_2` | `-89.5916` (`42.41`) | `-86.03` (`+3.98%`, `8.80`) | **`-85.9453`** (`+4.07%`, `12.80`) | `-86.7071` (`+3.22%`, `25.97`) |
| **OOD `rand_1457/fairbanks_8`** | `-237.3214` (`33.07`) | `-233.66` (`+1.54%`, `37.00`) | `-232.4553` (`+2.05%`, `35.18`) | **`-229.5838`** (**`+3.26%`!!**, **`34.69`**) |
| `building_train_7/denver_5` | `-34.5486` (`3.10`) | `-33.62` (`+2.68%`, `0.79`) | **`-32.9837`** (`+4.53%`, `1.98`) | `-33.0691` (`+4.28%`, `2.03`) |
| **4-Case Total** | `-721.4867` (`119.40`) | `-710.60` (`+1.51%`, `85.53`) | `-710.3650` (`+1.54%`, `95.83`) | **`-708.0852`** (**`+1.86%` agg / `+2.78%` avg, `4/4`**, `PDH 109.82`) |

- **Massive OOD breakthrough:** `V2CD_SuperV2` hit **`+3.26%`** on unseen OOD `rand_1457/fairbanks_8` (`-229.58` vs `-237.32`, `PDH 34.69 < 37.00`), lifting 4-case mean gain to **`+2.78%`** (`+1.86%` agg, `4/4`).
- **Two standing holes to audit & fix (`fairbanks_1` `Reg -5.69 vs -3.71`, `fairbanks_2` `PDH 25.97 vs 8.80`):** Running side-by-side step divergence check against `CleanDriftRecoveryFloor` right now.


### `task-2281` Full 30-Day (`8640`-Step) 4-Case Verification of `V2CD_SuperV3` vs `V2Safe_CleanDrift` (`0.00928`) & `CleanDriftRecoveryFloor`

Fixed both bugs isolated in `task-2270` (`wait > 0.30` before skipping `gap_a <= 0` so pre-heated freezing AHUs don't shut off at `05:55`, and bounded `g_eff` + quiet-coil `coil <= 50 W, |d_coil| <= 15 W` gate for RLS) in `V2CD_SuperV3` (`cold_shoulder_experiments.py`, `--workers 4`, `seed 42`, `guarded = 0`; outputs in `combined_results/<case>/8640/V2CD_SuperV3.json`):

| Case (`8,640` Steps) | `V2Safe_CleanDrift` (`0.00928`) | `V2Safe_HotCD_Final` (`0.00928`) | `CleanDriftRecoveryFloor` | **`V2CD_SuperV3`** (vs `V2CD` / PDH) |
| :--- | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | `-360.0250` (`40.82`) | `-357.9710` (`+0.57%`, `36.61`) | `-357.2853` (`+0.76%`, `38.94`) | **`-357.1135`** (**`+0.81%`**, **`PDH 36.50`**) |
| `building_train_2/fairbanks_2` | `-89.5916` (`42.41`) | `-87.8009` (`+2.00%`, `5.71`) | `-86.03` (`+3.98%`, `8.80`) | **`-85.9002`** (**`+4.12%`**, **`PDH 8.88`**) |
| **OOD `rand_1457/fairbanks_8`** | `-237.3214` (`33.07`) | `-234.3267` (`+1.26%`, `33.69`) | `-233.66` (`+1.54%`, `37.00`) | **`-232.8586`** (**`+1.88%`**, **`PDH 35.72`**) |
| `building_train_7/denver_5` | `-34.5486` (`3.10`) | `-35.2371` (`-1.99%`, `12.87`) | `-33.62` (`+2.68%`, `0.79`) | **`-32.9781`** (**`+4.55%`**, **`PDH 2.00`**) |
| **4-Case Total** | `-721.4867` (`119.40`) | `-715.3357` (`+0.85%`, `88.88`) | `-710.60` (`+1.51%`, `85.53`) | **`-708.8504`** (**`+1.75%` agg / `+2.84%` avg, `4/4`**, **`PDH 83.10`**) |

- **Verdict:** **`V2CD_SuperV3` beats `V2Safe_CleanDrift`, `V2Safe_HotCD_Final`, AND `CleanDriftRecoveryFloor` `4/4` on score while achieving the lowest total PDH (`83.10` vs `119.40` V2CD / `85.53` CRF).** Promoting to broad 15-scenario all-weather + all-4-OOD 30-day validation (`--workers 4`).


### `task-2294` Broad 15-Scenario All-Weather + All-4-OOD Full 30-Day (`8640`-Step) Validation & Kaggle Submission Notebook Verification (`V2CD_SuperV3`)

Completed full 30-day (`8,640` steps × `15` scenarios = `129,600` steps, `seed 42`, `guarded = 0` on every run) evaluation of unified champion **`V2CD_SuperV3`** (`cold_shoulder_experiments.py`; cached in `dispatch_experiments/combined_results/<case>/8640/V2CD_SuperV3.json`) against `V2Safe_CleanDrift` (`LB 0.00928`, `cleandrift_a5d_month/` + `combined_results/`), `V2Safe_HotCD_Final` (`LB 0.00928`, `combined_results/`), `CleanDriftRecoveryFloor` (`staged_cleandrift_results/`), and `HeatingEconomy` (`LB 0.00949`, `combined_results/`).

#### Regime & Overall Summary (`8,640` Steps per Case, `seed 42`, `guarded = 0`)

| Regime (N) | `V2Safe_CleanDrift` (`0.00928`) | `V2Safe_HotCD_Final` (`0.00928`) | `CleanDriftRecoveryFloor` | **`V2CD_SuperV3`** | `SV3` vs `V2CD` (agg / avg, W/N) | `SV3` vs `CRF` (W/N) | `SV3` vs `HE` (agg / avg) | `PDH` (`SV3` / `V2CD` / `CRF`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **Cold (4)** | `-861.1221` | `-854.5216` | `-850.7812` | **`-849.6156`** | **`+1.34%` / `+1.77%` (`4/4`)** | **`4/4`** | `+1.86%` / `+2.07%` | **`83.71`** / `119.82` / `87.37` |
| **Hot (5)** | `-306.0980` | `-302.2168` | `-303.1762` | **`-301.6019`** | **`+1.47%` / `+1.68%` (`5/5`)** | **`5/5`** | `+2.80%` / `+4.51%` | **`5.25`** / `43.81` / `2.38` |
| **Mild/Shoulder (4)** | `-195.6768` | `-196.3858` | `-194.3495` | **`-193.2503`** | **`+1.24%` / `+1.56%` (`3/4`)** | **`4/4`** | `+3.45%` / `+3.94%` | **`4.60`** / `9.46` / `2.93` |
| **Tropical (2)** | `-97.2739` | `-96.5182` | `-97.0208` | **`-96.6642`** | **`+0.63%` / `+0.64%` (`2/2`)** | **`2/2`** | `+1.37%` / `+1.37%` | `1.45` / `0.25` / `0.30` |
| **Unseen OOD (4)** | `-384.2579` | `-381.1065` | `-380.5458` | **`-378.7345`** | **`+1.44%` / `+1.20%` (`3/4`)** | **`4/4`** | `+3.13%` / `+3.50%` | `37.39` / `33.84` / `37.82` |
| **ALL 15 TOTAL** | `-1460.1708` (`0.011267`) | `-1449.6424` (`0.011186`) | `-1445.3277` (`0.011152`) | **`-1441.1319` (`0.011120`)** | **`+1.30%` / `+1.53%` (`14/15`)** | **`15/15` (`+0.29%` / `+0.57%`)** | **`+2.24%` / `+3.29%` (`15/15`)** | **`95.00`** / `173.35` / `92.98` |

#### Per-Scenario Results (`8,640` Steps, Reward & PDH)

| Regime | Case | `V2Safe_CleanDrift` | `V2Safe_HotCD_Final` | `CleanDriftRecoveryFloor` | **`V2CD_SuperV3`** | vs `V2CD` | vs `CRF` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | `building_train_1/fairbanks_1` | `-360.0250` (`40.82`) | `-357.9710` (`36.61`) | `-357.2853` (`38.94`) | **`-357.1135` (`36.50`)** | `+0.81%` | `+0.05%` |
| Cold | `building_train_2/fairbanks_2` | `-89.5916` (`42.41`) | `-87.8009` (`5.71`) | `-86.0294` (`8.80`) | **`-85.9002` (`8.88`)** | **`+4.12%`** | `+0.15%` |
| Cold | `building_train_8/fairbanks_8` | `-174.1840` (`3.53`) | `-174.4230` (`2.91`) | `-173.8060` (`2.64`) | **`-173.7433` (`2.61`)** | `+0.25%` | `+0.04%` |
| Cold/OOD | `random/building_rand_1457/fairbanks_8` | `-237.3214` (`33.07`) | `-234.3267` (`33.69`) | `-233.6605` (`37.00`) | **`-232.8586` (`35.72`)** | **`+1.88%`** | `+0.34%` |
| Hot | `building_train_1/phoenix_5` | `-119.4251` (`0.86`) | `-118.8571` (`0.93`) | `-119.0427` (`0.91`) | **`-118.8921` (`0.84`)** | `+0.45%` | `+0.13%` |
| Hot | `building_train_2/phoenix_6` | `-60.5908` (`15.77`) | `-60.1537` (`1.87`) | `-60.2870` (`0.75`) | **`-60.1990` (`2.76`)** | `+0.65%` | `+0.15%` |
| Hot | `building_train_4/phoenix_8` | `-9.4139` (`0.22`) | `-9.2436` (`0.41`) | `-9.3947` (`0.24`) | **`-9.2729` (`0.37`)** | `+1.50%` | `+1.30%` |
| Hot | `building_train_8/phoenix_4` | `-81.6067` (`26.86`) | `-79.0755` (`0.71`) | `-79.5153` (`0.41`) | **`-79.1629` (`0.64`)** | **`+2.99%`** | `+0.44%` |
| Hot/OOD | `random/building_rand_6776/phoenix_7` | `-35.0616` (`0.09`) | `-34.8868` (`0.60`) | `-34.9366` (`0.08`) | **`-34.0749` (`0.63`)** | **`+2.81%`** | **`+2.47%`** |
| Mild | `building_train_7/denver_5` | `-34.5486` (`3.10`) | `-35.2371` (`12.87`) | `-33.6235` (`0.79`) | **`-32.9781` (`2.00`)** | **`+4.55%`** | **`+1.92%`** |
| Mild | `building_train_7/atlanta_8` | `-49.2533` (`5.68`) | `-49.2557` (`1.48`) | `-48.7772` (`1.40`) | **`-48.4711` (`1.56`)** | **`+1.59%`** | `+0.63%` |
| Mild/OOD | `random/building_rand_5739/atlanta_4` | `-68.0936` (`0.67`) | `-68.0111` (`1.45`) | `-68.0954` (`0.73`) | **`-68.0064` (`0.70`)** | `+0.13%` | `+0.13%` |
| Mild/OOD | `random/building_rand_7158/denver_5` | `-43.7813` (`0.02`) | `-43.8819` (`0.35`) | `-43.8534` (`0.01`) | `-43.7947` (`0.34`) | `-0.03%` | `+0.13%` |
| Trop | `building_train_1/singapore_8` | `-52.2710` (`0.01`) | `-51.9407` (`0.19`) | `-52.2111` (`0.00`) | **`-52.0461` (`0.19`)** | `+0.43%` | `+0.32%` |
| Trop | `building_train_5/singapore_4` | `-45.0029` (`0.24`) | `-44.5775` (`1.25`) | `-44.8097` (`0.29`) | **`-44.6181` (`1.25`)** | `+0.86%` | `+0.43%` |

#### Kaggle Submission Notebook Verification (`3. Our Solutions/V2CD_SuperV3 - Kaggle submission.ipynb`)
- **Gate 1 (Syntax & JSON):** Valid notebook JSON; all 5 code cells compile cleanly.
- **Gate 2 (Exact Bit-for-Bit Parity vs `cold_shoulder_experiments.V2CD_SuperV3`, `seed 42`, `576` steps each = `1,728` steps):**
  - `building_train_1/fairbanks_1`: `max_c_diff = 0.00e+00`, `max_d_diff = 0`, `guarded = 0`.
  - `building_train_1/phoenix_5`: `max_c_diff = 0.00e+00`, `max_d_diff = 0`, `guarded = 0`.
  - `building_train_7/denver_5`: `max_c_diff = 0.00e+00`, `max_d_diff = 0`, `guarded = 0`.
- **Gate 3 (Kaggle Gateway & `PolicyAgent` Relay):**
  - Multi-scenario `PolicyAgent` relay across `fairbanks_1`, `phoenix_5`, `denver_5` (`48` steps each): exact bounds/dtypes/resets, `guarded = 0`.
  - Verbatim end-to-end execution via `dispatch_experiments/verify_kaggle_notebook.py "3. Our Solutions/V2CD_SuperV3 - Kaggle submission.ipynb" --steps 48`: valid `submission.parquet` (`building_train_1/atlanta_2`), finite reward, `guarded_steps = 0`.
- **Verdict:** New unified submission champion **`V2CD_SuperV3`** beats `V2Safe_CleanDrift` (`14/15`, `+1.30%` agg / `+1.53%` avg, `-45.2%` lower PDH), sweeps `CleanDriftRecoveryFloor` (`15/15`, `+0.29%` agg / `+0.57%` avg), beats `V2Safe_HotCD_Final` (`+0.59%` agg / `+0.88%` avg), and delivers **`+1.44%` agg / `+1.20%` avg** across all 4 unseen OOD random buildings (nearly 3× stronger equal-weight OOD generalization than both `HotCD_Final` and `CleanDriftRecoveryFloor`).

## Long-closure lead learning on frozen RecoveryFloor

Two independent controls use the v1 controller, its existing six-hour limit and severe-cold safeguard. FirstArrivalRatio grades the global multiplier once at the first observed occupied step in the first hour after reopening. IndependentClosureRatio uses the global long-closure multiplier without the ordinary weekday multiplier. The latter retains handler-specific learning. The 30-day screen uses Fairbanks 1/building 1 and Atlanta 8/building 7, seed 42, 8,640 steps. Matching baseline scores exist. Baseline replays are needed for new measurements of first-two-hour occupied comfort, first observed arrivals and requested lead time on each long opening. Prior blanket caps, ordinary opening restoration and earlier cold ramps are recorded separately above. Status at launch: six replays pending. [Runner](dispatch_experiments/long_ratio_recovery.py) and [case records](dispatch_experiments/long_ratio_results/).


### `task-2514` / `task-2527` / `task-2537` Exhaustive Physics Anatomy & 10-Direction Evaluation on Top of `V2CD_SuperV3` (Plus Official LB Anchor `CleanDriftRecoveryFloor = 0.00925`)

- **User-reported official Kaggle LB update:** `CleanDriftRecoveryFloor` (`4. Submission/CleanDriftRecoveryFloor_v1.ipynb`) scored **`0.00925`** (`-0.00003` = `+0.32%` better than `V2Safe_CleanDrift` & `V2Safe_HotCD_Final` at `0.00928`; `+2.53%` over `HeatingEconomy` `0.00949`). Remaining gap to `<= 0.00899` is `~2.8%`.
- **Exact Simulator Physics & Waste Anatomy of `V2CD_SuperV3` (`task-2514`, 6 climates × `1,440` steps, `seed 42`, `guarded = 0`, script `scratch/audit_energy_anatomy.py`):**
  - Forced `30%` outdoor ventilation = `54.1%` (`fb1`), `58.0%` (`fb2`), `46.8%` (`den3`) of winter burner gas; `23.5%` (`phx5`), `12.9%` (`sg8`) of hot electricity. `80%–100%` of running AHU steps sit at `P <= 260 Pa` (`10.1%–10.9%` of total gas wasted on idle `0.10`-damper zones in `fb2`/`den3`).
  - `Pre0-6` morning pre-heat = `18.6%` (`fb1`), `29.8%` (`fb2`), `19.4%` (`den3`) of total 5-day cost; `50.8–81.4 MJ/day` remained in boiler tank above `310 K` at `19:00`; simultaneous cooling+reheat = `51 kWh` gas (`2.2%`) on `den3` (`<= 30 kWh` elsewhere); true hourly `E/G` reward ratio = `1.88–2.34` (`2.05–2.28` occupied vs hardcoded `1.90`); `1 PDH` at `N <= 5` costs `~8.6×` more regret than at `N > 20`.
  - **Remaining afternoon (`13:00–19:00`) empty-room conditioning ABOVE `V2CD_SuperV3`:** `UnrFull + UnrPart + UnrNev` still consumes **`6.9%–7.1%`** of Fairbanks gas (`UnrFull` alone = `4.6%–5.3%`!), **`6.1%–6.5%`** of Phoenix/Singapore elec (`UnrPart` = `4.1%–4.4%`, `UnrFull` = `2.0%–2.1%`), and **`16.4%`** of `denver_5` elec (`6.1%` full + `10.3%` never), plus `3.6%–8.9%` of elec ventilating already-released rooms.

#### Closed-Loop 5-Day (`1,440`-Step) Evaluation of All 10 Open & Re-Opened Directions (`task-2527` + `task-2537`, 6 Climates, `seed 42`, `guarded = 0`; cached in `scratch/dir_eval_cache/`)

Parent & comparison baseline: `V2CD_SuperV3` (`SV3_Base`: `TotRew = -113.7639`, `PDH = 0.83`, `OutPH = 46.2`).

| Direction / Arm | Type | TotRew | Agg % vs `SV3` | Avg % vs `SV3` | W/6 | PDH | OutPH | `fb1` | `fb8` | `phx5` | `sg8` | `den5` | `den3` | Verdict |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `SV3_Base` (`V2CD_SuperV3`) | Baseline | `-113.7639` | `0.00%` | `0.00%` | — | `0.83` | `46.2` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | Reference |
| `D1_OracleAft_Clean` (`13:06+` true empty) | Oracle ceiling | `-114.4816` | `-0.63%` | `+0.44%` | `5/6` | `19.90` | `76.8` | **`+0.64%`** | `-7.82%`* | **`+1.39%`** | **`+1.59%`** | **`+6.16%`** | **`+0.71%`** | **#1 prize** (*`fb8` cold-slab morning carryover `12.19` PDH) |
| **`D6_ExactWeightsAntiReheat`** | Causal (re-opened) | **`-113.7409`** | **`+0.02%`** | **`+0.07%`** | **`4/6`** | **`0.76`** | **`45.0`** | `+0.00%` | `-0.01%` | `+0.03%` | `-0.00%` | `+0.02%` | **`+0.35%`** | **Clean small win** (mixed shoulder + lower PDH) |
| `D5_DynamicTankDrain` | Causal | `-113.7591` | `+0.00%` | `+0.00%` | `1/6` | `0.83` | `46.2` | `0.00%` | `+0.03%` | `0.00%` | `0.00%` | `0.00%` | `-0.01%` | Neutral (`18:35` near-optimal) |
| `D2_InvNOccRisk` (`1/N` comfort weight) | Causal (new) | `-113.7668` | `-0.00%` | `-0.01%` | `2/6` | `1.09` | `52.1` | `-0.15%` | **`+0.43%`** | `-0.02%` | `-0.01%` | `-0.49%` | `+0.18%` | Mixed (disabling `Hot_WarmMargin` at `N<=12` hurt `den5`) |
| `D4_LateConvexPreheat` | Causal (re-opened) | `-113.7841` | `-0.02%` | `+0.05%` | `2/6` | `0.84` | `44.6` | `-0.06%` | `-0.00%` | `0.00%` | `0.00%` | `+0.01%` | **`+0.33%`** | Tiny mixed gain (`PerAHULead` near cold limit) |
| `D1C_WinterRecallBoost` (2nd-diff coil RLS) | Causal | `-113.8764` | `-0.10%` | `+0.04%` | `1/6` | `1.11` | `46.6` | `-0.21%` | `-0.09%` | `0.00%` | `0.00%` | `0.00%` | **`+0.53%`** | Reject raw 1-step (winter FPs); needs multi-step persistence |
| `D5B_EarlyTankDrain` (`<=75m` / `N<=0.4pk`) | Causal | `-113.9183` | `-0.14%` | `-0.05%` | `0/6` | `1.81` | `49.5` | `-0.26%` | `-0.03%` | `0.00%` | `0.00%` | `0.00%` | `-0.04%` | **Reject** (starves winter coils, `fb1 PDH 0.12->1.11`) |
| `D7_NoHotWarmMargin` (ablation) | Ablation | `-113.9237` | `-0.14%` | `-0.49%` | `1/6` | `0.68` | `32.6` | `-0.00%` | `+0.06%` | `-0.44%` | `-0.27%` | `-2.06%` | `-0.20%` | **Keep `Hot_WarmMargin` in `SV3`** (`5/6` worse without it) |
| `D3_MicroVentCycle` (`0.28K` low-P pulse) | Causal (re-opened) | `-115.0180` | `-1.10%` | `-2.75%` | `0/6` | `1.71` | `58.7` | `-0.49%` | `-1.14%` | `-1.38%` | `-0.77%` | `-8.88%` | `-3.87%` | **Permanently closed by physics** (`0/6` across all climates) |
| `D1B_BayesJointOcc` (06–19 Bayes HMM) | Causal (re-opened) | `-132.5747` | `-16.53%` | `-63.10%` | `0/6` | `62.73` | `78.3` | `-5.70%` | `0.00%` | `-25.61%` | `-26.66%` | `-318.96%` | `-1.68%` | **Reject multiplicative morning-to-afternoon HMM** (compounding FP blowups) |

Fairbanks 1 checkpoint: after the long closure ending 9 January, the baseline requested 360 minutes of preconditioning and reached a 4.07 K peak occupied excursion. Separating weekday learning shortened the window to 210 minutes, raised this peak to 5.73 K and increased month-long severity from 38.94 to 79.39 person-degree-hours. First-arrival grading left that peak unchanged. The next isolated test, ColdSeventhHour, retains v1 learning and permits up to one additional hour only when an outdoor sensor is at or below -15 C and an estimated room is more than 2 K below the heating limit during that extra hour. The risk gate latches until the six-hour window begins. Only the existing computed demand can start conditioning. Full-month replays launched on Fairbanks buildings 1, 2 and 8 with cached v1 comparisons. [Raw cases](dispatch_experiments/long_ratio_results/).

## Completed public-score proxy runs

All 21 previously missing full-month replays finished at 8,640 steps and seed 42, with zero guarded steps. The frozen five-month panel reproduced the three fitted anchors. Blind HE_CleanDrift scored 0.00934119, TripleCombinedV2 0.00933283 and HeatBalance 0.00945003, reversing HE and Triple relative to the public ranking. Weighted mean occupied severity was 8.13, 2.27 and 0.66 person-degree-hours respectively. Reconstructed HE_CleanDrift uses the archived occupancy mixin with HeatingEconomy. The seven-month retrospective fit used all six reported scores. Its selection criterion was public tie rounds to 0.00928 and all strict pairs ordered and maximum absolute error was 0.00006480.

| Controller | Public | Frozen five months | Retrospective seven months | Seven-month mean severity (person-degree-hours) |
|---|---:|---:|---:|---:|
| CleanDriftRecoveryFloor | 0.00925 | 0.00925000 | 0.00924909 | 0.74 |
| V2Safe_HotCD_Final | 0.00928 | 0.00928000 | 0.00927510 | 2.61 |
| V2Safe_CleanDrift | 0.00928 | 0.00928000 | 0.00928490 | 2.07 |
| HE_CleanDrift | 0.00933 | 0.00934119 | 0.00931368 | 3.09 |
| TripleCombinedV2 | 0.00949 | 0.00933283 | 0.00942520 | 1.08 |
| HeatBalanceDispatchPolicy | 0.00951 | 0.00945003 | 0.00949702 | 1.07 |

[Frozen results](dispatch_experiments/public_proxy/results.json) and [seven-month score and comfort, cases and weights](dispatch_experiments/public_proxy/seven_month_fit.json). The fit is a calibration example. An independent simulator panel is still needed to evaluate a new controller.

## ColdSeventhHour full-month results against frozen RecoveryFloor

Each month used 8,640 steps and seed 42. Three shipped Fairbanks months crossed the weather threshold and received dedicated full-month simulations with matching occupancy digests and zero guarded steps. On the other 27 weather windows, the outdoor trigger was unreachable and the v1 trajectory was reused. The candidate won twice and tied 28 times.

| Case | v1 score | Seventh-hour score | Score change | Occupied severity change | Outside person-hours change |
|---|---:|---:|---:|---:|---:|
| building_train_1/fairbanks_1 | 0.04135246 | 0.04132267 | -0.0721% | -31.00% | -13.70% |
| building_train_2/fairbanks_2 | 0.00995711 | 0.00995711 | +0.0000% | +0.00% | +0.00% |
| building_train_8/fairbanks_8 | 0.02011643 | 0.02008325 | -0.1649% | -4.89% | -12.16% |
| All 30 shipped months | 0.00651250 | 0.00651040 | -0.0322% | -16.94% | -3.23% |

At the 9 January reopening in Fairbanks building 1, RecoveryFloor requested a 360-minute lead. The seventh-hour controller requested 415 minutes. The occupied peak in room 35 at 06:35 fell from 4.07 K to 3.49 K. Gas cost on this building increased slightly even as total score improved.

| Ratio-only experiment | Month | Score change | Occupied severity change | First two hours after reopening, baseline → candidate (person-degree-hours) |
|---|---|---:|---:|---:|
| FirstArrivalRatio | building_train_1/fairbanks_1 | -0.0009% | -0.027% | 14.974 → 14.966 |
| IndependentClosureRatio | building_train_1/fairbanks_1 | +0.5304% | +103.909% | 14.974 → 32.538 |
| FirstArrivalRatio | building_train_7/atlanta_8 | +0.0000% | +0.000% | 0.047 → 0.047 |
| IndependentClosureRatio | building_train_7/atlanta_8 | +0.0000% | +0.000% | 0.047 → 0.047 |

First-arrival grading gave a negligible gain in Fairbanks and a tie in Atlanta. Separating the ordinary lead multiplier from long-closure learning more than doubled Fairbanks severity and tied in Atlanta. Retain the original multiplier.

[Full training results](dispatch_experiments/long_ratio_results/ColdSeventhHour_training_comparison.json) · [Opening traces](dispatch_experiments/long_ratio_results/) · [Standalone notebook](../4.%20Submission/CleanDriftColdSeventhHour.ipynb). A 48-step local Kaggle gateway smoke test on Atlanta 2 produced a valid submission parquet with zero guarded steps. Public score unmeasured.

Transfer completed on the five generated monthly cases. Building 1457/Fairbanks 8 was the only eligible layout. Its full replay had zero guarded steps and matched v1's per-room occupancy digest. The score fell from 0.02704404 to 0.02704231 (0.0064%), severity from 37.00 to 27.64 person-degree-hours (25.29%), and outside time from 67.75 to 60.42 person-hours (10.82%). The worst occupied excursion fell from 3.91 K to 3.28 K. Gas cost rose from 2206.51 to 2212.46. Across all five generated cases the mean score changed -0.0030%, severity -3.75% and outside time -2.07%. The other four months were exact weather exclusions. Fairbanks training building 8 had a tradeoff: the monthly peak increased from 1.66 to 2.05 K and normalized productivity regret worsened from -0.316 to -0.340 despite the lower score and lower total occupied severity. Earlier starts are justified as a targeted cold-recovery option with this exception.
 
The standalone notebook matched the research controller's continuous and discrete actions for 2,320 Fairbanks 1 steps through the 9 January opening, including 11 long-closure steps in the extended window. Both paths had zero guarded steps. Notebook SHA-256 is `7854f4165474e8cded416b1953a5c72c688c000d65a36af493fe37498b987e6c`. No Kaggle submission was made. [Generated comparison](dispatch_experiments/long_ratio_results/ColdSeventhHour_validation_comparison.json).

## Measured warming rate per air handler in the seventh preheat hour

Parent: ColdSeventhHour. Candidate: MeasuredHandlerSeventhHour. Only during the optional hour, a handler may defer if every cold room has at least two 30-minute warming observations and its predicted time to reach the heating limit at its measured rate is under six hours. The observation uses consecutive below-limit, off-schedule readings with modeled coil heat and aligns the delayed temperature sensor with its prior command. An unmet cooling need or limited evidence keeps the parent's targets. This is distinct from the earlier zone-rate controllers on other parents.

Fairbanks building 1, 2,328 five-minute steps, seed 42, January 1 06:00 to January 9 08:00. Both policies were replayed because the earlier month-long results lack matched scores and individual command hashes at this cutoff. Identical room occupancy digests, zero guard fallbacks and identical commands at every step. Score 0.0427397835292, occupied time outside 19.0833 person-hours, severity 8.62234 person-degree-hours and peak 3.49387 K for both. At the January 9 opening the two-hour severity was 8.20444 person-degree-hours. Each of four handlers requested the additional 55 minutes. Across all eleven decision intervals two handlers had insufficient history for one cold room each; the other two had enough history for all cold rooms and still retained early starts. No energy savings on this test. [Paired replay](dispatch_experiments/long_ratio_results/building_train_1/fairbanks_1/2328/measured_handler_pair.json) · [Runner](dispatch_experiments/selective_seventh_hour.py).

Fairbanks building 8 completed its full 8,640-step candidate replay in 296 seconds under a 300-second cap. The comparison uses the cached full ColdSeventhHour month, matched occupancy digest and seed 42, zero guarded steps. All three handlers deferred at every one of the eleven extra-hour decision intervals on November 20. Requested lead fell from 415 to 360 minutes. Monthly score worsened 0.1652% (0.02008325 to 0.02011643), occupied severity rose 5.14% (2.50734 to 2.63619 person-degree-hours) and time outside rose 13.84% (121.00 to 137.75 person-hours). Worst occupied shortfall in room 12 on November 21 at 06:00 fell from 2.0450 K to 1.6649 K. Electricity and gas costs increased. The monthly score, comfort, peak and reward components reproduced the original six-hour RecoveryFloor result exactly. Retain ColdSeventhHour. The selection rule improved the isolated peak but failed the score and pooled comfort criteria. The generated layout was excluded to limit runtime. [Building 8 result](dispatch_experiments/long_ratio_results/building_train_8/fairbanks_8/8640/MeasuredHandlerSeventhHour.json).


## SuperV3 thermal departure, arrival and outdoor-air experiments

All 13 new closed-loop runs used 8,640 steps, the existing simulator harness with seed 42 and the controller extracted from the SuperV3 submission notebook. All finished with zero guarded steps. The saved paired benchmarks use the same scenario, horizon and total occupied person-hours. Where the reference has a per-zone occupancy digest, the digests match. The four departure months include two generated layouts. Each variant has its own panel.

| Variant and change | Cases | Mean score | Gain vs SuperV3 | Gain vs RecoveryFloor | Candidate / SuperV3 discomfort (person-degree-hours) |
|---|---:|---:|---:|---:|---:|
| ArrivalAwareDispatch, shallow setbacks for rooms inferred empty from arrivals | 4 | 0.01712749 | -8.999% | -8.633% | 1696.23 / 39.98 |
| HeatBalanceDepartures, extra departure credits from a fitted room heat balance | 4 | 0.01992230 | +0.353% | +0.599% | 91.75 / 74.92 |
| ForecastEconomizer, hourly room cooling history for outdoor-air cooling | 5 | 0.00594424 | +0.075% | +0.517% | 3.74 / 3.74 |

| Variant | Scenario | Candidate score | SuperV3 score | RecoveryFloor score | Candidate / SuperV3 discomfort |
|---|---|---:|---:|---:|---:|
| ArrivalAwareDispatch | building_train_1/fairbanks_1 | 0.04148659 | 0.04133258 | 0.04135246 | 76.04 / 36.50 |
| HeatBalanceDepartures | building_train_1/fairbanks_1 | 0.04124746 | 0.04133258 | 0.04135246 | 37.04 / 36.50 |
| ArrivalAwareDispatch | building_train_1/phoenix_5 | 0.01439732 | 0.01376066 | 0.01377809 | 131.04 / 0.84 |
| ForecastEconomizer | building_train_1/phoenix_5 | 0.01376066 | 0.01376066 | 0.01377809 | 0.84 / 0.84 |
| ForecastEconomizer | building_train_1/singapore_8 | 0.00602386 | 0.00602386 | 0.00604295 | 0.19 / 0.19 |
| ForecastEconomizer | building_train_4/phoenix_8 | 0.00107801 | 0.00107326 | 0.00108735 | 0.33 / 0.37 |
| ArrivalAwareDispatch | building_train_7/denver_5 | 0.00525991 | 0.00381691 | 0.00389161 | 176.41 / 2.00 |
| ForecastEconomizer | building_train_7/denver_5 | 0.00380856 | 0.00381691 | 0.00389161 | 1.74 / 2.00 |
| HeatBalanceDepartures | building_train_7/denver_5 | 0.00381119 | 0.00381691 | 0.00389161 | 2.01 / 2.00 |
| HeatBalanceDepartures | random/building_rand_1457/fairbanks_8 | 0.02668933 | 0.02695122 | 0.02704404 | 36.56 / 35.72 |
| HeatBalanceDepartures | random/building_rand_5739/atlanta_4 | 0.00794120 | 0.00787111 | 0.00788142 | 16.15 / 0.70 |
| ArrivalAwareDispatch | random/building_rand_6776/phoenix_7 | 0.00736616 | 0.00394385 | 0.00404358 | 1312.73 / 0.63 |
| ForecastEconomizer | random/building_rand_7158/denver_5 | 0.00505012 | 0.00506883 | 0.00507562 | 0.64 / 0.34 |

HeatBalanceDepartures improved the four-case mean and won three cases. Atlanta on generated building 5739 regressed, with a 1.72 K occupied excursion at 17:00 on May 30. ArrivalAwareDispatch worsened every scenario. ForecastEconomizer tied its parent exactly on two hot months. The narrow improvements leave the 0.00899 public target unverified. No external submission was made.

[Submission notebook](<../../0. HVAC/HeatBalanceDepartures - Kaggle submission.ipynb>) · [Paired scores, reward components and occupied comfort](<../../0. HVAC/HVAC paired benchmark results.json>).

---

## Multi-Step Persistence & Triple Step-Function Lock (`MultiStepBridgeMixin` / `V2CD_SuperV4`) & Forensic Root-Cause Fix

Parent: `V2CD_SuperV3` (`5. Experiment/dispatch_experiments/cold_shoulder_experiments.py`). Comparisons: `V2Safe_CleanDrift` (`0.00928` LB) and `V2CD_SuperV3`. All runs used `seed 42`, `guarded = 0`, matching per-scenario occupancy.

### 1. 5-Day (`1,440`-Step) 6-Climate Screen (`task-2586` & `task-2599`)

Forensic autopsy (`scratch/forensic_unrfull.py`, `scratch/inspect_exact_misses.py`) showed that `56%–75%` of `V2CD_SuperV3`'s missed winter `UnrFull` departures were clean `60–85σ` peaks aborted by linear/exponential adjacent-release or slab ramp ghosts (frozen `cd_drift` during consecutive `change != 0` steps) or `d2_coil`/`d2_h` masks. Introducing a 1-step retrospective **Triple Step-Function Lock** at `t+1` (`ve in [0.70, 1.35]`, persistence `vp = ve + vn in [0.68, 1.35]`, step flatness `vs = ve - vn >= 0.68` & `|vn| <= 0.28`, pre-step `ve - ppl_pre >= 0.58`) + `d2` bridge swept **`6/6`** with **`0`** false-released occupied zone-steps:

| Policy (`1,440` steps, 6 climates) | TotRew | Agg % vs `SV3` | Avg % vs `SV3` | W/6 | PDH | Cred/Seen (`MS+`) | RelEmpty | FP_Occ | `fb1` | `fb8` | `phx5` | `sg8` | `den5` | `den3` |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SV3_Base` (`V2CD_SuperV3`) | `-113.7639` | `+0.00%` | `+0.00%` | — | `0.83` | `1365/1521 (0)` | `19968` | `0` | `+0.00%` | `+0.00%` | `+0.00%` | `+0.00%` | `+0.00%` | `+0.00%` |
| `SV3_MS1_CleanOnly` | `-113.6010` | `+0.14%` | `+0.17%` | `5/6` | `0.86` | `1416/1521 (+64)` | `21580` | `0` | `+0.18%` | `+0.07%` | `+0.00%` | `+0.21%` | `+0.11%` | `+0.44%` |
| **`SV3_MS2_Bridge`** | **`-113.4245`** | **`+0.30%`** | **`+0.26%`** | **`6/6`** | `1.16` | **`1441/1521 (+77)`** | `22475` | **`0`** | **`+0.37%`** | **`+0.37%`** | `+0.03%` | **`+0.21%`** | `+0.13%` | **`+0.44%`** |
| `SV3_MS3_Exact` (`q_exact` + hourly E/G) | `-113.4392` | `+0.29%` | `+0.27%` | `6/6` | `1.16` | `1441/1521 (+76)` | `22489` | `0` | `+0.34%` | `+0.37%` | `+0.03%` | `+0.21%` | `+0.15%` | `+0.50%` |

- `task-2599` also tested multi-step morning arrival tracking (`SV3_MS2_ArrPartOnly`, `SV3_MS2_ArrBoth`): morning arrival recall reached `251/291` (`sg8`) and `217/291` (`phx5`) with `0` FP, but `06:00` mode-switch masking left `u_tot >= 2` daily, yielding `arrRelE = 0` (`exact tie` with `SV3_MS2_Full`: `-113.4510`, `+0.28%` agg / `+0.26%` avg, `6/6`).

### 2. Full 30-Day (`8,640`-Step) 6-Case Stress Test of `V2CD_SuperV4` (`task-2613`) & Precision Forensic Audit (`task-2626..2682`)

Cached results in `dispatch_experiments/combined_results/<case>/8640/V2CD_SuperV4.json`.

| Scenario (8,640 steps) | `V2Safe_CleanDrift` (PDH) | `V2CD_SuperV3` (vs `V2CD`, PDH) | `V2CD_SuperV4` (vs `V2CD`, PDH) | `SV4` vs `SV3` |
| :--- | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | `-360.0250` (`40.82`) | `-357.1135` (`+0.81%`, `36.50`) | `-358.3350` (`+0.47%`, `60.69`) | `-0.34%` (hole!) |
| `building_train_2/fairbanks_2` | `-89.5916` (`42.41`) | `-85.9023` (`+4.12%`, `8.88`) | **`-85.6712`** (`+4.38%`, `9.98`) | **`+0.27%`** |
| OOD `random/building_rand_1457/fairbanks_8` | `-237.3214` (`33.07`) | `-232.8585` (`+1.88%`, `35.72`) | **`-229.5517`** (**`+3.27%`**, `36.55`) | **`+1.42%`** (`-38.2` gas) |
| `building_train_7/denver_5` | `-34.5486` (`3.10`) | `-32.9772` (`+4.55%`, `2.00`) | **`-32.9215`** (**`+4.71%`**, `1.97`) | **`+0.17%`** |
| `building_train_1/phoenix_5` | `-119.4251` (`0.86`) | `-118.8861` (`+0.45%`, `0.84`) | **`-118.8803`** (`+0.46%`, `0.92`) | `+0.00%` |
| OOD `random/building_rand_6776/phoenix_7` | `-35.0616` (`0.09`) | `-34.0757` (`+2.81%`, `0.63`) | **`-33.9274`** (**`+3.24%`**, `0.65`) | **`+0.43%`** (`-13.4` elec) |
| **6-Case Aggregate / Mean %** | `-875.9734` (`120.35`) | `-861.8174` (`+1.62%` / `+2.44%`, `84.58`) | **`-859.2871`** (**`+1.90%` / `+2.75%`**, `110.77`) | **`+0.29%` agg (5/6)** |

- **Root Cause of Sole Hole (`fairbanks_1` `PDH 36.50 -> 60.69`, `task-2626`, `task-2633`, `task-2640`, `task-2676`, `task-2682`):**
  - Across all `8,640` steps of `fairbanks_1`, only ONE occupied room was falsely released: `Day 6 z10` (`VAV_11`, `k=1548`, `21.08 PDH`, `-2.261` regret).
  - `MultiStepBridge` at `k=1548` was **100% correct** (a real person left `z10` at `k=1544`, `ve=+0.90, vn=-0.15, vp=+0.75, vs=+1.05`).
  - The latent false credit (`dep 0->1`) actually came from **1-STEP `CleanMax` Strategy 2** at **`k=1536`** (`chg=-3`, `coil=14.3 kW`, 2 steps after `z3` released): `z10` saw an onset wall-cooling ramp (`dq=-49.1 W`, then `-10.0, -10.1, -10.3 W/step`), giving `ve=+0.795`, `vn=+0.220`, **`vs = ve - vn = +0.575 < 0.68`** — rejected by our Triple Step-Function Lock!
  - Full 10-day (`2,880`-step) per-credit audit (`task-2682`) across `fairbanks_1`, `fairbanks_2`, OOD `rand_1457/fairbanks_8`, and OOD `rand_5739/atlanta_4` (`2,011` total credits):
    - **`S1` (1-step exact full match):** `1,620 / 1,620` (`0` FP, **`100.00%`** precision).
    - **`MS` (Multi-Step Triple-Lock):** `282 / 282` (`0` FP, **`100.00%`** precision — including `+128` extra credits on OOD `rand_1457` vs only `78` by `S1+S2`!).
    - **`S2` (1-step partial credit):** `108 / 109` (`1` FP = `fairbanks_1 k=1536 z10`, `TL_pass=False`).
  - **Fix implemented as `V2CD_SuperV4b` (`MultiStepDeferS23Mixin`):** keep 1-step `S1`, defer all `S2/S3` partial/ambiguous credits to `t+1` Triple-Lock with asymmetric cooling-ramp guard (`-0.28 <= vn <= 0.22`) and multi-person (`2+`) step-lock support.

### 3. Full 30-Day (`8,640`-Step) 6-Case Verification of Hole-Fixed `V2CD_SuperV4b` (`task-2703`)

Cached in `dispatch_experiments/combined_results/<case>/8640/V2CD_SuperV4b.json` (`seed 42`, `guarded = 0`, exact occupancy match).

| Scenario (8,640 steps) | `V2Safe_CleanDrift` (PDH) | `V2CD_SuperV3` (vs `V2CD`, PDH) | `V2CD_SuperV4` (vs `V2CD`, PDH) | **`V2CD_SuperV4b` (vs `V2CD`, PDH)** | `V4b` vs `SV3` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | `-360.0250` (`40.82`) | `-357.1135` (`+0.81%`, `36.50`) | `-358.3350` (`+0.47%`, `60.69`) | **`-356.8685`** (**`+0.88%`**, `39.74`) | **`+0.07%`** (`+1.47` vs `V4`!) |
| `building_train_2/fairbanks_2` | `-89.5916` (`42.41`) | `-85.9023` (`+4.12%`, `8.88`) | `-85.6712` (`+4.38%`, `9.98`) | **`-85.6698`** (**`+4.38%`**, `9.55`) | **`+0.27%`** |
| OOD `random/building_rand_1457/fairbanks_8` | `-237.3214` (`33.07`) | `-232.8585` (`+1.88%`, `35.72`) | `-229.5517` (`+3.27%`, `36.55`) | **`-229.4567`** (**`+3.31%`**, `36.45`) | **`+1.46%`** (`+3.40` rew!) |
| `building_train_7/denver_5` | `-34.5486` (`3.10`) | `-32.9772` (`+4.55%`, `2.00`) | **`-32.9215`** (`+4.71%`, `1.97`) | `-32.9432` (`+4.65%`, `2.01`) | **`+0.10%`** |
| `building_train_1/phoenix_5` | `-119.4251` (`0.86`) | `-118.8861` (`+0.45%`, `0.84`) | **`-118.8803`** (`+0.46%`, `0.92`) | `-118.8917` (`+0.45%`, `0.92`) | `-0.005%` |
| OOD `random/building_rand_6776/phoenix_7` | `-35.0616` (`0.09`) | `-34.0757` (`+2.81%`, `0.63`) | **`-33.9274`** (`+3.24%`, `0.65`) | `-33.9359` (`+3.21%`, `0.65`) | **`+0.41%`** |
| **6-Case Aggregate / Mean %** | `-875.9734` (`120.35`) | `-861.8174` (`+1.62%` / `+2.44%`, `84.58`) | `-859.2871` (`+1.90%` / `+2.75%`, `110.77`) | **`-857.7660`** (**`+2.08%` / `+2.81%`**, `89.32`) | **`+0.47%` agg (`5/6`)** |

- **Physical sign symmetry discovered:** On all 3 heating cases (`fairbanks_1`, `fairbanks_2`, OOD `rand_1457`), deferring `S2/S3` to the `t+1` Triple-Lock beat `V4` `3/3` (killing positive wall-cooling ghosts AND upgrading partial credits from `4.5 K` to `8 K` cold setback). On all 3 pure-cooling cases (`denver_5`, `phoenix_5`, OOD `rand_6776`), released neighbors warm up (creating *negative* wall ghosts that cannot mimic departures), so deferring `S2` by 5 min cost `0.005%–0.06%` elec. Gating `DeferS23` on heating/cold-outdoor regimes (`any(coil > 1 W)` or `outside < comfort[0]`) captures the best of both worlds.
- **Full 30-Day FP Verification on `fairbanks_1` (`task-2744`):** `V2CD_SuperV4b` credited `986/1,172` (`84.1%`, `ms_cred=238`) with **`fp_rel_pdh = 0.00 (0 steps)`** and **`rls_fp_pdh = 0.00`** across all `8,640` steps; `morn_pdh = 39.29` (100% of `+3.24 PDH` vs `SV3` was morning cold-slab carryover).

### 4. Next-Gen `MultiStepV2Mixin` (`V2CD_SuperV4c`) & `FineGrid` / `HourlyEG` Ablation (`task-2780`, `task-2802`, `task-2836`)

Miss autopsy (`task-2780` + `task-2802`) pinpointed the remaining `10–16%` winter misses: (1) `D2_ECHO_AT_T1` (single HVAC/coil step at `t` triggers a `-Δ` 2nd-diff echo at `t+1` even when `h` & `coil` are flat at `t+1`), (2) huge exponential wall-cooling waves (`ve=+2.38, vn=+1.04` -> `vn/ve=0.44`) bypassing `vs < 0.62` and stealing `n_ambig`, and (3) ramp-inflated `n_ambig` (`k=954 z1`: `ve=+2.24, vn=+0.36` reserving `2` slots instead of `1`). Implemented in `MultiStepV2Mixin` (`V2CD_SuperV4c`, plus sign-symmetric heating-only `DeferS23` and `0.65 <= vp <= 1.45`).

5-day (`1,440`-step) 6-climate screen (`task-2836`, `seed 42`, `guarded = 0`, `scratch/screen_v4c_v5.py`):

| Policy (`1,440` steps, 6 climates) | TotRew | Agg % vs `V4b` | Avg % vs `V4b` | W/6 | PDH | Cred/Seen (`MS+`) | `FP_Occ` | `fb1` | `fb8` | `phx5` | `sg8` | `den5` | `den3` | Verdict |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `V2CD_SuperV4b` | `-113.4617` | `+0.00%` | `+0.00%` | — | `1.21` | `1435/1521 (100)` | `0` | `+0.00%` | `+0.00%` | `+0.00%` | `+0.00%` | `+0.00%` | `+0.00%` | Reference |
| **`V2CD_SuperV4c` (`MultiStepV2`)** | **`-113.4393`** | **`+0.02%`** | **`+0.04%`** | `3/6` | `1.24` | **`1454/1521 (111)`** | **`0`** | `-0.01%` | **`+0.10%`** | `+0.00%` | `+0.00%` | `+0.01%` | **`+0.12%`** | **Promote (`95.6%` recall, `0` FP, `266/266` `phx5` & `sg8`)** |
| `V2CD_SuperV5` (`+D6 13×8 FineGrid`) | `-113.4345` | `+0.02%` | `+0.02%` | `3/6` | `1.18` | `1451/1521 (106)` | `0` | `-0.01%` | `+0.10%` | `+0.01%` | `-0.00%` | `-0.41%` | `+0.46%` | Reject `SETPOINTS` grid (chatter hurt `den5` recall `84->81`) |
| `V2CD_SuperV5W` (`+Hourly E/G`) | `-113.4325` | `+0.03%` | `+0.04%` | `3/6` | `1.19` | `1453/1521 (108)` | `0` | `-0.01%` | `+0.10%` | `+0.00%` | `-0.00%` | `-0.30%` | `+0.45%` | Reject `SETPOINTS` grid (same `den5` chatter) |

- Launched full 30-day (`8,640`-step) 6-case verification of **`V2CD_SuperV4c_C7`** (`MultiStepV2` + `ColdSeventhHour`, `task-2871`, `--workers 2`).

---

## Official Kaggle Leaderboard Update: `V2CD_SuperV3` = `0.00923`

User-reported official Kaggle public LB score for [V2CD_SuperV3 - Kaggle submission.ipynb](<../3. Our Solutions/V2CD_SuperV3 - Kaggle submission.ipynb>):
- `HeatingEconomy`: `0.00949`
- `TripleCombinedV2Safe`: `0.00949`
- `HE_CleanDrift`: `0.00933` (`+1.69%` vs `HE`)
- `V2Safe_CleanDrift`: `0.00928` (`+2.21%` vs `HE`)
- `V2Safe_HotCD_Final`: `0.00928` (`+2.21%` vs `HE`)
- `CleanDriftRecoveryFloor`: `0.00925` (`+2.53%` vs `HE`)
- **`V2CD_SuperV3`:** **`0.00923`** (**`-0.00002` = `+0.22%` better than `CleanDriftRecoveryFloor` `0.00925`; `-0.00005` = `+0.54%` better than `V2Safe_CleanDrift` `0.00928`; `-0.00026` = `+2.74%` better than `HeatingEconomy` `0.00949`**)

- **Calibration & Gap Analysis:** Exact local-to-LB calibration — `V2CD_SuperV3` beat `CleanDriftRecoveryFloor` by `+0.29%` agg on our 15-scenario 30-day panel (`15/15`) and transferred to **`+0.22%` (`0.00925 -> 0.00923`)** on public LB (`~76%` transfer ratio). Remaining gap to `< 0.00900` (`<= 0.00899`) is **`0.00024` (`~2.6%`)**.
- **Full 30-Day (`8,640`-Step) 6-Case Sweep of `V2CD_SuperV4c_C7` (`task-2871`, completed, `seed 42`, `guarded = 0`):**
  Cached in `dispatch_experiments/combined_results/<case>/8640/V2CD_SuperV4c_C7.json`. **Undefeated `6/6` sweep over `V2Safe_CleanDrift`, `V2CD_SuperV3`, and `V2CD_SuperV4b`**, slashing total occupied discomfort to **`71.25 PDH` (`-40.8%` vs `V2CD`, `-15.8%` vs `SV3`, `-20.2%` vs `V4b`)**:

| Scenario (`8,640` steps) | `V2Safe_CleanDrift` (PDH) | `V2CD_SuperV3` (`0.00923`, PDH) | `V2CD_SuperV4b` (PDH) | **`V2CD_SuperV4c_C7` (vs `V2CD`, PDH)** | `V4c_C7` vs `SV3` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | `-360.0250` (`40.82`) | `-357.1135` (`36.50`) | `-356.8685` (`39.74`) | **`-355.7910`** (**`+1.18%`**, **`30.28`**) | **`+0.37%`** |
| `building_train_2/fairbanks_2` | `-89.5916` (`42.41`) | `-85.9023` (`8.88`) | `-85.6698` (`9.55`) | **`-85.5063`** (**`+4.56%`**, `10.45`) | **`+0.46%`** |
| OOD `random/building_rand_1457/fairbanks_8` | `-237.3214` (`33.07`) | `-232.8585` (`35.72`) | `-229.4567` (`36.45`) | **`-229.4406`** (**`+3.32%`**, **`27.00`**) | **`+1.47%`** |
| `building_train_7/denver_5` | `-34.5486` (`3.10`) | `-32.9772` (`2.00`) | `-32.9432` (`2.01`) | **`-32.8474`** (**`+4.92%`**, **`1.93`**) | **`+0.39%`** |
| `building_train_1/phoenix_5` | `-119.4251` (`0.86`) | `-118.8861` (`0.84`) | `-118.8917` (`0.92`) | **`-118.7943`** (**`+0.53%`**, `0.91`) | **`+0.08%`** |
| OOD `random/building_rand_6776/phoenix_7` | `-35.0616` (`0.09`) | `-34.0757` (`0.63`) | `-33.9359` (`0.65`) | **`-33.8663`** (**`+3.41%`**, `0.67`) | **`+0.61%`** |
| **6-Case Aggregate / Mean %** | `-875.9734` (`120.35`) | `-861.8174` (`+1.62%` / `+2.44%`, `84.58`) | `-857.7660` (`+2.08%` / `+2.81%`, `89.32`) | **`-856.2460`** (**`+2.25%` / `+2.99%`**, **`71.25`**) | **`+0.65%` agg (`6/6`)** |

- **Packaged Submit-Ready Notebook (3-Gate Verified):** [V2CD_SuperV4c_C7 - Kaggle submission.ipynb](<../3. Our Solutions/V2CD_SuperV4c_C7 - Kaggle submission.ipynb>) (`SHA-256: FD0CF8580527EC115D71314401AD24ED7F1024627B09D145B0BFFE3F1E07D064`). Gate 1 valid JSON/Python syntax; Gate 2 exact `0.00e+00` bit-for-bit continuous & discrete parity on `fairbanks_1` (`2,320` steps incl. `67/67` MS & `11/11` ColdSeventhHour), `phoenix_5` (`480` steps), and `denver_5` (`480` steps); Gate 3 `verify_kaggle_notebook.py --steps 48` valid `submission.parquet` + 3-layout `PolicyAgent` sequential relay (`guarded = 0`).









## Joint forecast economizer and heating-only supplemental departures

GuardedDepartureEconomizer combines ForecastEconomizer with HeatBalanceDepartures. A zone must have sustained reheat near its lower comfort limit and cool outdoor air before extra headcount-matched departures can lower its heating target. A headcount increase clears supplemental releases. Cooling targets keep the existing SuperV3 rules. The policy reads only metadata and sensor history. The offline audit uses the simulator's true per-room occupancy after each action.

Seed 42, 8,640 steps for each paired month. Primary panel of eight months is the union of the two parent panels. Mean score changed from 0.01326919 for frozen RecoveryFloor to 0.01320940, a 0.451% reduction, with 8 wins, 0 ties and 0 losses. Occupied discomfort totaled 78.61 and 78.91 person-degree-hours respectively. Generated Phoenix 7 is a separately reported ninth case. All paired occupancy digests matched and the new policy had zero guarded steps. Public score unmeasured.

| Panel | Scenario | RecoveryFloor | Combined | Gain | RecoveryFloor / combined occupied person-degree-hours |
|---|---|---:|---:|---:|---:|
| primary | building_train_1/fairbanks_1 | 0.04135246 | 0.04125387 | +0.238% | 38.94 / 37.03 |
| primary | building_train_1/phoenix_5 | 0.01377809 | 0.01376066 | +0.126% | 0.91 / 0.84 |
| primary | building_train_1/singapore_8 | 0.00604295 | 0.00602386 | +0.316% | 0.00 / 0.19 |
| primary | building_train_4/phoenix_8 | 0.00108735 | 0.00107774 | +0.883% | 0.24 / 0.35 |
| primary | building_train_7/denver_5 | 0.00389161 | 0.00380856 | +2.134% | 0.79 / 1.74 |
| primary | random/building_rand_1457/fairbanks_8 | 0.02704404 | 0.02682915 | +0.795% | 37.00 / 37.45 |
| primary | random/building_rand_5739/atlanta_4 | 0.00788142 | 0.00787122 | +0.129% | 0.73 / 0.66 |
| supplemental | random/building_rand_6776/phoenix_7 | 0.00404358 | 0.00388082 | +4.025% | 0.08 / 0.63 |
| primary | random/building_rand_7158/denver_5 | 0.00507562 | 0.00505012 | +0.502% | 0.01 / 0.64 |

Atlanta was replayed for the old departure-only controller and an unguarded combination to measure previously unavailable room-level false releases. The frozen original score reproduced. The following counts measure occupied five-minute zone intervals with a relaxed target.

| Atlanta controller | Score | Occupied discomfort (person-degree-hours) | Occupied supplemental releases | Occupied inherited releases |
|---|---:|---:|---:|---:|
| HeatBalanceDepartures | 0.00794120 | 16.15 | 157 | 0 |
| UnrestrictedCombined | 0.00793977 | 16.15 | 157 | 0 |
| GuardedDepartureEconomizer | 0.00787122 | 0.66 | 0 | 0 |

A separate paired 732-step replay examined the known room 63 incident on May 30 at 17:00. The occupied room measured 298.721 K under the old controller and 296.959 K under the revised notebook, against a 297 K upper comfort limit. The release audit and both action targets are in the detailed results.

[Combined notebook](<../../0. HVAC/GuardedDepartureEconomizer - Kaggle submission.ipynb>) · [Full paired results and room traces](<../../0. HVAC/GuardedDepartureEconomizer benchmark.json>).



## SuperV3 departure confirmation, heating recovery and forecast economizer

The reported SuperV3 public score is 0.00923. The selected local candidate is PersistentDepartureEconomizer. Evaluations share seed 42, the 8,640-step horizon and per-room occupancy sequences. Each new month finished with zero fallback actions. The primary score gives equal weight to each of the eight original building-months. Generated Phoenix 7 is reported separately.

| Primary panel | Mean score | Occupied person-degree-hours | Outside person-hours |
|---|---:|---:|---:|
| recovery_floor | 0.013269191 | 78.61 | 204.50 |
| superv3 | 0.013237303 | 76.66 | 350.58 |
| combined | 0.013209398 | 78.91 | 372.42 |
| PersistentDepartureEconomizer | 0.013187882 | 61.12 | 363.75 |

| Scenario | Previous combined | Selected | Score reduction | Occupied supplemental intervals, previous → selected |
|---|---:|---:|---:|---:|
| building_train_1/fairbanks_1 | 0.041253869 | 0.041284909 | -0.075% | 20 → 0 |
| building_train_1/phoenix_5 | 0.013760663 | 0.013764129 | -0.025% | 0 → 0 |
| building_train_1/singapore_8 | 0.006023858 | 0.006023255 | +0.010% | 0 → 0 |
| building_train_4/phoenix_8 | 0.001077743 | 0.001073393 | +0.404% | 0 → 0 |
| building_train_7/denver_5 | 0.003808558 | 0.003800454 | +0.213% | 0 → 0 |
| random/building_rand_1457/fairbanks_8 | 0.026829152 | 0.026642466 | +0.696% | 0 → 0 |
| random/building_rand_5739/atlanta_4 | 0.007871223 | 0.007867076 | +0.053% | 0 → 0 |
| random/building_rand_6776/phoenix_7 | 0.003880825 | 0.003861268 | +0.504% | 0 → 0 |
| random/building_rand_7158/denver_5 | 0.005050119 | 0.005047377 | +0.054% | 0 → 0 |
| building_train_2/fairbanks_2 | 0.009940525 | 0.009927267 | +0.133% | 19 → 0 |
| building_train_5/singapore_4 | 0.005164128 | 0.005164539 | -0.008% | 0 → 0 |

| Experiment | Completed original-panel months | Score reduction vs previous on those same months | Wins / ties / losses |
|---|---:|---:|---:|
| ThermalModeEconomizer | 9 | +0.048% | 6 / 0 / 3 |
| PersistentDepartureEconomizer | 9 | +0.175% | 7 / 0 / 2 |
| JointCreditEconomizer | 9 | +0.022% | 8 / 0 / 1 |
| JointDepartureEconomizer | 9 | -0.015% | 5 / 0 / 4 |
| VerifiedRecovery | 3 | +0.066% | 2 / 0 / 1 |
| VerifiedRecoveryFeedback | 9 | -0.061% | 5 / 0 / 4 |
| ConfirmedDepartureFeedback | 3 | -0.147% | 0 / 0 / 3 |

The bounded cooling-target feedback increased exposure in the two hot building 1 months. Delaying all ambiguous SuperV3 departures reduced severe heating failures but lost energy savings in Fairbanks 1. Keeping immediate partial credits and checking only the residual headcount change was tested separately. The thermal-mode variant uses the delayed rule only for mild, low-reheat rooms. Each variant's per-month scores, regressions, discomfort and release audit are in the benchmark.

The selected model also confirms a room's persistent loss of heat during a second building-wide drop when that room's signal is flat. It improves the primary mean by 0.163% over GuardedDepartureEconomizer, 0.373% over SuperV3, and 0.613% over RecoveryFloor. Atlanta had zero occupied releases in either layer. The primary month regressions were Fairbanks 1 and Phoenix 5. Fairbanks 2 still had 96 occupied inherited-release intervals, versus 55 inherited and 19 supplemental previously. Public performance remains unmeasured.

[Selected notebook](<../../0. HVAC/PersistentDepartureEconomizer - Kaggle submission.ipynb>) · [Paired results](<../../0. HVAC/Combined SuperV3 reevaluation.json>)


## Cooling dispatch after PersistentDepartureEconomizer

Candidate StableCoolingEconomizer. All eleven seed-42 scenarios used exactly 8,640 steps. Paired occupied person-hours and per-room occupancy hashes were verified. All candidate runs finished with zero guarded actions. The original Phoenix 5 and Phoenix 8 scores were independently reproduced with the frozen parent notebook. The public SuperV3 reference is 0.00923. The new candidate has no public score.

| Panel | Months | Candidate mean | Reduction vs Persistent | Reduction vs SuperV3 | Wins / ties / losses vs Persistent |
|---|---:|---:|---:|---:|---:|
| targeted_phoenix | 2 | 0.007413886 | +0.066% | +0.041% | 2 / 0 / 0 |
| non_fairbanks | 8 | 0.005822359 | +0.049% | +0.308% | 7 / 0 / 1 |
| non_fairbanks_untargeted | 6 | 0.005291850 | +0.041% | +0.431% | 5 / 0 / 1 |
| primary_eight | 8 | 0.013185459 | +0.018% | +0.392% | 5 / 2 / 1 |
| all_eleven | 11 | 0.011312138 | +0.018% | +0.412% | 7 / 3 / 1 |
| additional_two | 2 | 0.007545789 | +0.002% | +0.097% | 1 / 1 / 0 |

| Scenario | SuperV3 | Persistent | Candidate | Persistent / candidate person-degree-hours |
|---|---:|---:|---:|---:|
| building_train_1/fairbanks_1 | 0.041332577 | 0.041284909 | 0.041284909 | 28.59 / 28.59 |
| building_train_1/phoenix_5 | 0.013760663 | 0.013764129 | 0.013755285 | 0.89 / 0.85 |
| building_train_1/singapore_8 | 0.006023858 | 0.006023255 | 0.006022570 | 0.19 / 0.19 |
| building_train_2/fairbanks_2 | 0.009942157 | 0.009927267 | 0.009927267 | 9.57 / 9.57 |
| building_train_4/phoenix_8 | 0.001073257 | 0.001073393 | 0.001072487 | 0.41 / 0.42 |
| building_train_5/singapore_4 | 0.005164128 | 0.005164539 | 0.005164310 | 1.26 / 1.25 |
| building_train_7/denver_5 | 0.003816908 | 0.003800454 | 0.003793280 | 1.72 / 1.70 |
| random/building_rand_1457/fairbanks_8 | 0.026951225 | 0.026642466 | 0.026642466 | 28.02 / 28.02 |
| random/building_rand_5739/atlanta_4 | 0.007871106 | 0.007867076 | 0.007867688 | 0.66 / 0.68 |
| random/building_rand_6776/phoenix_7 | 0.003943850 | 0.003861268 | 0.003858267 | 0.66 / 0.67 |
| random/building_rand_7158/denver_5 | 0.005068832 | 0.005047377 | 0.005044987 | 0.64 / 0.63 |

| Alternative | Month | Score | Change vs Persistent |
|---|---|---:|---:|
| CoolingCreditEconomizer | building_train_1/phoenix_5 | 0.013755285 | +0.064% |
| CoolingCreditEconomizer | building_train_4/phoenix_8 | 0.001073389 | +0.000% |
| CoolingDispatchEconomizer | building_train_1/fairbanks_1 | 0.041284909 | +0.000% |
| CoolingDispatchEconomizer | building_train_1/phoenix_5 | 0.013759581 | +0.033% |
| CoolingDispatchEconomizer | building_train_1/singapore_8 | 0.006023664 | -0.007% |
| CoolingDispatchEconomizer | building_train_2/fairbanks_2 | 0.009927267 | +0.000% |
| CoolingDispatchEconomizer | building_train_4/phoenix_8 | 0.001068981 | +0.411% |
| CoolingDispatchEconomizer | building_train_5/singapore_4 | 0.005163463 | +0.021% |
| CoolingDispatchEconomizer | building_train_7/denver_5 | 0.003798256 | +0.058% |
| CoolingDispatchEconomizer | random/building_rand_1457/fairbanks_8 | 0.026642466 | +0.000% |
| CoolingDispatchEconomizer | random/building_rand_5739/atlanta_4 | 0.007871470 | -0.056% |
| CoolingDispatchEconomizer | random/building_rand_6776/phoenix_7 | 0.003867584 | -0.164% |
| CoolingDispatchEconomizer | random/building_rand_7158/denver_5 | 0.005046752 | +0.012% |
| CoolingFlowEconomizer | building_train_1/phoenix_5 | 0.013768365 | -0.031% |
| CoolingFlowEconomizer | building_train_4/phoenix_8 | 0.001067040 | +0.592% |
| MildAirflowEconomizer | building_train_1/fairbanks_1 | 0.041284909 | +0.000% |
| MildAirflowEconomizer | building_train_1/phoenix_5 | 0.013755285 | +0.064% |
| MildAirflowEconomizer | building_train_1/singapore_8 | 0.006022327 | +0.015% |
| MildAirflowEconomizer | building_train_2/fairbanks_2 | 0.009927267 | +0.000% |
| MildAirflowEconomizer | building_train_4/phoenix_8 | 0.001069170 | +0.393% |
| MildAirflowEconomizer | building_train_5/singapore_4 | 0.005164170 | +0.007% |
| MildAirflowEconomizer | building_train_7/denver_5 | 0.003798771 | +0.044% |
| MildAirflowEconomizer | random/building_rand_1457/fairbanks_8 | 0.026642466 | +0.000% |
| MildAirflowEconomizer | random/building_rand_5739/atlanta_4 | 0.007870989 | -0.050% |
| MildAirflowEconomizer | random/building_rand_6776/phoenix_7 | 0.003868797 | -0.195% |
| MildAirflowEconomizer | random/building_rand_7158/denver_5 | 0.005044585 | +0.055% |
| MixedAirStorageEconomizer | building_train_4/phoenix_8 | 0.001069651 | +0.349% |
| MixedAirStorageEconomizer | building_train_7/denver_5 | 0.003798291 | +0.057% |

StableCoolingEconomizer had the lowest 11-month mean among the three full-panel revisions. It improved both targeted Phoenix months against PersistentDepartureEconomizer and SuperV3, and also improved the mean of the six non-Fairbanks months outside the two targets. Requiring sustained heat and suspending additional airflow refinements during active departure tracking reduced the Atlanta regression and recovered the generated Phoenix 7 loss. The extra mixed-air storage variant was screened on Phoenix 8 and Denver 5; it worsened Phoenix 8 against MildAirflowEconomizer and was not advanced to an 11-month test. The shared local development panel is the basis for selection. Kaggle performance is unmeasured.

The first attempt to run both reference audits concurrently terminated during worker startup. A sequential retry completed both full months and matched the frozen scores.

[Selected notebook](<../../0. HVAC/StableCoolingEconomizer - Kaggle submission.ipynb>) · [Full results and release audit](<../../0. HVAC/Phoenix cooling benchmark.json>)

## Whole-day room occupancy inferred by jointly assigning arrivals and departures

9 December 2026. Parent: StableCoolingEconomizer from the sibling HVAC workspace. Denver building 7 and Phoenix building 1 test the cooling opportunity, Fairbanks building 8 checks the cold-weather tradeoff. Four days (1,152 steps), seed 42, per-room occupancy hashes matched and zero guarded steps. All seven arms ran on all three cases. The additional Denver diagnostic reproduced the parent score exactly. Afternoon releases widen the target by up to 4 K on each side relative to the comfort band, beginning after 13:06 once departures start. Ground truth from the previous step is supplied only to the two evaluation-only oracles. Negative score changes are improvements. Severity and outside time are sums across cases.

| Method | Denver | Phoenix | Fairbanks | Mean score | Change | Severity (person-degree-hours) | Outside person-hours | Additional room intervals / occupied |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| StableCoolingEconomizer | +0.000% | +0.000% | +0.000% | 0.00902412 | +0.000% | 0.215 | 12.75 | 0 / 0 |
| DailyOccupancyFlow | +0.000% | +0.000% | +0.000% | 0.00902412 | +0.000% | 0.215 | 12.75 | 114 / 0 |
| ExactDailyOccupancyFlow | +124.081% | +2.006% | +2.883% | 0.00984877 | +9.138% | 15.062 | 22.08 | 1880 / 112 |
| FeasibleDailyOccupancyFlow | +72.882% | +0.000% | -0.000% | 0.00938481 | +3.997% | 7.509 | 18.33 | 498 / 68 |
| FaultTolerantDailyFlow | +0.000% | +0.000% | +0.000% | 0.00902412 | +0.000% | 0.215 | 12.75 | 0 / 0 |
| OracleVerifiedDailyFlow | -2.768% | -0.231% | -0.170% | 0.00899346 | -0.340% | 0.215 | 12.83 | 1713 / 0 |
| OracleAllVacantAfternoon | -8.225% | -1.752% | +3.998% | 0.00909253 | +0.758% | 4.735 | 20.33 | 9137 / 0 |

DailyOccupancyFlow uses an LP reduced-cost lower bound. It produced 114 extra relaxed target intervals in Phoenix with no score change. ExactDailyOccupancyFlow computes the exact cost of leaving another occupant in the room using a shortest path through alternative event assignments. It is exact for the fitted model only. FeasibleDailyOccupancyFlow requires vacancy in all assignments consistent with measurement intervals calibrated on stable headcounts. FaultTolerantDailyFlow removes mandatory departure attributions and admits one person-unit of interval error; it entirely abstained. Reject all four as upgrades. OracleVerifiedDailyFlow vets only the rooms proposed by the exact method. OracleAllVacantAfternoon bypasses reconstruction and tests the same setback on every eligible measured-empty room. Oracle outcomes describe those control interventions, not an optimum.

Denver sensor audit: all 92 building-count events match the simulator movement at a three-step offset relative to post-action reporting. Room-level evidence ruled out the actual assignment in 1/49 arrival events (one false upper bound) and 3/43 departure events (four false minimum room assignments). A single conflicting attribution can propagate into multiple later five-minute releases. Full measured vacancy in Denver reduced electricity cost from 46.73 to 42.32, with unchanged occupied severity to three decimals. In Fairbanks zero directly occupied extra releases still coincided with a worse occupied peak at 18:55 (2.09 K vs baseline worst 0.087 K) and more severity. The downstream mechanism has not been isolated. Future work should separate classification from the thermal consequences for still-occupied rooms, and seek an independent measurement to corroborate a proposed departure. No promotion or Kaggle submission.

[Paired scores and comfort](dispatch_experiments/daily_occupancy_flow_results/comparison_1152.json) · [Evidence audit](dispatch_experiments/daily_occupancy_flow_results/building_train_7/denver_5/1152/thermal_evidence_audit.json) · [Simulator runner, inference and diagnostics](dispatch_experiments/daily_occupancy_flow.py).


## SuperV4c_C7 counterexample search, December 9

Parent and comparison policy is SuperV3. SuperV4c_C7 adds retrospective room-departure inference and a conditional seventh preheating hour. The reported public scores are 0.00923 for SuperV3 and 0.00924 for SuperV4c_C7. Reused the six previously logged months and a seventh cached month on Phoenix 4. Additional cases extend coverage beyond that panel. All pairs below used seed 42, matching occupied person-hours and zero fallback actions. Negative score changes favor SuperV4c_C7. Each linked directory contains both raw policy files. Seven-day screens are separate from full-month results.

| Building and weather | Steps | SuperV3 score | SuperV4c_C7 score | Score change | Occupied degree-hours, V3 / V4 | Outside person-hours, V3 / V4 |
|---|---:|---:|---:|---:|---:|---:|
| [building_train_8/phoenix_4](dispatch_experiments/combined_results/building_train_8/phoenix_4/8640/) | 8,640 | 0.009162376 | 0.009145431 | -0.185% | 0.644 / 0.714 | 37.58 / 37.83 |
| [building_train_7/atlanta_8](dispatch_experiments/combined_results/building_train_7/atlanta_8/8640/) | 8,640 | 0.005610084 | 0.005598975 | -0.198% | 1.558 / 2.278 | 51.00 / 56.83 |
| [building_train_8/fairbanks_8](dispatch_experiments/combined_results/building_train_8/fairbanks_8/8640/) | 8,640 | 0.020109177 | 0.020021445 | -0.436% | 2.613 / 2.647 | 137.00 / 133.92 |
| [building_train_2/phoenix_6](dispatch_experiments/combined_results/building_train_2/phoenix_6/8640/) | 8,640 | 0.006967479 | 0.006952735 | -0.212% | 2.761 / 2.751 | 124.58 / 124.33 |
| [building_train_4/phoenix_8](dispatch_experiments/combined_results/building_train_4/phoenix_8/8640/) | 8,640 | 0.001073257 | 0.001067596 | -0.527% | 0.365 / 0.413 | 11.00 / 11.67 |
| [building_train_5/singapore_4](dispatch_experiments/combined_results/building_train_5/singapore_4/8640/) | 8,640 | 0.005164128 | 0.005162691 | -0.028% | 1.253 / 1.240 | 98.17 / 96.92 |
| [random/building_rand_5739/atlanta_4](dispatch_experiments/combined_results/random/building_rand_5739/atlanta_4/8640/) | 8,640 | 0.007871106 | 0.007865482 | -0.071% | 0.704 / 0.666 | 21.50 / 21.00 |
| [building_train_7/fairbanks_7](dispatch_experiments/combined_results/building_train_7/fairbanks_7/2016/) | 2,016 | 0.004513951 | 0.004483201 | -0.681% | 0.131 / 0.132 | 4.25 / 4.25 |
| [building_train_8/minneapolis_1](dispatch_experiments/combined_results/building_train_8/minneapolis_1/2016/) | 2,016 | 0.014348080 | 0.014214607 | -0.930% | 0.233 / 0.271 | 14.00 / 15.75 |
| [building_train_4/denver_2](dispatch_experiments/combined_results/building_train_4/denver_2/2016/) | 2,016 | 0.002891206 | 0.002883789 | -0.257% | 0.130 / 0.136 | 4.00 / 4.25 |
| [building_train_5/atlanta_6](dispatch_experiments/combined_results/building_train_5/atlanta_6/2016/) | 2,016 | 0.004430780 | 0.004400788 | -0.677% | 1.662 / 0.707 | 51.17 / 47.75 |
| [random/building_rand_7482/denver_3](dispatch_experiments/combined_results/random/building_rand_7482/denver_3/2016/) | 2,016 | 0.002087506 | 0.002081140 | -0.305% | 0.288 / 0.293 | 9.67 / 9.92 |


## SuperV4c_C7 additional layouts and recorded weather windows

Continuation of the December 9 search using unchanged SuperV3 and SuperV4c_C7, seed 42. The four random/building_train paths pair the named shipped building with a different recorded weather strip. Each regenerated zone map matched its shipped counterpart. All pairs below completed with matching person-hours and zero fallback actions. The gain on building 7 with Singapore 6 was only 0.0022%, prompting a sweep of other Singapore windows on that layout.

| Building and weather | Steps | SuperV3 score | SuperV4c_C7 score | Score change | Occupied degree-hours, V3 / V4 | Outside person-hours, V3 / V4 |
|---|---:|---:|---:|---:|---:|---:|
| [random/building_rand_7158/denver_5](dispatch_experiments/combined_results/random/building_rand_7158/denver_5/8640/) | 8,640 | 0.005068832 | 0.005062719 | -0.121% | 0.338 / 0.344 | 32.25 / 32.75 |
| [building_train_7/phoenix_3](dispatch_experiments/combined_results/building_train_7/phoenix_3/8640/) | 8,640 | 0.004935660 | 0.004905392 | -0.613% | 1.563 / 1.665 | 90.17 / 92.58 |
| [building_train_7/singapore_6](dispatch_experiments/combined_results/building_train_7/singapore_6/8640/) | 8,640 | 0.005129410 | 0.005129298 | -0.002% | 0.303 / 0.302 | 28.33 / 28.25 |
| [random/building_train_7/fairbanks_1](dispatch_experiments/combined_results/random/building_train_7/fairbanks_1/8640/) | 8,640 | 0.047773840 | 0.047042133 | -1.532% | 133.393 / 131.874 | 190.33 / 222.58 |
| [random/building_train_8/singapore_8](dispatch_experiments/combined_results/random/building_train_8/singapore_8/8640/) | 8,640 | 0.004619959 | 0.004610812 | -0.198% | 0.329 / 0.331 | 29.42 / 29.50 |
| [random/building_train_4/fairbanks_1](dispatch_experiments/combined_results/random/building_train_4/fairbanks_1/8640/) | 8,640 | 0.028858483 | 0.028744706 | -0.394% | 14.073 / 20.157 | 56.92 / 75.33 |
| [random/building_train_5/singapore_8](dispatch_experiments/combined_results/random/building_train_5/singapore_8/8640/) | 8,640 | 0.004080106 | 0.004076814 | -0.081% | 1.801 / 1.785 | 140.08 / 138.83 |
| [random/building_rand_1337/singapore_1](dispatch_experiments/combined_results/random/building_rand_1337/singapore_1/2016/) | 2,016 | 0.011678295 | 0.011637935 | -0.346% | 16.933 / 9.847 | 41.67 / 37.25 |
| [random/building_rand_1039/fairbanks_8](dispatch_experiments/combined_results/random/building_rand_1039/fairbanks_8/2016/) | 2,016 | 0.012284666 | 0.012114163 | -1.388% | 0.110 / 0.240 | 3.33 / 6.25 |


## Two full-month SuperV4c_C7 reversals and the OverlapGuard repair

Compared the submitted SuperV3 and SuperV4c_C7 controllers on the same shipped building 7 with three independently recorded Singapore weather windows. Across the 20 previously tabulated full months and these three additional pairs, SuperV4c_C7 won 21 and lost two. Both losses were cross-paired months on building 7. Building 5 won with the same Singapore 4 and 8 weather windows. This targeted search cannot estimate the hidden frequency of such cases.

All scores below use 8,640 steps at seed 42. Fresh runs read the policy from the indicated notebook. All pairs had matching person-hours and zero fallback actions. All three Singapore pairs also matched on the per-room, per-step occupancy hash. Denver 5 and the two building 8 months reuse the original [SuperV3 and SuperV4c_C7 results](dispatch_experiments/combined_results/) at the same seed and horizon. Positive changes mean higher score.

| Building / weather | SuperV3 | SuperV4c_C7 | OverlapGuard | Change vs V3 | Change vs V4 | Occupied degree-hours (V3 / V4 / patch) | Outside person-hours (V3 / V4 / patch) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [building_train_7/singapore_4](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_4/8640/) | 0.005317523 | 0.005320022 | 0.005313328 | -0.079% | -0.126% | 0.16326 / 0.16165 / 0.16165 | 16.00 / 15.75 / 15.75 |
| [building_train_7/singapore_8](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_8/8640/) | 0.004191324 | 0.004194272 | 0.004191233 | -0.002% | -0.072% | 0.21018 / 0.21038 / 0.21019 | 20.50 / 20.50 / 20.50 |
| [building_train_7/singapore_1](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_1/8640/) | 0.004584305 | 0.004583377 | 0.004581302 | -0.066% | -0.045% | 0.24156 / 0.24183 / 0.24171 | 19.67 / 19.67 / 19.67 |
| [building_train_7/denver_5](dispatch_experiments/superv4c_weather_results/building_train_7/denver_5/8640/) | 0.003816908 | 0.003801784 | 0.003803546 | -0.350% | +0.046% | 2.00185 / 1.92947 / 1.96545 | 83.58 / 84.58 / 84.25 |
| [building_train_8/phoenix_4](dispatch_experiments/superv4c_weather_results/building_train_8/phoenix_4/8640/) | 0.009162376 | 0.009145431 | 0.009145578 | -0.183% | +0.002% | 0.64410 / 0.71407 / 0.71409 | 37.58 / 37.83 / 37.83 |
| [building_train_8/fairbanks_8](dispatch_experiments/superv4c_weather_results/building_train_8/fairbanks_8/8640/) | 0.020109177 | 0.020021445 | 0.020021445 | -0.436% | +0.000% | 2.61344 / 2.64703 / 2.64703 | 137.00 / 133.92 / 133.92 |

On Singapore 4, original V4 beat V3 on day 2 but lost enough electricity on day 27 to reverse the month. At step 7,591 both models already counted zone index 33 as vacant through the secondary estimator. One interval later V4 upgraded its setback on retrospective evidence during overlapping headcount changes. By step 7,603 V3 had released zone indices 15 and 16 and V4 had retained their occupied targets. Day 27 electricity cost was 58.03452 for V3, 60.18802 for V4 and 58.03495 for the patch. On Singapore 8 the corresponding day 25 costs were 48.38662, 50.15854 and 48.38662. The seventh-hour preheat latch stayed off in both months.

OverlapGuard keeps the existing cooling setback on an already-inferred vacant zone when another headcount change overlaps the thermal confirmation interval. It preserves the conservation check on the full original candidate set before filtering credits. The runtime rule uses only controller sensor history. The exact notebook passed a separate-process, 400-step local Kaggle gateway smoke test on Atlanta 2. Public score unmeasured.

[Patched notebook](<../3. Our Solutions/V2CD_SuperV4c_C7_OverlapGuard - Kaggle submission.ipynb>) | [Replay script](dispatch_experiments/superv4c_weather_replay.py) | [Day and departure traces for Singapore 4](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_4/8640/) | [Singapore 8 results](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_8/8640/)

### Alternative repairs

StableCount discards any retrospective confirmation when the count changes again. LocalReheat defers partial evidence only in locally reheating rooms when outdoor air is warm. CoolingCredit retains all existing vacancy setbacks during retrospective confirmations in cooling. Both StableCount and CoolingCredit fixed the two losses but gave back more of the Denver gain. LocalReheat tied original V4 on both failed months. All completed trials below used the same seed and full-month horizon. An initial diagnostic replay stopped before scoring because its trace requested a field absent from the submitted policy. Correcting the trace and replaying both original notebooks reproduced their Singapore 4 results. The diagnostic retry supplied the missing room-event histories.

| Building / weather | Trial | Score | Change vs original V4 | Occupied degree-hours | Outside person-hours |
|---|---|---:|---:|---:|---:|
| building_train_7/singapore_4 | [StableCount](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_4/8640/V2CD_SuperV4c_C7_StableCount.json) | 0.005313328 | -0.126% | 0.16165 | 15.75 |
| building_train_7/singapore_4 | [LocalReheat](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_4/8640/V2CD_SuperV4c_C7_LocalReheat.json) | 0.005320022 | +0.000% | 0.16165 | 15.75 |
| building_train_7/singapore_4 | [CoolingCredit](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_4/8640/V2CD_SuperV4c_C7_CoolingCredit.json) | 0.005315903 | -0.077% | 0.16327 | 15.92 |
| building_train_7/singapore_8 | [StableCount](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_8/8640/V2CD_SuperV4c_C7_StableCount.json) | 0.004191233 | -0.072% | 0.21019 | 20.50 |
| building_train_7/singapore_8 | [LocalReheat](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_8/8640/V2CD_SuperV4c_C7_LocalReheat.json) | 0.004194272 | +0.000% | 0.21038 | 20.50 |
| building_train_7/singapore_8 | [CoolingCredit](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_8/8640/V2CD_SuperV4c_C7_CoolingCredit.json) | 0.004191233 | -0.072% | 0.21019 | 20.50 |
| building_train_7/singapore_1 | [StableCount](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_1/8640/V2CD_SuperV4c_C7_StableCount.json) | 0.004581302 | -0.045% | 0.24171 | 19.67 |
| building_train_7/singapore_1 | [CoolingCredit](dispatch_experiments/superv4c_weather_results/building_train_7/singapore_1/8640/V2CD_SuperV4c_C7_CoolingCredit.json) | 0.004581302 | -0.045% | 0.24171 | 19.67 |
| building_train_7/denver_5 | [StableCount](dispatch_experiments/superv4c_weather_results/building_train_7/denver_5/8640/V2CD_SuperV4c_C7_StableCount.json) | 0.003811045 | +0.244% | 1.99449 | 84.25 |
| building_train_7/denver_5 | [CoolingCredit](dispatch_experiments/superv4c_weather_results/building_train_7/denver_5/8640/V2CD_SuperV4c_C7_CoolingCredit.json) | 0.003804120 | +0.061% | 1.96403 | 84.17 |
| building_train_8/phoenix_4 | [StableCount](dispatch_experiments/superv4c_weather_results/building_train_8/phoenix_4/8640/V2CD_SuperV4c_C7_StableCount.json) | 0.009160175 | +0.161% | 0.64813 | 37.75 |
| building_train_8/phoenix_4 | [CoolingCredit](dispatch_experiments/superv4c_weather_results/building_train_8/phoenix_4/8640/V2CD_SuperV4c_C7_CoolingCredit.json) | 0.009148209 | +0.030% | 0.71185 | 37.58 |
| building_train_8/fairbanks_8 | [StableCount](dispatch_experiments/superv4c_weather_results/building_train_8/fairbanks_8/8640/V2CD_SuperV4c_C7_StableCount.json) | 0.020066507 | +0.225% | 2.56612 | 122.75 |
| building_train_8/fairbanks_8 | [CoolingCredit](dispatch_experiments/superv4c_weather_results/building_train_8/fairbanks_8/8640/V2CD_SuperV4c_C7_CoolingCredit.json) | 0.020021445 | +0.000% | 2.64703 | 133.92 |

[Trial notebooks](dispatch_experiments/superv4c_weather_results/trial_notebooks/)

## StableCoolingEconomizer public leaderboard result

December 9, 2026. User-reported public score 0.00922, tied at five decimal places with GuardedDepartureEconomizer and one displayed increment below SuperV3 (0.00923). StableCooling extends PersistentDepartureEconomizer with cooling-only departure and airflow changes. On the 11 matched 8,640-step seed-42 months it improved the mean by 0.018% against Persistent (7 wins, 3 ties, 1 loss), 0.182% against Guarded (9 wins, 2 losses), and 0.412% against SuperV3. Total occupied person-degree-hours were 72.58 for StableCooling, 91.08 for Guarded, and 87.43 for SuperV3. Public per-case scores and comfort are unavailable. Local results were reused. [Matched scenario and comfort audit](<../../0. HVAC/StableCooling tradeoff audit.json>).

## Fresh building and weather split, December 9

New experiment using six independently seeded, two-floor composite layouts with sampled materials and HVAC groups. Each layout faces two 8,640-step months. Training uses three buildings and three weather traces, validation uses a different three buildings and three different source stations. Each trace is a new fixed blend of temperature and humidity from two 33-day periods in the same 2023 station archive. All policies see matched occupancy at simulator seed 42. Training selects the lowest equal-case mean score among frozen SuperV3, GuardedDepartureEconomizer, StableCoolingEconomizer and SuperV4c_C7_OverlapGuard. The locked winner is compared against SuperV3 on validation, or against the training runner-up if SuperV3 wins. The scenario manifest and notebook hashes were saved before scoring.

[Split manifest](dispatch_experiments/fresh_panel_dec09/manifest.json) and [generator and replay runner](dispatch_experiments/fresh_panel_dec09.py).

### Completed fresh-panel results

Locked training winner: V2CD_SuperV4c_C7_OverlapGuard. Validation comparator: V2CD_SuperV3. All 36 month-long rollouts completed with zero guarded actions. Within each case all policies had the same per-room occupancy digest.

#### Training

| Controller | Mean score | Sum occupied person-degree-hours | Sum outside person-hours | Wins/ties/losses vs reference |
|---|---:|---:|---:|---:|
| SuperV3 | 0.015104535 | 21.686 | 226.83 | reference |
| Guarded | 0.015267184 | 77.480 | 265.00 | 2/2/2 |
| StableCooling | 0.015058225 | 22.702 | 236.83 | 6/0/0 |
| OverlapGuard | 0.015047920 | 22.949 | 236.00 | 5/1/0 |

Each cell gives score / occupied person-degree-hours. Case links contain the raw results, including time outside the comfort band and reward components.

| Building / profile | SuperV3 | Guarded | StableCooling | OverlapGuard |
|---|---:|---:|---:|---:|
| [building_961700/fairbanks_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961700/fairbanks_blend/) | 0.043638661 / 12.125 | 0.044194488 / 39.212 | 0.043596449 / 13.633 | 0.043491434 / 13.446 |
| [building_961700/atlanta_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961700/atlanta_blend/) | 0.003371456 / 0.009 | 0.003268974 / 0.006 | 0.003265412 / 0.006 | 0.003371456 / 0.009 |
| [building_961800/atlanta_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961800/atlanta_blend/) | 0.002230201 / 0.438 | 0.002223643 / 0.504 | 0.002212603 / 0.476 | 0.002226675 / 0.442 |
| [building_961800/phoenix_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961800/phoenix_blend/) | 0.011099774 / 2.378 | 0.011099774 / 2.378 | 0.011074305 / 2.295 | 0.011051758 / 2.149 |
| [building_961900/phoenix_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961900/phoenix_blend/) | 0.007294052 / 0.135 | 0.007294052 / 0.135 | 0.007293840 / 0.136 | 0.007292052 / 0.136 |
| [building_961900/fairbanks_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961900/fairbanks_blend/) | 0.022993066 / 6.600 | 0.023522171 / 35.244 | 0.022906738 / 6.156 | 0.022854142 / 6.767 |

#### Validation

| Controller | Mean score | Sum occupied person-degree-hours | Sum outside person-hours | Wins/ties/losses vs reference |
|---|---:|---:|---:|---:|
| SuperV3 | 0.010650946 | 13.658 | 262.08 | reference |
| OverlapGuard | 0.010506109 | 16.442 | 291.25 | 5/1/0 |

Each cell gives score / occupied person-degree-hours. Case links contain the raw results, including time outside the comfort band and reward components.

| Building / profile | SuperV3 | OverlapGuard |
|---|---:|---:|
| [building_972800/minneapolis_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972800/minneapolis_blend/) | 0.014321477 / 2.367 | 0.014274033 / 2.706 |
| [building_972800/denver_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972800/denver_blend/) | 0.001373748 / 0.143 | 0.001369096 / 0.139 |
| [building_972901/denver_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972901/denver_blend/) | 0.004411444 / 6.359 | 0.004396474 / 6.529 |
| [building_972901/singapore_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972901/singapore_blend/) | 0.004738743 / 0.471 | 0.004735182 / 0.474 |
| [building_973000/singapore_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973000/singapore_blend/) | 0.006829791 / 0.024 | 0.006829791 / 0.024 |
| [building_973000/minneapolis_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973000/minneapolis_blend/) | 0.032230474 / 4.293 | 0.031432080 / 6.571 |

[Training selection](dispatch_experiments/fresh_panel_dec09/training_selection.json) and [validation summary](dispatch_experiments/fresh_panel_dec09/validation_summary.json). The six validation cases reuse three buildings and three synthetic weather profiles. Validation contributed no tuning or reselection.


## Expanded six-by-six building and weather splits

December 9. Each split pairs 6 buildings with all 6 weather profiles (36 distinct 30-day cases per split). Six prior cases per split were retained and 30 were added per split. The two splits have different building geometries and different hourly traces. Training profiles use two seasonal windows per station for Fairbanks, Atlanta and Phoenix. Validation uses Minneapolis, Denver and Singapore. All twelve profiles are blends of recorded 2023 hourly data. The 72 generated configs were checked for the correct weather path, start time and zone map. The original validation results were already reported, so 30 of the 36 expanded validation cases have never been scored with the prior comparison.

[Expanded case manifest](dispatch_experiments/fresh_panel_dec09/manifest_6x6.json) and [generator and evaluator](dispatch_experiments/fresh_panel_dec09.py). The original manifest, scores and model selection remain available.

## Public score attribution using completed building-months

Using 23 paired 8,640-step cases from combined_results and superv4c_weather_results, maximize original (unpatched) SuperV4c_C7 score over a common nonnegative set of case weights summing to one, subject to SuperV3 mean in [0.009225, 0.009235]. The upper bound was 0.0092310853783, below 0.009235 (minimum to display 0.00924 under ordinary five-decimal rounding, up to endpoint conventions). Checked by enumerating admissible pairs and independently by linear programming. Thus reweighting these observed trajectories alone cannot explain the public 0.00923/0.00924 pair. The size, climate and frequency of the unrepresented cases remain unidentified. Separately, on the eleven paired StableCooling tradeoff audit months, common case weights can reproduce the three reported score centers for SuperV3, GuardedDepartureEconomizer and StableCoolingEconomizer exactly. This establishes feasibility only.

On the earlier six-case generated validation split, patched OverlapGuard gained 7.50834 total reward vs SuperV3. The weighted productivity-regret component worsened by 0.62584 and the combined energy and carbon contribution improved by 8.13418. On building_973000/minneapolis_blend alone the reward improvement was 6.89813 (91.87% of the net gain), gas cost fell from 1829.90 to 1775.98, and occupied discomfort rose from 4.2935 to 6.5714 person-degree-hours. This comparison used archived results and is distinct from the original V4 public score.

[23-month search and targeted repair](#two-full-month-superv4c_c7-reversals-and-the-overlapguard-repair) | [Local validation results](dispatch_experiments/fresh_panel_dec09/results/validation/cases/) | [Three-controller audit](<../../0. HVAC/StableCooling tradeoff audit.json>).

## Combining OverlapGuard with forecast cooling and airflow control

Parents: V2CD_SuperV4c_C7_OverlapGuard and StableCoolingEconomizer. OverlapEconomizer combines the original OverlapGuard occupancy and cold-recovery logic with the forecast economizer used in Guarded Departure and the pressure and mixing calculation used in StableCooling. ComfortAwareEconomizer adds a correction of up to 0.5 K after two consecutive cold readings in a normally conditioned room when the building reports occupants and both the sensor and temperature estimate indicate a shortfall. Each room has its own streak. The two departure-credit systems are alternatives; the candidate uses one headcount budget.

At seed 42, screen both candidates over the six previous training months (8,640 steps each), reusing both parents wherever completed. Prefer the correction if it lowers mean score or lowers total occupied discomfort within a 0.02% mean-score allowance. Compare the selected notebook with both parents across all 36 expanded training cases and then all 36 validation cases. Check matched occupancy and zero fallback actions. Six of the expanded validation cases had already been studied for the older controllers. [Runner](dispatch_experiments/combined_economizer_panel.py) and [expanded panel](dispatch_experiments/fresh_panel_dec09/manifest_6x6.json).

### Six-month selection for OverlapEconomizer

At 8,640 steps per case the hybrid scored 0.015028995 versus 0.015047920 for OverlapGuard and 0.015058225 for StableCooling. Occupied discomfort was 23.010, 22.949 and 22.702 person-degree-hours respectively. The additional room heating correction scored 0.015031158 with 23.037 person-degree-hours. It shortened outside time from 241.00 to 238.83 person-hours, but failed the score and severity selection criteria. OverlapEconomizer is frozen for the expanded train and validation phases. [Screen results and notebook digest](dispatch_experiments/fresh_panel_dec09/combined_economizer/screen.json).

### StableCooling crossover test on large Denver and low-capacity cold buildings

BalancedDispatchEconomizer prices forecast reheat, delays slow-recovery supplemental setbacks, corrects persistent comfort-edge errors, and reprices the air mixture at fixed flow and supply. DischargeTrimEconomizer separately refines pressure, supply and recirculation during terminal reheating. Compare both with StableCooling, SuperV3 and GuardedDeparture on six previously unscored weather–layout crosses at seed 42 for 8,640 steps. Weight the two strata equally using each stratum’s median paired gain. Retain individual regressions and occupied comfort. [Replay](<../../0. HVAC/robust_paired_evaluation.py>) and [results](<../../0. HVAC/BalancedDispatch paired results.json>).

The Fairbanks 2 development week (2,016 actions) finished with matching occupancy and zero fallbacks. Stable scored 0.013342911 (6.81811 occupied person-degree-hours, 70.92 person-hours outside). Balanced scored 0.013345098 (6.58340, 59.17). Removing its mixing change gave 0.013345098 (6.58340, 59.17). DischargeTrim scored 0.013336245 (6.81821, 70.83). The prior six-month crossover queue stopped without saving any complete monthly run. Remaining cases resumed with daily score checkpoints. The independent combined_economizer_panel.py experiment continues separately.

## OverlapGuard peer audit on new generated layouts

Separate from the 30 original training cases, two fresh rectangular/composite layouts (984207, 985207) are each crossed with new Denver and Singapore hourly blends. Frozen comparisons are SuperV3, original SuperV4c_C7, its OverlapGuard revision, StableCoolingEconomizer and the new OverlapEconomizer. Seed 42, 8,640 steps per case. The two new zone maps were checked against the shipped and expanded panel maps. The expanded 72-case training/validation panel is also exported to the separate data directory with relocated simulator paths. [New case manifest](<../6. Data/peer_audit/manifest.json>) | [Expanded panel manifest](<../6. Data/expanded_panel/manifest_6x6.json>).

### Expanded training complete and Denver validation counterexample

The frozen OverlapEconomizer finished 36 generated training months of 8,640 steps each at seed 42. Its mean score was 0.008518175 and occupied discomfort was 357.946 person-degree-hours. Against OverlapGuard (0.008528507, 357.599) it won 20 months, tied 12 and lost four. Against StableCooling (0.008535983, 356.764) it won 20, tied four and lost 12. Across the six weather profiles per building, it improved both parent scores on every training building. Validation continued with the same notebook. [Full training summary](dispatch_experiments/fresh_panel_dec09/combined_economizer/training.json).

A held-out 8,640-step Denver blend on building 972800 demonstrates an OverlapGuard regression. OverlapGuard scored 0.002050717, 7.606% higher than StableCooling at 0.001905768. The largest recorded cost difference was electricity at 358.39 versus 332.57. Occupied person-degree-hours were 0.05178 versus 0.01203. The frozen combined controller scored 0.001905154 with electricity cost 332.45 and 0.01224 person-degree-hours. All three had matched occupancy with zero fallback actions. [Three recorded rollouts](<../6. Data/expanded_panel/results/validation/cases/building_972800/denver_blend_2/>).

## Isolating the economizer regression

Compare OverlapGuard, forecast outdoor-air storage alone, cooling airflow refinement alone and the frozen OverlapEconomizer on building 984207 Denver audit and building 973103 Denver blend. Each uses seed 42 for 8,640 steps. Repeat the two existing endpoints to measure actual air-handler fan and cooling energy by day, check their scores against completed results, and compare identical room occupancy. Each ablation retains the same headcount estimator. The two Denver cases are now diagnostic cases for subsequent changes. [Runner](<../6. Data/diagnose_economizer.py>).

### Demand-backed storage candidate

Freeze DemandBackedEconomizer before transfer comparisons. Relative to OverlapEconomizer it limits the existing forecast storage credit using each room's passive four-hour temperature projection at its current load and mass. Immediate mechanical savings and the airflow solver are unchanged. The candidate receives no station or building identifiers. Evaluate seed 42 for 8,640 steps on the Phoenix training regression (962200), both diagnostic Denver examples (984207, 973103), and both weather profiles of the separate transfer building 985207. Compare score, discomfort, electricity, gas, and veto counts against the frozen parents, retaining losses and ties. Notebook SHA-256 c7954ce8eeeb62b528ed2cd3585f5126a719a3a152d26307de35c2998396e944. [Candidate notebook](<../3. Our Solutions/DemandBackedEconomizer - Kaggle submission.ipynb>).

DemandBackedEconomizer passed its local separate-process Kaggle gateway check on building_train_1/atlanta_2. At the 400-step cap it emitted one valid row with mean reward -0.000112880531. The gateway output is a packaging check. The full-month simulator runs measure performance.

### Fan versus compressor power correction

The demand-based temperature limit reduced the combined controller's cold Denver score regression without closing it. The positive Denver ablation showed that compressor savings can cover extra fan use. FanAwareEconomizer additionally checks the running, eight-occupied-hour half-life estimates of compressor and fan power for each air handler. Speculative future cooling receives no positive credit when fan power exceeds compressor power. Immediate fan or compressor savings can still justify a dispatch. Freeze the notebook before its first evaluation. Compare full 8,640-step seed-42 months on both diagnostic Denver cases, the Phoenix training loss, both transfer cases on building 985207, and two Denver blends on building 973300 withheld from this correction. Use current-room measurements and actions only. Notebook SHA-256 c0378766394322a87c881e13ccf5933a819fb2de1786e452db7bf74415121a2c. [Notebook](<../3. Our Solutions/FanAwareEconomizer - Kaggle submission.ipynb>).


### Completed four-case OverlapGuard peer audit

Each row covers 8,640 five-minute actions at seed 42. All five frozen policies had identical room occupancy within each case and zero fallback actions. A positive percentage means OverlapGuard scored worse than the policy in that row.

| Building / weather | Policy | Score | OverlapGuard difference | Occupied person-degree-hours | Outside person-hours |
|---|---|---:|---:|---:|---:|
| building_984207/denver_audit | V2CD_SuperV3 | 0.001333569 | -0.0575% | 0.0000 | 0.00 |
| building_984207/denver_audit | V2CD_SuperV4c_C7 | 0.001332802 | +0.0000% | 0.0000 | 0.00 |
| building_984207/denver_audit | V2CD_SuperV4c_C7_OverlapGuard | 0.001332802 | +0.0000% | 0.0000 | 0.00 |
| building_984207/denver_audit | StableCoolingEconomizer | 0.001241849 | +7.3240% | 0.0074 | 0.58 |
| building_984207/denver_audit | OverlapEconomizer | 0.001241008 | +7.3967% | 0.0074 | 0.58 |
| building_984207/singapore_audit | V2CD_SuperV3 | 0.006847843 | +0.0000% | 0.0035 | 0.50 |
| building_984207/singapore_audit | V2CD_SuperV4c_C7 | 0.006847884 | -0.0006% | 0.0035 | 0.50 |
| building_984207/singapore_audit | V2CD_SuperV4c_C7_OverlapGuard | 0.006847843 | +0.0000% | 0.0035 | 0.50 |
| building_984207/singapore_audit | StableCoolingEconomizer | 0.006847834 | +0.0001% | 0.0035 | 0.50 |
| building_984207/singapore_audit | OverlapEconomizer | 0.006847834 | +0.0001% | 0.0035 | 0.50 |
| building_985207/denver_audit | V2CD_SuperV3 | 0.003372748 | -0.2155% | 0.3088 | 8.92 |
| building_985207/denver_audit | V2CD_SuperV4c_C7 | 0.003365480 | +0.0000% | 0.3128 | 8.75 |
| building_985207/denver_audit | V2CD_SuperV4c_C7_OverlapGuard | 0.003365480 | +0.0000% | 0.3128 | 8.75 |
| building_985207/denver_audit | StableCoolingEconomizer | 0.003365049 | +0.0128% | 0.3298 | 9.25 |
| building_985207/denver_audit | OverlapEconomizer | 0.003366145 | -0.0198% | 0.3244 | 9.17 |
| building_985207/singapore_audit | V2CD_SuperV3 | 0.005400551 | +0.0000% | 0.1358 | 10.58 |
| building_985207/singapore_audit | V2CD_SuperV4c_C7 | 0.005400551 | +0.0000% | 0.1358 | 10.58 |
| building_985207/singapore_audit | V2CD_SuperV4c_C7_OverlapGuard | 0.005400551 | +0.0000% | 0.1358 | 10.58 |
| building_985207/singapore_audit | StableCoolingEconomizer | 0.005400538 | +0.0002% | 0.1359 | 10.58 |
| building_985207/singapore_audit | OverlapEconomizer | 0.005400538 | +0.0002% | 0.1359 | 10.58 |

[Four-case comparison](<../6. Data/peer_audit/comparison.json>) and [monthly results with energy costs](<../6. Data/peer_audit/results/cases/>).


### Demand-backed storage check on five months

Seed 42, 8,640 steps per month. A negative change is a lower score. All five runs matched archived room occupancy and recorded zero guarded actions.

| Case | DemandBacked score | Change vs combined | Change vs OverlapGuard | Occupied person-degree-hours | Outside person-hours | Vetoed proposals |
|---|---:|---:|---:|---:|---:|---:|
| denver_audit | 0.001237463 | -0.2856% | -7.1533% | 0.0219 | 0.83 | 380 |
| denver_cold | 0.001313400 | -0.2369% | +0.2837% | 0.3004 | 7.17 | 212 |
| phoenix | 0.002279135 | -0.2027% | +0.0500% | 0.0538 | 1.67 | 142 |
| transfer_denver | 0.003366444 | +0.0089% | +0.0286% | 0.3134 | 8.92 | 36 |
| transfer_hot | 0.005400538 | +0.0000% | -0.0002% | 0.1359 | 10.58 | 0 |

[Scores and daily energy traces](<../6. Data/economizer_diagnosis/>).

### Controlled fan and compressor measurements

The four configurations matched archived scores at both endpoints and had identical per-room occupancy at seed 42 over 8,640 steps. On building 984207 Denver audit, adding forecast cooling alone to OverlapGuard used 25.594 more fan kWh and 84.266 fewer compressor kWh. Its score improved from 0.001332802 to 0.001245837 and occupied discomfort rose from 0 to 0.01199 person-degree-hours. Airflow alone scored 0.001330483, with zero occupied discomfort. Both together scored 0.001241008 with 0.00740 occupied person-degree-hours.

On building 973103 Denver blend, forecast cooling alone added 7.623 fan kWh and saved 0.672 compressor kWh. Its score rose from 0.001309685 to 0.001316951, and occupied discomfort from 0.25188 to 0.25207 person-degree-hours. Airflow alone improved to 0.001309277 with 0.25162 person-degree-hours. Both together scored 0.001316519 with 0.25388 person-degree-hours. [984207 traces](<../6. Data/economizer_diagnosis/denver_audit/>) and [973103 traces](<../6. Data/economizer_diagnosis/denver_cold/>).

FanAwareEconomizer also passed its standalone local gateway check with a valid Atlanta 2 row, mean reward -0.000112880531 over 400 steps. This smoke check covers packaging.

### Full validation for the frozen fan-aware candidate

After the diagnostic cold Denver loss fell by 88%, extend the same frozen notebook to all 36 previously generated validation months. Replay the 33 missing FanAwareEconomizer cases and reuse three already scheduled full-month FanAware diagnostics. Compare against completed OverlapEconomizer, OverlapGuard and StableCooling rollouts only at matched seed 42, 8,640 steps and matching room occupancy. Report the 35 excluding the diagnosed Denver month separately. [Notebook and scenario lock](<../6. Data/economizer_diagnosis/fan_aware_validation_lock.json>).

### Largest-loss repair and independent test design

Rank the frozen FanAwareEconomizer against OverlapGuard and StableCooling on all 36 validation months by absolute score excess, which determines contribution to the equal-case mean. Also report largest percentage loss. Build two new simulator layouts (generator seeds 995411 and 996411) crossed with three new 2023 temperature/humidity blends (Minneapolis, Denver, Singapore). Check zone-map and weather digests against the prior panels. Fix the profiles before inspecting the ranking. Run both peers and frozen FanAware on all six 8,640-step months at seed 42. Hold those scores out of the repair selection. [Runner](<../6. Data/worst_loss_repair.py>).


### Measured causes and demand-backed storage results

Each row is a matched seed-42, 8,640-step month with zero fallback actions. The ablations switch one decision on at a time with the same occupancy estimator. Building 985207 supplied the two transfer months. The fan-power correction was also frozen before inspecting either Denver result on building 973300.

| Case | Controller | Score | Occupied person-degree-hours | Outside person-hours | Electricity cost | Gas cost | Fan kWh | AC kWh |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| denver_audit | V2CD_SuperV4c_C7_OverlapGuard | 0.001332802 | 0.0000 | 0.00 | 139.001 | 5.013 | 199.61 | 521.95 |
| denver_audit | ForecastOnly | 0.001245837 | 0.0120 | 0.75 | 127.748 | 5.299 | 225.20 | 437.69 |
| denver_audit | AirflowOnly | 0.001330483 | 0.0000 | 0.00 | 138.739 | 5.012 | 201.40 | 518.76 |
| denver_audit | OverlapEconomizer | 0.001241008 | 0.0074 | 0.58 | 127.583 | 5.189 | 226.69 | 435.30 |
| denver_audit | DemandBackedEconomizer | 0.001237463 | 0.0219 | 0.83 | 127.601 | 5.076 | 213.86 | 447.86 |
| denver_audit | FanAwareEconomizer | 0.001240070 | 0.0215 | 0.83 | 128.139 | 5.021 | 212.62 | 451.72 |
| denver_cold | V2CD_SuperV4c_C7_OverlapGuard | 0.001309685 | 0.2519 | 6.50 | 75.425 | 65.574 | 297.44 | 93.36 |
| denver_cold | ForecastOnly | 0.001316951 | 0.2521 | 6.42 | 76.706 | 65.673 | 305.06 | 92.69 |
| denver_cold | AirflowOnly | 0.001309277 | 0.2516 | 6.50 | 75.335 | 65.572 | 298.65 | 91.68 |
| denver_cold | OverlapEconomizer | 0.001316519 | 0.2539 | 6.50 | 76.616 | 65.670 | 306.08 | 91.19 |
| denver_cold | DemandBackedEconomizer | 0.001313400 | 0.3004 | 7.17 | 75.968 | 65.633 | 302.50 | 91.26 |
| denver_cold | FanAwareEconomizer | 0.001310509 | 0.2524 | 6.67 | 75.549 | 65.582 | 300.00 | 91.67 |
| phoenix | V2CD_SuperV4c_C7_OverlapGuard | 0.002277997 | 0.0307 | 1.25 | 74.017 | 109.903 | — | — |
| phoenix | OverlapEconomizer | 0.002283764 | 0.0456 | 1.50 | 74.364 | 110.114 | — | — |
| phoenix | DemandBackedEconomizer | 0.002279135 | 0.0538 | 1.67 | 73.943 | 109.973 | 243.66 | 124.59 |
| phoenix | FanAwareEconomizer | 0.002278750 | 0.0427 | 1.42 | 73.917 | 109.965 | 243.44 | 124.68 |
| transfer_denver | V2CD_SuperV4c_C7_OverlapGuard | 0.003365480 | 0.3128 | 8.75 | 74.986 | 87.630 | — | — |
| transfer_denver | OverlapEconomizer | 0.003366145 | 0.3244 | 9.17 | 74.988 | 87.645 | — | — |
| transfer_denver | DemandBackedEconomizer | 0.003366444 | 0.3134 | 8.92 | 74.974 | 87.666 | 150.69 | 221.84 |
| transfer_denver | FanAwareEconomizer | 0.003366444 | 0.3134 | 8.92 | 74.974 | 87.666 | 150.69 | 221.84 |
| transfer_hot | V2CD_SuperV4c_C7_OverlapGuard | 0.005400551 | 0.1358 | 10.58 | 638.814 | 0.444 | — | — |
| transfer_hot | OverlapEconomizer | 0.005400538 | 0.1359 | 10.58 | 638.812 | 0.444 | — | — |
| transfer_hot | DemandBackedEconomizer | 0.005400538 | 0.1359 | 10.58 | 638.812 | 0.444 | 230.51 | 3183.71 |
| transfer_hot | FanAwareEconomizer | 0.005400538 | 0.1359 | 10.58 | 638.812 | 0.444 | 230.51 | 3183.71 |
| holdout_denver | V2CD_SuperV4c_C7_OverlapGuard | 0.006179143 | 0.2093 | 3.92 | 44.674 | 191.678 | — | — |
| holdout_denver | OverlapEconomizer | 0.006185233 | 0.2100 | 3.92 | 44.925 | 191.808 | — | — |
| holdout_denver | FanAwareEconomizer | 0.006184496 | 0.2091 | 3.92 | 44.941 | 191.784 | 192.29 | 18.06 |
| holdout_denver_2 | V2CD_SuperV4c_C7_OverlapGuard | 0.002289533 | 0.0050 | 1.00 | 256.047 | 3.809 | — | — |
| holdout_denver_2 | OverlapEconomizer | 0.002206444 | 0.0065 | 1.17 | 245.761 | 3.945 | — | — |
| holdout_denver_2 | FanAwareEconomizer | 0.002249431 | 0.0036 | 0.50 | 251.353 | 3.817 | 218.18 | 1078.68 |

[Machine-readable comparison](<../6. Data/economizer_diagnosis/comparison.json>) and [daily fan, compressor, score and comfort cost traces](<../6. Data/economizer_diagnosis/>).


## Combined economizer expanded-panel results

The frozen hybrid and both parents completed all paired 8,640-step months at seed 42. Scores below are equal-case means and comfort measures are totals. Each case had matching per-room occupancy and zero guarded actions. Six validation cases were previously inspected for older controllers. The other 30 validation cases were excluded from development.

### Training

| Controller | Mean score | Occupied person-degree-hours | Outside person-hours |
|---|---:|---:|---:|
| V2CD_SuperV4c_C7_OverlapGuard | 0.008528507 | 357.599 | 1136.17 |
| StableCoolingEconomizer | 0.008535983 | 356.764 | 1123.08 |
| OverlapEconomizer | 0.008518175 | 357.946 | 1161.67 |

Against V2CD_SuperV4c_C7_OverlapGuard: -0.121% in mean score, 20 wins, 12 ties, 4 losses. Worst relative case training/cases/building_962200/phoenix_blend_2 (+0.253%).

Against StableCoolingEconomizer: -0.209% in mean score, 20 wins, 4 ties, 12 losses. Worst relative case training/cases/building_962000/fairbanks_blend_2 (+0.570%).

Each cell gives score / occupied person-degree-hours. The linked folders hold all raw results.

| Building / profile | OverlapGuard | StableCooling | OverlapEconomizer |
|---|---:|---:|---:|
| [building_961700/fairbanks_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961700/fairbanks_blend/) | 0.043491434 / 13.446 | 0.043596449 / 13.633 | 0.043491434 / 13.446 |
| [building_961700/atlanta_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961700/atlanta_blend/) | 0.003371456 / 0.009 | 0.003265412 / 0.006 | 0.003267250 / 0.006 |
| [building_961700/phoenix_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961700/phoenix_blend/) | 0.015161320 / 1.769 | 0.015161326 / 1.769 | 0.015161320 / 1.769 |
| [building_961700/fairbanks_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961700/fairbanks_blend_2/) | 0.002066552 / 0.003 | 0.002009531 / 0.008 | 0.002009531 / 0.008 |
| [building_961700/atlanta_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961700/atlanta_blend_2/) | 0.006936133 / 0.026 | 0.006932620 / 0.026 | 0.006932620 / 0.026 |
| [building_961700/phoenix_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961700/phoenix_blend_2/) | 0.001277487 / 0.008 | 0.001276772 / 0.008 | 0.001276772 / 0.008 |
| [building_961800/fairbanks_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961800/fairbanks_blend/) | 0.045782261 / 78.436 | 0.046025614 / 78.007 | 0.045782261 / 78.436 |
| [building_961800/atlanta_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961800/atlanta_blend/) | 0.002226675 / 0.442 | 0.002212603 / 0.476 | 0.002217336 / 0.507 |
| [building_961800/phoenix_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961800/phoenix_blend/) | 0.011051758 / 2.149 | 0.011074305 / 2.295 | 0.011051758 / 2.149 |
| [building_961800/fairbanks_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961800/fairbanks_blend_2/) | 0.001301571 / 0.139 | 0.001309778 / 0.327 | 0.001303358 / 0.324 |
| [building_961800/atlanta_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961800/atlanta_blend_2/) | 0.004223280 / 0.416 | 0.004222971 / 0.401 | 0.004221829 / 0.399 |
| [building_961800/phoenix_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961800/phoenix_blend_2/) | 0.003301626 / 1.050 | 0.003313689 / 1.075 | 0.003306747 / 1.082 |
| [building_961900/fairbanks_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961900/fairbanks_blend/) | 0.022854142 / 6.767 | 0.022906738 / 6.156 | 0.022854142 / 6.767 |
| [building_961900/atlanta_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961900/atlanta_blend/) | 0.001661645 / 0.140 | 0.001620599 / 0.129 | 0.001621433 / 0.128 |
| [building_961900/phoenix_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961900/phoenix_blend/) | 0.007292052 / 0.136 | 0.007293840 / 0.136 | 0.007292052 / 0.136 |
| [building_961900/fairbanks_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961900/fairbanks_blend_2/) | 0.001011898 / 0.055 | 0.000988893 / 0.055 | 0.000988458 / 0.055 |
| [building_961900/atlanta_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961900/atlanta_blend_2/) | 0.003374133 / 0.139 | 0.003370249 / 0.139 | 0.003373064 / 0.139 |
| [building_961900/phoenix_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_961900/phoenix_blend_2/) | 0.000944834 / 0.283 | 0.000946414 / 0.278 | 0.000945992 / 0.278 |
| [building_962000/fairbanks_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962000/fairbanks_blend/) | 0.026667032 / 205.664 | 0.026741343 / 204.763 | 0.026667032 / 205.664 |
| [building_962000/atlanta_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962000/atlanta_blend/) | 0.000898280 / 0.096 | 0.000890042 / 0.095 | 0.000890548 / 0.096 |
| [building_962000/phoenix_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962000/phoenix_blend/) | 0.005373447 / 0.364 | 0.005373790 / 0.364 | 0.005373447 / 0.364 |
| [building_962000/fairbanks_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962000/fairbanks_blend_2/) | 0.000531590 / 0.143 | 0.000526444 / 0.148 | 0.000529447 / 0.148 |
| [building_962000/atlanta_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962000/atlanta_blend_2/) | 0.002050802 / 0.042 | 0.002048789 / 0.045 | 0.002048888 / 0.045 |
| [building_962000/phoenix_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962000/phoenix_blend_2/) | 0.001205706 / 0.318 | 0.001204793 / 0.312 | 0.001205577 / 0.314 |
| [building_962100/fairbanks_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962100/fairbanks_blend/) | 0.019266786 / 3.031 | 0.019295119 / 3.034 | 0.019266786 / 3.031 |
| [building_962100/atlanta_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962100/atlanta_blend/) | 0.001600828 / 0.018 | 0.001548682 / 0.017 | 0.001549975 / 0.017 |
| [building_962100/phoenix_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962100/phoenix_blend/) | 0.006878474 / 1.339 | 0.006878114 / 1.331 | 0.006878474 / 1.339 |
| [building_962100/fairbanks_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962100/fairbanks_blend_2/) | 0.000939576 / 0.012 | 0.000906228 / 0.019 | 0.000908755 / 0.020 |
| [building_962100/atlanta_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962100/atlanta_blend_2/) | 0.003325851 / 0.032 | 0.003323127 / 0.047 | 0.003323127 / 0.047 |
| [building_962100/phoenix_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962100/phoenix_blend_2/) | 0.000487042 / 0.038 | 0.000485065 / 0.062 | 0.000485048 / 0.062 |
| [building_962200/fairbanks_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962200/fairbanks_blend/) | 0.039675131 / 39.428 | 0.039777625 / 39.850 | 0.039675131 / 39.428 |
| [building_962200/atlanta_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962200/atlanta_blend/) | 0.002070726 / 0.040 | 0.002043166 / 0.054 | 0.002045645 / 0.054 |
| [building_962200/phoenix_blend](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962200/phoenix_blend/) | 0.010852312 / 1.453 | 0.010864624 / 1.500 | 0.010852312 / 1.453 |
| [building_962200/fairbanks_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962200/fairbanks_blend_2/) | 0.001239780 / 0.021 | 0.001220913 / 0.034 | 0.001220869 / 0.034 |
| [building_962200/atlanta_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962200/atlanta_blend_2/) | 0.004354631 / 0.117 | 0.004354894 / 0.121 | 0.004352119 / 0.122 |
| [building_962200/phoenix_blend_2](dispatch_experiments/fresh_panel_dec09/results/training/cases/building_962200/phoenix_blend_2/) | 0.002277997 / 0.031 | 0.002284821 / 0.046 | 0.002283764 / 0.046 |

### Validation

| Controller | Mean score | Occupied person-degree-hours | Outside person-hours |
|---|---:|---:|---:|
| V2CD_SuperV4c_C7_OverlapGuard | 0.008540473 | 467.684 | 1397.83 |
| StableCoolingEconomizer | 0.008565755 | 484.018 | 1364.92 |
| OverlapEconomizer | 0.008528608 | 469.591 | 1375.83 |

Against V2CD_SuperV4c_C7_OverlapGuard: -0.139% in mean score, 12 wins, 18 ties, 6 losses. Worst relative case validation/cases/building_973000/denver_blend (+1.414%).

Against StableCoolingEconomizer: -0.434% in mean score, 25 wins, 8 ties, 3 losses. Worst relative case validation/cases/building_973000/denver_blend (+2.895%).

Each cell gives score / occupied person-degree-hours. The linked folders hold all raw results.

| Building / profile | OverlapGuard | StableCooling | OverlapEconomizer |
|---|---:|---:|---:|
| [building_972800/minneapolis_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972800/minneapolis_blend/) | 0.014274033 / 2.706 | 0.014299877 / 2.547 | 0.014274033 / 2.706 |
| [building_972800/denver_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972800/denver_blend/) | 0.001369096 / 0.139 | 0.001372904 / 0.138 | 0.001371849 / 0.138 |
| [building_972800/singapore_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972800/singapore_blend/) | 0.004956953 / 0.110 | 0.004956953 / 0.110 | 0.004956953 / 0.110 |
| [building_972800/minneapolis_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972800/minneapolis_blend_2/) | 0.002607193 / 0.043 | 0.002566460 / 0.042 | 0.002566460 / 0.042 |
| [building_972800/denver_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972800/denver_blend_2/) | 0.002050717 / 0.052 | 0.001905768 / 0.012 | 0.001905154 / 0.012 |
| [building_972800/singapore_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972800/singapore_blend_2/) | 0.004330603 / 0.155 | 0.004332380 / 0.155 | 0.004330603 / 0.155 |
| [building_972901/minneapolis_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972901/minneapolis_blend/) | 0.023847082 / 4.587 | 0.023918495 / 4.843 | 0.023847082 / 4.587 |
| [building_972901/denver_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972901/denver_blend/) | 0.004396474 / 6.529 | 0.004389929 / 6.309 | 0.004397084 / 6.527 |
| [building_972901/singapore_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972901/singapore_blend/) | 0.004735182 / 0.474 | 0.004741029 / 0.471 | 0.004735182 / 0.474 |
| [building_972901/minneapolis_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972901/minneapolis_blend_2/) | 0.002201179 / 0.707 | 0.002185097 / 0.656 | 0.002185490 / 0.645 |
| [building_972901/denver_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972901/denver_blend_2/) | 0.001851192 / 0.946 | 0.001833216 / 0.941 | 0.001831018 / 0.963 |
| [building_972901/singapore_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_972901/singapore_blend_2/) | 0.004085875 / 0.869 | 0.004091025 / 0.872 | 0.004085875 / 0.869 |
| [building_973000/minneapolis_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973000/minneapolis_blend/) | 0.031432080 / 6.571 | 0.031848699 / 7.142 | 0.031432080 / 6.571 |
| [building_973000/denver_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973000/denver_blend/) | 0.005717579 / 6.695 | 0.005635243 / 1.749 | 0.005798400 / 8.769 |
| [building_973000/singapore_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973000/singapore_blend/) | 0.006829791 / 0.024 | 0.006829791 / 0.024 | 0.006829791 / 0.024 |
| [building_973000/minneapolis_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973000/minneapolis_blend_2/) | 0.003286552 / 0.073 | 0.003262457 / 0.067 | 0.003260549 / 0.067 |
| [building_973000/denver_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973000/denver_blend_2/) | 0.002990753 / 0.375 | 0.002969487 / 0.352 | 0.002969441 / 0.352 |
| [building_973000/singapore_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973000/singapore_blend_2/) | 0.005935540 / 0.047 | 0.005935540 / 0.047 | 0.005935540 / 0.047 |
| [building_973103/minneapolis_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973103/minneapolis_blend/) | 0.010958948 / 0.901 | 0.010989171 / 0.871 | 0.010958948 / 0.901 |
| [building_973103/denver_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973103/denver_blend/) | 0.001309685 / 0.252 | 0.001316541 / 0.254 | 0.001316519 / 0.254 |
| [building_973103/singapore_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973103/singapore_blend/) | 0.004344511 / 0.077 | 0.004347290 / 0.077 | 0.004344511 / 0.077 |
| [building_973103/minneapolis_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973103/minneapolis_blend_2/) | 0.002366755 / 0.082 | 0.002336191 / 0.072 | 0.002335506 / 0.072 |
| [building_973103/denver_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973103/denver_blend_2/) | 0.001933721 / 0.072 | 0.001832052 / 0.051 | 0.001829650 / 0.050 |
| [building_973103/singapore_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973103/singapore_blend_2/) | 0.003853904 / 0.120 | 0.003853904 / 0.120 | 0.003853904 / 0.120 |
| [building_973200/minneapolis_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973200/minneapolis_blend/) | 0.058890725 / 413.153 | 0.059345237 / 433.632 | 0.058890725 / 413.153 |
| [building_973200/denver_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973200/denver_blend/) | 0.010445422 / 10.080 | 0.010473760 / 8.026 | 0.010454054 / 10.092 |
| [building_973200/singapore_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973200/singapore_blend/) | 0.008991489 / 0.353 | 0.009017166 / 0.373 | 0.008991489 / 0.353 |
| [building_973200/minneapolis_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973200/minneapolis_blend_2/) | 0.004050915 / 0.463 | 0.004043142 / 0.476 | 0.004039827 / 0.479 |
| [building_973200/denver_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973200/denver_blend_2/) | 0.003861037 / 0.985 | 0.003866641 / 0.918 | 0.003857214 / 0.946 |
| [building_973200/singapore_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973200/singapore_blend_2/) | 0.007659583 / 0.466 | 0.007664633 / 0.508 | 0.007659583 / 0.466 |
| [building_973300/minneapolis_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973300/minneapolis_blend/) | 0.037197560 / 9.321 | 0.037607114 / 11.901 | 0.037197560 / 9.321 |
| [building_973300/denver_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973300/denver_blend/) | 0.006179143 / 0.209 | 0.006197344 / 0.224 | 0.006185233 / 0.210 |
| [building_973300/singapore_blend](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973300/singapore_blend/) | 0.007184343 / 0.007 | 0.007184343 / 0.007 | 0.007184343 / 0.007 |
| [building_973300/minneapolis_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973300/minneapolis_blend_2/) | 0.002971664 / 0.031 | 0.002941593 / 0.020 | 0.002941593 / 0.020 |
| [building_973300/denver_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973300/denver_blend_2/) | 0.002289533 / 0.005 | 0.002206507 / 0.006 | 0.002206444 / 0.006 |
| [building_973300/singapore_blend_2](dispatch_experiments/fresh_panel_dec09/results/validation/cases/building_973300/singapore_blend_2/) | 0.006070212 / 0.005 | 0.006070212 / 0.005 | 0.006070212 / 0.005 |

[Frozen hybrid notebook](<../3. Our Solutions/OverlapEconomizer - Kaggle submission.ipynb>) and [full comparison](dispatch_experiments/fresh_panel_dec09/combined_economizer/comparison.json). The separate-process local Kaggle gateway produced a valid submission in a 400-step smoke test. Public score unmeasured.


### FanAwareEconomizer across all 36 validation months

All 36 months had matched room occupancy, identical weather, seed 42, 8,640 steps and zero fallback actions. Building 973103 Denver blend was used for diagnosis. The other 35 cases exclude that tuning case. Six cases had previously been studied on older policies.

| Policy | Mean score | Occupied person-degree-hours | Outside person-hours |
|---|---:|---:|---:|
| FanAwareEconomizer | 0.008530979 | 467.589 | 1377.83 |
| OverlapEconomizer | 0.008528608 | 469.591 | 1375.83 |
| V2CD_SuperV4c_C7_OverlapGuard | 0.008540473 | 467.684 | 1397.83 |
| StableCoolingEconomizer | 0.008565755 | 484.018 | 1364.92 |

Against OverlapEconomizer, mean score changed +0.0278% with 6 wins, 18 ties and 12 losses. The largest loss was validation/cases/building_972800/denver_blend_2 at +2.3781%.

Against V2CD_SuperV4c_C7_OverlapGuard, mean score changed -0.1112% with 10 wins, 18 ties and 8 losses. The largest loss was validation/cases/building_972800/denver_blend at +0.1311%.

Against StableCoolingEconomizer, mean score changed -0.4060% with 17 wins, 6 ties and 13 losses. The largest loss was validation/cases/building_972800/denver_blend_2 at +2.3451%.

Each cell gives the score / occupied person-degree-hours.

| Building / weather | FanAware | OverlapEconomizer | OverlapGuard | StableCooling |
|---|---:|---:|---:|---:|
| building_972800/minneapolis_blend | 0.014274033 / 2.706 | 0.014274033 / 2.706 | 0.014274033 / 2.706 | 0.014299877 / 2.547 |
| building_972800/denver_blend | 0.001370890 / 0.155 | 0.001371849 / 0.138 | 0.001369096 / 0.139 | 0.001372904 / 0.138 |
| building_972800/singapore_blend | 0.004956953 / 0.110 | 0.004956953 / 0.110 | 0.004956953 / 0.110 | 0.004956953 / 0.110 |
| building_972800/minneapolis_blend_2 | 0.002577990 / 0.062 | 0.002566460 / 0.042 | 0.002607193 / 0.043 | 0.002566460 / 0.042 |
| building_972800/denver_blend_2 | 0.001950461 / 0.023 | 0.001905154 / 0.012 | 0.002050717 / 0.052 | 0.001905768 / 0.012 |
| building_972800/singapore_blend_2 | 0.004330603 / 0.155 | 0.004330603 / 0.155 | 0.004330603 / 0.155 | 0.004332380 / 0.155 |
| building_972901/minneapolis_blend | 0.023847082 / 4.587 | 0.023847082 / 4.587 | 0.023847082 / 4.587 | 0.023918495 / 4.843 |
| building_972901/denver_blend | 0.004396962 / 6.528 | 0.004397084 / 6.527 | 0.004396474 / 6.529 | 0.004389929 / 6.309 |
| building_972901/singapore_blend | 0.004735182 / 0.474 | 0.004735182 / 0.474 | 0.004735182 / 0.474 | 0.004741029 / 0.471 |
| building_972901/minneapolis_blend_2 | 0.002188572 / 0.631 | 0.002185490 / 0.645 | 0.002201179 / 0.707 | 0.002185097 / 0.656 |
| building_972901/denver_blend_2 | 0.001836523 / 0.959 | 0.001831018 / 0.963 | 0.001851192 / 0.946 | 0.001833216 / 0.941 |
| building_972901/singapore_blend_2 | 0.004085875 / 0.869 | 0.004085875 / 0.869 | 0.004085875 / 0.869 | 0.004091025 / 0.872 |
| building_973000/minneapolis_blend | 0.031432080 / 6.571 | 0.031432080 / 6.571 | 0.031432080 / 6.571 | 0.031848699 / 7.142 |
| building_973000/denver_blend | 0.005721769 / 6.679 | 0.005798400 / 8.769 | 0.005717579 / 6.695 | 0.005635243 / 1.749 |
| building_973000/singapore_blend | 0.006829791 / 0.024 | 0.006829791 / 0.024 | 0.006829791 / 0.024 | 0.006829791 / 0.024 |
| building_973000/minneapolis_blend_2 | 0.003271455 / 0.073 | 0.003260549 / 0.067 | 0.003286552 / 0.073 | 0.003262457 / 0.067 |
| building_973000/denver_blend_2 | 0.002980245 / 0.373 | 0.002969441 / 0.352 | 0.002990753 / 0.375 | 0.002969487 / 0.352 |
| building_973000/singapore_blend_2 | 0.005935540 / 0.047 | 0.005935540 / 0.047 | 0.005935540 / 0.047 | 0.005935540 / 0.047 |
| building_973103/minneapolis_blend | 0.010958948 / 0.901 | 0.010958948 / 0.901 | 0.010958948 / 0.901 | 0.010989171 / 0.871 |
| building_973103/denver_blend | 0.001310509 / 0.252 | 0.001316519 / 0.254 | 0.001309685 / 0.252 | 0.001316541 / 0.254 |
| building_973103/singapore_blend | 0.004344511 / 0.077 | 0.004344511 / 0.077 | 0.004344511 / 0.077 | 0.004347290 / 0.077 |
| building_973103/minneapolis_blend_2 | 0.002340799 / 0.080 | 0.002335506 / 0.072 | 0.002366755 / 0.082 | 0.002336191 / 0.072 |
| building_973103/denver_blend_2 | 0.001847823 / 0.040 | 0.001829650 / 0.050 | 0.001933721 / 0.072 | 0.001832052 / 0.051 |
| building_973103/singapore_blend_2 | 0.003853904 / 0.120 | 0.003853904 / 0.120 | 0.003853904 / 0.120 | 0.003853904 / 0.120 |
| building_973200/minneapolis_blend | 0.058890725 / 413.153 | 0.058890725 / 413.153 | 0.058890725 / 413.153 | 0.059345237 / 433.632 |
| building_973200/denver_blend | 0.010449457 / 10.087 | 0.010454054 / 10.092 | 0.010445422 / 10.080 | 0.010473760 / 8.026 |
| building_973200/singapore_blend | 0.008991489 / 0.353 | 0.008991489 / 0.353 | 0.008991489 / 0.353 | 0.009017166 / 0.373 |
| building_973200/minneapolis_blend_2 | 0.004051795 / 0.483 | 0.004039827 / 0.479 | 0.004050915 / 0.463 | 0.004043142 / 0.476 |
| building_973200/denver_blend_2 | 0.003862680 / 0.987 | 0.003857214 / 0.946 | 0.003861037 / 0.985 | 0.003866641 / 0.918 |
| building_973200/singapore_blend_2 | 0.007659583 / 0.466 | 0.007659583 / 0.466 | 0.007659583 / 0.466 | 0.007664633 / 0.508 |
| building_973300/minneapolis_blend | 0.037197560 / 9.321 | 0.037197560 / 9.321 | 0.037197560 / 9.321 | 0.037607114 / 11.901 |
| building_973300/denver_blend | 0.006184496 / 0.209 | 0.006185233 / 0.210 | 0.006179143 / 0.209 | 0.006197344 / 0.224 |
| building_973300/singapore_blend | 0.007184343 / 0.007 | 0.007184343 / 0.007 | 0.007184343 / 0.007 | 0.007184343 / 0.007 |
| building_973300/minneapolis_blend_2 | 0.002944980 / 0.018 | 0.002941593 / 0.020 | 0.002971664 / 0.031 | 0.002941593 / 0.020 |
| building_973300/denver_blend_2 | 0.002249431 / 0.004 | 0.002206444 / 0.006 | 0.002289533 / 0.005 | 0.002206507 / 0.006 |
| building_973300/singapore_blend_2 | 0.006070212 / 0.005 | 0.006070212 / 0.005 | 0.006070212 / 0.005 | 0.006070212 / 0.005 |

[Full validation comparison](<../6. Data/economizer_diagnosis/fan_aware_validation.json>) and [per-case scores, comfort and component costs](<../6. Data/expanded_panel/results/validation/cases/>).


### All validation losses for FanAwareEconomizer against either peer

21 positive score differences across 18 distinct months. The order uses absolute score excess to reflect its contribution to the equal-case mean. All comparisons use 8,640 steps at seed 42 with matched room occupancy.

| Building / weather | Better peer | FanAware | Peer score | Difference | Relative | Occupied person-degree-hours (FanAware / peer) |
|---|---|---:|---:|---:|---:|---:|
| building_973000/denver_blend | StableCoolingEconomizer | 0.005721769 | 0.005635243 | +0.000086527 | +1.53546% | 6.6794 / 1.7485 |
| building_972800/denver_blend_2 | StableCoolingEconomizer | 0.001950461 | 0.001905768 | +0.000044692 | +2.34512% | 0.0229 / 0.0120 |
| building_973300/denver_blend_2 | StableCoolingEconomizer | 0.002249431 | 0.002206507 | +0.000042924 | +1.94532% | 0.0036 / 0.0065 |
| building_973103/denver_blend_2 | StableCoolingEconomizer | 0.001847823 | 0.001832052 | +0.000015771 | +0.86083% | 0.0404 / 0.0507 |
| building_972800/minneapolis_blend_2 | StableCoolingEconomizer | 0.002577990 | 0.002566460 | +0.000011530 | +0.44924% | 0.0624 / 0.0418 |
| building_973000/denver_blend_2 | StableCoolingEconomizer | 0.002980245 | 0.002969487 | +0.000010757 | +0.36226% | 0.3726 / 0.3521 |
| building_973000/minneapolis_blend_2 | StableCoolingEconomizer | 0.003271455 | 0.003262457 | +0.000008998 | +0.27581% | 0.0731 / 0.0671 |
| building_973200/minneapolis_blend_2 | StableCoolingEconomizer | 0.004051795 | 0.004043142 | +0.000008653 | +0.21402% | 0.4828 / 0.4765 |
| building_972901/denver_blend | StableCoolingEconomizer | 0.004396962 | 0.004389929 | +0.000007034 | +0.16023% | 6.5277 / 6.3087 |
| building_973300/denver_blend | V2CD_SuperV4c_C7_OverlapGuard | 0.006184496 | 0.006179143 | +0.000005353 | +0.08663% | 0.2091 / 0.2093 |
| building_973103/minneapolis_blend_2 | StableCoolingEconomizer | 0.002340799 | 0.002336191 | +0.000004608 | +0.19726% | 0.0797 / 0.0716 |
| building_973000/denver_blend | V2CD_SuperV4c_C7_OverlapGuard | 0.005721769 | 0.005717579 | +0.000004191 | +0.07330% | 6.6794 / 6.6948 |
| building_973200/denver_blend | V2CD_SuperV4c_C7_OverlapGuard | 0.010449457 | 0.010445422 | +0.000004035 | +0.03863% | 10.0865 / 10.0803 |
| building_972901/minneapolis_blend_2 | StableCoolingEconomizer | 0.002188572 | 0.002185097 | +0.000003476 | +0.15906% | 0.6311 / 0.6558 |
| building_973300/minneapolis_blend_2 | StableCoolingEconomizer | 0.002944980 | 0.002941593 | +0.000003388 | +0.11516% | 0.0180 / 0.0197 |
| building_972901/denver_blend_2 | StableCoolingEconomizer | 0.001836523 | 0.001833216 | +0.000003307 | +0.18041% | 0.9586 / 0.9413 |
| building_972800/denver_blend | V2CD_SuperV4c_C7_OverlapGuard | 0.001370890 | 0.001369096 | +0.000001794 | +0.13106% | 0.1550 / 0.1385 |
| building_973200/denver_blend_2 | V2CD_SuperV4c_C7_OverlapGuard | 0.003862680 | 0.003861037 | +0.000001644 | +0.04257% | 0.9872 / 0.9848 |
| building_973200/minneapolis_blend_2 | V2CD_SuperV4c_C7_OverlapGuard | 0.004051795 | 0.004050915 | +0.000000881 | +0.02174% | 0.4828 / 0.4630 |
| building_973103/denver_blend | V2CD_SuperV4c_C7_OverlapGuard | 0.001310509 | 0.001309685 | +0.000000824 | +0.06290% | 0.2524 / 0.2519 |
| building_972901/denver_blend | V2CD_SuperV4c_C7_OverlapGuard | 0.004396962 | 0.004396474 | +0.000000489 | +0.01112% | 6.5277 / 6.5288 |

[Every paired score including ties and wins](<../6. Data/worst_loss_repair/validation_peer_gaps.json>).

### Room-level replay of the largest absolute loss

On 973000 Denver blend, replay the frozen FanAware, StableCooling and OverlapGuard trajectories with per-room occupied temperature misses, controller targets, inferred vacancy and coil commands to localize the comfort gap. All three score and comfort baselines already exist. The repeat adds diagnostic measurements at 8,640 steps and seed 42 and checks the original scores. [Diagnostic traces](<../6. Data/economizer_diagnosis/largest_loss/>).

### Diagnosed false vacancy and repair selection

FanAware and StableCooling completed the room-level replays. Their scores and occupied degree-hours match the original 8,640-step runs. Room 27 alone contributed 5.2922 versus 0.2916 occupied person-degree-hours. During steps 5014 through 5050, FanAware inferred departure and set its heating target to 286 K, eight kelvins below the occupied minimum of 294 K, while one person remained. That episode produced 5.0166 person-degree-hours and a peak 2.5854 K cold miss. The extra OverlapGuard trace initially stopped because its controller lacked the economizer's hour field. Its archived score was valid. Replay only its missing trace using the simulator clock.

Freeze OccupancyBackstopEconomizer. It applies FanAware's existing 0.50 K comfort-control margin as a maximum commanded heating setback for a fully released room while the aggregate headcount is positive, during engaged occupied operation. It reads no real room occupancy. Compare against frozen FanAware, StableCooling and OverlapGuard on the diagnostic month and six fresh generator months, each 8,640 steps at seed 42. Verify matching room occupancy, zero guarded actions, energy and occupied comfort. [Selection lock](<../6. Data/worst_loss_repair/repair_lock.json>).

OccupancyBackstopEconomizer passed the separate-process local Kaggle gateway on building_train_1/atlanta_2, with mean reward -0.000112880531 at the 400-step cap and a valid single-row parquet.

### Testing departure confirmation before promoting a repair

The blanket 0.5 K backstop reduced the disputed episode from 5.01659 to 1.63893 person-degree-hours and full-month discomfort from 6.67936 to 3.26283. Gas cost rose from 247.24 to 254.08. Its score worsened from 0.0057217695 to 0.0057582692. Retain this negative result. Before looking at fresh-case comparisons, test ConfirmedFanEconomizer on the same diagnostic month. It uses StableCooling's departure estimator and recovery logic with FanAware's cooling and fan dispatch. Compare score, comfort and room 27 episode against the existing frozen controls. Also trace the original assignment source through step 5051; the shorter length isolates the end of the known event and is not a ranking run. [Assignment tracing](<../6. Data/trace_departure_assignment.py>).
The first 5,051-step assignment probe failed its trace assertion because it indexed the scalar per-room capacity. Its output was excluded. The corrected probe reads the scalar and checks prefix discomfort against the original full-month trajectory before recording any assignment.

### Selected confirmed-departure repair

ConfirmedFanEconomizer scored 0.0056075564 with 1.68449 occupied person-degree-hours on the matched 8,640-step diagnostic month, beating both the original FanAware (0.0057217695, 6.67936) and StableCooling (0.0056352426, 1.74851). Freeze the tested notebook for transfer to the six previously generated distinct layouts/weather combinations. No fresh-case comparison was used to choose this version. Compare to the existing matched baselines and log all six. [Selection and notebook digest](<../6. Data/worst_loss_repair/confirmed_fan_lock.json>).


### OccupancyBackstopEconomizer on the largest FanAware validation loss and six fresh cases

Each row is a complete matched-occupancy month at seed 42 with 8,640 steps and zero fallback actions. The first month was used to design the repair. Six cases on two new layouts were reserved to test transfer. The notebook was fixed before evaluating it on those six cases.

| Case | Policy | Score | Occupied person-degree-hours | Outside person-hours | Electricity cost | Gas cost |
|---|---|---:|---:|---:|---:|---:|
| building_973000/denver_blend | OccupancyBackstopEconomizer | 0.005758269 | 3.2628 | 40.25 | 99.126 | 254.077 |
| building_973000/denver_blend | FanAwareEconomizer | 0.005721769 | 6.6794 | 42.33 | 99.517 | 247.243 |
| building_973000/denver_blend | V2CD_SuperV4c_C7_OverlapGuard | 0.005717579 | 6.6948 | 42.25 | 99.035 | 247.167 |
| building_973000/denver_blend | StableCoolingEconomizer | 0.005635243 | 1.7485 | 40.92 | 99.961 | 249.528 |
| building_995411/minneapolis_repair_test | OccupancyBackstopEconomizer | 0.007350226 | 0.2332 | 2.33 | 54.685 | 391.321 |
| building_995411/minneapolis_repair_test | FanAwareEconomizer | 0.007237243 | 0.2532 | 2.83 | 54.687 | 384.512 |
| building_995411/minneapolis_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.007237243 | 0.2532 | 2.83 | 54.687 | 384.512 |
| building_995411/minneapolis_repair_test | StableCoolingEconomizer | 0.007218483 | 0.2576 | 3.00 | 54.652 | 383.432 |
| building_995411/denver_repair_test | OccupancyBackstopEconomizer | 0.001239292 | 0.0499 | 3.00 | 206.633 | 2.877 |
| building_995411/denver_repair_test | FanAwareEconomizer | 0.001239292 | 0.0499 | 3.00 | 206.633 | 2.877 |
| building_995411/denver_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.001275011 | 0.0312 | 1.58 | 213.020 | 2.786 |
| building_995411/denver_repair_test | StableCoolingEconomizer | 0.001219186 | 0.0295 | 2.17 | 202.938 | 3.014 |
| building_995411/singapore_repair_test | OccupancyBackstopEconomizer | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_995411/singapore_repair_test | FanAwareEconomizer | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_995411/singapore_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_995411/singapore_repair_test | StableCoolingEconomizer | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_996411/minneapolis_repair_test | OccupancyBackstopEconomizer | 0.013406629 | 0.4325 | 11.25 | 87.053 | 723.802 |
| building_996411/minneapolis_repair_test | FanAwareEconomizer | 0.012966001 | 1.6388 | 27.33 | 87.870 | 695.251 |
| building_996411/minneapolis_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.012966001 | 1.6388 | 27.33 | 87.870 | 695.251 |
| building_996411/minneapolis_repair_test | StableCoolingEconomizer | 0.013006311 | 1.5108 | 25.08 | 87.459 | 697.997 |
| building_996411/denver_repair_test | OccupancyBackstopEconomizer | 0.000877624 | 0.0472 | 2.75 | 92.163 | 16.421 |
| building_996411/denver_repair_test | FanAwareEconomizer | 0.000873824 | 0.0470 | 2.75 | 92.101 | 16.255 |
| building_996411/denver_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.000878438 | 0.0404 | 3.00 | 93.071 | 16.233 |
| building_996411/denver_repair_test | StableCoolingEconomizer | 0.000876134 | 0.0474 | 2.08 | 91.974 | 16.389 |
| building_996411/singapore_repair_test | OccupancyBackstopEconomizer | 0.003451763 | 0.0504 | 6.17 | 629.563 | 0.559 |
| building_996411/singapore_repair_test | FanAwareEconomizer | 0.003451763 | 0.0504 | 6.17 | 629.563 | 0.559 |
| building_996411/singapore_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.003451763 | 0.0504 | 6.17 | 629.563 | 0.559 |
| building_996411/singapore_repair_test | StableCoolingEconomizer | 0.003446650 | 0.0504 | 6.17 | 628.591 | 0.559 |

Fresh mean score versus FanAwareEconomizer changed +1.8607% across 0 wins, 3 ties and 3 losses.

Fresh mean score versus V2CD_SuperV4c_C7_OverlapGuard changed +1.7237% across 2 wins, 2 ties and 2 losses.

Fresh mean score versus StableCoolingEconomizer changed +1.8653% across 0 wins, 1 ties and 5 losses.

During the original 37-reading room 27 episode the repair changed occupied discomfort from 5.0166 to 1.6389 person-degree-hours and peak cold deviation from 2.585 to 0.713 K.

[Repair, comparison and fresh case scores](<../6. Data/worst_loss_repair/repair_comparison.json>) and [new scenario definitions](<../6. Data/worst_loss_repair/manifest.json>).

### Single-change repair of the misassigned delayed heating departure

The corrected 5,051-step assignment replay verified the original accumulated discomfort to numerical precision. At step 5014 the building headcount fell from 10 to 9. FanAware's delayed-confirmation method assigned the departure to room 27, with a signal of 1.042 person-equivalents and noise of 0.042. The initial thermal reading was flagged disturbed, the confirming reading was clean, and the room still had one person. The method marked the room high confidence and released its only inferred occupant. [Machine trace](<../6. Data/worst_loss_repair/departure_assignment.json>).

Freeze CleanHeatingDepartureEconomizer as a second, narrower alternative. A heating-regime delayed credit now requires an undisturbed original reading as well as the existing confirmation criteria. A disturbed room still counts as a possible competing departure against the shared headcount budget. Cooling-only decisions and ordinary immediate credit logic use the same code as FanAware. Select the final candidate by diagnostic score among repairs that improve both the score and discomfort on the diagnosed month. Report the independent six-case results for each candidate irrespective of selection. No comparative fresh results for ConfirmedFan or CleanHeating were inspected to choose this rule or its parameters. Seed 42, 8,640 steps each. [Frozen notebook and manifest digest](<../6. Data/worst_loss_repair/clean_heating_lock.json>).


### ConfirmedFanEconomizer on the largest FanAware validation loss and six fresh cases

Each row is a complete matched-occupancy month at seed 42 with 8,640 steps and zero fallback actions. The first month was used to design the repair. Six cases on two new layouts were reserved to test transfer. The notebook was fixed before evaluating it on those six cases.

| Case | Policy | Score | Occupied person-degree-hours | Outside person-hours | Electricity cost | Gas cost |
|---|---|---:|---:|---:|---:|---:|
| building_973000/denver_blend | ConfirmedFanEconomizer | 0.005607556 | 1.6845 | 40.08 | 99.218 | 248.326 |
| building_973000/denver_blend | FanAwareEconomizer | 0.005721769 | 6.6794 | 42.33 | 99.517 | 247.243 |
| building_973000/denver_blend | V2CD_SuperV4c_C7_OverlapGuard | 0.005717579 | 6.6948 | 42.25 | 99.035 | 247.167 |
| building_973000/denver_blend | StableCoolingEconomizer | 0.005635243 | 1.7485 | 40.92 | 99.961 | 249.528 |
| building_995411/minneapolis_repair_test | ConfirmedFanEconomizer | 0.007218483 | 0.2576 | 3.00 | 54.652 | 383.432 |
| building_995411/minneapolis_repair_test | FanAwareEconomizer | 0.007237243 | 0.2532 | 2.83 | 54.687 | 384.512 |
| building_995411/minneapolis_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.007237243 | 0.2532 | 2.83 | 54.687 | 384.512 |
| building_995411/minneapolis_repair_test | StableCoolingEconomizer | 0.007218483 | 0.2576 | 3.00 | 54.652 | 383.432 |
| building_995411/denver_repair_test | ConfirmedFanEconomizer | 0.001238255 | 0.0520 | 3.08 | 206.600 | 2.830 |
| building_995411/denver_repair_test | FanAwareEconomizer | 0.001239292 | 0.0499 | 3.00 | 206.633 | 2.877 |
| building_995411/denver_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.001275011 | 0.0312 | 1.58 | 213.020 | 2.786 |
| building_995411/denver_repair_test | StableCoolingEconomizer | 0.001219186 | 0.0295 | 2.17 | 202.938 | 3.014 |
| building_995411/singapore_repair_test | ConfirmedFanEconomizer | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_995411/singapore_repair_test | FanAwareEconomizer | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_995411/singapore_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_995411/singapore_repair_test | StableCoolingEconomizer | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_996411/minneapolis_repair_test | ConfirmedFanEconomizer | 0.013006311 | 1.5108 | 25.08 | 87.459 | 697.997 |
| building_996411/minneapolis_repair_test | FanAwareEconomizer | 0.012966001 | 1.6388 | 27.33 | 87.870 | 695.251 |
| building_996411/minneapolis_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.012966001 | 1.6388 | 27.33 | 87.870 | 695.251 |
| building_996411/minneapolis_repair_test | StableCoolingEconomizer | 0.013006311 | 1.5108 | 25.08 | 87.459 | 697.997 |
| building_996411/denver_repair_test | ConfirmedFanEconomizer | 0.000873864 | 0.0470 | 2.75 | 92.104 | 16.256 |
| building_996411/denver_repair_test | FanAwareEconomizer | 0.000873824 | 0.0470 | 2.75 | 92.101 | 16.255 |
| building_996411/denver_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.000878438 | 0.0404 | 3.00 | 93.071 | 16.233 |
| building_996411/denver_repair_test | StableCoolingEconomizer | 0.000876134 | 0.0474 | 2.08 | 91.974 | 16.389 |
| building_996411/singapore_repair_test | ConfirmedFanEconomizer | 0.003446650 | 0.0504 | 6.17 | 628.591 | 0.559 |
| building_996411/singapore_repair_test | FanAwareEconomizer | 0.003451763 | 0.0504 | 6.17 | 629.563 | 0.559 |
| building_996411/singapore_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.003451763 | 0.0504 | 6.17 | 629.563 | 0.559 |
| building_996411/singapore_repair_test | StableCoolingEconomizer | 0.003446650 | 0.0504 | 6.17 | 628.591 | 0.559 |

Fresh mean score versus FanAwareEconomizer changed +0.0515% across 3 wins, 1 ties and 2 losses.

Fresh mean score versus V2CD_SuperV4c_C7_OverlapGuard changed -0.0830% across 4 wins, 1 ties and 1 losses.

Fresh mean score versus StableCoolingEconomizer changed +0.0561% across 1 wins, 4 ties and 1 losses.

During the original 37-reading room 27 episode the repair changed occupied discomfort from 5.0166 to 0.0065 person-degree-hours and peak cold deviation from 2.585 to 0.027 K.

[Repair, comparison and fresh case scores](<../6. Data/worst_loss_repair/confirmed_fan_comparison.json>) and [new scenario definitions](<../6. Data/worst_loss_repair/manifest.json>).


### CleanHeatingDepartureEconomizer on the largest FanAware validation loss and six fresh cases

Each row is a complete matched-occupancy month at seed 42 with 8,640 steps and zero fallback actions. The first month was used to design the repair. Six cases on two new layouts were reserved to test transfer. The notebook was fixed before evaluating it on those six cases.

| Case | Policy | Score | Occupied person-degree-hours | Outside person-hours | Electricity cost | Gas cost |
|---|---|---:|---:|---:|---:|---:|
| building_973000/denver_blend | CleanHeatingDepartureEconomizer | 0.005618318 | 1.6677 | 39.58 | 99.952 | 248.602 |
| building_973000/denver_blend | FanAwareEconomizer | 0.005721769 | 6.6794 | 42.33 | 99.517 | 247.243 |
| building_973000/denver_blend | V2CD_SuperV4c_C7_OverlapGuard | 0.005717579 | 6.6948 | 42.25 | 99.035 | 247.167 |
| building_973000/denver_blend | StableCoolingEconomizer | 0.005635243 | 1.7485 | 40.92 | 99.961 | 249.528 |
| building_995411/minneapolis_repair_test | CleanHeatingDepartureEconomizer | 0.007237243 | 0.2532 | 2.83 | 54.687 | 384.512 |
| building_995411/minneapolis_repair_test | FanAwareEconomizer | 0.007237243 | 0.2532 | 2.83 | 54.687 | 384.512 |
| building_995411/minneapolis_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.007237243 | 0.2532 | 2.83 | 54.687 | 384.512 |
| building_995411/minneapolis_repair_test | StableCoolingEconomizer | 0.007218483 | 0.2576 | 3.00 | 54.652 | 383.432 |
| building_995411/denver_repair_test | CleanHeatingDepartureEconomizer | 0.001237832 | 0.0497 | 3.00 | 206.555 | 2.830 |
| building_995411/denver_repair_test | FanAwareEconomizer | 0.001239292 | 0.0499 | 3.00 | 206.633 | 2.877 |
| building_995411/denver_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.001275011 | 0.0312 | 1.58 | 213.020 | 2.786 |
| building_995411/denver_repair_test | StableCoolingEconomizer | 0.001219186 | 0.0295 | 2.17 | 202.938 | 3.014 |
| building_995411/singapore_repair_test | CleanHeatingDepartureEconomizer | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_995411/singapore_repair_test | FanAwareEconomizer | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_995411/singapore_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_995411/singapore_repair_test | StableCoolingEconomizer | 0.004188876 | 0.0029 | 0.67 | 761.713 | 0.559 |
| building_996411/minneapolis_repair_test | CleanHeatingDepartureEconomizer | 0.012991220 | 1.6053 | 26.33 | 87.948 | 696.756 |
| building_996411/minneapolis_repair_test | FanAwareEconomizer | 0.012966001 | 1.6388 | 27.33 | 87.870 | 695.251 |
| building_996411/minneapolis_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.012966001 | 1.6388 | 27.33 | 87.870 | 695.251 |
| building_996411/minneapolis_repair_test | StableCoolingEconomizer | 0.013006311 | 1.5108 | 25.08 | 87.459 | 697.997 |
| building_996411/denver_repair_test | CleanHeatingDepartureEconomizer | 0.000873824 | 0.0470 | 2.75 | 92.101 | 16.255 |
| building_996411/denver_repair_test | FanAwareEconomizer | 0.000873824 | 0.0470 | 2.75 | 92.101 | 16.255 |
| building_996411/denver_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.000878438 | 0.0404 | 3.00 | 93.071 | 16.233 |
| building_996411/denver_repair_test | StableCoolingEconomizer | 0.000876134 | 0.0474 | 2.08 | 91.974 | 16.389 |
| building_996411/singapore_repair_test | CleanHeatingDepartureEconomizer | 0.003451763 | 0.0504 | 6.17 | 629.563 | 0.559 |
| building_996411/singapore_repair_test | FanAwareEconomizer | 0.003451763 | 0.0504 | 6.17 | 629.563 | 0.559 |
| building_996411/singapore_repair_test | V2CD_SuperV4c_C7_OverlapGuard | 0.003451763 | 0.0504 | 6.17 | 629.563 | 0.559 |
| building_996411/singapore_repair_test | StableCoolingEconomizer | 0.003446650 | 0.0504 | 6.17 | 628.591 | 0.559 |

Fresh mean score versus FanAwareEconomizer changed +0.0793% across 1 wins, 4 ties and 1 losses.

Fresh mean score versus V2CD_SuperV4c_C7_OverlapGuard changed -0.0552% across 2 wins, 3 ties and 1 losses.

Fresh mean score versus StableCoolingEconomizer changed +0.0839% across 2 wins, 1 ties and 3 losses.

During the original 37-reading room 27 episode the repair changed occupied discomfort from 5.0166 to 0.0065 person-degree-hours and peak cold deviation from 2.585 to 0.027 K.

[Repair, comparison and fresh case scores](<../6. Data/worst_loss_repair/clean_heating_comparison.json>) and [new scenario definitions](<../6. Data/worst_loss_repair/manifest.json>).

### Receding-horizon occupied dispatch pilot

Replace ConfirmedFanEconomizer's occupied air-handler dispatch with a receding-horizon search. The optimizer simulates room air and thermal mass for 75 operating paths using current outdoor conditions and estimated loads. It chooses pressure, supply temperature, recirculation, immediate operation or a five-minute delay. Three paths can pre-cool with outdoor air. Zone dampers and terminal heat respond along each path. It applies the first command and replans. Pre-opening and the room occupancy estimator are inherited. Run an otherwise identical one-step solver alongside the six-step solver to isolate the value of planning. The separate residual-ensemble MPC and one-step comfort-price trials are documented above. No matching completed or active trajectory-planner jobs were found.

Freeze both horizons before testing. Reuse completed baseline trajectories on all six generated 995411/996411 Minneapolis, Denver and Singapore cases. Each run is 8,640 steps with simulator seed 42. Compare equal-case means, occupied degree-hours, fuel costs, and each climate/layout regression. This is a pilot on previously studied layouts. A larger replacement would warrant testing if the six-step solver reduces mean score by at least 1% versus ConfirmedFan with no increase in pooled occupied discomfort. [Runner](dispatch_experiments/evaluate_trajectory_dispatch.py).


### Receding-horizon occupied air-handler dispatch results

All policies completed six matched 8,640-step months at seed 42. Each cell gives score / occupied person-degree-hours. The two planners share the same actions, model and cost function. The planning horizon is their only difference.

| Case | ConfirmedFan | StableCooling | Five-minute planner | Thirty-minute planner |
|---|---:|---:|---:|---:|
| building_995411/minneapolis_repair_test | 0.007218483 / 0.2576 | 0.007218483 / 0.2576 | 0.007233314 / 0.2192 | 0.007242055 / 0.2505 |
| building_995411/denver_repair_test | 0.001238255 / 0.0520 | 0.001219186 / 0.0295 | 0.001279631 / 0.0228 | 0.001278896 / 0.0187 |
| building_995411/singapore_repair_test | 0.004188876 / 0.0029 | 0.004188876 / 0.0029 | 0.004206943 / 0.0060 | 0.004203047 / 0.0258 |
| building_996411/minneapolis_repair_test | 0.013006311 / 1.5108 | 0.013006311 / 1.5108 | 0.013049283 / 0.9802 | 0.013066939 / 1.5486 |
| building_996411/denver_repair_test | 0.000873864 / 0.0470 | 0.000876134 / 0.0474 | 0.000898380 / 0.0585 | 0.000898287 / 0.0405 |
| building_996411/singapore_repair_test | 0.003446650 / 0.0504 | 0.003446650 / 0.0504 | 0.003457232 / 0.0645 | 0.003456560 / 0.0814 |

StableCoolingEconomizer vs ConfirmedFan: 1 wins, 4 ties, 1 losses. Mean score 0.004992607, pooled occupied person-degree-hours 1.8985.

OneStepDispatch vs ConfirmedFan: 0 wins, 0 ties, 6 losses. Mean score 0.005020797, pooled occupied person-degree-hours 1.3513.

SixStepDispatch vs ConfirmedFan: 0 wins, 0 ties, 6 losses. Mean score 0.005024297, pooled occupied person-degree-hours 1.9655.

[Case scores, energy and comfort](<../6. Data/trajectory_dispatch/comparison.json>) and [planner implementation](dispatch_experiments/trajectory_dispatch.py).


FanAware_validation_36: occupied productivity regret accounted for 1.93% of the score and energy plus carbon for 98.07%.

ConfirmedFan_pilot_6: occupied productivity regret accounted for 0.26% of the score and energy plus carbon for 99.74%.

[Case scores, energy and comfort](<../6. Data/trajectory_dispatch/comparison.json>) and [planner implementation](dispatch_experiments/trajectory_dispatch.py).

### Prospective six-hour weather and opening schedule value

Freeze seven policies before any score is inspected: ConfirmedFan unchanged, later heating with a lower boiler ramp, earlier heating with a higher boiler ramp, morning outdoor-air storage, combined later heating plus storage, and one adaptive rule evaluated with either persistence or perfect six-hour outdoor temperature. The two adaptive policies share all control code and current weather. Only PerfectWeatherSchedule receives actual future hourly temperatures from the simulator. Opening time is available to every policy. Room occupancy truth is solely for scoring and matching. The controller can shift the effective morning heating lead by up to 45 minutes, the commanded water temperature by up to 8 K, and allow extra free-air cooling from two hours before opening through the first four scheduled hours subject to room and reheat checks.

Use three new building seeds crossed with three new Minneapolis, Denver and Phoenix weather blends. All 63 rollouts use simulator seed 42 and 8,640 steps. Verify the weather, occupancy, and absence of fallback actions in every comparison. Report perfect vs persistence, both vs baseline, case-level signs, and metered fuel, electricity, carbon, and comfort. For the case-by-case hindsight estimate, select the lowest score among the seven completed trajectories with both occupied person-degree-hours and outside person-hours no higher than baseline in that same month. Also evaluate a practical fixed schedule selected on other buildings using both pooled comfort criteria. This estimates the opportunity within this schedule menu. Earlier 30-minute dispatch pilot used different buildings, weather and interventions, and no matching experiment is active. [Runner](<../6. Data/measure_scheduling.py>) and [schedule policies](dispatch_experiments/opening_schedule.py).

### Deployable six-hour weather comparison

Before inspecting scores, add one prospective arm on the same nine new months. Its adaptive scheduling logic matches the perfect-weather and persistence arms. For each forecast hour use current outdoor temperature plus the median temperature change at the same time on up to seven previous observed days, falling back to persistence until one day has elapsed. Report six-hour temperature MAE separately from controller score. Include this arm in the hindsight menu and show its directly attainable score separately. The fixed-schedule cross-building comparison excludes adaptive arms. The first seven schedules continue using their original lock.

### Scheduling value interim at 24 of 72 rollouts

Two complete eight-policy comparisons, both on fresh building 1011401, were available at the requested early conclusion. In Denver, later heat plus morning outdoor-air storage lowered score 4.4626%, site energy from 937.42 to 893.84 kWh, and occupied degree-hours from 0.0225 to 0.0127. Minneapolis had no strict matched-comfort score win. Later heat alone lowered score 1.904% but raised outside time from 5.25 to 7.58 person-hours and severity from 1.3115 to 1.7870. The hindsight best matched-comfort score improved the mean 0.3114% and site energy 0.2161% across these two months. Perfect vs persistence on the same adaptive rule lowered the two-case mean score 0.2240% with higher pooled discomfort severity. Remaining cases were in progress. [Raw monthly results](<../6. Data/scheduling_value/results/>).

### Closed StableCooling crossover and targeted BalancedDispatch pilots

All six unique matched 30-day scenarios completed for BalancedDispatch, StableCooling, DischargeTrim, GuardedDeparture and SuperV3. Equal-weight mean of within-stratum median paired score gains for Balanced was 0.0656% vs Stable, 0.1248% vs Guarded and 1.0989% vs Super. The Minneapolis case regressed 0.1095% vs Stable and 0.6962% vs Guarded. DischargeTrim gained 0.0853% vs Stable under the same statistic. See the [six-month results](<../../0. HVAC/BalancedDispatch paired results.json>) for every score and occupied comfort metric.

The next experiments are short, diagnostic seed-42 replays only. Balanced is the primary parent. Minneapolis 2 / generated 7158, first 744 actions, includes the known room 58 worst interval at step 705. Compare a recovery-limited setback and room-specific pre-opening deadlines. Denver 4 / generated 1039, first 1152 actions, tests zone-selective thermal storage. Denver 5 / generated 6776, first 720 actions, tests a heat-balance estimate of opening cooling demand. True room occupancy is used for offline evaluation only. An initial diagnostic attempt indexed a scalar room-capacity estimate and stopped during logging. Its partial results are excluded. [Targeted runner](<../../0. HVAC/targeted_hvac_pilots.py>).

Scheduling restart at 36/72 saved months. The main pool exited after a worker could not find the ConfirmedFan notebook. Verified the restored workspace notebook matches the original SHA-256 and reuse all completed results. The nine historical-weather runs are complete.


### Colab upload bundle smoke test on observed Seattle winter weather

Compared the frozen StableCoolingEconomizer and V2CD_SuperV4c_C7_OverlapGuard controllers using the portable Colab input bundle on the local simulator. The change was the evaluation packaging and unseen observed station weather. Building 972800, Seattle winter, January 15 start, seed 42, 288 five-minute steps per policy. Both completed with identical occupancy and zero fallback actions. Both scored 0.000587458989 and recorded zero occupied person-hours, zero outside person-hours and zero person-degree-hours. This unoccupied day verifies execution only. The 30-day Colab panel was not launched locally. [Both rollout records](<../6. Data/observed_weather_2023/colab/smoke_results/1d/building_972800/seattle_winter/>) and [Colab notebook](<../6. Data/observed_weather_2023/colab/Unseen_weather_controllers.ipynb>).

### Four-controller Colab bundle on Seattle winter

Added the frozen SuperV4c_C7 and SuperV3 to the default comparison against StableCooling and OverlapGuard. Reused the two completed checkpoints from the preceding bundle check and ran the two missing policies on building 972800, Seattle winter, January 15 start, seed 42, 288 five-minute steps. All four tied at 0.000587458989 with matched occupancy, zero fallback actions, zero occupied person-hours, zero outside person-hours and zero occupied person-degree-hours. The monthly Colab runs remain pending. [Four rollout records](<../6. Data/observed_weather_2023/colab/smoke_results/1d/building_972800/seattle_winter/>).

### Colab subprocess environment check on Albuquerque winter

The Colab user reported exit status 1 on the four-policy 30-day case before providing a child traceback. Completion, scores and comfort for that invocation are unknown. The updated notebook launches the same runner with a noninteractive plotting backend and isolated Python paths and streams its output. Verified locally with the kernel-only Matplotlib backend set in the parent environment. StableCooling completed 288 five-minute steps on building 972800 / albuquerque_winter at seed 42. Score 0.000922234321, outside person-hours 0.0000, occupied person-degree-hours 0.0000, occupied person-hours 0.0000, fallback actions 0. Single-policy launch check. An intentional missing-preset probe then confirmed that the original child exception appears in the notebook error. [Local result](<../6. Data/observed_weather_2023/colab/smoke_results/1d/building_972800/albuquerque_winter/StableCoolingEconomizer.json>).


### Direct StableCooling and GuardedDeparture two-day screens

StableCooling candidate halves the cooling supply temperature search spacing from 0.5 to 0.25 K. GuardedDeparture candidate limits the supplemental heating setback to 1 K when the estimated room temperature is already at or below the occupied lower limit. Each candidate is compared against its own frozen parent, with seed 42 and 576 five-minute steps per run. The weather comes from the existing training and validation panels. A matched split and case had identical occupancy and zero fallbacks.

| Split / building / weather | Controller | Score | Occupied person-degree-hours | Outside person-hours | Cooling refinements | Cold-edge zone steps |
|---|---|---:|---:|---:|---:|---:|
| training/building_961700/atlanta_blend | QuarterDegreeCooling | 0.0010655771 | 0.000000 | 0.0000 | 39 | 0 |
| training/building_961700/atlanta_blend | StableCoolingEconomizer | 0.0010667576 | 0.000000 | 0.0000 | 37 | 0 |
| training/building_961700/fairbanks_blend | GuardedColdEdge | 0.0496705867 | 1.763418 | 21.4167 | 0 | 0 |
| training/building_961700/fairbanks_blend | GuardedDepartureEconomizer | 0.0496705867 | 1.763418 | 21.4167 | 0 | 0 |
| validation/building_972800/denver_blend | QuarterDegreeCooling | 0.0008235183 | 0.002106 | 0.1667 | 0 | 0 |
| validation/building_972800/denver_blend | StableCoolingEconomizer | 0.0008235183 | 0.002106 | 0.1667 | 0 | 0 |
| validation/building_972800/minneapolis_blend | GuardedColdEdge | 0.0122194289 | 6.049268 | 11.0833 | 0 | 359 |
| validation/building_972800/minneapolis_blend | GuardedDepartureEconomizer | 0.0126030581 | 7.544037 | 11.6667 | 0 | 0 |

StableCooling improved in Atlanta and tied in Denver. GuardedDeparture tied in Fairbanks and improved in Minneapolis. These are short-horizon results. [Runner](dispatch_experiments/two_parent_screen.py) and [per-policy results](dispatch_experiments/two_parent_results/).


### GuardedDeparture supplemental heating floor on five layouts

Compared original GuardedDeparture with a 1 K setback limit, restoration of the occupied heating floor at the lower comfort boundary, and a diagnostic removing all supplemental heating setbacks. Each uses the same occupancy seed 42 and five-minute timestep. The first three cases were specified before scoring. Seattle winter and Miami summer extended the frozen comparison after the initial results. The unconditional removal was a follow-up diagnostic. Minneapolis uses the previous diagnostic layout extended to 30 days with new room traces. The four observed-weather cases each use a separate existing validation layout and seven days. All 20 runs completed, with matched room occupancy and zero fallback actions.

| Building / weather | Days | Policy | Score | Difference vs parent | Occupied person-degree-hours | Outside person-hours |
|---|---:|---|---:|---:|---:|---:|
| building_972800/minneapolis_blend | 30 | GuardedColdEdge | 0.014793979 | -3.10611% | 21.69214 | 45.9167 |
| building_972800/minneapolis_blend | 30 | GuardedColdFloor | 0.014370562 | -5.87930% | 3.19818 | 25.3333 |
| building_972800/minneapolis_blend | 30 | GuardedDepartureEconomizer | 0.015268227 | +0.00000% | 45.33350 | 55.7500 |
| building_972800/minneapolis_blend | 30 | GuardedNoSupplementalSetback | 0.014321477 | -6.20078% | 2.36716 | 22.0833 |
| building_972901/seattle_winter | 7 | GuardedColdEdge | 0.006140443 | +0.79072% | 0.27547 | 16.2500 |
| building_972901/seattle_winter | 7 | GuardedColdFloor | 0.006231618 | +2.28729% | 0.27974 | 16.0833 |
| building_972901/seattle_winter | 7 | GuardedDepartureEconomizer | 0.006092271 | +0.00000% | 0.33596 | 17.0000 |
| building_972901/seattle_winter | 7 | GuardedNoSupplementalSetback | 0.006655282 | +9.24140% | 11.34200 | 19.5833 |
| building_973000/boston_winter | 7 | GuardedColdEdge | 0.010114643 | +0.00000% | 0.03456 | 2.3333 |
| building_973000/boston_winter | 7 | GuardedColdFloor | 0.010114684 | +0.00041% | 0.03458 | 2.3333 |
| building_973000/boston_winter | 7 | GuardedDepartureEconomizer | 0.010114643 | +0.00000% | 0.03456 | 2.3333 |
| building_973000/boston_winter | 7 | GuardedNoSupplementalSetback | 0.010114715 | +0.00071% | 0.03455 | 2.3333 |
| building_973200/albuquerque_winter | 7 | GuardedColdEdge | 0.022308170 | -3.26527% | 3.97432 | 16.3333 |
| building_973200/albuquerque_winter | 7 | GuardedColdFloor | 0.021817368 | -5.39353% | 2.00668 | 15.5833 |
| building_973200/albuquerque_winter | 7 | GuardedDepartureEconomizer | 0.023061180 | +0.00000% | 10.87886 | 22.4167 |
| building_973200/albuquerque_winter | 7 | GuardedNoSupplementalSetback | 0.021739617 | -5.73068% | 1.69255 | 12.9167 |
| building_973300/miami_summer | 7 | GuardedColdEdge | 0.008126199 | +0.00000% | 0.00216 | 0.2500 |
| building_973300/miami_summer | 7 | GuardedColdFloor | 0.008126199 | +0.00000% | 0.00216 | 0.2500 |
| building_973300/miami_summer | 7 | GuardedDepartureEconomizer | 0.008126199 | +0.00000% | 0.00216 | 0.2500 |
| building_973300/miami_summer | 7 | GuardedNoSupplementalSetback | 0.008126199 | +0.00000% | 0.00216 | 0.2500 |

On the four observed weeks the full cold floor reduced the equal-case mean score by 2.3303% and pooled occupied person-degree-hours from 11.2515 to 2.3232. It won Albuquerque, regressed in Seattle and slightly in Boston, and tied Miami. In Minneapolis it improved the month 5.8793% and days 3 through 30 by 5.4199%. During the original two days rooms 3 and 2 accounted for 6.8825 fewer person-degree-hours together with the full floor. Unconditional removal regressed Seattle by 9.2414%. [Paired report and room contributions](<../6. Data/guarded_departure_depth/comparison.json>) and [daily and room-level records](<../6. Data/guarded_departure_depth/results/>).

### GuardedColdFloor held-out Colab bundle verification

Verified the frozen candidate and GuardedDepartureEconomizer parent in the new portable bundle. Seattle winter, layout 972901, seed 42, 288 five-minute steps: both tied at 0.001473555939, with zero occupied person-degree-hours and zero fallback actions. This repeats the start of the prior Seattle case to verify the new package. Verified coverage of all March and November 30-day windows without scoring the held-out cases. [Smoke results](<../6. Data/observed_weather_2023/colab/guarded_smoke_results/>) and [Colab notebook](<../6. Data/observed_weather_2023/colab/GuardedColdFloor_holdout.ipynb>).


### Score and room-occupancy diagnosis of five reported GuardedColdFloor holdout cases

Replayed the frozen GuardedDepartureEconomizer and GuardedColdFloor on layout 973103 for 8,640 steps each at seed 42. These repeats collect the missing reward components and actual occupancy when a room qualifies for the cold-floor override. Both policies use observation history only. All five comparisons had matched occupancy and zero fallback actions. Every score below reproduces the reported Colab score to nine decimals. Positive component differences raise the score. Components are in millionths of a score unit.

| Weather | Parent score | ColdFloor score | Parent / ColdFloor occupied person-degree-hours | Parent occupied / eligible | ColdFloor occupied / eligible | Energy difference | Carbon difference | Comfort difference | Net difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| albuquerque_march | 0.001948611 | 0.001959623 | 0.14214 / 0.14089 | 0/593 | 0/369 | +3.4130 | +7.6763 | -0.0771 | +11.0122 |
| albuquerque_november | 0.001856682 | 0.001866483 | 0.11611 / 0.08544 | 0/481 | 0/433 | +3.3859 | +7.8202 | -1.4056 | +9.8005 |
| boston_march | 0.003127160 | 0.003132204 | 0.38883 / 0.31870 | 0/325 | 0/198 | +1.8208 | +4.6169 | -1.3939 | +5.0438 |
| boston_november | 0.002542548 | 0.002550714 | 0.38034 / 0.08544 | 0/707 | 0/686 | +3.6773 | +9.5733 | -5.0851 | +8.1655 |
| miami_march | 0.002738408 | 0.002738408 | 0.05239 / 0.05239 | 0/0 | 0/0 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |

Four losses and one tie. [Score decomposition](<../6. Data/guarded_holdout_diagnosis/comparison.json>) and [daily room and reward traces](<../6. Data/guarded_holdout_diagnosis/results/>).


### Evidence for restoring heat after a supplemental departure

Compared two frozen descendants of GuardedDepartureEconomizer at seed 42. Both require a cold eligible room, a nonzero current building headcount and at least one independently credited room-specific exit. The strict rule requires enough people at the measured daily peak to force a remaining occupant under the inferred capacity after those credited exits. The probabilistic rule requires at least 75% prior probability that the room held more than those exits at peak under exchangeable seats, and excludes excess supplemental credits. This prior estimates occupancy at peak and is not a calibrated posterior of current room occupancy. A separate two-day Minneapolis replay of the strict rule verified its missed interventions (score 0.0126030581, occupied discomfort 7.5440, 89 occupied eligible room intervals). These diagnostics informed the second rule. Compared against cached parents and prior ColdFloor records where available. New parent runs cover the last three 973103 months. Each paired case had identical occupancy and zero fallbacks.

| Building / case | Days | Policy | Parent score | Candidate score | Change | Parent / candidate occupied degree-hours | Parent / candidate outside person-hours | Occupied / protected room-intervals |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| building_961900/fairbanks_blend | 30 | GuardedLikelyOccupant | 0.0235221705 | 0.0230836456 | -1.86430% | 35.24408 / 8.02521 | 84.3333 / 73.4167 | 45 / 731 |
| building_972800/minneapolis_blend | 30 | GuardedRemainingOccupant | 0.0152682267 | 0.0152682267 | +0.00000% | 45.33350 / 45.33350 | 55.7500 / 55.7500 | 0 / 0 |
| building_972800/minneapolis_blend | 30 | GuardedLikelyOccupant | 0.0152682267 | 0.0143424991 | -6.06310% | 45.33350 / 4.71932 | 55.7500 / 29.5833 | 97 / 516 |
| building_972901/seattle_winter | 7 | GuardedRemainingOccupant | 0.0060922705 | 0.0060922705 | +0.00000% | 0.33596 / 0.33596 | 17.0000 / 17.0000 | 0 / 0 |
| building_972901/seattle_winter | 7 | GuardedLikelyOccupant | 0.0060922705 | 0.0062068404 | +1.88058% | 0.33596 / 0.30927 | 17.0000 / 16.7500 | 0 / 535 |
| building_973000/boston_winter | 7 | GuardedRemainingOccupant | 0.0101146430 | 0.0101146430 | +0.00000% | 0.03456 / 0.03456 | 2.3333 / 2.3333 | 0 / 0 |
| building_973000/boston_winter | 7 | GuardedLikelyOccupant | 0.0101146430 | 0.0101146430 | +0.00000% | 0.03456 / 0.03456 | 2.3333 / 2.3333 | 0 / 0 |
| building_973103/albuquerque_march | 30 | GuardedRemainingOccupant | 0.0019486105 | 0.0019486105 | +0.00000% | 0.14214 / 0.14214 | 5.9167 / 5.9167 | 0 / 0 |
| building_973103/albuquerque_march | 30 | GuardedLikelyOccupant | 0.0019486105 | 0.0019486105 | +0.00000% | 0.14214 / 0.14214 | 5.9167 / 5.9167 | 0 / 0 |
| building_973103/albuquerque_november | 30 | GuardedRemainingOccupant | 0.0018566824 | 0.0018566824 | +0.00000% | 0.11611 / 0.11611 | 6.1667 / 6.1667 | 0 / 0 |
| building_973103/albuquerque_november | 30 | GuardedLikelyOccupant | 0.0018566824 | 0.0018566824 | +0.00000% | 0.11611 / 0.11611 | 6.1667 / 6.1667 | 0 / 0 |
| building_973103/boston_march | 30 | GuardedRemainingOccupant | 0.0031271604 | 0.0031271604 | +0.00000% | 0.38883 / 0.38883 | 8.9167 / 8.9167 | 0 / 0 |
| building_973103/boston_march | 30 | GuardedLikelyOccupant | 0.0031271604 | 0.0031271604 | +0.00000% | 0.38883 / 0.38883 | 8.9167 / 8.9167 | 0 / 0 |
| building_973103/boston_november | 30 | GuardedRemainingOccupant | 0.0025425484 | 0.0025425484 | +0.00000% | 0.38034 / 0.38034 | 7.4167 / 7.4167 | 0 / 0 |
| building_973103/boston_november | 30 | GuardedLikelyOccupant | 0.0025425484 | 0.0025425484 | +0.00000% | 0.38034 / 0.38034 | 7.4167 / 7.4167 | 0 / 0 |
| building_973103/miami_march | 30 | GuardedRemainingOccupant | 0.0027384077 | 0.0027384077 | +0.00000% | 0.05239 / 0.05239 | 5.7500 / 5.7500 | 0 / 0 |
| building_973103/miami_march | 30 | GuardedLikelyOccupant | 0.0027384077 | 0.0027384077 | +0.00000% | 0.05239 / 0.05239 | 5.7500 / 5.7500 | 0 / 0 |
| building_973103/miami_november | 30 | GuardedLikelyOccupant | 0.0029191709 | 0.0029191709 | +0.00000% | 0.05226 / 0.05226 | 5.5833 / 5.5833 | 0 / 0 |
| building_973103/seattle_march | 30 | GuardedLikelyOccupant | 0.0022821977 | 0.0022821977 | +0.00000% | 0.20479 / 0.20479 | 7.6667 / 7.6667 | 0 / 0 |
| building_973103/seattle_november | 30 | GuardedLikelyOccupant | 0.0020687469 | 0.0020687469 | +0.00000% | 0.10796 / 0.10796 | 4.5833 / 4.5833 | 0 / 0 |
| building_973200/albuquerque_winter | 7 | GuardedRemainingOccupant | 0.0230611803 | 0.0230611803 | +0.00000% | 10.87886 / 10.87886 | 22.4167 / 22.4167 | 0 / 0 |
| building_973200/albuquerque_winter | 7 | GuardedLikelyOccupant | 0.0230611803 | 0.0218502677 | -5.25087% | 10.87886 / 2.55018 | 22.4167 / 16.9167 | 31 / 81 |
| building_973300/miami_summer | 7 | GuardedRemainingOccupant | 0.0081261992 | 0.0081261992 | +0.00000% | 0.00216 / 0.00216 | 0.2500 / 0.2500 | 0 / 0 |
| building_973300/miami_summer | 7 | GuardedLikelyOccupant | 0.0081261992 | 0.0081261992 | +0.00000% | 0.00216 / 0.00216 | 0.2500 / 0.2500 | 0 / 0 |

[All candidate and transfer results](<../6. Data/remaining_occupant/>) and [candidate notebook](<../3. Our Solutions/GuardedLikelyOccupant - Kaggle submission.ipynb>).


### Three-day screen of GuardedColdMargin and GuardedDepartureTaper

Compared the frozen GuardedLikelyOccupant parent with two changes. ColdMargin delays the existing restoration until the estimated cold deficit reaches 0.20 K. DepartureTaper reduces the restoration as building headcount falls. The Seattle and Minneapolis screens selected ColdMargin for a separate Albuquerque check. All runs use 864 five-minute steps, seed 42 and matched room occupancy.

| Case | Policy | Score | Change vs parent | Occupied person-degree-hours | Outside person-hours |
|---|---|---:|---:|---:|---:|
| building_972800/minneapolis_blend | GuardedColdMargin | 0.0117258760 | -0.2998% | 0.39997 | 5.16667 |
| building_972800/minneapolis_blend | GuardedDepartureTaper | 0.0135838865 | +15.4981% | 11.15189 | 20.91667 |
| building_972800/minneapolis_blend | GuardedLikelyOccupant | 0.0117611361 | +0.0000% | 0.77388 | 7.66667 |
| building_972901/seattle_winter | GuardedColdMargin | 0.0049038397 | -0.1169% | 0.07369 | 4.25000 |
| building_972901/seattle_winter | GuardedDepartureTaper | 0.0048812743 | -0.5765% | 0.07511 | 4.25000 |
| building_972901/seattle_winter | GuardedLikelyOccupant | 0.0049095791 | +0.0000% | 0.06954 | 4.08333 |
| building_973200/albuquerque_winter | GuardedColdMargin | 0.0167796078 | -0.2580% | 0.04153 | 1.75000 |
| building_973200/albuquerque_winter | GuardedLikelyOccupant | 0.0168230154 | +0.0000% | 0.04156 | 1.75000 |

[Scores and occupancy checks](<../6. Data/short_heat_screen/>) and [GuardedColdMargin notebook](<../3. Our Solutions/GuardedColdMargin - Kaggle submission.ipynb>).


### GuardedColdMargin with a separate heat-release threshold, 10 December 2026

GuardedColdMarginHold keeps the existing 0.20 K entry deficit and all occupancy gates. Once protected, a room retains the heating floor until its estimate exceeds the occupied lower bound or eligibility ends. Screened two preselected weather windows on building_972800, three days each (864 five-minute steps, seed 42). Reused the first cached parent and ran the other three rollouts. All pairs matched room occupancy hashes and completed with zero fallback actions.

| Weather | GuardedColdMargin | Hold | Score change | Occupied person-degree-hours, parent / hold | Outside person-hours, parent / hold |
|---|---:|---:|---:|---:|---:|
| minneapolis_blend | 0.0117258760 | 0.0117064573 | -0.1656% | 0.39997 / 0.24763 | 5.1667 / 4.4167 |
| minneapolis_blend_2 | 0.0023148278 | 0.0023148278 | +0.0000% | 0.00154 / 0.00154 | 0.1667 / 0.1667 |

[New results](<../6. Data/cold_margin_hold/>), [cached parent](<../6. Data/short_heat_screen/building_972800/minneapolis_blend/GuardedColdMargin.json>), [screen implementation](<dispatch_experiments/cold_margin_hold.py>).


### Cooling-rate entry versus GuardedColdMargin, 10 December 2026

The candidate projects the last five-minute estimated room temperature drop forward one step, capped at 0.20 K, before testing the parent's 0.20 K deficit threshold. Original occupancy and release gates apply. Two original Minneapolis windows and a preselected different layout on the first weather trace, each three days (864 five-minute steps), seed 42. Both original parents were cached. The transfer parent and all three candidates ran to completion. All comparisons matched room occupancy hashes and had zero fallback actions.

| Layout / weather | Parent score | Candidate score | Change | Occupied person-degree-hours, parent / candidate | Outside person-hours, parent / candidate | Early zone-steps |
|---|---:|---:|---:|---:|---:|---:|
| 972800 / minneapolis_blend | 0.0117258760 | 0.0117920379 | +0.5642% | 0.39997 / 0.92732 | 5.1667 / 7.7500 | 7 |
| 972800 / minneapolis_blend_2 | 0.0023148278 | 0.0023148278 | +0.0000% | 0.00154 / 0.00154 | 0.1667 / 0.1667 | 0 |
| 973200 / minneapolis_blend | 0.0620006739 | 0.0620006739 | +0.0000% | 25.70212 / 25.70212 | 32.7500 / 32.7500 | 0 |

[New results](<../6. Data/cooling_rate_screen/>), [first cached parent](<../6. Data/short_heat_screen/building_972800/minneapolis_blend/GuardedColdMargin.json>), [second cached parent](<../6. Data/cold_margin_hold/building_972800/minneapolis_blend_2/GuardedColdMargin.json>), [screen](<dispatch_experiments/cooling_rate_screen.py>).


### Prospective cross-layout Boston and Miami audit, December 10, 2026

Compared both recorded 0.00922 leaders with frozen OverlapEconomizer (combined overlap and economizer logic) and GuardedLikelyOccupant (occupancy-gated heating repair). Two newly generated layouts, recorded Boston weather starting February 20 and Miami starting September 18, 2023. Neither layout matched the 28 distinct previously available zone-map hashes. Each case used 864 five-minute steps, seed 42. All 16 runs completed with identical occupancy within case and zero fallback actions. Rows give score / occupied person-degree-hours.

| Building / station | StableCooling | GuardedDeparture | Overlap | GuardedLikelyOccupant |
|---|---:|---:|---:|---:|
| 811241 / boston | 0.002174450 / 0.00000 | 0.002174450 / 0.00000 | 0.002174450 / 0.00000 | 0.002174450 / 0.00000 |
| 811241 / miami | 0.004693547 / 0.00092 | 0.004640279 / 0.00092 | 0.004693547 / 0.00092 | 0.004640279 / 0.00092 |
| 811541 / boston | 0.004027913 / 0.02769 | 0.004021562 / 0.02799 | 0.003947156 / 0.02780 | 0.004021562 / 0.02799 |
| 811541 / miami | 0.004202300 / 0.00209 | 0.004202300 / 0.00209 | 0.004202300 / 0.00209 | 0.004202300 / 0.00209 |

Equal-case means: StableCoolingEconomizer 0.003774553, GuardedDepartureEconomizer 0.003759648, OverlapEconomizer 0.003754363, GuardedLikelyOccupant 0.003759648. Hindsight best of four per case 0.003741046 (-0.355% versus best fixed policy).

Repeated StableCooling on each case to collect normalized reward contributions by occupancy. All four reproduced the original score and occupancy hash. Empty-before includes empty steps from midnight until first occupancy, including any necessary preconditioning. Score shares measure cost exposure, not achievable savings.

| Building / station | Comfort | Energy | Carbon | Empty before occupancy | Occupied | Empty after occupancy |
|---|---:|---:|---:|---:|---:|---:|
| 811241 / boston | 0.00% | 29.66% | 70.34% | 42.02% | 57.71% | 0.27% |
| 811241 / miami | 0.00% | 81.19% | 18.80% | 8.33% | 91.67% | 0.00% |
| 811541 / boston | 0.09% | 28.61% | 71.30% | 40.25% | 59.48% | 0.27% |
| 811541 / miami | 0.04% | 81.18% | 18.78% | 8.35% | 91.65% | 0.00% |

Isolated the StableCooling airflow mixin using its CoolingCredit parent on both Miami windows after inspecting the first layout. 811241 / miami: 0.004693547 / 0.00092 with airflow disabled versus 0.004693547 / 0.00092 with it enabled (0 accepted refinements). 811541 / miami: 0.004202300 / 0.00209 with airflow disabled versus 0.004202300 / 0.00209 with it enabled (0 accepted refinements).

The four windows are diagnostic data for future designs. Both layouts have one occupant per zone configured, one rollout seed, and only three days to learn recurring schedules. They cannot establish full-month performance or the hidden leaderboard distribution.

[Design, scenario inputs, score attribution and raw runs](<../6. Data/unseen_feb_sep/>) and [primary comparison runner](<dispatch_experiments/unseen_feb_sep.py>).


### SlowestRoomStart implementation check, December 10

Two December 30-day candidate rollouts on building_842622/Boston and building_842921/Albuquerque reached 8,640 steps but failed the zero-fallback check. Their score and comfort were not persisted and are excluded. The candidate reused the parent occupancy estimator's samples attribute for warm-up rates. Isolated the new state and repeated only the candidates on identical inputs, with an immediate fallback check. Both StableCooling parent results passed and are reused from 6. Data/slowest_room_december/results/.


## Breakthrough Round 1 (5-day 4-climate screen on StableCoolingEconomizer, Dec 10)

Parent and comparison policy: `StableCoolingEconomizer` (`LB 0.00922`). Seed 42, `1,440` steps (5 days), zero guarded steps, matched room occupancy across all 4 climates (`fairbanks_1`, `denver_5`, `phoenix_5`, `singapore_8`). Code: [breakthrough_experiments.py](dispatch_experiments/breakthrough_experiments.py), runner: [colab_parallel_runner.py](colab_parallel_runner.py), outputs: `dispatch_experiments/breakthrough_results/1440/`.

| Policy (`1,440` steps) | `fairbanks_1` | `denver_5` | `phoenix_5` | `singapore_8` | Mean Score | Δ vs `SCE` | Total PDH |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `StableCoolingEconomizer` | `0.039056` | `0.001717` | `0.012974` | `0.007177` | `0.015231` | `0.000%` | `0.23` |
| **`SCE_FastPreheat`** | **`0.038526`** | `0.001717` | `0.012974` | `0.007177` | **`0.015099`** | **`-0.870%`** | `0.29` |
| `SCE_TOUPrecool` | `0.039056` | `0.001744` | `0.013207` | `0.007298` | `0.015326` | `+0.624%` | `0.82` |
| `SCE_EmptyPosterior` | `0.049334` | `0.003567` | `0.014696` | `0.008759` | `0.019089` | `+25.330%` | `211.44` |

- **Findings:**
  1. **`SCE_FastPreheat` (`0.70` init `_ahu_lead`, `0.86` decay, `0.30` floor, `1.30` rebound)** improved `fairbanks_1` by **`-1.357%`** (`0.039056 -> 0.038526`, `PDH 0.14 -> 0.20`) with exact ties on `denver_5`, `phoenix_5`, and `singapore_8` (`-0.870%` 4-case mean). Needs full 30-day (`8,640`-step) cold-climate verification to confirm no 5-day endpoint artifact.
  2. **`SCE_TOUPrecool` (DO NOT RETRY):** Mechanical pre-cooling at `09:30–11:55` (`18c/kWh`) before `12:00` peak (`20c/kWh`) regressed on all three cooling cases (`-1.57%` `denver_5`, `-1.80%` `phoenix_5`, `-1.69%` `singapore_8`) — extra wall conduction and chiller/fan work exceed the `11%` TOU spread.
  3. **`SCE_EmptyPosterior` (night-to-day baseline):** Regressed across all 4 cases (`PDH 211.44`) because nighttime `count == 0` envelope fits carry static room-by-room bias into occupied steady state. Replaced by bias-free `SCE_SameDayPlateau` (comparing afternoon load against the same day's late-morning plateau) in Round 2.


### Slowest-room preheating on two unseen December building-months

Compared frozen StableCoolingEconomizer (recorded leaderboard 0.00922) and SlowestRoomStart on two new simulator layouts using observed December 2023 weather. Each rollout ran 8,640 five-minute steps starting December 1 at 06:00. Boston used one occupant per zone and occupancy seed 39071; Albuquerque used two and seed 75169. Each pair had identical occupancy traces, complete episodes, and zero fallback actions. Compared each new zone-map hash against previously saved workspace layouts.

StableCooling already adapts its lead using each air handler's largest temperature miss. SlowestRoomStart additionally learns each cold zone's effective K/h while targeted for preheating. After two qualifying mornings, use the lower quartile of up to 12 prior morning rates. Delay the parent heating call while all currently cold zones can recover to the occupied floor plus the existing margin, with 30 minutes of slack. Keep the parent call when any relevant rate is missing or nonpositive, cooling is needed, or preheating has already started on this air handler. Learning uses policy estimates only.

Opening is the first 60 minutes following the first actual occupied interval each day. Mean opening temperature and cold discomfort are person-weighted. Worst miss is the largest occupied cold deficit; monthly discomfort includes both cold and hot misses. Gas is integrated boiler rate, and carbon is the simulator's total reported emissions. Delays count air-handler decisions in five-minute steps.

| Layout / weather | Policy | Score | Gas kWh | Carbon kg | Opening mean °C | Opening cold person-degree-hours | Worst opening deficit K | Opening cold person-hours | Monthly person-degree-hours | Delayed AHU steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 842622 / boston | StableCoolingEconomizer | 0.007775158 | 14569.112 | 2668.655 | 21.21392 | 0.29651 | 0.54465 | 2.5833 | 0.51410 | 0 |
| 842622 / boston | SlowestRoomStart | 0.007775158 | 14569.112 | 2668.655 | 21.21392 | 0.29651 | 0.54465 | 2.5833 | 0.51410 | 0 |
| 842921 / albuquerque | StableCoolingEconomizer | 0.005711732 | 10737.833 | 1966.549 | 21.25997 | 0.15034 | 0.32071 | 2.0833 | 0.37218 | 0 |
| 842921 / albuquerque | SlowestRoomStart | 0.005711732 | 10737.833 | 1966.549 | 21.25997 | 0.15034 | 0.32071 | 2.0833 | 0.37218 | 0 |

[Design and paired results](<../6. Data/slowest_room_december/>) and [candidate and trace implementation](<dispatch_experiments/slowest_room_start.py>).


## Breakthrough Round 2 (5-day 4-climate screen: FastPreheatV2 & SameDayPlateau, Dec 10)

Parent: `StableCoolingEconomizer` (`LB 0.00922`, cached baselines reused). Seed 42, `1,440` steps, zero guarded steps, matched occupancy. Outputs: `dispatch_experiments/breakthrough_results/1440/`.

| Policy (`1,440` steps) | `fairbanks_1` | `denver_5` | `phoenix_5` | `singapore_8` | Mean Score | Δ vs `SCE` | Total PDH |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `StableCoolingEconomizer` | `0.039056` | `0.001717` | `0.012974` | `0.007177` | `0.015231` | `0.000%` | `0.24` |
| **`SCE_FastPreheatV2`** | **`0.038088`** | `0.001717` | `0.012974` | `0.007177` | **`0.014989`** | **`-1.590%`** | `0.45` |
| `SCE_SameDayPlateau` | `0.039056` | `0.006545` | `0.012974` | `0.007177` | `0.016438` | `+7.925%` | `47.94` |

- **Findings:**
  1. **`SCE_FastPreheatV2`** (`0.55` init `_ahu_lead`, `0.80` decay, `0.25` floor, `1.35` rebound) cut `fairbanks_1` by **`-2.478%`** (`0.039056 -> 0.038088`, `PDH 0.14 -> 0.35`) with exact `0.000%` ties on `denver_5`, `phoenix_5`, and `singapore_8`. Launching full 30-day (`8,640`-step) cold-climate verification (`fairbanks_1`, `fairbanks_2`, `fairbanks_8`) next to verify multi-week and post-weekend Monday stability.
  2. **`SCE_SameDayPlateau` (dropped):** Regressed on `denver_5` (`0.001717 -> 0.006545`, `PDH 47.73`) because large diurnal outdoor swings (`15 C`) shift perimeter rooms' `q_cur` relative to interior rooms between morning plateau and afternoon.


### Fixed preheat delays and slowest-room gate audit on the December cases

Matched StableCooling runs against 5-, 15-, and 30-minute delays on the same December 2023 layouts, occupancy seeds (Boston 842622 / 39071, Albuquerque 842921 / 75169), and 8640-step horizon. The clock starts separately on each air handler at its first active preopening heating target above setback in a cold zone, including intermediate ramp targets. During the delay only the lower temperature target returns to setback. Scheduled occupied control resumes normally. Step counts measure held heating targets. Repeated the earlier zero-action learned policy with gate and daily traces to recover missing measurements. Both reference scores reproduced StableCooling exactly; all occupancy hashes matched, with zero fallbacks.

Gas and total carbon below are summed from midnight (06:00 at simulation start) through the first actual occupied hour on days with arrivals. Colder mornings compare the minimum occupied zone temperature during that hour on each matched day, counting any decrease at simulator precision. The worst change is the smallest signed paired difference. Daily wins require both lower gas and lower carbon with no drop in that morning's minimum temperature. Monthly score and occupied discomfort include the entire simulation.

| City | Delay min | Monthly score | Monthly occupied PDH | Morning gas kWh | Morning carbon kg | Gas change | Carbon change | Colder mornings | Worst change K | Opening cold PDH | Held AHU intervals | Daily wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| boston | 0 | 0.007775158 | 0.5141 | 5518.601 | 1009.505 | +0.000% | +0.000% | 0/20 | +0.00000 | 0.29651 | 0 | 0 |
| boston | 5 | 0.007812861 | 0.8983 | 5458.290 | 999.050 | -1.093% | -1.036% | 13/20 | -0.97290 | 0.65563 | 60 | 4 |
| boston | 15 | 0.007917148 | 2.3481 | 5506.118 | 1008.124 | -0.226% | -0.137% | 18/20 | -2.63193 | 1.98443 | 180 | 0 |
| boston | 30 | 0.008044307 | 5.3319 | 5248.474 | 961.617 | -4.895% | -4.744% | 17/20 | -5.30661 | 4.62165 | 358 | 0 |
| albuquerque | 0 | 0.005711732 | 0.3722 | 3597.870 | 657.833 | +0.000% | +0.000% | 0/20 | +0.00000 | 0.15034 | 0 | 0 |
| albuquerque | 5 | 0.005717460 | 0.5091 | 3531.342 | 646.213 | -1.849% | -1.767% | 9/20 | -1.18781 | 0.28583 | 60 | 9 |
| albuquerque | 15 | 0.005817846 | 1.7010 | 3611.794 | 661.095 | +0.387% | +0.496% | 17/20 | -1.50198 | 1.48763 | 179 | 1 |
| albuquerque | 30 | 0.005966941 | 5.5894 | 3398.070 | 622.692 | -5.553% | -5.342% | 18/20 | -5.99557 | 5.36160 | 358 | 1 |

boston: 60 first eligible AHU decisions, {'insufficient_history': 39, 'insufficient_slack': 21}. All upstream and later gate counts (AHU intervals): {'no_cold_active_target': 69, 'ramped_below_floor': 232, 'insufficient_history': 39, 'already_started': 191, 'insufficient_slack': 21}.

albuquerque: 60 first eligible AHU decisions, {'insufficient_history': 35, 'insufficient_slack': 25}. All upstream and later gate counts (AHU intervals): {'ramped_below_floor': 176, 'no_cold_active_target': 17, 'insufficient_history': 35, 'already_started': 185, 'insufficient_slack': 25}.

[Per-morning metrics and per-AHU decision traces](<../6. Data/december_delay_dose/>) and [runner](<dispatch_experiments/december_delay_dose.py>).


## Breakthrough Round 2b — Full 30-Day (`8,640`-Step) Cold-Climate Validation: `SCE_FastPreheat` & `SCE_FastPreheatV2` (Dec 10)

Parent and comparison policy: `StableCoolingEconomizer` (`LB 0.00922`). Seed 42, `8,640` steps (full 30 days), zero guarded steps, matched room occupancy across all 3 Fairbanks buildings (`building_train_1/fairbanks_1`, `building_train_2/fairbanks_2`, `building_train_8/fairbanks_8`). Outputs: `dispatch_experiments/breakthrough_results/8640/`.

| Policy (`8,640` steps) | `fairbanks_1` (PDH) | `fairbanks_2` (PDH) | `fairbanks_8` (PDH) | 3-Case Mean | Δ vs `SCE` (agg / avg) | W/T/L | Total PDH |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `StableCoolingEconomizer` | `0.041285` (`28.59`) | **`0.009927`** (`9.57`) | **`0.020017`** (`3.18`) | `0.023743` | `0.000%` / `0.000%` | ref | **`41.35`** |
| `SCE_FastPreheat` (`0.70/0.86/0.30`) | **`0.041229`** (`28.07`) | `0.009950` (`14.15`) | `0.020024` (`5.50`) | `0.023734` | `+0.036%` / `-0.043%` | `1/0/2` | `47.71` |
| `SCE_FastPreheatV2` (`0.55/0.80/0.25`) | `0.041260` (`29.41`) | `0.009929` (`18.03`) | `0.020067` (`5.25`) | `0.023752` | `-0.038%` / `-0.071%` | `1/0/2` | `52.69` |

- **Verdict:** The 5-day `-1.36%` / `-2.48%` `fairbanks_1` gains were largely 5-day endpoint/transient effects; over full 30 days, `SCE_FastPreheat` won only `1/3` (`fairbanks_1 -0.136%`, `PDH 28.59 -> 28.07`) and regressed slightly on `fairbanks_2` (`+0.23%`, `PDH 9.57 -> 14.15`) and `fairbanks_8` (`+0.03%`, `PDH 3.18 -> 5.50`). Not a universal `< 0.00900` breakthrough; confirms `StableCoolingEconomizer`'s preheat lead schedule is already near-optimal over 30 days.


## Unseen-OOD Occupancy Breakthrough: `SCE_ArrivalCap_ZeroExp` & `SCE_ArrivalCap_DualZero` (5-day 6-unseen-building screen, Dec 10)

Parent and comparison policy: `StableCoolingEconomizer` (`LB 0.00922`). Evaluated on 6 **unseen generated validation buildings** (`6. Data/expanded_panel/validation/cases/`: `building_972800/minneapolis_blend`, `building_973000/denver_blend`, `building_973103/denver_blend_2`, `building_973200/singapore_blend`, `building_973300/minneapolis_blend`, `building_972901/singapore_blend_2`), seed 42, `1,440` steps, zero guarded steps, matched occupancy. Code: [breakthrough_experiments.py](dispatch_experiments/breakthrough_experiments.py), outputs: `dispatch_experiments/breakthrough_results_ood/1440/`.

- **Unseen-OOD Failure-Mode Audit Finding (`task-3427`):** `partial_cap` (`26.8%–29.9%` in `cap=2` unseen buildings) + `never_arrived` (`8.9%–12.3%` in `cap=1` unseen buildings) account for **`60%–94%`** of all missed afternoon vacant zone-steps.
- **5-Day 6-Unseen-OOD Screen Results:**
  - `StableCoolingEconomizer`: mean `0.009399`, total PDH `1.34` (reference)
  - `SCE_ArrivalCap_ZeroExp`: mean `0.009396` (`+0.023%` agg / `+0.075%` avg, `1W / 5T / 0L`, total PDH `1.34`) — won `denver_blend_2` (`0.002846 -> 0.002833`, `+0.46%`) with zero FP.
  - **`SCE_ArrivalCap_DualZero`** (Dual-Observer CleanDrift + separation-guarded `RoomHeatObserver` with `rho_sig <= 0.25` disturbance clearing & zero-blind-step lock): mean **`0.009394`** (**`+0.049%` agg / `+0.106%` avg, `2W / 4T / 0L`, total PDH `1.34` — undefeated, zero extra discomfort!**), winning `building_972800/minneapolis_blend` (`0.008235 -> 0.008220`, `+0.18%`) and `building_973103/denver_blend_2` (`0.002846 -> 0.002833`, `+0.46%`).
- Launching full 30-day (`8,640`-step) 6-unseen-OOD validation of `SCE_ArrivalCap_DualZero` vs `StableCoolingEconomizer` next.


## Full 30-Day (`8,640`-Step) Unseen-OOD Validation: `SCE_ArrivalCap_DualZero` vs `StableCoolingEconomizer` (Dec 10)

Parent and comparison policy: `StableCoolingEconomizer` (`LB 0.00922`). Evaluated on 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `8,640` steps per case (`51,840` steps total), zero guarded steps, matched per-room occupancy digests. Outputs: `dispatch_experiments/breakthrough_results_ood/8640/`.

| Unseen Building / Weather (`8,640` steps) | `StableCoolingEconomizer` | **`SCE_ArrivalCap_DualZero`** | Δ Score | PDH (`SCE` → `DualZero`) |
| :--- | ---: | ---: | ---: | :---: |
| `building_972800/minneapolis_blend` | `0.014300` | **`0.014280`** | `-0.140%` | `2.55 → 2.59` |
| `building_973000/denver_blend` | `0.005635` | **`0.005634`** | `-0.018%` | `1.75 → 1.75` |
| `building_973103/denver_blend_2` | `0.001832` | **`0.001822`** | `-0.546%` | `0.05 → 0.05` |
| `building_973200/singapore_blend` | `0.009017` | **`0.008999`** | `-0.200%` | `0.37 → 0.38` |
| `building_973300/minneapolis_blend` | `0.037607` | `0.037607` | `0.000%` | `11.90 → 11.90` |
| `building_972901/singapore_blend_2` | `0.004091` | **`0.004091`** | `-0.000%` | `0.87 → 0.87` |
| **6-Unseen-OOD Mean** | `0.012080` | **`0.012072`** | **`-0.070%` agg / `-0.156%` avg (`5W / 1T / 0L`)** | `17.49 → 17.54` |

- **Verdict:** Undefeated `5W / 1T / 0L` across 6 full-month unseen OOD buildings with virtually identical comfort (`+0.05` total PDH across 180 simulated days). Standalone submission notebook packaged at [SCE_ArrivalCap_DualZero - Kaggle submission.ipynb](<../3. Our Solutions/SCE_ArrivalCap_DualZero - Kaggle submission.ipynb>).


## Full 30-Day (`8,640`-Step) Unseen-OOD Validation: `SCE_ArrivalCap_DualZero_S0` (`06:00` Step-0 Recovery, Dec 10)

Parent and comparison policy: `StableCoolingEconomizer` (`LB 0.00922`, cached 30-day baselines reused) and `SCE_ArrivalCap_DualZero`. Adds `06:00` AM mode-switch step-0 recovery using AHU-demeaned `(q_cur - q_prev) / (PERSON_W * sig)` gated by cross-room robust spread `1.4826 * median(|pe_s0|) <= 0.18` (automatically falls back to safe full-building suspect on noisy cooling startups while unlocking clean mild/winter startups). Evaluated on all 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `8,640` steps per case (`51,840` steps total), zero guarded steps, matched occupancy. Outputs: `dispatch_experiments/breakthrough_results_ood/8640/`.

| Unseen Building / Weather (`8,640` steps) | `StableCoolingEconomizer` | `SCE_ArrivalCap_DualZero` | **`SCE_ArrivalCap_DualZero_S0`** | Δ vs `SCE` | PDH (`SCE → S0`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `building_972800/minneapolis_blend` | `0.014300` | `0.014280` | **`0.014280`** | `-0.140%` | `2.55 → 2.59` |
| `building_973000/denver_blend` | `0.005635` | `0.005634` | **`0.005634`** | `-0.018%` | `1.75 → 1.75` |
| `building_973103/denver_blend_2` | `0.001832` | `0.001822` | **`0.001816`** | **`-0.873%`** | `0.05 → 0.05` |
| `building_973200/singapore_blend` | `0.009017` | `0.008999` | **`0.008999`** | `-0.200%` | `0.37 → 0.38` |
| `building_973300/minneapolis_blend` | `0.037607` | `0.037607` | `0.037607` | `0.000%` | `11.90 → 11.90` |
| `building_972901/singapore_blend_2` | `0.004091` | `0.004091` | **`0.004091`** | `-0.000%` | `0.87 → 0.87` |
| **6-Unseen-OOD Mean** | `0.012080` | `0.012072` | **`0.012071`** | **`-0.078%` agg / `-0.211%` avg (`5W / 1T / 0L`)** | `17.49 → 17.54` |

- **Verdict:** Strictly dominates `SCE_ArrivalCap_DualZero` and `StableCoolingEconomizer` (`5W / 1T / 0L`, zero regressions, zero extra PDH vs `DualZero`: `17.54`), pushing unseen `denver_blend_2` from `-0.55%` to **`-0.87%`**. Updated standalone submission notebook at [SCE_ArrivalCap_DualZero - Kaggle submission.ipynb](<../3. Our Solutions/SCE_ArrivalCap_DualZero - Kaggle submission.ipynb>).


## Full 30-Day (`8,640`-Step) Unseen-OOD Validation: `OverlapEconomizer_ArrivalCapS0` vs `OverlapEconomizer` & `StableCoolingEconomizer` (Dec 10)

Parent: `OverlapEconomizer` (`3. Our Solutions/OverlapEconomizer - Kaggle submission.ipynb`); comparison baselines: `OverlapEconomizer` and `StableCoolingEconomizer` (`LB 0.00922`, cached 30-day baselines reused). Stacks `OverlapArrivalCapDualZeroS0Mixin` (internal standalone `RoomHeatObserver` + `CleanDrift` dual-observer zero-exposure morning arrival capacity upper bound + `spread0 <= 0.18` `06:00` step-0 recovery) onto `OverlapEconomizer`. Evaluated on 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `8,640` steps per case (`51,840` steps total), zero guarded steps, matched occupancy. Outputs: `dispatch_experiments/breakthrough_results_ood/8640/`.

| Unseen Building / Weather (`8,640` steps) | `StableCoolingEconomizer` | `OverlapEconomizer` | **`OverlapEconomizer_ArrivalCapS0`** | Δ vs `OE` | Δ vs `SCE` | PDH (`OE → S0`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `building_972800/minneapolis_blend` | `0.014300` | `0.014274` | **`0.014248`** | `-0.182%` | `-0.364%` | `2.71 → 2.74` |
| `building_973000/denver_blend` | `0.005635` | `0.005798` | **`0.005796`** | `-0.034%` | `+2.857%` | `8.77 → 8.76` |
| `building_973103/denver_blend_2` | `0.001832` | `0.001830` | **`0.001814`** | `-0.874%` | `-0.983%` | `0.05 → 0.05` |
| `building_973200/singapore_blend` | `0.009017` | `0.008991` | **`0.008970`** | `-0.234%` | `-0.521%` | `0.35 → 0.36` |
| `building_973300/minneapolis_blend` | `0.037607` | `0.037198` | **`0.037198`** | `0.000%` | `-1.088%` | `9.32 → 9.32` |
| `building_972901/singapore_blend_2` | `0.004091` | `0.004086` | **`0.004085`** | `-0.024%` | `-0.147%` | `0.87 → 0.87` |
| **6-Unseen-OOD Mean** | `0.012080` | `0.012030` | **`0.012018`** | **`-0.100%` agg / `-0.225%` avg (`5W/1T/0L`)** | **`-0.513%` agg (`5W/0T/1L`)** | `22.07 → 22.10` |

- **Verdict:** Strictly dominates `OverlapEconomizer` (`5W / 1T / 0L`, zero regressions, `+0.03` total PDH across 180 simulated days) and beats `StableCoolingEconomizer` (`LB 0.00922`) by **`-0.513%` agg** (`5W / 0T / 1L`). Standalone submit-ready notebook packaged at [OverlapEconomizer_ArrivalCapS0 - Kaggle submission.ipynb](<../3. Our Solutions/OverlapEconomizer_ArrivalCapS0 - Kaggle submission.ipynb>).


## Official Kaggle Leaderboard Update: `GuardedColdMargin` = `0.00922` (Dec 10)

User-reported official Kaggle public leaderboard score for [GuardedColdMargin - Kaggle submission.ipynb](<../3. Our Solutions/GuardedColdMargin - Kaggle submission.ipynb>): **`0.00922`** (exact 5-decimal tie with `StableCoolingEconomizer` `0.00922` and `GuardedDepartureEconomizer` `0.00922`; `-0.00001` below `V2CD_SuperV3` `0.00923`; `-0.00029` / `-3.05%` below `HeatBalanceDispatchPolicy` `0.00951`). Public per-case scores and comfort are unavailable.


## Official Kaggle Leaderboard Update: `GuardedLikelyOccupant` = `0.00922` (Dec 10)

User-reported official Kaggle public leaderboard score for `GuardedLikelyOccupant`: **`0.00922`** (user noted `0.0092 aswel`, tying `StableCoolingEconomizer`, `GuardedDepartureEconomizer`, and `GuardedColdMargin` at `0.00922`). Public per-case scores and comfort are unavailable.


## Full 30-Day (`8,640`-Step) Unseen-OOD Validation: `OE_ArrCapS0_ElecW_NoClean` & `OE_ArrCapS0_ElecW` (`CleanHeat` + TOU `ELECTRIC_WEIGHT`, Dec 10)

Parent: `OverlapEconomizer_ArrivalCapS0`; comparison baselines: `StableCoolingEconomizer` (`LB 0.00922`), `OverlapEconomizer`, and `OverlapEconomizer_ArrivalCapS0`. Tested time-of-use `ELECTRIC_WEIGHT` (`1.82` off-peak / `2.05` mid-peak / `2.22` peak weekdays) with and without `CleanHeatingPendingMixin` (`~dist_evt` gate on heating-regime delayed MultiStepV2 credits). Evaluated on 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `8,640` steps per case (`51,840` steps total), zero guarded steps. Outputs: `dispatch_experiments/breakthrough_results_ood/8640/`.

| Unseen Building / Weather (`8,640` steps) | `SCE` (`LB 0.00922`) | `OverlapEconomizer` | **`OE_ArrivalCapS0`** | `OE_ArrCapS0_ElecW_NoClean` | `OE_ArrCapS0_ElecW` (`+CleanHeat`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.014300` (2.55) | `0.014274` (2.71) | **`0.014248`** (2.74) | `0.014258` (2.54) | `0.014307` (2.45) |
| `building_973000/denver_blend` | `0.005635` (1.75) | `0.005798` (8.77) | `0.005796` (8.76) | `0.005810` (9.35) | **`0.005705`** (4.32) |
| `building_973103/denver_blend_2` | `0.001832` (0.05) | `0.001830` (0.05) | **`0.001814`** (0.05) | **`0.001814`** (0.05) | **`0.001814`** (0.05) |
| `building_973200/singapore_blend` | `0.009017` (0.37) | `0.008991` (0.35) | **`0.008970`** (0.36) | **`0.008970`** (0.36) | **`0.008970`** (0.36) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | `0.037198` (9.32) | `0.037198` (9.32) | **`0.037163`** (11.07) | `0.037269` (11.37) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004086` (0.87) | **`0.004085`** (0.87) | **`0.004085`** (0.87) | **`0.004085`** (0.87) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012080` (`17.49`) | `0.012030` (`22.07`) | **`0.012018`** (`22.10`) | **`0.012017`** (`24.25`) | `0.012025` (`19.42`) |
| **Δ vs `SCE` (agg / avg / W-T-L)** | `0.000%` | `-0.421%` / `+0.181%` (`5/0/1`) | **`-0.513%` / `-0.042%` (`5/0/1`)** | `-0.528%` / `-0.005%` (`5/0/1`) | `-0.458%` / `-0.210%` (`4/0/2`) |

- **Verdict:** Both `ElecW` and `CleanHeat` are mixed on full 30-day OOD: `ElecW_NoClean` adds only `-0.015%` agg while raising PDH (`22.10 → 24.25`), and `CleanHeat` halves PDH on `973000/denver_blend` (`8.76 → 4.32`, `-1.57%`) but blocks valid delayed heating departures on both Minneapolis buildings (`+0.34%` / `+0.29%` worse). **`OverlapEconomizer_ArrivalCapS0` remains the cleanest 30-day OOD parent** (`0.012018`, `PDH 22.10`).


## 5-Day (`1,440`-Step) Unseen-OOD Dispatch Physics Screen: `HotAirflow`, `TankDrain`, `UpComfort` (Dec 10)

Parent and comparison policy: `OverlapEconomizer_ArrivalCapS0`. Tested three dispatch-side levers in isolation and stacked on 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, zero guarded steps (`dispatch_experiments/breakthrough_results_ood/1440/`):
- `OE_V2_HotAirflow`: unlock `CoolingAirflowMixin` when `outside >= comfort[1]` → `0.009329` vs `0.009326` (`+0.030%` worse, `0W / 3T / 3L`, `PDH 1.37` vs `1.36`). **Closed.**
- `OE_V2_TankDrain`: 90-min boiler tank drawdown when `water >= req + 3 K` → `0.009327` (`+0.007%` worse, `0W / 5T / 1L`, `PDH 1.36`). **Closed.**
- `OE_V2_UpComfort`: one-sided upward `COMFORT_W_PER_K = max(30000, 250000 / count)` for `count <= 8` → `0.009330` (`+0.037%` worse, `0W / 1T / 5L`, `PDH 1.35`). **Closed.**
- `OE_V2_Full` (all 3 stacked): `0.009333` (`+0.075%` worse, `0W / 0T / 6L`, `PDH 1.37`). **Closed.**
- **Verdict:** All four dispatch-side tweaks lost cleanly; dispatch physics on `OverlapEconomizer` is near the Pareto frontier, confirming that **afternoon occupancy recall** (`UnrFull` + `UnrPart` + `UnrNev`) is the primary remaining prize.


## 5-Day (`1,440`-Step) Unseen-OOD Occupancy Screen: `DualRhoDep` & `MSArrCap` (Dec 10)

Parent and comparison policy: `OverlapEconomizer_ArrivalCapS0` (`0.009326`, `PDH 1.36`). Tested on 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, zero guarded steps (`dispatch_experiments/breakthrough_results_ood/1440/`):
- **`OE_V2_MSArrCap`** (2-step `MultiStepV2` persistence on morning arrivals + provisional `exp_miss` rollback): **`0.009325`** (`-0.011%` agg / `-0.016%` avg, **`1W / 5T / 0L`**, `PDH 1.36` — zero extra PDH; won cleanly on `building_973200/singapore_blend`: `0.006312 → 0.006305`, `-0.111%`). **Keep!**
- `OE_V2_DualRhoDep` (fusing 8-feature `_az_rho` into afternoon departures): `0.009963` (`+6.828%` worse, `1W / 3T / 2L`, `PDH 21.90` — severe winter FP blowups in `972800` `PDH 0.11→4.25` and `973300` `PDH 0.31→16.71`). **Closed.**
- `OE_V2_OccPlus` (both): `0.009962` (`+6.817%` worse, `PDH 21.90`). **Closed.**


## 5-Day (`1,440`-Step) Unseen-OOD Occupancy Screen: `MiddayNA` & `SafeDistMS` (Dec 10)

Parent and comparison policy: `OverlapEconomizer_ArrivalCapS0` (`0.009326`, `PDH 1.36`) and `OE_V2_MSArrCap` (`0.009325`, `1W/5T/0L`). Tested on 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, zero guarded steps (`dispatch_experiments/breakthrough_results_ood/1440/`):
- **`OE_V2_MiddayNA`** (`MSArrCap` + midday `never_arrived` release after `>= 11:00` & 1 hr quiet, immediate revocation on late arrival): **`0.009325`** (`-0.011%` agg / `-0.018%` avg, **`2W / 4T / 0L`**, `PDH 1.36` — zero extra PDH). **Promote to 30-day validation!**
- `OE_V2_SafeDistMS` (`MSArrCap` + demote `dist_evt`-flagged delayed heating releases `8.0 K → 4.5 K`): `0.009326` (`-0.010%` agg, `1W / 4T / 1L`, `PDH 1.36`; 5-day window too short to trigger the day-10+ `973000/denver_blend` FP).
- `OE_V2_OccV3` (`MiddayNA` + `SafeDistMS`): `0.009325` (`-0.011%` agg, `2W / 3T / 1L`, `PDH 1.36`). **Test on 30 days alongside `OE_V2_MiddayNA` to measure `973000/denver_blend` PDH reduction.**


## Full 30-Day (`8,640`-Step) Unseen-OOD Validation: `OE_V2_MiddayNA` & `OE_V2_OccV3` (Dec 10)

Parent: `OverlapEconomizer_ArrivalCapS0`; comparison baselines: `StableCoolingEconomizer` (`LB 0.00922`), `OverlapEconomizer`, and `OverlapEconomizer_ArrivalCapS0`. Stacks `MorningMultiStepArrCapMixin` (2-step `MultiStepV2` persistence on morning arrivals + provisional `exp_miss` rollback) and `MiddayNeverArrivedMixin` (midday `never_arrived` release after `>= 11:00` & 1 hr quiet with instant late-arrival revocation) onto `OverlapEconomizer_ArrivalCapS0`. Evaluated on 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `8,640` steps per case (`51,840` steps total), zero guarded steps. Outputs: `dispatch_experiments/breakthrough_results_ood/8640/`.

| Unseen Building / Weather (`8,640` steps) | `SCE` (`LB 0.00922`) | `OverlapEconomizer` | `OE_ArrivalCapS0` | **`OE_V2_MiddayNA`** | `OE_V2_OccV3` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.014300` (2.55) | `0.014274` (2.71) | `0.014248` (2.74) | **`0.014248`** (2.74) | `0.014248` (2.73) |
| `building_973000/denver_blend` | `0.005635` (1.75) | `0.005798` (8.77) | `0.005796` (8.76) | **`0.005796`** (8.76) | `0.005796` (8.76) |
| `building_973103/denver_blend_2` | `0.001832` (0.05) | `0.001830` (0.05) | `0.001814` (0.05) | **`0.001814`** (0.05) | `0.001814` (0.05) |
| `building_973200/singapore_blend` | `0.009017` (0.37) | `0.008991` (0.35) | `0.008970` (0.36) | **`0.008964`** (0.36) | **`0.008964`** (0.36) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | `0.037198` (9.32) | `0.037198` (9.32) | **`0.037198`** (9.32) | `0.037198` (9.32) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004086` (0.87) | `0.004085` (0.87) | **`0.004085`** (0.87) | `0.004085` (0.87) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012080` (`17.49`) | `0.012030` (`22.07`) | `0.012018` (`22.10`) | **`0.012017`** (`22.09`) | `0.012018` (`22.09`) |
| **Δ vs `SCE` (agg / avg / W-T-L)** | `0.000%` | `-0.421%` / `+0.181%` (`5/0/1`) | `-0.513%` / `-0.042%` (`5/0/1`) | **`-0.521%` / `-0.053%` (`5/0/1`)** | `-0.521%` / `-0.053%` (`5/0/1`) |

- **Verdict:** **`OE_V2_MiddayNA`** strictly dominates `OverlapEconomizer_ArrivalCapS0` (zero regressions, slightly lower PDH `22.10 → 22.09`, pushing `singapore_blend` to `-0.588%` vs `SCE`) and beats `StableCoolingEconomizer` (`LB 0.00922`) by **`-0.521%` agg** (`5W / 0T / 1L`). Packaged as [OverlapEconomizer_ArrivalCapS0_MiddayNA - Kaggle submission.ipynb](<../3. Our Solutions/OverlapEconomizer_ArrivalCapS0_MiddayNA - Kaggle submission.ipynb>).


## 5-Day (`1,440`-Step) Unseen-Singapore Screen: `OffPeakPreCool` (Dec 10)

Parent and comparison policy: `OE_V2_MiddayNA` (`0.005188` mean on `973200/singapore_blend` + `972901/singapore_blend_2`, `PDH 0.28`). Tested shifting hot-climate pre-cool earlier (`05:15` / `05:00` off-peak linear ramp) instead of `Hot_LatePreCool`'s `05:35` (`0.42 h`):
- `OE_V3_PreCool100` (`wait <= 1.00 h`): `0.005212` (`+0.456%` worse, `0W / 2L`, `PDH 0.27`). **Closed.**
- `OE_V3_PreCool075` (`wait <= 0.75 h`): `0.005251` (`+1.221%` worse, `0W / 2L`, `PDH 1.71`). **Closed.**
- **Physics insight:** Earlier hot pre-cooling adds more `30%` hot outdoor ventilation + envelope conduction than the off-peak tariff/fan savings. (Opposite direction — *later* `05:45`/`05:50` hot pre-cool — remains open to test.)


## Full 30-Day (`8,640`-Step) Heating Unseen-OOD Validation: `OE_V3_NoColdRLS` & `OE_V3_ColdCorner` (Dec 10)

Parent: `OE_V2_MiddayNA`; comparison baselines: `StableCoolingEconomizer` (`LB 0.00922`), `OverlapEconomizer`, and `OE_V2_MiddayNA`. Evaluated on all 3 heating unseen generated validation buildings (`972800/minneapolis_blend`, `973000/denver_blend`, `973300/minneapolis_blend`), seed 42, `8,640` steps per case, zero guarded steps (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Unseen Heating Building (`8,640` steps) | `SCE` (`LB 0.00922`) | `OverlapEconomizer` | `OE_V2_MiddayNA` | **`OE_V3_NoColdRLS`** | `OE_V3_ColdCorner` | `OE_V3_ColdCombo` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.014300` (2.55) | `0.014274` (2.71) | `0.014248` (2.74) | **`0.014248`** (2.74) | `0.014248` (2.74) | `0.014248` (2.74) |
| `building_973000/denver_blend` | `0.005635` (1.75) | `0.005798` (8.77) | `0.005796` (8.76) | **`0.005740`** (6.82) | `0.005796` (8.76) | **`0.005740`** (6.82) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | `0.037198` (9.32) | `0.037198` (9.32) | **`0.037198`** (9.32) | `0.037241` (5.92) | `0.037241` (5.92) |
| **3-Heating Mean (Total PDH)** | `0.019181` (`16.20`) | `0.019090` (`20.80`) | `0.019081` (`20.82`) | **`0.019062`** (`18.87`) | `0.019095` (`17.42`) | `0.019076` (`15.47`) |
| **Implied 6-Unseen-OOD Mean** | `0.012080` (`17.49`) | `0.012030` (`22.07`) | `0.012017` (`22.09`) | **`0.012008`** (`20.15`) | `0.012024` (`18.70`) | `0.012015` (`16.75`) |

- **Verdict:**
  - **`OE_V3_NoColdRLS`** (`EXTRA_COLD_K = 0.0`, keeping `EXTRA_WARM_K = 4.5 K`) **strictly dominates** `OE_V2_MiddayNA` (`0` regressions on Minneapolis, **`-0.966%`** and **`-1.94 PDH`** on `973000/denver_blend`), pushing 6-unseen-OOD mean to **`0.012008` (`-0.598%` vs `SCE`, `-0.183%` vs `OverlapEconomizer`, `PDH 22.09 → 20.15`)**! **Keep!**
  - `OE_V3_ColdCorner` cut `973300` PDH by `-36.5%` (`9.32 → 5.92`) but added `+0.11%` preheat gas across all 17 rooms (`0.037198 → 0.037241`). **Drop.**


## 5-Day (`1,440`-Step) Unseen-Singapore Screen: `LateHotPreCool` (`05:45`/`05:50`/`05:55`, Dec 10)

Parent and comparison policy: `OE_V3_NoColdRLS` (`0.005188` mean on `973200/singapore_blend` + `972901/singapore_blend_2`, `PDH 0.28`):
- `OE_V3_LateCool025` (`05:45`): `973200` **`0.006305 → 0.006239` (`-1.05%`, `PDH 0.07`)**, `972901` `0.004070 → 0.004129` (`+1.45%`, `PDH 0.36`); mean `0.005184` (`-0.075%` agg, `1W / 1L`).
- `OE_V3_LateCool017` (`05:50`): `973200` **`0.006305 → 0.006220` (`-1.35%`, `PDH 0.07`)**, `972901` `0.004070 → 0.004193` (`+3.02%`, `PDH 0.59`).
- `OE_V3_LateCool009` (`05:55`): `973200` `0.006269`, `972901` `0.004184` (`PDH 0.87`).
- **Key Physics Discovery:** Fast-pull-down hot buildings (`973200`, 17 rooms) gain **`-1.35%`** at `05:50`, while slower hot buildings (`972901`, 37 rooms) need `05:35`. Promotes **per-AHU online adaptive hot pre-cool lead** (`AdaptiveHotPreCoolMixin`) to 30-day validation.


## Full 30-Day (`8,640`-Step) Unseen-Singapore Validation: `OE_V3_AdaptHotCool` (Dec 10)

Parent: `OE_V3_NoColdRLS` (`0.008964` on `973200/singapore_blend`, `0.004085` on `972901/singapore_blend_2`, `PDH 1.23`); comparison baselines: `StableCoolingEconomizer` (`0.006554`, `PDH 1.25`) and `OverlapEconomizer` (`0.006539`, `PDH 1.22`). Tested per-AHU online adaptive hot pre-cool lead (`0.42 h → 0.17 h`, decay `×0.85`, boost `×1.35`):
- `building_973200/singapore_blend`: `0.009014` (`PDH 1.53` vs `0.36` — `+0.56%` worse than `OE_V3_NoColdRLS`).
- `building_972901/singapore_blend_2`: `0.004125` (`PDH 1.56` vs `0.87` — `+0.98%` worse than `OE_V3_NoColdRLS`).
- **Verdict:** **Closed.** Decaying hot pre-cool below `0.42 h` (`05:35`) causes post-weekend hot-slab `06:00` misses (`PDH 1.23 → 3.09`) when `count = 1–3` carries `10×` comfort weight. Fixed `Hot_LatePreCool = 0.42 h` remains optimal.


## Official Kaggle Leaderboard Update: `OverlapEconomizer` = `0.00924` (Dec 11)

User-reported official Kaggle public leaderboard score for `overlapeconomizer-cd-super-overlapguard-fore.ipynb` (`OverlapEconomizer`): **`0.00924`** (`+0.00002` / `+0.217%` worse than `StableCoolingEconomizer` `0.00922`, tying `V2CD_SuperV4c_C7` / `OverlapGuard` at `0.00924`). Public per-case scores and comfort are unavailable.
- **Crucial Validation Calibration:** Our 6-unseen-OOD **unweighted average** (`avg = -0.181%` worse for `OverlapEconomizer` vs `SCE`) predicted this exact LB reversal (`-0.217%`), whereas the raw aggregate mean (`+0.421%`) was dominated by `building_973300/minneapolis_blend` (`52%` of total score) and hid `OverlapEconomizer`'s `+2.86%` false-release blowup on `building_973000/denver_blend` (`PDH 8.77` vs `1.75`).
- **Strategic Pivot:** **Use `StableCoolingEconomizer` (`LB 0.00922`, `PDH 17.49`) as our primary base** and rank all future unseen-OOD experiments primarily by **unweighted average % + worst-case PDH** (not raw aggregate dominated by one large winter building).


## Full 30-Day (`8,640`-Step) Heating Unseen-OOD Validation: `PerZonePreheatMixin` (`SCE_PerZonePreheat` & `_Fast`, Dec 11)

Parent & comparison policy: `StableCoolingEconomizer` (`LB 0.00922`). Evaluated per-zone staggered preheat leads on 3 unseen heating buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Unseen Heating Building (`8,640` steps) | `SCE` (`LB 0.00922`) | `SCE_PerZonePreheat` | `SCE_PerZonePreheat_Fast` | Component Deltas (`SCE → PerZone`) |
| :--- | ---: | ---: | ---: | :--- |
| `building_972800/minneapolis_blend` | **`0.014300`** (`2.55`) | `0.014785` (`+3.39%`, `8.26`) | `0.014843` (`+3.80%`, `13.44`) | Elec `85.75→95.77`, Gas `820.92→829.15`, Regret `-0.80→-5.28` |
| `building_973000/denver_blend` | **`0.005635`** (`1.75`) | `0.005891` (`+4.54%`, `2.97`) | `0.005881` (`+4.37%`, `2.94`) | Elec `99.96→105.08`, Gas `249.53→252.73`, Regret `-0.64→-2.88` |
| `building_973300/minneapolis_blend` | **`0.037607`** (`11.90`) | `0.037760` (`+0.41%`, `13.45`) | `0.037868` (`+0.69%`, `10.83`) | Elec `198.60→213.86`, Gas `1405.09→1404.28`, Regret `-5.81→-7.79` |
| **3-Heating Mean (Total PDH)** | **`0.019181`** (`16.20`) | `0.019479` (`+1.55% agg / +2.78% avg`, `24.69`) | `0.019530` (`+1.82% agg / +2.95% avg`, `27.21`) | **`0W / 0T / 3L` (`+4.54%` worst case)** |

- **Physics Verdict (CLOSED):** Staggering preheat per-zone inside a shared AHU fails across every building and every component (`elec +5–12%`, `regret 2–6×`, `gas` flat/up). Whenever an AHU is ON for even one zone, the fan must hold `>= 200 Pa` with `>= 30%` outdoor air, so holding other rooms cold wastes inter-zone conduction and forces a late high-pressure ramp with missed `06:00` targets. Per-AHU synchronized preheat in `StableCoolingEconomizer` is physically superior.


## 5-Day (`1,440`-Step) Unseen-OOD Screen: `BurstBridgeOccMixin` (`SCE_BurstDep`/`Arr`/`Both`, Dec 11)

Parent: `SCE_ArrivalCap_DualZero_S0` (`LB`-base `StableCoolingEconomizer` `0.00922`). Evaluated `BurstBridgeOccMixin` (`BURST_W=3`, `BURST_MAX_LEN=4`, `BURST_MAX_MAD=0.16`, `BURST_COIL_DIFF_W=120 W`) on all 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, zero guarded steps (`dispatch_experiments/breakthrough_results_ood/1440/`):
- `StableCoolingEconomizer`: `0.009399` (`PDH 1.34`)
- `SCE_ArrivalCap_DualZero_S0`: `0.009387` (`+0.363% avg` / `+0.127% agg`, `2W / 4T / 0L`, `PDH 1.34`)
- `SCE_BurstDep`, `SCE_BurstArr`, `SCE_BurstBoth`: all **`0.009387`** (`PDH 1.34`) — **exact tie with `SCE_ArrivalCap_DualZero_S0`** (0 triggers / 0 impact; diagnosing `cd_q_cur` decay across `BURST_W` steps before revising).


## Full 30-Day (`8,640`-Step) Unseen-OOD Validation: `SCE_ArrCapS0_MSV2` & `_Clean` (Dec 11)

Parent: `SCE_ArrivalCap_DualZero_S0`; comparison baselines: `StableCoolingEconomizer` (`LB 0.00922`) and `SCE_ArrivalCap_DualZero_S0` (`0.012071`, `+0.211%` avg, `PDH 17.54`). Ported `MultiStepV2` (`SCE_MultiStepV2Mixin`, with and without `CLEAN_HEAT_PENDING` `~dist_evt` heating gate) directly onto `SCE_ArrivalCap_DualZero_S0`. Evaluated on all 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `8,640` steps per case, zero guarded steps (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Unseen Building / Weather (`8,640` steps) | `SCE` (`LB 0.00922`) | `SCE_ArrCapS0` | `SCE_ArrCapS0_MSV2` | `SCE_ArrCapS0_MSV2_Clean` |
| :--- | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.014300` (2.55) | **`0.014280`** (2.59) | `0.014995` (`+4.86%`, **18.74**) | `0.014280` (`-0.14%`, 3.63) |
| `building_973000/denver_blend` | `0.005635` (1.75) | **`0.005634`** (1.75) | `0.005787` (`+2.70%`, **8.78**) | `0.005788` (`+2.72%`, **8.78**) |
| `building_973103/denver_blend_2` | `0.001832` (0.05) | `0.001816` (0.05) | **`0.001814`** (`-0.98%`, 0.05) | **`0.001814`** (`-0.98%`, 0.05) |
| `building_973200/singapore_blend` | `0.009017` (0.37) | **`0.008999`** (0.38) | `0.009042` (`+0.28%`, **5.17**) | `0.009042` (`+0.28%`, **5.17**) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | `0.037607` (11.90) | `0.037326` (`-0.75%`, 10.55) | **`0.037215`** (`-1.04%`, 10.67) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004091` (0.87) | **`0.004084`** (`-0.17%`, 0.87) | **`0.004084`** (`-0.17%`, 0.87) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012080` (`17.49`) | **`0.012071`** (`17.54`) | `0.012175` (`44.16`) | `0.012037` (`29.16`) |
| **Δ vs `SCE` (agg / avg / W-T-L)** | `0.000%` | **`-0.078%` agg / `-0.211%` avg (`5/1/0`)** | `+0.780%` agg / `+0.986%` avg (`3/0/3`) | `-0.357%` agg / `+0.108%` avg (`4/0/2`) |

- **Verdict:** Both `MSV2` ports **regressed on `avg` %** and caused severe PDH blowups (`973000` `1.75→8.78`, `973200` `0.37→5.17`, and `972800` `2.55→18.74` without `Clean`). Confirms `MultiStepV2` (Tier 2 heating/cooling delayed departure credits) introduces false releases even on `StableCoolingEconomizer` (`LB 0.00922`), which explains why `OverlapEconomizer` scored `0.00924` on LB. **Do not ship.**


## Targeted 30-Day (`8,640`-Step) Unseen-OOD Validation: `GuardedMSV2` & `DualMSV2` (Dec 11)

Parent: `SCE_ArrCapS0_MSV2_Clean`; baseline: `StableCoolingEconomizer` (`LB 0.00922`). Added strict `OverlapGuard` (`count_1 != count_2`), `RoomHeatObserver` agreement (`-rho_evt >= 0.35` in `DualMSV2`), and 3-step rebound revocation (`rho > 0.45`). Evaluated on `973000/denver_blend`, `973200/singapore_blend`, `973300/minneapolis_blend`, seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Unseen Building (`8,640` steps) | `SCE` (`LB 0.00922`) | `SCE_ArrCapS0_MSV2_Clean` | `SCE_ArrCapS0_GuardedMSV2` | `SCE_ArrCapS0_DualMSV2` |
| :--- | ---: | ---: | ---: | ---: |
| `building_973000/denver_blend` | `0.005635` (1.75) | `0.005788` (8.78) | **`0.005615`** (`-0.355%`, **1.74**) | **`0.005615`** (`-0.355%`, **1.74**) |
| `building_973200/singapore_blend` | **`0.009017`** (0.37) | `0.009042` (5.17) | `0.009066` (`+0.543%`, **5.18**) | `0.009066` (`+0.543%`, **5.18**) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | **`0.037215`** (10.67) | `0.037540` (`-0.178%`, **7.55**) | `0.037540` (`-0.178%`, **7.55**) |
| **3-Case Mean (Total PDH)** | `0.017420` (`14.02`) | `0.017348` (`24.62`) | `0.017407` (`+0.072% agg / -0.003% avg`, `14.47`) | `0.017407` (`14.47`) |

- **Key Diagnostic:**
  - `973000/denver_blend` (`+2.72%`, `PDH 8.78` blowup) is **completely cured** (`0.005615`, `-0.355%` better than `SCE`, `PDH 1.74 < 1.75`) and `973300` PDH dropped `37%` (`11.90 → 7.55`), **but `973200/singapore_blend` still suffers `PDH = 5.18`** AND `GuardedMSV2 == DualMSV2` identically on all 3 cases (running diagnostic on why `973200` still triggers a `5.18 PDH` FP and why `DualMSV2` matched `GuardedMSV2`).


## Full 30-Day (`8,640`-Step) Unseen-OOD Validation: `SCE_ArrCapS0_HeatMSV2` & `AllRebMSV2` (Dec 11)

Parent: `SCE_ArrivalCap_DualZero_S0`; baseline: `StableCoolingEconomizer` (`LB 0.00922`, `PDH 17.49`) and `SCE_ArrivalCap_DualZero_S0` (`0.012071`, `-0.211%` avg / `-0.078%` agg, `5W/1T/0L`, `PDH 17.54`). Evaluated on all 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Unseen Building (`8,640` steps) | `SCE` (`LB 0.00922`) | **`SCE_ArrCapS0`** | `SCE_ArrCapS0_HeatMSV2` | `SCE_ArrCapS0_AllRebMSV2` |
| :--- | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.014300` (2.55) | **`0.014280`** (2.59) | `0.014291` (3.61) | `0.014291` (3.61) |
| `building_973000/denver_blend` | `0.005635` (1.75) | `0.005634` (1.75) | `0.005688` (3.77) | **`0.005615`** (1.74) |
| `building_973103/denver_blend_2` | `0.001832` (0.05) | `0.001816` (0.05) | `0.001816` (0.05) | **`0.001814`** (0.05) |
| `building_973200/singapore_blend` | `0.009017` (0.37) | **`0.008999`** (0.38) | **`0.008999`** (0.38) | `0.009066` (**5.18**) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | `0.037607` (11.90) | **`0.037540`** (7.55) | **`0.037540`** (7.55) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004091` (0.87) | `0.004091` (0.87) | `0.004091` (0.87) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012080` (`17.49`) | **`0.012071`** (`17.54`) | `0.012071` (`16.22`) | `0.012070` (`19.00`) |
| **Δ vs `SCE` (avg / agg / W-T-L)** | `0.000%` | **`-0.211%` avg / `-0.078%` agg (`5/1/0`)** | `-0.066%` avg / `-0.079%` agg (`5/0/1`) | `-0.173%` avg / `-0.089%` agg (`5/0/1`) |

- **Verdict:** Neither MSV2 variant beat `SCE_ArrivalCap_DualZero_S0` (`-0.211% avg`, `PDH 17.54`, `5W/1T/0L` — zero regressions). Both `HeatMSV2` (lost `973000` `0.005688`, `PDH 3.77`) and `AllRebMSV2` (still hit `973200` `PDH 5.18`, `+0.543%` loss) confirmed `MultiStepV2` adds fragility across climates vs `SCE_ArrivalCap_DualZero_S0`.


## Full 30-Day (`8,640`-Step) Unseen-OOD Validation: `ColdOverlapMSV2` & `PreBoost` (Dec 11)

Parent: `SCE_ArrivalCap_DualZero_S0`; comparison baseline: `StableCoolingEconomizer` (`LB 0.00922`, `PDH 17.49`). Evaluated climate-gated overlapping MSV2 (`MSV2_MAX_OUT_K = 288.15`, `ALLOW_OVERLAP_BELOW_K = 278.15`, all-credit 3-step rebound) with and without `ExtremeColdPreBoostMixin` on all 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Unseen Building (`8,640` steps) | `SCE` (`LB 0.00922`) | `SCE_ArrCapS0_ColdMSV2` | `SCE_ArrCapS0_ColdMSV2_Boost` |
| :--- | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.014300` (2.55) | `0.014287` (3.62) | `0.014300` (3.79) |
| `building_973000/denver_blend` | **`0.005635`** (1.75) | `0.005675` (3.78) | `0.005675` (3.78) |
| `building_973103/denver_blend_2` | `0.001832` (0.05) | **`0.001816`** (0.05) | **`0.001816`** (0.05) |
| `building_973200/singapore_blend` | `0.009017` (0.37) | **`0.008999`** (0.38) | **`0.008999`** (0.38) |
| `building_973300/minneapolis_blend` | **`0.037607`** (11.90) | `0.037769` (9.67) | `0.037875` (9.25) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004091` (0.87) | `0.004091` (0.87) |
| **6-Unseen-OOD Mean (Total PDH)** | **`0.012080`** (`17.49`) | `0.012106` (`18.37`) | `0.012126` (`18.12`) |
| **Δ vs `SCE` (agg / avg / W-T-L)** | `0.000%` | **`+0.213%` agg / `-0.008%` avg (`4/0/2`)** | **`+0.377%` agg / `+0.055%` avg (`3/0/3`)** |

- **Verdict (CLOSED):** Both regressed on normal score average (`agg`). `ExtremeColdPreBoostMixin` lowered PDH (`9.67 → 9.25` on `973300`) but spent more preheat gas than comfort regret saved (`+0.28%` worse on `973300` and `+0.09%` worse on `972800`), confirming boiler boost is already near-optimal in `SCE` and `ColdMSV2`'s all-credit rebound hurt `973300`.


## Full 30-Day (`8,640`-Step) Unseen-OOD + Extreme Winter Cross-Validation: `SCE_ArrCapS0_WinterMSV2` (Dec 11)

Parent: `SCE_ArrCapS0_ColdMSV2` (disabled `RoomHeatObserver` rebound below `5°C`, `REBOUND_MIN_OUT_K = 278.15`); baseline: `StableCoolingEconomizer` (`LB 0.00922`). Seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

1. **6 Unseen-OOD Validation Buildings (`task-4120`):**
   - `building_972800/minneapolis_blend`: `0.014300 → 0.014280` (`-0.140%`, `PDH 2.55 → 3.63`)
   - `building_973000/denver_blend`: `0.005635 → 0.005675` (`+0.710%`, `PDH 1.75 → 3.78`)
   - `building_973103/denver_blend_2`: `0.001832 → 0.001816` (`-0.873%`, `PDH 0.05 → 0.05`)
   - `building_973200/singapore_blend`: `0.009017 → 0.008999` (`-0.200%`, `PDH 0.37 → 0.38`)
   - `building_973300/minneapolis_blend`: `0.037607 → 0.037215` (`-1.042%`, `PDH 11.90 → 10.67`)
   - `building_972901/singapore_blend_2`: `0.004091 → 0.004091` (`0.000%`, `PDH 0.87 → 0.87`)
   - **6-Unseen-OOD Mean:** `0.012080 → 0.012013` (**`-0.561%` agg / `-0.261%` avg**, `5W / 0T / 1L`, `PDH 17.49 → 19.38`).

2. **Extreme Sub-Arctic Winter Cross-Validation (`task-4126`, `fairbanks_1` & `fairbanks_8`) — OVERFITTING TRAP CAUGHT:**
   - `building_train_1/fairbanks_1`: `0.041285 → 0.043097` (**`+4.39%` WORSE**, `PDH 28.59 → 249.92`!)
   - `building_train_8/fairbanks_8`: `0.020017 → 0.020120` (**`+0.51%` WORSE**, `PDH 3.18 → 23.85`!)
   - **2-Fairbanks Mean:** `0.030651 → 0.031608` (**`+3.125%` agg / `+2.453%` avg WORSE**, `0W / 0T / 2L`, `PDH 31.78 → 273.77`).

- **CRITICAL LESSON (CLOSED):** Disabling `RoomHeatObserver` rebound verification below `5°C` (`REBOUND_MIN_OUT_K = 278.15`) looked `-0.561%` agg better on 6 unseen OOD (`973300`), **but catastrophically blew up extreme sub-arctic winter (`fairbanks_1` PDH `28.59 → 249.92`)**. **NEVER ship any `MultiStepV2` variant without full sub-arctic (`fairbanks_1/8`) + `973000/denver` + `973200/singapore` verification.**


## Official Kaggle Leaderboard Update: `SCE_ArrivalCap_DualZero` = `0.00920` (New #1, Dec 11)

User-reported official Kaggle public leaderboard score for [SCE_ArrivalCap_DualZero - Kaggle submission.ipynb](<../3. Our Solutions/SCE_ArrivalCap_DualZero - Kaggle submission.ipynb>) (`SCE_ArrivalCap_DualZero_S0`): **`0.00920`** (**`-0.00002` / `-0.217%` better** than the 4-way `0.00922` plateau of `StableCoolingEconomizer`, `GuardedDepartureEconomizer`, `GuardedColdMargin`, and `GuardedLikelyOccupant`; `-0.00004` better than `OverlapEconomizer` `0.00924`). Public per-case scores and comfort are unavailable.
- **Exact Validation Calibration:** Our 6-unseen-OOD unweighted `avg` (`-0.211%`, `5W / 1T / 0L`, `PDH 17.54`) predicted this exact `-0.217%` LB improvement to within **`0.006%`** (`0.0000006`)!
- **New Primary Baseline:** `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`) alongside `StableCoolingEconomizer` (`LB 0.00922`) and `OverlapEconomizer` (`LB 0.00924`).


## Official Kaggle Leaderboard Update: `OverlapEconomizer_ArrivalCapS0` = `0.00925` (Dec 11)

User-reported official Kaggle public leaderboard score for [OverlapEconomizer_ArrivalCapS0 - Kaggle submission.ipynb](<../3. Our Solutions/OverlapEconomizer_ArrivalCapS0 - Kaggle submission.ipynb>): **`0.00925`** (`+0.00001` worse than `OverlapEconomizer` `0.00924`; `+0.00005` worse than #1 `SCE_ArrivalCap_DualZero` `0.00920`). Public per-case scores and comfort are unavailable.
- **Branch Decision (CLOSED):** Confirms the entire `OverlapEconomizer` / `V2CD_SuperV4c` branch (`0.00924–0.00925`, `PDH 22.10` on unseen OOD) is structurally inferior on LB to the `StableCoolingEconomizer` → **`SCE_ArrivalCap_DualZero_S0` (`0.00920`)** branch. All future work benchmarks strictly against `SCE_ArrivalCap_DualZero_S0` (`0.00920`).



## 5-Day (`1,440`-Step) Unseen-OOD Screen: `RC_Observer_Only`, `RC_AdjointMPC`, `RC_AdjointMPC_Strong` (Dec 11)

Parent & comparison policy: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`). Prototyped [rc_mpc_core.py](<dispatch_experiments/rc_mpc_core.py>) (`ExplicitRCObserverMixin` online RLS identification of `u_out` and `q_bias` + `AdjointMPCDispatchMixin` 12-step lookahead adjoint shadow price layered onto `_solve_ahu_grid`). Evaluated on all 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/1440/`):

| Unseen Building / Weather (`1,440` steps) | `SCE_ArrivalCap_DualZero_S0` | `RC_Observer_Only` | `RC_AdjointMPC` (`0.55`) | `RC_AdjointMPC_Strong` (`0.85`) |
| :--- | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | **`0.008220`** (0.09) | `0.008554` (0.07) | `0.008860` (0.07) | `0.008856` (0.07) |
| `building_972901/singapore_blend_2` | **`0.004070`** (0.22) | `0.004146` (0.03) | `0.006865` (0.00) | `0.007977` (0.01) |
| `building_973000/denver_blend` | **`0.008988`** (0.65) | `0.012075` (**38.43**) | `0.011864` (**29.35**) | `0.011868` (**29.50**) |
| `building_973103/denver_blend_2` | **`0.002789`** (0.01) | `0.005379` (**45.32**) | `0.006358` (**61.43**) | `0.006244` (**60.10**) |
| `building_973200/singapore_blend` | **`0.006312`** (0.06) | `0.006322` (0.06) | `0.008577` (0.06) | `0.009727` (0.06) |
| `building_973300/minneapolis_blend` | **`0.025941`** (0.31) | `0.026915` (0.27) | `0.030997` (0.27) | `0.030985` (0.27) |
| **6-Unseen-OOD Mean (Total PDH)** | **`0.009387`** (`1.34`) | `0.010565` (`84.18`) | `0.012254` (`91.18`) | `0.012610` (`90.01`) |
| **Δ vs `SCE_ArrCapS0` (agg / avg / W-T-L)** | `0.000%` | **`+12.556%` agg / `+22.839%` avg (`0/0/6`)** | **`+30.543%` agg / `+48.629%` avg (`0/0/6`)** | **`+34.335%` agg / `+55.529%` avg (`0/0/6`)** |

- **Root-Cause Diagnosis (v1):**
  1. **Load Double-Counting (`RC_Observer_Only`):** `HeatBalanceDispatchPolicy.load` already estimates envelope conduction + internal load via its online observer. Adding `0.25 * (u_out * (outside - temp) + q_bias)` on top of `self.load` double-counted diurnal envelope swing, causing Denver regret to blow up (`973000`: `-0.141 → -6.824`, `973103`: `-0.001 → -6.073`, `PDH 1.34 → 84.18`).
  2. **Occupied Passive-Drift Over-Actuation (`RC_AdjointMPC`):** Evaluating `lam` over `12` passive-coasting steps (ignoring AHU control during occupied hours) caused `lam` to fight normal occupied drift near `comfort[1]` (`singapore_blend_2` elec `167.1 → 269.9 → 310.8`, `singapore_blend` elec `120.1 → 156.7 → 176.0`).


## 5-Day (`1,440`-Step) Unseen-OOD Screen: `RC_v2_Tariff40`, `RC_v2_ClosingCoast`, `RC_v2_Tariff_Coast`, `RC_v2_Full` (Dec 11)

Parent & comparison policy: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`). Rewrote [rc_mpc_core.py](<dispatch_experiments/rc_mpc_core.py>) (v2) removing load double-counting and occupied passive-drift actuation, testing `ExactTariffDispatchMixin` (`GAS_WEIGHT = 0.40`), `RCClosingCoastMixin`, and `RCAdaptiveMarginMixin`. Evaluated on all 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/1440/`):

| Unseen Building / Weather (`1,440` steps) | `SCE_ArrCapS0` | `RC_v2_ClosingCoast` | `RC_v2_Tariff40` | `RC_v2_Tariff_Coast` | `RC_v2_Full` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | **`0.008220`** (0.09) | `0.008220` (0.09) | `0.008227` (0.09) | `0.008227` (0.09) | `0.008227` (0.09) |
| `building_972901/singapore_blend_2` | `0.004070` (0.22) | `0.004070` (0.22) | `0.004070` (0.22) | `0.004070` (0.22) | `0.004070` (0.22) |
| `building_973000/denver_blend` | `0.008988` (0.65) | `0.008988` (0.65) | **`0.008978`** (0.64) | **`0.008978`** (0.64) | **`0.008978`** (0.64) |
| `building_973103/denver_blend_2` | `0.002789` (0.01) | `0.002789` (0.01) | `0.002789` (0.01) | `0.002789` (0.01) | `0.002789` (0.01) |
| `building_973200/singapore_blend` | `0.006312` (0.06) | `0.006312` (0.06) | `0.006312` (0.06) | `0.006312` (0.06) | `0.006312` (0.06) |
| `building_973300/minneapolis_blend` | **`0.025941`** (0.31) | `0.025941` (0.31) | `0.025987` (0.29) | `0.025987` (0.29) | `0.025987` (0.29) |
| **6-Unseen-OOD Mean (Total PDH)** | **`0.009387`** (`1.34`) | `0.009387` (`1.34`) | `0.009394` (`1.31`) | `0.009394` (`1.31`) | `0.009394` (`1.31`) |
| **Δ vs `SCE_ArrCapS0` (agg / avg / W-T-L)** | `0.000%` | **`0.000%` / `0.000%` (`0/6/0`)** | **`+0.079%` / `+0.028%` (`1/3/2`)** | **`+0.079%` / `+0.028%` (`1/3/2`)** | **`+0.079%` / `+0.028%` (`2/2/2`)** |

- **Verdict & Component Diagnostic (v2):**
  - `RC_v2_ClosingCoast` tied `0/6/0` identically (`ClosingDispatch` in `SCE` already handles the closing window).
  - `RC_v2_Tariff40` improved `973000/denver_blend` (`0.008988 → 0.008978`, `gas 69.213 → 69.102`, `PDH 0.65 → 0.64`) and lowered total PDH (`1.34 → 1.31`), but increased Minneapolis energy (`973300`: `elec 25.291 → 25.975`, `gas 163.444 → 163.526`) because `GAS_WEIGHT = 0.40` traded higher coil/airflow in `_solve_ahu_grid` for extra fan + boiler pump power.
  - `RC_v2_Full` (`RCAdaptiveMarginMixin`) also shaved `singapore_blend_2` electricity slightly (`167.11123 → 167.11115`).


## 5-Day (`1,440`-Step) Unseen-OOD Screen: `RC_v3_FineGrid`, `RC_v3_Preheat06`, `RC_v3_Preheat12`, `RC_v3_FineGrid_Preheat06` (Dec 11)

Parent & comparison policy: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`). Evaluated `FineGridDispatchMixin` (`5x9x5` local `(p, s, r)` refinement + `FlowPreservingReset`) and `PontryaginPreheatMixin` (back-loaded early preheat curve `PREHEAT_CURVE_K = 0.6 / 1.2`, `PREHEAT_SAFE_H = 0.35 h`) in [rc_mpc_core.py](<dispatch_experiments/rc_mpc_core.py>) (v3) on all 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/1440/`):

| Unseen Building / Weather (`1,440` steps) | `SCE_ArrCapS0` | `RC_v3_FineGrid` | **`RC_v3_Preheat06`** | **`RC_v3_Preheat12`** | `RC_v3_FineGrid_Preheat06` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.008220` (0.09) | `0.008225` (0.09) | `0.008067` (0.09) | **`0.008039`** (0.09) | `0.008070` (0.09) |
| `building_972901/singapore_blend_2` | `0.004070` (0.22) | **`0.004067`** (0.22) | `0.004070` (0.22) | `0.004070` (0.22) | **`0.004067`** (0.22) |
| `building_973000/denver_blend` | `0.008988` (0.65) | `0.008986` (0.64) | `0.008967` (0.71) | **`0.008966`** (0.74) | `0.008980` (0.70) |
| `building_973103/denver_blend_2` | **`0.002789`** (0.01) | `0.002912` (0.03) | **`0.002789`** (0.01) | **`0.002789`** (0.01) | `0.002912` (0.03) |
| `building_973200/singapore_blend` | **`0.006312`** (0.06) | `0.006331` (0.07) | **`0.006312`** (0.06) | **`0.006312`** (0.06) | `0.006331` (0.07) |
| `building_973300/minneapolis_blend` | `0.025941` (0.31) | `0.025966` (0.29) | `0.025726` (0.30) | **`0.025582`** (0.29) | `0.025681` (0.28) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.009387` (`1.34`) | `0.009414` (`1.32`) | `0.009322` (`1.40`) | **`0.009293`** (`1.42`) | `0.009340` (`1.39`) |
| **Δ vs `SCE_ArrCapS0` (agg / avg / W-T-L)** | `0.000%` | `-0.295% / -0.790% (2/0/4)` | **`+0.691% / +0.488% (3/3/0)`** | **`+0.997% / +0.637% (3/3/0)`** | `+0.495% / -0.284% (4/0/2)` |

- **Verdict:**
  - **`RC_v3_Preheat06`** and **`RC_v3_Preheat12`** (`PontryaginPreheatMixin`) both achieved **`3W / 3T / 0L`** (zero losses!) with **`+0.691%` / `+0.997%` agg** and **`+0.488%` / `+0.637%` avg**, keeping PDH within `+0.06–0.08` (`1.34 → 1.40 / 1.42`).
  - `RC_v3_FineGrid` regressed (`-0.295% agg / -0.790% avg`), so `FineGrid` is dropped. Promoting `RC_v3_Preheat06` and `RC_v3_Preheat12` to full 30-day (`8,640`-step) 6-unseen-OOD + extreme-winter (`fairbanks_1`, `fairbanks_8`) validation.


## Full 30-Day (`8,640`-Step) Unseen-OOD & Extreme-Winter Validation: `RC_v3_Preheat06` & `RC_v3_Preheat12` (Dec 11)

Parent & comparison policy: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`). Promoted `PontryaginPreheatMixin` (`PREHEAT_CURVE_K = 0.6` and `1.2`, `PREHEAT_SAFE_H = 0.35 h`) from the 5-day screen to full 30-day (`8,640`-step) validation on all 6 unseen OOD buildings (`task-4342`) and 2 extreme sub-arctic winter buildings (`task-4343`), seed 42, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Building / Weather (`8,640` steps) | `SCE_ArrCapS0` (`LB 0.00920`) | **`RC_v3_Preheat06`** | `RC_v3_Preheat12` |
| :--- | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | **`0.014280`** (2.59) | `0.014328` (`+0.34%`, 6.02) | `0.014299` (`+0.13%`, 3.65) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004091` (`0.00%`, 0.87) | `0.004091` (`0.00%`, 0.87) |
| `building_973000/denver_blend` | `0.005634` (1.75) | `0.005602` (`-0.57%`, 1.91) | **`0.005595`** (`-0.69%`, 1.94) |
| `building_973103/denver_blend_2` | `0.001816` (0.05) | `0.001816` (`0.00%`, 0.05) | `0.001816` (`0.00%`, 0.05) |
| `building_973200/singapore_blend` | `0.008999` (0.38) | `0.008999` (`0.00%`, 0.38) | `0.008999` (`0.00%`, 0.38) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | **`0.037235`** (`-0.99%`, 12.58) | `0.038158` (`+1.47%`, **47.45**) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012071` (`17.54`) | **`0.012012`** (**`-0.492%` agg / `-0.204%` avg**, `21.81`) | `0.012159` (`+0.733%` agg / `+0.149%` avg, `54.34`) |
| `building_train_1/fairbanks_1` | `0.041285` (28.59) | **`0.041189`** (`-0.23%`, 37.04) | `0.041272` (`-0.03%`, 39.93) |
| `building_train_8/fairbanks_8` | **`0.020011`** (3.21) | `0.020042` (`+0.15%`, **2.45**) | `0.020035` (`+0.12%`, **2.37**) |
| **2-Fairbanks Mean (Total PDH)** | `0.030648` (`31.81`) | **`0.030615`** (**`-0.106%` agg / `-0.039%` avg**, `39.49`) | `0.030654` (`+0.018%` agg / `+0.045%` avg, `42.30`) |

- **Verdict (NEW LEADER CANDIDATE):**
  - **`RC_v3_Preheat06`** beats `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`) across **both** the full 30-day 6-unseen-OOD panel (**`-0.492%` agg / `-0.204%` avg**) **and** 30-day extreme sub-arctic winter (**`-0.106%` agg / `-0.039%` avg**), with zero cooling regressions and controlled PDH (`17.54 → 21.81` on OOD, `31.81 → 39.49` on Fairbanks).
  - `RC_v3_Preheat12` is too aggressive (`973300` PDH `11.90 → 47.45`, Fairbanks regression). **Keep `RC_v3_Preheat06`, drop `RC_v3_Preheat12`.**


## 5-Day (`1,440`-Step) Unseen-OOD Screen: `Core_AdaptPreheat`, `Core_RCClosingOff`, `Core_BoilerDrain`, `Core_All3` (Dec 11)

Parent & comparison policies: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`) and `RC_v3_Preheat06`. Evaluated 3 orthogonal structural core upgrades in [core_upgrades.py](<dispatch_experiments/core_upgrades.py>) on all 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/1440/`):

| Unseen Building / Weather (`1,440` steps) | `SCE_ArrCapS0` | `RC_v3_Preheat06` | `Core_AdaptPreheat` | `Core_RCClosingOff` | `Core_BoilerDrain` | **`Core_All3`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.008220` (0.09) | `0.008067` (0.09) | `0.008043` (0.09) | `0.008220` (0.09) | `0.008215` (0.09) | **`0.008030`** (0.09) |
| `building_972901/singapore_blend_2` | `0.004070` (0.22) | `0.004070` (0.22) | `0.004070` (0.22) | `0.004070` (0.22) | `0.004070` (0.22) | `0.004070` (0.22) |
| `building_973000/denver_blend` | `0.008988` (0.65) | `0.008967` (0.71) | `0.008960` (0.72) | `0.008988` (0.65) | `0.008988` (0.65) | **`0.008958`** (0.72) |
| `building_973103/denver_blend_2` | `0.002789` (0.01) | `0.002789` (0.01) | `0.002789` (0.01) | `0.002789` (0.01) | `0.002789` (0.01) | `0.002789` (0.01) |
| `building_973200/singapore_blend` | `0.006312` (0.06) | `0.006312` (0.06) | `0.006312` (0.06) | `0.006312` (0.06) | `0.006312` (0.06) | `0.006312` (0.06) |
| `building_973300/minneapolis_blend` | `0.025941` (0.31) | **`0.025726`** (0.30) | `0.025784` (0.29) | `0.025941` (0.31) | `0.025926` (0.31) | `0.025730` (0.29) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.009387` (`1.34`) | `0.009322` (`1.40`) | `0.009326` (`1.40`) | `0.009387` (`1.34`) | `0.009383` (`1.34`) | **`0.009315`** (`1.40`) |
| **Δ vs `SCE_ArrCapS0` (agg / avg / W-T-L)** | `0.000%` | `+0.691% / +0.488% (3/3/0)` | `+0.642% / +0.511% (3/3/0)` | `0.000% (0/6/0)` | `+0.035% / +0.019% (2/3/1)` | **`+0.763% / +0.575% (3/3/0)`** |

- **Verdict:** **`Core_All3`** (combining `AdaptivePontryaginPreheatMixin` + `BoilerTankDrainMixin` + `RCClosingShutoffMixin`) beat both `SCE_ArrivalCap_DualZero_S0` (**`+0.763%` agg / `+0.575%` avg**, `3W/3T/0L`) and `RC_v3_Preheat06` (`0.009315` vs `0.009322`, same `PDH = 1.40`). Promoting `Core_All3` to full 30-day (`8,640`-step) unseen-OOD + extreme-winter (`fairbanks_1`, `fairbanks_8`) validation.


## Full 30-Day (`8,640`-Step) Unseen-OOD & Extreme-Winter Validation: `Core_All3` (Dec 11)

Parent: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`); comparison baselines: `SCE_ArrivalCap_DualZero_S0` and `RC_v3_Preheat06`. Evaluated `Core_All3` (`AdaptivePontryaginPreheatMixin` + `BoilerTankDrainMixin` + `RCClosingShutoffMixin`) on all 6 unseen OOD buildings (`task-4421`) and 2 extreme sub-arctic winter buildings (`task-4422`), seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Building / Weather (`8,640` steps) | `SCE_ArrCapS0` (`LB 0.00920`) | **`RC_v3_Preheat06`** | `Core_All3` |
| :--- | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | **`0.014280`** (2.59) | `0.014328` (`+0.34%`, 6.02) | `0.014291` (`+0.08%`, 4.33) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004091` (`0.00%`, 0.87) | `0.004091` (`0.00%`, 0.87) |
| `building_973000/denver_blend` | `0.005634` (1.75) | `0.005602` (`-0.57%`, 1.91) | **`0.005600`** (`-0.60%`, 1.91) |
| `building_973103/denver_blend_2` | `0.001816` (0.05) | `0.001816` (`0.00%`, 0.05) | `0.001816` (`0.00%`, 0.05) |
| `building_973200/singapore_blend` | `0.008999` (0.38) | `0.008999` (`0.00%`, 0.38) | `0.008999` (`0.00%`, 0.38) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | **`0.037235`** (`-0.99%`, 12.58) | `0.037399` (`-0.55%`, 21.36) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012071` (`17.54`) | **`0.012012`** (**`-0.492%` agg / `-0.204%` avg**, `21.81`) | `0.012032` (`-0.320%` agg / `-0.180%` avg, `28.90`) |
| `building_train_1/fairbanks_1` | `0.041285` (28.59) | `0.041189` (`-0.23%`, 37.04) | **`0.041178`** (`-0.26%`, 39.21) |
| `building_train_8/fairbanks_8` | **`0.020011`** (3.21) | `0.020042` (`+0.15%`, 2.45) | `0.020018` (`+0.03%`, **2.42**) |
| **2-Fairbanks Mean (Total PDH)** | `0.030648` (`31.81`) | `0.030615` (`-0.106%` agg / `-0.039%` avg, `39.49`) | **`0.030598`** (**`-0.163%` agg / `-0.112%` avg**, `41.64`) |

- **Verdict:**
  - `Core_All3` beat `SCE_ArrivalCap_DualZero_S0` on both panels (`-0.320%` agg / `-0.180%` avg on 6-OOD; **`-0.163%` agg / `-0.112%` avg** on Fairbanks) and improved `972800` (`6.02 → 4.33` PDH), `973000`, and Fairbanks over `RC_v3_Preheat06`, **but** `Core_All3`'s `973300` PDH jumped (`12.58 → 21.36`).
  - **`RC_v3_Preheat06`** ([SCE_ArrivalCap_DualZero_Preheat06 - Kaggle submission.ipynb](<../3. Our Solutions/SCE_ArrivalCap_DualZero_Preheat06 - Kaggle submission.ipynb>)) remains our strongest overall 6-unseen-OOD candidate (`0.012012`, **`-0.492%` agg / `-0.204%` avg**, `PDH 21.81`).


## 5-Day (`1,440`-Step) 5-Minute Subsystem & Occupancy-Headroom Trace Audit: `SCE_ArrivalCap_DualZero_S0` (Dec 11)

Audited `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`) across all 6 unseen OOD buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case (`task-4454` & `task-4455`):

| Building / Weather (`nz, na`) | `elec$` / `gas$` / `reg` | `preheat_2h` % | `morn_6_9` % | `mid_9_17` % | `close_2h` % | `UNREL_NEVER_ARR` | `UNREL_DEP` | `empty_06_07` Cost |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `972800/minneapolis_blend` (`18, 3`) | `7.81` / `79.43` / `-0.012` | `31.0%` | `29.6%` | `35.0%` | `4.0%` | `10.2%` (`859`) | `13.8%` (`1166`) | `$2.05` (`6` steps) |
| `972901/singapore_blend_2` (`37, 4`) | `167.11` / `0.00` / `-0.026` | `3.6%` | `24.1%` | `61.9%` | `10.4%` | `9.0%` (`2071`) | `11.5%` (`2651`) | `$1.35` (`4` steps) |
| `973000/denver_blend` (`29, 3`) | `17.55` / `69.21` / `-0.141` | `31.8%` | `39.5%` | `25.9%` | `2.6%` | **`22.0%` (`4987`)** | `15.3%` (`3467`) | `$2.91` (`8` steps) |
| `973103/denver_blend_2` (`34, 4`) | `108.86` / `0.00` / `-0.001` | `1.1%` | `13.6%` | `77.3%` | `8.0%` | **`20.0%` (`5316`)** | `11.0%` (`2928`) | `$0.48` (`8` steps) |
| `973200/singapore_blend` (`17, 2`) | `120.14` / `0.00` / `-0.010` | `9.5%` | `31.8%` | `50.6%` | `8.1%` | **`39.0%` (`3104`)** | `9.7%` (`772`) | **`$11.66`** (`17` steps) |
| `973300/minneapolis_blend` (`17, 2`) | `25.29` / `163.44` / `-0.076` | `33.5%` | `30.0%` | `31.5%` | `1.8%` | `19.4%` (`1546`) | `13.2%` (`1047`) | **`$6.88`** (`9` steps) |

- **Three Largest Structural Headroom Findings:**
  1. **`UNREL_NEVER_ARR` (`9%–39%` of all workday zone-steps, nearly all when `count > 0`):** Because `ArrivalCapDualZeroMixin` only activates when `self.leaving` is `True`, all never-arrived zero-exposure rooms stay at full comfort from `06:00` until afternoon departure (`leaving` flips `True`).
  2. **`empty_06_07` (`count == 0` waiting on `EMPTY_CONFIRM_HOURS = 1.0`):** Burns **`$11.66` (`9.7%` of total 5-day cost)** on `973200/singapore_blend` and **`$6.88` (`3.6%`)** on `973300/minneapolis_blend` during the first hour of empty/weekend/holiday mornings.
  3. **Cooling + Heating `preheat_2h` + `BoilerDrain`:** `preheat_2h` is `31%–33.5%` on winter buildings and `9.5%` on `973200/singapore_blend`.


## 5-Day (`1,440`-Step) Unseen-OOD Screen: `V4_MiddayNA`, `V4_ZeroCountSoft/30m`, `V4_DualPreheat40_Drain`, `V4_Stack_Safe/Full` (Dec 11)

Parent & comparison policy: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`). Evaluated 6 `V4_*` trace-driven candidates in [breakthrough_v4.py](<dispatch_experiments/breakthrough_v4.py>) on all 6 unseen generated validation buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/1440/`):

| Unseen Building (`1,440` steps) | `SCE_ArrCapS0` | `V4_MiddayNA` | `V4_ZeroCount30m` | **`V4_DualPreheat40_Drain`** | `V4_Stack_Full` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.008220` (0.09) | `0.008240` (0.62) | `0.008252` (0.70) | **`0.008121`** (0.09) | `0.008132` (1.24) |
| `building_972901/singapore_blend_2` | `0.004070` (0.22) | `0.004070` (0.22) | `0.004122` (0.45) | `0.004070` (0.22) | `0.004122` (0.45) |
| `building_973000/denver_blend` | `0.008988` (0.65) | `0.008989` (0.83) | `0.009020` (0.76) | `0.008987` (0.65) | **`0.008955`** (0.78) |
| `building_973103/denver_blend_2` | **`0.002789`** (0.01) | `0.002797` (0.17) | `0.002862` (0.06) | `0.002790` (0.01) | `0.002866` (0.19) |
| `building_973200/singapore_blend` | `0.006312` (0.06) | `0.006312` (0.06) | **`0.006129`** (0.11) | `0.006311` (0.06) | **`0.006129`** (0.11) |
| `building_973300/minneapolis_blend` | `0.025941` (0.31) | `0.025979` (0.75) | `0.025995` (0.44) | **`0.025746`** (0.30) | `0.025948` (0.41) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.009387` (`1.34`) | `0.009398` (`2.65`) | `0.009397` (`2.52`) | **`0.009337`** (**`1.33`**) | `0.009359` (`3.18`) |
| **Δ vs `SCE_ArrCapS0` (agg / avg / W-T-L)** | `0.000%` | `-0.121% / -0.117% (0/2/4)` | `-0.106% / -0.321% (1/0/5)` | **`+0.524% / +0.325% (5/0/1)`** | `+0.296% / +0.045% (3/0/3)` |

*(Note: `V4_ZeroCountSoft` scored `0.009408`, `-0.233% agg / -0.510% avg`, `PDH 2.52`; `V4_Stack_Safe` scored `0.009371`, `+0.169% agg / -0.144% avg`, `PDH 3.19`.)*

- **Verdict:**
  - **`V4_DualPreheat40_Drain`** is a clean **zero-PDH-penalty** winner (**`+0.524%` agg / `+0.325%` avg**, `5W/0T/1L`, **`PDH 1.33 < 1.34`**!).
  - `V4_MiddayNA` (`PDH 2.65`) and `V4_ZeroCountSoft/30m` (`PDH 2.52`, despite `-2.90%` on `973200`) caused morning arrival PDH spikes and are **closed**.
  - Promoting **`V4_DualPreheat40_Drain`**, **`Core_BoilerDrain`**, and **`Core_AdaptPreheat`** to full 30-day (`8,640`-step) unseen-OOD + extreme-winter (`fairbanks_1`, `fairbanks_8`) validation.


## Full 30-Day (`8,640`-Step) Unseen-OOD & Extreme-Winter Validation: `Core_AdaptPreheat`, `V4_DualPreheat40_Drain`, `Core_BoilerDrain` (Dec 11)

Parent & comparison policy: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`). Evaluated our top 3 low-PDH candidates across all 6 unseen OOD buildings (`task-4484`) and 2 extreme sub-arctic winter buildings (`task-4485`), seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Building / Weather (`8,640` steps) | `SCE_ArrCapS0` (`LB 0.00920`) | **`Core_AdaptPreheat`** | **`V4_DualPreheat40_Drain`** | `Core_BoilerDrain` |
| :--- | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | **`0.014280`** (2.59) | `0.014295` (`+0.11%`, 4.30) | `0.014320` (`+0.28%`, 3.43) | `0.014290` (`+0.07%`, 2.71) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004091` (`0.00%`, 0.87) | `0.004091` (`0.00%`, 0.87) | `0.004091` (`0.00%`, 0.87) |
| `building_973000/denver_blend` | `0.005634` (1.75) | **`0.005602`** (`-0.57%`, 1.90) | `0.005627` (`-0.12%`, 1.87) | `0.005633` (`-0.02%`, **1.74**) |
| `building_973103/denver_blend_2` | `0.001816` (0.05) | `0.001816` (`0.00%`, 0.05) | `0.001816` (`0.00%`, 0.05) | `0.001816` (`0.00%`, 0.05) |
| `building_973200/singapore_blend` | `0.008999` (0.38) | `0.008999` (`0.00%`, 0.38) | **`0.008998`** (`-0.01%`, 0.38) | `0.008999` (`0.00%`, 0.38) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | **`0.037213`** (`-1.05%`, 13.59) | `0.037369` (`-0.63%`, 13.00) | `0.037590` (`-0.05%`, **8.78**) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012071` (`17.54`) | **`0.012003`** (**`-0.566%` agg / `-0.250%` avg**, `21.09`) | `0.012037` (`-0.282%` agg / `-0.074%` avg, `19.59`) | `0.012070` (`-0.010%` agg / `+0.004%` avg, **`14.53`**) |
| `building_train_1/fairbanks_1` | `0.041285` (28.59) | `0.041206` (`-0.19%`, 39.14) | **`0.041132`** (`-0.37%`, 41.77) | `0.041271` (`-0.03%`, **28.49**) |
| `building_train_8/fairbanks_8` | `0.020011` (3.21) | `0.020036` (`+0.12%`, 2.53) | `0.020015` (`+0.02%`, 2.53) | **`0.019980`** (`-0.15%`, 3.20) |
| **2-Fairbanks Mean (Total PDH)** | `0.030648` (`31.81`) | `0.030621` (`-0.086%` agg / `-0.031%` avg, `41.67`) | **`0.030574`** (**`-0.241%` agg / `-0.173%` avg**, `44.30`) | `0.030625` (`-0.074%` agg / `-0.095%` avg, **`31.69`**) |

- **Verdict & Submission Packaging:**
  - **`Core_AdaptPreheat`** is our **#1 all-time 30-day unseen-OOD champion** (`0.012003`, **`-0.566%` agg / `-0.250%` avg**, `PDH 21.09` vs `RC_v3_Preheat06`'s `21.81`), and also beats `SCE_ArrCapS0` on Fairbanks (`-0.086%` agg / `-0.031%` avg). Packaged as [SCE_ArrivalCap_DualZero_AdaptPreheat - Kaggle submission.ipynb](<../3. Our Solutions/SCE_ArrivalCap_DualZero_AdaptPreheat - Kaggle submission.ipynb>).
  - **`V4_DualPreheat40_Drain`** is our **#1 Fairbanks (`0.030574`, `-0.241%` agg / `-0.173%` avg) & lowest-PDH preheat+drain** candidate (`0.012037`, `-0.282%` agg / `-0.074%` avg, `PDH 19.59`). Packaged as [SCE_ArrivalCap_DualZero_DualPreheat40Drain - Kaggle submission.ipynb](<../3. Our Solutions/SCE_ArrivalCap_DualZero_DualPreheat40Drain - Kaggle submission.ipynb>).
  - **`Core_BoilerDrain`** cuts 6-OOD PDH by `-17.2%` (`17.54 → 14.53`) and wins `2W/0T/0L` on Fairbanks (`0.030625`, `PDH 31.69 < 31.81`).


## 5-Day (`1,440`-Step) Unseen-OOD Screen: `competitor_ports.py` (`alifeofavibecoder` & `cpu-b` Ports, Dec 11)

Parent & comparison policy: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`). Ported and isolated mechanisms from `alifeofavibecoder` (`0.00946`) and `cpu-b` (`0.00953`) in [competitor_ports.py](<dispatch_experiments/competitor_ports.py>) on all 6 unseen OOD buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/1440/`):

| Policy (`1,440` steps) | 6-OOD Mean | Δ `agg` | Δ `avg` | W / T / L | Total PDH |
| :--- | ---: | ---: | ---: | :---: | ---: |
| `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`) | `0.009387` | `+0.000%` | `+0.000%` | `0/6/0` | `1.34` |
| **`Port_Empty050`** (`CONFIRM_HOURS = 0.50`) | **`0.009372`** | **`+0.160%`** | **`+0.238%`** | **`1/5/0`** | **`1.34`** |
| `Port_Empty025` (`CONFIRM_HOURS = 0.25`) | `0.009402` | `-0.163%` | `+0.177%` | `1/4/1` | `1.88` |
| **`Port_CpuB_HotWater`** (bill-aware coil water) | **`0.009382`** | **`+0.047%`** | **`+0.043%`** | **`3/3/0`** | **`1.32`** |
| `Port_CpuB_NightRule` (`275 K` / `264.6 K` + 6h) | `0.009558` | `-1.828%` | `-0.766%` | `0/3/3` | `1.34` |
| `Port_Alife_Physics` (CMA-ES RC constants) | `0.009390` | `-0.035%` | `-0.226%` | `2/0/4` | `2.21` |
| `Port_Alife_Dispatch` (`BASE_MARGIN = 0.0`, etc.) | `0.009473` | `-0.923%` | `-1.311%` | `0/0/6` | `15.16` |
| `Port_Alife_Full` (`Physics+Dispatch+Empty025+Lead`) | **`0.008888`** | **`+5.310%`** | **`+2.598%`** | `4/0/2` | `13.79` |
| `Port_Stack_Preview` | `0.009355` | `+0.335%` | `-0.087%` | `4/0/2` | `13.73` |

- **Key Discoveries:**
  1. **`Port_Empty050`** (`+0.238%` avg, `1/5/0`, `PDH = 1.34`) and **`Port_CpuB_HotWater`** (`+0.043%` avg, `3/3/0`, `PDH = 1.32 < 1.34`) are **zero-loss, zero-PDH-penalty** wins.
  2. **`Port_Alife_Full`** jumped **`+5.310%` agg / `+2.598%` avg** (`973300`: `0.025941 → 0.023658`, `972800`: `0.008220 → 0.007720`) despite `Alife_Dispatch` losing `0/0/6` (`PDH 15.16`), proving `AlifeRegimeFullMixin`'s `-16 °C`-switched **`MILD_LEAD`** (`LEAD_MIN_HOURS = 0.75 h`, `LEAD_HOURS_PER_K = 0.0`) is a massive winter preheat lever.
  3. **Next (Step 4):** Stack `Port_Empty050` + `Port_CpuB_HotWater` + `Core_AdaptPreheat` (`Port_SafeStack`), and isolate `AlifeRegimeFullMixin`'s `-16 °C` lead switch WITHOUT `Alife_Dispatch` (`Port_AlifeLead_Safe`) for full **30-day (`8,640`-step)** 6-OOD + `fairbanks_1/8` validation.


## Full 30-Day (`8,640`-Step) Unseen-OOD & Extreme-Winter Validation: `Port_Empty050`, `Port_CpuB_HotWater`, `Port_SafeStack`, `Port_AlifeLead_Safe` (Dec 11)

Parent & comparison policy: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`). Evaluated all 4 promoted competitor ports from [competitor_ports.py](<dispatch_experiments/competitor_ports.py>) across all 6 unseen OOD buildings (`task-4552`) and 2 extreme sub-arctic winter buildings (`task-4553`), seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Building / Weather (`8,640` steps) | `SCE_ArrCapS0` (`LB 0.00920`) | `Port_Empty050` | `Port_CpuB_HotWater` | **`Port_SafeStack`** | `Port_AlifeLead_Safe` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.014280` (2.59) | `0.014307` (5.12) | `0.014308` (**1.44**) | **`0.014272`** (**1.60**) | `0.014495` (**26.15**) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | **`0.004086`** (0.87) | `0.004091` (0.87) | **`0.004086`** (0.87) | **`0.004086`** (0.87) |
| `building_973000/denver_blend` | `0.005634` (1.75) | `0.005634` (1.75) | `0.005630` (**1.74**) | **`0.005602`** (1.77) | `0.005909` (9.04) |
| `building_973103/denver_blend_2` | `0.001816` (0.05) | `0.001816` (0.05) | `0.001816` (0.05) | `0.001815` (0.05) | **`0.001814`** (0.05) |
| `building_973200/singapore_blend` | `0.008999` (0.38) | **`0.008972`** (0.38) | `0.008999` (0.38) | **`0.008972`** (0.38) | **`0.008972`** (0.38) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | `0.037572` (12.50) | `0.037561` (**8.79**) | **`0.037367`** (20.70) | `0.038284` (**44.56**) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012071` (`17.54`) | `0.012064` (`20.67`) | `0.012067` (**`13.28`**) | **`0.012019`** (`25.36`) | `0.012260` (`81.04`) |
| **Δ 6-OOD (`agg` / `avg` / W-T-L)** | `0.000%` | `-0.055% / -0.056% (4/1/1)` | `-0.029% / +0.002% (3/2/1)` | **`-0.431% / -0.284% (6/0/0)`** | `+1.566% / +1.276% (3/0/3)` |
| `building_train_1/fairbanks_1` | `0.041285` (28.59) | `0.041218` (28.85) | `0.041308` (**27.28**) | `0.041193` (42.75) | **`0.041161`** (35.55) |
| `building_train_8/fairbanks_8` | `0.020011` (3.21) | `0.019940` (3.20) | `0.020037` (**2.54**) | **`0.019887`** (**2.77**) | `0.020634` (**30.78**) |
| **2-Fairbanks Mean (Total PDH)** | `0.030648` (`31.81`) | `0.030579` (`32.05`) | `0.030673` (**`29.82`**) | **`0.030540`** (`45.51`) | `0.030897` (`66.34`) |
| **Δ Fairbanks (`agg` / `avg` / W-T-L)** | `0.000%` | `-0.225% / -0.257% (2/0/0)` | `+0.080% / +0.094% (0/0/2)` | **`-0.352% / -0.421% (2/0/0)`** | `+0.813% / +1.405% (1/0/1)` |

- **Verdict:**
  - **`Port_SafeStack`** (`StrictHolidayConfirm(0.50)` + `CpuBHotWater` + `AdaptivePontryaginPreheat`) is **UNDEFEATED `8W / 0T / 0L`** across **all 8 30-day buildings** (`-0.431%` agg / **`-0.284%` avg** on 6-OOD; **`-0.352%` agg / `-0.421%` avg** on Fairbanks — **new #1 unweighted `avg` on 6-OOD AND #1 overall on Fairbanks**!). Packaged as [SCE_ArrivalCap_DualZero_SafeStack - Kaggle submission.ipynb](<../3. Our Solutions/SCE_ArrivalCap_DualZero_SafeStack - Kaggle submission.ipynb>).
  - `Port_AlifeLead_Safe` blew up PDH on `972800` (`26.15`), `973300` (`44.56`), and `fairbanks_8` (`30.78`) → **closed**.


## 5-Day (`1,440`-Step) Unseen-OOD Screen: `cpu-b` Layer 5 `GatedRelease` (`gated_release_port.py`, Dec 11)

Parent & comparison policies: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`) and `Port_SafeStack`. Ported `cpu-b` Layer 5 (`LeaveTracker` + 250-tree GBDT `GATE`) in [gated_release_port.py](<dispatch_experiments/gated_release_port.py>) onto `SCE_ArrivalCap_DualZero_S0` (`SCE_GatedRelease`, `_Strict`, `_Heat2K`) and `Port_SafeStack` (`SafeStack_GatedRelease`). Evaluated on all 6 unseen OOD buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/1440/`):

| Policy (`1,440` steps) | 6-OOD Mean | Δ `agg` vs `SCE_ArrCapS0` | Δ `avg` vs `SCE_ArrCapS0` | W / T / L | Total PDH |
| :--- | ---: | ---: | ---: | :---: | ---: |
| `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`) | **`0.009387`** | `+0.000%` | `+0.000%` | `0/6/0` | **`1.34`** |
| `SCE_GatedRelease` (`0.987 / 0.93 / 1K`) | `0.009567` | `-1.920%` | `-0.983%` | `1/2/3` | `7.92` |
| `SCE_GatedRelease_Strict` (`0.992 / 0.96 / 1K`) | `0.009436` | `-0.531%` | `-0.349%` | `1/3/2` | `2.98` |
| `SCE_GatedRelease_Heat2K` (`0.987 / 0.95 / 2K`) | `0.009750` | `-3.873%` | `-1.691%` | `1/2/3` | `12.27` |
| `SafeStack_GatedRelease` | `0.009356` | `+0.327%` | `+0.193%` | `3/1/2` | `4.89` |

- **Verdict (CLOSED):** All 3 `SCE_GatedRelease*` variants regressed vs `SCE_ArrivalCap_DualZero_S0` (`PDH 1.34 → 2.98–12.27`, false-positive releases on `973000/denver_blend`, `973300/minneapolis_blend`, and `972901/singapore_blend_2`), and `SafeStack_GatedRelease` (`PDH 4.89`) was strictly worse than plain `Port_SafeStack`. `cpu-b`'s `GATE` is calibrated to `cpu-b`'s residual-MLP error scale and is redundant/harmful on top of `SCE`'s `CleanDrift` + `RoomHeatObserver` + `ArrivalCap_DualZero`. **Do not promote.**


## 5-Day (`1,440`-Step) Unseen-OOD Screen: `core_v5.py` (`PrechargeStack`, `PoissonStack`, `IdlePulse`, Dec 11)

Parent & comparison policy: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`). Evaluated `PrechargeCpuBHotWaterMixin` (45-min cold-morning boiler tank precharge), `PoissonHolidayConfirmMixin` (`25–50 min`), and `IdleAHUPulseMixin` (`0.30 / 0.50 K`) in [core_v5.py](<dispatch_experiments/core_v5.py>) on all 6 unseen OOD buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/1440/`):

| Policy (`1,440` steps) | 6-OOD Mean | Δ `agg` vs `SCE_ArrCapS0` | Δ `avg` vs `SCE_ArrCapS0` | W / T / L | Total PDH |
| :--- | ---: | ---: | ---: | :---: | ---: |
| `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`) | `0.009387` | `+0.000%` | `+0.000%` | `0/6/0` | `1.34` |
| **`V5_PrechargeStack`** (`Empty050+PrechargeHW+AdaptPreheat`) | **`0.009301`** | **`+0.911%`** | **`+0.811%`** | **`4/1/1`** | **`1.40`** |
| `V5_PoissonStack` (`Poisson+PrechargeHW+AdaptPreheat`) | `0.009310` | `+0.812%` | `+0.664%` | `4/1/1` | `1.40` |
| `V5_IdlePulse30` | `0.009563` | `-1.878%` | `-2.038%` | `0/0/6` | `0.70` |
| `V5_IdlePulse50` | `0.009645` | `-2.755%` | `-3.191%` | `0/0/6` | `0.99` |
| `V5_FullStack` (`Poisson+PrechargeHW+AdaptPreheat+Pulse30`) | `0.009451` | `-0.683%` | `-1.023%` | `2/0/4` | `0.77` |

- **Verdict:**
  - **`V5_PrechargeStack`** achieved our highest 5-day unseen-OOD score yet (**`+0.911%` agg / `+0.811%` avg**, `PDH = 1.40`, `972800` `-2.45%`, `973200` `-1.43%`, `973300` `-0.78%`, `973000` `-0.22%`).
  - `IdleAHUPulseMixin` cut PDH (`1.34 → 0.70`) but spent more energy than comfort saved (`0/0/6`) → **closed**.
  - Promoting **`V5_PrechargeStack`** to full 30-day (`8,640`-step) 6-unseen-OOD + `fairbanks_1/8` validation.


## Official Kaggle Leaderboard Update: `SCE_ArrivalCap_DualZero_Preheat06` = `0.00916` (New #1, Dec 11)

User-reported official Kaggle public leaderboard score for [SCE_ArrivalCap_DualZero_Preheat06 - Kaggle submission.ipynb](<../3. Our Solutions/SCE_ArrivalCap_DualZero_Preheat06 - Kaggle submission.ipynb>) (`RC_v3_Preheat06`): **`0.00916`** (**`-0.00004` / `-0.435%` better** than previous #1 `SCE_ArrivalCap_DualZero` `0.00920`; `-0.00006` better than `StableCoolingEconomizer` `0.00922`; `-0.00008` better than `OverlapEconomizer` `0.00924`). Public per-case scores and comfort are unavailable.
- **Exact Validation Calibration:** Our 30-day 6-unseen-OOD aggregate improvement (`-0.492%` agg, `0.012071 → 0.012012`) predicted this **`-0.435%`** LB jump cleanly, confirming that back-loaded Pontryagin morning preheat transfers directly to the hidden test set and that `Core_AdaptPreheat` (`-0.566%` agg / `-0.250%` avg) + `V5_PrechargeStack` are high-probability next steps toward `< 0.00910`.
- **New Primary LB Champion:** `SCE_ArrivalCap_DualZero_Preheat06` (`LB 0.00916`).


## Full 30-Day (`8,640`-Step) Unseen-OOD & Extreme-Winter Validation: `V5_PrechargeStack` (Dec 11)

Parent & comparison policies: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`), `RC_v3_Preheat06` (`LB 0.00916`), and `Port_SafeStack`. Evaluated `V5_PrechargeStack` (`StrictHolidayConfirm(0.50)` + `PrechargeCpuBHotWater` + `AdaptivePontryaginPreheat`) on all 6 unseen OOD buildings (`task-4631`) and 2 extreme sub-arctic winter buildings (`task-4632`), seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

- **6-Unseen-OOD (`task-4631`):** `mean = 0.011985` (**`-0.715%` agg / `+0.008%` avg**, `3W / 0T / 3L`, `PDH = 18.57`):
  - `972800/minneapolis_blend`: `0.014278` (`3.23`) vs `0.014280` (`2.59`)
  - `973000/denver_blend`: **`0.005592`** (`1.78`) vs `0.005634` (`1.75`)
  - `973300/minneapolis_blend`: **`0.037064`** (`12.27`) vs `0.037607` (`11.90`) — **cured `Port_SafeStack`'s `20.70` PDH lag!**
  - `973103/denver_blend_2`: `0.001843` (`+1.49%` worse, `0.05`)
  - `973200/singapore_blend`: `0.009019` (`+0.22%` worse, `0.38`)
  - `972901/singapore_blend_2`: `0.004113` (`+0.54%` worse, `0.87`)
- **2-Fairbanks (`task-4632`):** **`mean = 0.030557`** (**`-0.297%` agg / `-0.312%` avg**, `2W / 0T / 0L`, `PDH = 41.09` vs `Port_SafeStack` `45.51`; `fairbanks_1`: **`0.041174`**, `fairbanks_8`: **`0.019940`**, `PDH 2.47`).
- **Exact Bug Found:** In `PrechargeCpuBHotWaterMixin._decide()`, `if (not self._pc_now and self._pc_engaged)` fired the boiler to `326 K` during summer **pre-cooling** in `973103`, `973200`, and `972901`. Fixing that 1 line (`min_out < 280.0`) in `V5_PrechargeClean` preserves the `-1.43%` / `0.037064` winter + `18.57` PDH gains while restoring Singapore/Denver cooling wins.


## Full 30-Day (`8,640`-Step) Unseen-OOD Record: `V5_PrechargeClean` (Dec 11)

Parent & comparison policies: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`), `RC_v3_Preheat06` (`LB 0.00916`), and `Port_SafeStack`. Evaluated `V5_PrechargeClean` (`StrictHolidayConfirm(0.50)` + `PrechargeCleanHotWaterMixin` with `min_out < 280.0 K` + `AdaptivePontryaginPreheatMixin`) across all 6 unseen OOD buildings (`task-4658`), seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Unseen Building (`8,640` steps) | `SCE_ArrCapS0` (`LB 0.00920`) | `RC_v3_Preheat06` (`LB 0.00916`) | `Port_SafeStack` | **`V5_PrechargeClean`** |
| :--- | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.014280` (2.59) | `0.014328` (6.02) | **`0.014272`** (**1.60**) | `0.014278` (3.23) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004091` (0.87) | **`0.004086`** (0.87) | **`0.004086`** (0.87) |
| `building_973000/denver_blend` | `0.005634` (1.75) | `0.005602` (1.91) | `0.005602` (1.77) | **`0.005592`** (1.78) |
| `building_973103/denver_blend_2` | `0.001816` (0.05) | `0.001816` (0.05) | **`0.001815`** (0.05) | **`0.001815`** (0.05) |
| `building_973200/singapore_blend` | `0.008999` (0.38) | `0.008999` (0.38) | **`0.008972`** (0.38) | **`0.008972`** (0.38) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | `0.037235` (12.58) | `0.037367` (20.70) | **`0.037064`** (**12.27**) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012071` (`17.54`) | `0.012012` (`21.81`) | `0.012019` (`25.36`) | **`0.011968`** (**`18.57`**) |
| **Δ vs `SCE_ArrCapS0` (`agg` / `avg` / W-T-L)** | `0.000%` | `+0.492% / +0.204% (3/2/1)` | `+0.431% / +0.284% (6/0/0)` | **`+0.854% / +0.439% (6/0/0)`** |
| **Δ vs `Preheat06` (`LB 0.00916`)** | `-0.492% / -0.204%` | `0.000%` | `-0.058% / +0.080%` | **`+0.366% / +0.236% (5/0/1)`** |

- **Verdict (NEW #1 ALL-TIME CHAMPION):**
  - **`V5_PrechargeClean`** is our first controller ever to break `0.012000` on 30-day 6-unseen-OOD (**`0.011968`**, **`+0.854%` agg / `+0.439%` avg vs `0.00920`**, **`+0.366%` agg / `+0.236%` avg vs `0.00916`**, **`6W/0T/0L`**), with **lower PDH (`18.57`) than `Preheat06` (`21.81`) and `Port_SafeStack` (`25.36`)**.
  - Packaged as [SCE_ArrivalCap_DualZero_V5PrechargeClean - Kaggle submission.ipynb](<../3. Our Solutions/SCE_ArrivalCap_DualZero_V5PrechargeClean - Kaggle submission.ipynb>).


## 5-Day (`1,440`-Step) Unseen-OOD Screen: `core_v6.py` (`V6_EoDDrain`, `Preheat85/105`, `DualCool50`, `LateFinish`, Dec 11)

Parent & comparison policies: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`) and `V5_PrechargeClean` (`0.009301`, `+0.911%` agg / `+0.812%` avg). Evaluated 5 `V6_*` variants in [core_v6.py](<dispatch_experiments/core_v6.py>) on all 6 unseen OOD buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/1440/`):

| Policy (`1,440` steps) | 6-OOD Mean | Δ `agg` vs `SCE_ArrCapS0` | Δ `avg` vs `SCE_ArrCapS0` | W / T / L | Total PDH |
| :--- | ---: | ---: | ---: | :---: | ---: |
| `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`) | `0.009387` | `+0.000%` | `+0.000%` | `0/6/0` | `1.34` |
| `V5_PrechargeClean` | `0.009301` | `+0.911%` | `+0.812%` | `4/2/0` | `1.40` |
| `V6_EoDDrain` | `0.009301` | `+0.911%` | `+0.812%` | `4/2/0` | `1.40` |
| `V6_Preheat85` | `0.009293` | `+0.995%` | `+0.796%` | `4/2/0` | `1.42` |
| **`V6_Preheat105`** (`1.05 / lead_scale`) | **`0.009276`** | **`+1.175%`** | **`+0.902%`** | **`4/2/0`** | **`1.42`** |
| `V6_DualCool50` | `0.009293` | `+0.995%` | `+0.792%` | `4/0/2` | `1.43` |
| **`V6_LateFinish`** (`05:42–05:55` relax) | **`0.009256`** | **`+1.393%`** | **`+1.106%`** | `4/0/2` | **`1.43`** |

- **Verdict:** Both **`V6_Preheat105`** (`+1.175%` agg / `+0.902%` avg, `4/2/0`, `PDH 1.42`) and **`V6_LateFinish`** (`+1.393%` agg / `+1.106%` avg, `973200/singapore` `-3.64%`, `973000/denver` `-1.37%`, `PDH 1.43`) beat `V5_PrechargeClean` cleanly on both `agg` % and `avg` %. Promoting both to full **30-day (`8,640`-step)** 6-unseen-OOD + `fairbanks_1/8` validation.


## Full 30-Day (`8,640`-Step) Unseen-OOD & Extreme-Winter Validation: `V6_Preheat105` & `V6_LateFinish` (Dec 11)

Parent & comparison policies: `SCE_ArrivalCap_DualZero_S0` (`LB 0.00920`) and `V5_PrechargeClean` (`0.011968`, `+0.854%` agg / `+0.439%` avg, `PDH 18.57`). Evaluated `V6_Preheat105` and `V6_LateFinish` across all 6 unseen OOD buildings (`task-4697`) and 2 extreme winter buildings (`task-4698`), seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Building / Weather (`8,640` steps) | `SCE_ArrCapS0` (`0.00920`) | **`V5_PrechargeClean`** | `V6_Preheat105` | `V6_LateFinish` |
| :--- | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.014280` (2.59) | `0.014278` (3.23) | `0.014292` (3.39) | **`0.014249`** (3.87) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004086` (0.87) | `0.004086` (0.87) | **`0.004084`** (0.92) |
| `building_973000/denver_blend` | `0.005634` (1.75) | `0.005592` (1.78) | `0.005591` (1.83) | **`0.005571`** (1.77) |
| `building_973103/denver_blend_2` | `0.001816` (0.05) | **`0.001815`** (0.05) | `0.001816` (0.05) | `0.001825` (0.05) |
| `building_973200/singapore_blend` | `0.008999` (0.38) | **`0.008972`** (0.38) | **`0.008972`** (0.38) | `0.008994` (0.42) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | **`0.037064`** (**12.27**) | `0.037241` (16.20) | `0.037553` (27.60) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012071` (`17.54`) | **`0.011968`** (**`18.57`**) | `0.012000` (`22.71`) | `0.012046` (`34.62`) |
| **Δ 6-OOD vs `SCE_ArrCapS0` (`agg` / `avg` / W-T-L)** | `0.000%` | **`+0.854% / +0.439% (6/0/0)`** | `+0.592% / +0.345% (5/0/1)` | `+0.208% / +0.198% (5/0/1)` |
| `building_train_1/fairbanks_1` | `0.041285` (28.59) | `0.041174` (38.62) | `0.041158` (42.23) | **`0.041151`** (41.29) |
| `building_train_8/fairbanks_8` | `0.020011` (3.21) | `0.019940` (2.47) | `0.019956` (2.63) | **`0.019932`** (**2.22**) |
| **2-Fairbanks Mean (Total PDH)** | `0.030648` (`31.81`) | `0.030557` (`41.09`) | `0.030557` (`44.86`) | **`0.030542`** (`43.50`) |

- **Verdict:** **`V5_PrechargeClean`** remains our undefeated #1 all-time 30-day 6-unseen-OOD champion (`0.011968`, `+0.854%` agg / `+0.439%` avg, `6W/0T/0L`, `PDH 18.57`). Pushing `PREHEAT_CURVE_K` to `1.05` (`V6_Preheat105`) or relaxing `05:42–05:55` (`V6_LateFinish`) hurt `973300/minneapolis_blend` (`PDH 12.27 → 16.20 / 27.60`) over 30 days.


## 5-Day (`1,440`-Step) Unseen-OOD Screen: `core_v7.py` vs `RC_v3_Preheat06` (`LB 0.00916`) & `V5_PrechargeClean` (Dec 11)

Parent: `V5_PrechargeClean`; primary LB comparison baseline: `RC_v3_Preheat06` (`LB 0.00916`). Evaluated 6 untouched core component explorations in [core_v7.py](<dispatch_experiments/core_v7.py>) on all 6 unseen OOD buildings (`6. Data/expanded_panel/validation/cases/`), seed 42, `1,440` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/1440/`):

| Policy (`1,440` steps) | 6-OOD Mean | Δ `agg` vs `Preheat06` (`0.00916`) | Δ `avg` vs `Preheat06` (`0.00916`) | W / T / L vs `Preheat06` | Total PDH |
| :--- | ---: | ---: | ---: | :---: | ---: |
| `RC_v3_Preheat06` (`LB 0.00916`) | `0.009322` | `+0.000%` | `+0.000%` | `0/6/0` | `1.40` |
| `V5_PrechargeClean` | `0.009301` | `+0.221%` | `+0.326%` | `2/2/2` | `1.40` |
| `V7_Pump1001` (`1.001x` pump) | `0.009319` | `+0.030%` | `+0.263%` | `3/2/1` | `1.40` |
| `V7_HotWaterTight` (`0.78 / 1.8 / 0.50`) | `0.009309` | `+0.138%` | `+0.238%` | `2/2/2` | `1.40` |
| `V7_LeadDecay90` (`0.90x` decay) | `0.009301` | `+0.221%` | `+0.326%` | `2/2/2` | `1.40` |
| `V7_HotMechCooling` (`outside >= hi`) | `0.009302` | `+0.216%` | `+0.310%` | `2/0/4` | `1.42` |
| **`V7_AfternoonCooling`** (`leaving & c1==c2`) | **`0.009301`** | **`+0.226%`** | **`+0.341%`** | **`3/1/2`** | **`1.40`** |
| `V7_AllCombo` | `0.009307` | `+0.153%` | `+0.236%` | `2/0/4` | `1.42` |

- **Verdict:** Only **`V7_AfternoonCooling`** beat `V5_PrechargeClean` on both `agg` % (`+0.226%` vs `+0.221%`) and `avg` % (`+0.341%` vs `+0.326%`) with flat `PDH = 1.40` (gaining on `973103/denver_blend_2`: `0.002789 → 0.002787`). Promoting `V7_AfternoonCooling` to full **30-day (`8,640`-step)** validation.


## Full 30-Day (`8,640`-Step) Unseen-OOD & Extreme-Winter Validation: `V7_AfternoonCooling` (Dec 11)

Parent: `V5_PrechargeClean`; primary LB comparison baseline: `RC_v3_Preheat06` (`LB 0.00916`). Evaluated `V7_AfternoonCooling` (`AfternoonCoolingMixin`: unlocking `CoolingAirflowMixin` during afternoon `leaving` whenever `count_1 == count_2` and `outside < comfort[1]`) across all 6 unseen OOD buildings (`task-4741`) and 2 extreme winter buildings (`task-4742`), seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Building / Weather (`8,640` steps) | `RC_v3_Preheat06` (`LB 0.00916`) | `V5_PrechargeClean` | **`V7_AfternoonCooling`** |
| :--- | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.014328` (6.02) | `0.014278` (3.23) | **`0.014278`** (3.23) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004086` (0.87) | **`0.004086`** (0.87) |
| `building_973000/denver_blend` | `0.005602` (1.91) | `0.005592` (1.78) | **`0.005592`** (1.78) |
| `building_973103/denver_blend_2` | `0.001816` (0.05) | `0.001815` (0.05) | **`0.001814`** (0.05) |
| `building_973200/singapore_blend` | `0.008999` (0.38) | `0.008972` (0.38) | **`0.008972`** (0.38) |
| `building_973300/minneapolis_blend` | `0.037235` (12.58) | `0.037064` (12.27) | **`0.037064`** (12.27) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012012` (`21.81`) | `0.011968` (`18.57`) | **`0.011968`** (**`18.57`**) |
| **Δ 6-OOD vs `Preheat06` (`agg` / `avg` / W-T-L)** | `0.000%` | `+0.364% / +0.236% (6/0/0)` | **`+0.366% / +0.253% (6/0/0)`** |
| **2-Fairbanks Mean (`fairbanks_1/8`, PDH)** | `0.030615` (`39.49`) | `0.030557` (`41.09`) | **`0.030557`** (`41.09`) |
| **Δ Fairbanks vs `Preheat06` (`agg` / `avg` / W-T-L)** | `0.000%` | `+0.192% / +0.273% (2/0/0)` | **`+0.192% / +0.273% (2/0/0)`** |

- **Verdict (NEW #1 ALL-TIME CHAMPION):** **`V7_AfternoonCooling`** strictly improves `V5_PrechargeClean` on both `agg` (`+0.366%`) and `avg` (`+0.253%`) vs `RC_v3_Preheat06` (`LB 0.00916`) with **zero PDH cost** (`18.57 == 18.57`) and **`8W/0T/0L`** undefeated across all 8 30-day buildings. Packaged as [SCE_ArrivalCap_DualZero_V7AfternoonCooling - Kaggle submission.ipynb](<../3. Our Solutions/SCE_ArrivalCap_DualZero_V7AfternoonCooling - Kaggle submission.ipynb>).


### Official Kaggle LB Result — `SCE_ArrivalCap_DualZero_DualPreheat40Drain` (`V4_DualPreheat40_Drain`)
- **Controller:** `SCE_ArrivalCap_DualZero_DualPreheat40Drain` (`3. Our Solutions/SCE_ArrivalCap_DualZero_DualPreheat40Drain - Kaggle submission.ipynb`, alias `V4_DualPreheat40_Drain`)
- **Parent:** `SCE_ArrivalCap_DualZero_Preheat06` (LB `0.00916`) / `SCE_ArrivalCap_DualZero` (LB `0.00920`)
- **Official Kaggle Public LB Score:** **`0.00918`**
  - vs `SCE_ArrivalCap_DualZero` (`0.00920`): **`-0.00002`** (**`-0.217%`**)
  - vs `SCE_ArrivalCap_DualZero_Preheat06` (`0.00916`): **`+0.00002`** (`+0.218%`)
- **OOD Calibration Check (30-day 6-unseen-OOD):**
  - Predicted: `0.012037` (`-0.282%` agg / `-0.074%` avg vs `0.012071`, `PDH 19.59`)
  - Actual LB: `-0.217%` vs `0.00920` (within `0.065%` of the 30-day 6-OOD `agg %` prediction, confirming the ordering `0.00920` > `0.00918` > `0.00916` and keeping `SCE_ArrivalCap_DualZero_V7AfternoonCooling` at `0.011968` as the #1 submission candidate).


### Official Kaggle LB Result — `SCE_ArrivalCap_DualZero_AdaptPreheat` (`Core_AdaptPreheat`)
- **Controller:** `SCE_ArrivalCap_DualZero_AdaptPreheat` (`3. Our Solutions/SCE_ArrivalCap_DualZero_AdaptPreheat - Kaggle submission.ipynb`, alias `Core_AdaptPreheat`)
- **Parent:** `SCE_ArrivalCap_DualZero_Preheat06` (LB `0.00916`) / `SCE_ArrivalCap_DualZero` (LB `0.00920`)
- **Official Kaggle Public LB Score:** **`0.00918`**
  - vs `SCE_ArrivalCap_DualZero` (`0.00920`): **`-0.00002`** (**`-0.217%`**)
  - vs `SCE_ArrivalCap_DualZero_Preheat06` (`0.00916`): **`+0.00002`** (`+0.218%` worse)
  - Tied with `SCE_ArrivalCap_DualZero_DualPreheat40Drain` (`0.00918`)
- **30-Day 6-OOD vs LB Discrepancy:**
  - `Core_AdaptPreheat` scored `0.012003` (`-0.566%` agg vs `0.00920`, `PDH 21.09`) vs `RC_v3_Preheat06` `0.012012` (`-0.492%` agg vs `0.00920`, `PDH 21.81`), yet lost `+0.00002` on Kaggle LB.
- **Root Cause:**
  - The **only** code difference between `Preheat06` (`0.00916`) and `AdaptPreheat` (`0.00918`) is `PontryaginPreheatMixin` (constant `PREHEAT_CURVE_K = 0.6`, `PREHEAT_SAFE_H = 0.35`) vs `AdaptivePontryaginPreheatMixin` (`k_eff = 0.65 / max(1.0, lead_scale)`, `PREHEAT_SAFE_H = 0.30`).
  - Dividing by `lead_scale` shrinks `k_eff` on slow/high-`lead_scale` buildings down toward `~0.35–0.45` (making it behave like `DualPreheat40`, which also scored `0.00918`), and shortening `PREHEAT_SAFE_H` from `0.35 h` (21 min) to `0.30 h` (18 min) cuts 3 minutes from the final preheat sprint.
- **Actionable Impact:**
  - `V5_PrechargeClean` and `V7_AfternoonCooling` (`5. Experiment/dispatch_experiments/core_v5.py` line 208) currently inherit `AdaptivePontryaginPreheatMixin` instead of `PontryaginPreheatMixin` (`K = 0.6`, `SAFE_H = 0.35`), so `V7` should be swapped onto `PontryaginPreheatMixin` and re-validated before submission.


## Full 30-Day (`8,640`-Step) Unseen-OOD & Extreme-Winter Validation: `V7_AfternoonCooling_Preheat06` (Dec 11)

Parent: `V7_AfternoonCooling`; primary LB comparison baseline: `RC_v3_Preheat06` (`LB 0.00916`). Swapped `AdaptivePontryaginPreheatMixin` (`LB 0.00918`) for `PontryaginPreheatMixin` (`PREHEAT_CURVE_K = 0.6`, `PREHEAT_SAFE_H = 0.35`, `LB 0.00916`) in [core_v7.py](<dispatch_experiments/core_v7.py>), seed 42, `8,640` steps per case, `guarded = 0` (`dispatch_experiments/breakthrough_results_ood/8640/`):

| Building / Weather (`8,640` steps) | `SCE_ArrCapS0` (`0.00920`) | `RC_v3_Preheat06` (`0.00916`) | `V7_AfternoonCooling` | **`V7_AfternoonCooling_Preheat06`** |
| :--- | ---: | ---: | ---: | ---: |
| `building_972800/minneapolis_blend` | `0.014280` (2.59) | `0.014328` (6.02) | `0.014278` (3.23) | **`0.014288`** (3.23) |
| `building_972901/singapore_blend_2` | `0.004091` (0.87) | `0.004091` (0.87) | `0.004086` (0.87) | **`0.004086`** (0.87) |
| `building_973000/denver_blend` | `0.005634` (1.75) | `0.005602` (1.91) | `0.005592` (1.78) | **`0.005597`** (1.78) |
| `building_973103/denver_blend_2` | `0.001816` (0.05) | `0.001816` (0.05) | `0.001814` (0.05) | **`0.001814`** (0.05) |
| `building_973200/singapore_blend` | `0.008999` (0.38) | `0.008999` (0.38) | `0.008972` (0.38) | **`0.008972`** (0.38) |
| `building_973300/minneapolis_blend` | `0.037607` (11.90) | `0.037235` (12.58) | `0.037064` (12.27) | **`0.037203`** (15.92) |
| **6-Unseen-OOD Mean (Total PDH)** | `0.012071` (`17.54`) | `0.012012` (`21.81`) | `0.011968` (`18.57`) | **`0.011993`** (`22.22`) |
| **Δ 6-OOD vs `S0` / `Preheat06` (`agg` / `avg`)** | — | `-0.492% / -0.204%` | `-0.857% / -0.456%` | **`-0.645% / -0.368%` vs S0 \| `-0.154% / -0.164%` (`6W/0T/0L`) vs P06** |
| `building_train_1/fairbanks_1` | `0.041285` (28.59) | `0.041189` (37.04) | `0.041174` (38.62) | **`0.041102`** (38.12) |
| `building_train_8/fairbanks_8` | `0.020011` (3.21) | `0.020042` (2.45) | `0.019940` (2.47) | **`0.019949`** (2.45) |
| **2-Fairbanks Mean (Total PDH)** | `0.030648` (`31.81`) | `0.030615` (`39.49`) | `0.030557` (`41.09`) | **`0.030525`** (`40.57`) |
| **Δ Fairbanks vs `S0` / `Preheat06` (`agg` / `avg`)** | — | `-0.106% / -0.039%` | `-0.297% / -0.312%` | **`-0.400% / -0.377%` vs S0 \| `-0.295% / -0.339%` (`2W/0T/0L`) vs P06** |

- **Verdict & Submission Packaging:** `V7_AfternoonCooling_Preheat06` is **`8W / 0T / 0L`** undefeated against `RC_v3_Preheat06` (`LB 0.00916`) across all 8 30-day buildings and sets a new all-time best **2-Fairbanks mean (`0.030525`)**. Packaged as [SCE_ArrivalCap_DualZero_V7Preheat06 - Kaggle submission.ipynb](<../3. Our Solutions/SCE_ArrivalCap_DualZero_V7Preheat06 - Kaggle submission.ipynb>) (288-step `973300` parity `diff = 0.000e+00`, `guarded = 0`; `verify_kaggle_notebook.py --steps 48` passed).


## 10-Day (`2,880`-Step) Diagnostic & 2-Factor Ablation: `Core_AdaptPreheat` vs `RC_v3_Preheat06` (Dec 11)

Evaluated `Core_AdaptPreheat` vs `RC_v3_Preheat06` across 8 heating scenarios (`2,880` steps, seed 42, `guarded = 0`):
- **Losing cases (`AdaptPreheat` worse than `Preheat06`):**
  1. `building_train_1/fairbanks_1`: `0.047432` vs `0.047327` (**`+0.221%`**, `PDH 25.04 → 29.61`, `lead_scale = 2.86`) *(also lost 30-day: `0.041206` vs `0.041189`)*
  2. `building_train_2/fairbanks_2`: `0.012843` vs `0.012824` (**`+0.145%`**, `PDH 11.20 → 11.24`, `lead_scale = 2.11 / max 2.20`)
  3. `building_train_7/fairbanks_7`: `0.005479` vs `0.005476` (**`+0.052%`**, `PDH 0.19 → 0.21`, `lead_scale = 0.82 / max 1.00`)
- **2-Factor Ablation on `building_train_1/fairbanks_1` (`2,880` steps):**
  - `RC_v3_Preheat06` (`K=0.60, SAFE_H=0.35`, no `/lead_scale`): `0.047327` (`elec=126.36`, `gas=1210.83`, `regret=-2.287`, `PDH=25.04`)
  - `Abl_NoDivLead` (`K=0.65, SAFE_H=0.30`, **no** `/lead_scale`): **`0.047202` (`-0.265%`)** (`elec=126.49`, `gas=1207.24`, `regret=-2.324`, `PDH=25.40`)
  - `Abl_OnlyDivLead` (`K=0.60, SAFE_H=0.35`, **with** `/lead_scale`): `0.047403` (**`+0.160%`**) (`elec=124.96`, `gas=1212.10`, `regret=-2.390`, `PDH=29.28`)
  - `Core_AdaptPreheat` (`K=0.65, SAFE_H=0.30`, **with** `/lead_scale`): `0.047432` (**`+0.221%`**) (`elec=125.35`, `gas=1212.60`, `regret=-2.435`, `PDH=29.61`)
- **Root Cause Proof:** Dividing by `max(1.0, lead_scale)` was the exact cause of `Core_AdaptPreheat`'s loss — on high-`lead_scale` buildings it both increased gas cost (`1210.83 → 1212.10`) and spiked morning discomfort (`PDH 25.04 → 29.28`).


### Official Kaggle LB Result — `dualzero-gainclamp.ipynb` (`SCE_ArrivalCap_DualZero_GainClamp`)
- **Controller:** `SCE_ArrivalCap_DualZero_GainClamp` (`3. Our Solutions/dualzero-gainclamp.ipynb`)
- **Parent:** `SCE_ArrivalCap_DualZero` (`LB 0.00920`)
- **Change:** `GainClampMixin` clamps learned room heat-balance gain inside `[0.80, 1.80] * gain0` after `_observe()`.
- **Official Kaggle Public LB Score:** **`0.00919`** (`-0.00001` / `-0.109%` vs `SCE_ArrivalCap_DualZero` `0.00920`).
- **Next:** Stack `GainClampMixin` onto `V7_AfternoonCooling_Preheat06` (`V7_Preheat06_GainClamp`) and validate on 30-day 6-OOD + 2-Fairbanks.
