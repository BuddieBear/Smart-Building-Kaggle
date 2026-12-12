# Smart Buildings Experiment Log

Concise master record of Kaggle Public LB submissions, LB-validated rules, active pure-stack 30-day (`8,640`-step) results, LB-Canary calibration, and closed experiment waves.  
Full chronological 2,800-line archive: [EXPERIMENT_LOG_FULL_ARCHIVE.md](<../1. archive/EXPERIMENT_LOG_FULL_ARCHIVE.md>).

---

## Official Kaggle Public LB Master Table

| Notebook | Parent | Official LB | Δ vs Parent | Status |
| :--- | :--- | :---: | :---: | :--- |
| **`v5_v12_safe.ipynb`** | `v11_pure` | **`0.00913`** | **`-0.00002`** vs `v11` (`-0.00003` vs `v4`) | **Milestone `[version 5]` — Current LB Champion** |
| **`v11_pure.ipynb`** | `v4_dualzero_preheat06` | **`0.00915`** | **`-0.00001`** vs `v4` | **Selected — LB Winner** |
| `v4_dualzero_preheat06.ipynb` | `v3_dualzero_base` | **`0.00916`** | **`-0.00004`** | **Milestone `[version 4]`** |
| `v10_pure.ipynb` | `v4_dualzero_preheat06` | `0.00918` | `+0.00002` vs `v4` | **Rejected (`GAIN_LO = 0.60` + `Preheat06`)** |
| `v12_alt60.ipynb` | `v11_pure` | `0.00925` | `+0.00012` vs `v5` | **Rejected (`MARGIN_SIGMA=1.8`, `OCC_REL=8K`, `GC60`)** |
| `v12_max.ipynb` | `v11_pure` | *Ungraded* | — | **Rejected (shares `MARGIN_SIGMA=1.8`/`OCC_REL=8K`)** |
| `dualzero_gainclamp.ipynb` | `v3_dualzero_base` | **`0.00919`** | **`-0.00001`** | **Selected — LB Winner** |
| `v3_dualzero_base.ipynb` | `stablecoolingeconomizer` | **`0.00920`** | **`-0.00002`** | **Milestone `[version 3]`** |
| `stablecoolingeconomizer.ipynb` | `cd_super` | `0.00922` | `-0.00001` | **Selected — Core Ancestor** |
| `guarded_departure.ipynb` | `cd_super` | `0.00922` | `-0.00001` | Intermediate (`rejected/`) |
| `cd_super.ipynb` | `v1_triple_v2safe` | `0.00923` | `-0.00026` vs `v1` | **Selected — Core Ancestor** |
| `cleandrift_recovery_floor.ipynb` | `v1_triple_v2safe` | `0.00925` | `-0.00024` vs `v1` | Intermediate (`rejected/`) |
| `v2_v2safe_cleandrift.ipynb` | `v1_triple_v2safe` | **`0.00928`** | **`-0.00021`** | **Milestone `[version 2]`** |
| `v1_triple_v2safe.ipynb` | `heat_economy` | **`0.00949`** | **`-0.00004`** vs `v0` | **Milestone `[version 1]`** |
| `heat_economy.ipynb` | `long_setback` | `0.00949` | `-0.00002` | **Selected — Core Ancestor** |
| `long_setback.ipynb` | `v0_baseline` | `0.00951` | `-0.00002` | **Selected — Core Ancestor** |
| `v0_baseline.ipynb` | — | **`0.00953`** | — | **Milestone `[version 0]` (Root)** |
| `dualzero_adapt_preheat.ipynb` | `dualzero_base` | `0.00918` | `+0.00002` vs `0.00916` | **Rejected (`/lead_scale` loss)** |
| `dualzero_preheat40_drain.ipynb` | `dualzero_base` | `0.00918` | `+0.00002` vs `0.00916` | **Rejected (weak preheat)** |
| `v7_preheat06.ipynb` | `dualzero_preheat06` | `0.00922` | **`+0.00006`** vs `0.00916` | **Rejected (`V7` boiler trap)** |
| `dualzero_safestack.ipynb` | `dualzero_adapt_preheat` | `0.00923` | **`+0.00005`** vs `0.00918` | **Rejected (`CpuBHotWater`)** |
| `v5_precharge_clean.ipynb` / `v7_afternoon_cooling.ipynb` | `dualzero_adapt_preheat` | `0.00924` | **`+0.00006`** vs `0.00918` | **Rejected (`V5/V7` boiler trap)** |
| `superv4c_overlap_guard.ipynb` / `overlap_economizer*.ipynb` | `v2cd_superv3` / `stable_cooling` | `0.00924–0.00925` | `+0.00001–0.00003` | **Rejected (overfit panel)** |

---

## LB-Validated Rules & DO NOT RETRY List

- **Keep (`LB` proven):**
  - `PontryaginPreheatMixin` with constant slope (`PREHEAT_CURVE_K = 0.60–0.70`, `PREHEAT_SAFE_H = 0.35`, no `/lead_scale`): **`-0.00004`** vs `0.00920` (`-0.00002` vs `AdaptPreheat`).
  - `GainClampMixin(0.55, 1.80)` + `BoilerTankDrainMixin` (off-hours) + `HOT_WATER_ACTIVE = 322 K` + `PREHEAT_CURVE_K = 0.70` + `1 K` cooling grid (`v11_pure` **`0.00915`**): **`-0.00001`** over `0.00916`.
  - `NarrowHalfHMixin (0.5 h)` + `Pump1001Mixin(1.005)` (`v5_v12_safe` **`0.00913`**): **`-0.00002`** over `0.00915` (**`-0.00003`** over `v4` `0.00916`; **`-0.00040`** over `v0` `0.00953`).
  - `AfternoonCoolingMixin`: **`0.00000`** LB penalty (`v5` vs `v7_afternoon_cooling` both `0.00924`) with clean cooling/mild OOD gains.
- **DO NOT RETRY (`LB` regressions):**
  - **Never use `GAIN_LO >= 0.60` stacked with `Preheat06` (`v10_pure` `0.00918`):** still slightly too tight with `Preheat06` on the hidden test set; `GAIN_LO = 0.55` resolves it (`0.00915` / `0.00913`).
  - **Never use `MARGIN_SIGMA = 1.8` + `OCC_RELEASE_COLD = 8.0 K` (`v12_alt60` `0.00925`):** caused a `+0.00012` LB regression vs `v5_v12_safe` (`0.00913`) from test-set comfort violations.
  - **Never use `CpuBHotWaterMixin` / `PrechargeCleanHotWaterMixin` or `StrictHolidayConfirmMixin (0.50 h)`:** adds **`+0.00005` to `+0.00006`** LB penalty (`SafeStack` `0.00923`, `V5`/`V7` `0.00924`, `V7Preheat06` `0.00922`) due to unbilled `310 K` tank cooling + morning recharge overcharge and premature morning shutoff.
  - **Never divide `PREHEAT_CURVE_K` by `lead_scale` or weaken to `0.40`:** adds **`+0.00002`** LB penalty on slow/cold buildings (`AdaptPreheat` & `DualPreheat40Drain` `0.00918` vs `0.00916`).
  - **Never promote from 5-day screens or 1–2 building gains alone:** every submission must pass 30-day (`8,640`-step) 6-OOD + 2-Fairbanks + 10-day `lb_canary_panel.json` with `guarded = 0`.

---

## Active Pure-Stack Validation (`seed = 42`, `guarded = 0` on all cases)

Panels: **6-OOD** (`972800`, `972901`, `973000`, `973103`, `973200`, `973300`, `8,640` steps), **2-Fairbanks** (`fairbanks_1`, `fairbanks_8`, `8,640` steps), **10d LB-Canary** (`fairbanks_2`, `atlanta_1`, `denver_8`, `fairbanks_1`, `2,880` steps).

| Controller (`notebook`) | 30d 6-OOD Mean (PDH) | Δ `6-OOD` vs `P06` (`agg`/`avg`) | 30d Fairbanks (PDH) | 10d LB-Canary (PDH) | Δ Canary vs `P06` (`W/L`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v3_dualzero_base.ipynb` (`LB 0.00920`) | `0.012071` (`17.54`) | `+0.494%` / `+0.206%` | `0.030648` (`31.81`) | `0.016872` (`28.80`) | `+0.152%` (`1W/3L`) |
| `dualzero_gainclamp.ipynb` (`LB 0.00919`) | `0.011931` (`14.41`) | `-0.673%` / `-0.415%` | `0.030542` (`24.00`) | — | — |
| `v4_dualzero_preheat06.ipynb` (`LB 0.00916`) | `0.012012` (`21.81`) | `0.000%` / `0.000%` | `0.030615` (`39.49`) | `0.016846` (`38.87`) | `0.000%` (`0W/4T/0L`) |
| `v10_pure.ipynb` (`LB 0.00918`, `rejected/`) | `0.011906` (`18.31`) | `-0.880%` / `-0.544%` | `0.030438` (`36.40`) | `0.016780` (`38.68`) | `-0.394%` (`4W/0L`) |
| `v11_pure.ipynb` (**`LB 0.00915`**, `selected/`) | `0.011888` (**`17.05`**) | `-1.031%` / `-0.665%` | `0.030436` (`38.09`) | `0.016755` (`37.53`) | `-0.537%` (`4W/0L`) |
| **`v5_v12_safe.ipynb`** (**`LB 0.00913`**, `milestones/`) | **`0.011882`** (`17.44`) | **`-1.077%`** / `-0.721%` | `0.030411` (`38.22`) | `0.016746` (`37.60`) | `-0.591%` (`4W/0L`) |
| `v12_alt60.ipynb` (`LB 0.00925`, `rejected/`) | `0.011884` (`19.38`) | `-1.062%` / **`-0.755%`** | **`0.030375`** (`38.71`) | **`0.016743`** (`40.23`) | **`-0.611%`** (`4W/0L`) |
| `v12_max.ipynb` (`Ungraded`, `rejected/`) | `0.011886` (`19.28`) | `-1.045%` / `-0.742%` | `0.030377` (`39.08`) | `0.016743` (`40.44`) | `-0.609%` (`4W/0L`) |

### LB-Canary Calibration (`lb_canary_panel.json`, `2,880` steps)
Reproduces exact Kaggle LB ordering: `dualzero_safestack` (`LB 0.00923` → `0.016916`, `PDH 56.79`) > `v3_dualzero_base` (`LB 0.00920` → `0.016872`) > `dualzero_adapt_preheat` (`LB 0.00918` → `0.016860`) > `v4_dualzero_preheat06` (`LB 0.00916` → `0.016846`) > all 5 `v10`/`v11`/`v12` pure notebooks (`0.016743–0.016780`, `4W/0L`).

---

## Closed / Rejected Research Waves (Summary)

- **`V8_GC_Lo70/80` & `V9_GC_Lo65`:** `GAIN_LO >= 0.70` (or `0.65` with `V5` boiler) spiked `973300` PDH (`44.56–73.97`). `V8_GC_HiOnly` (`GAIN_HI=1.80` alone) was `0/4/0` (`+0.000%`), proving `GAIN_LO` drives 100% of `GainClamp`.
- **`V8_Obs_*` (`GAIN_RATE=0.02`, `DISTURBANCE_RATE=0.35`, `MASS_RATE=0.035`):** All 3 regressed (`+0.35%` to `+0.91%` in 10d screen).
- **`V9_AdaptiveGC75`, `V9_ColdRed65`, `V9_WarmRed30`, `V9_SafeCoast15`:** Regressed or flat in 10d screen.
- **`V12_PH_K85_H35`, `V12_PH_K100_H40`, `V12_PH_Long45`:** Aggressive preheat (`K >= 0.85` or `4.5 h` window) regressed on `fairbanks_1` (`0.047179–0.047209` vs `0.047100`).
- **`V11_GC_Hi150`, `V12_Drain35`, `V12_HW318`:** Neutral or slight `fairbanks_1` regression.
- **Notebook Verification:** All 5 final batch notebooks (`v12_safe`, `v12_alt60`, `v12_max`, `v11_pure`, `v10_pure`) passed 288-step `973300/minneapolis_blend` exact parity (`diff = 0.000e+00`, `guarded = 0`) and `verify_kaggle_notebook.py --steps 48`.
