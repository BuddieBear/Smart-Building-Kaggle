# NeurIPS 2026 Smart Buildings Challenge — Heat-Balance Dispatch & Supervisory Control

Physics-identified HVAC dispatch, online thermal occupancy inference, back-loaded morning preheat, and bounded online gain identification for unseen commercial buildings without retraining.

---

## Repository Layout

- `submissions/milestones/` — Main LB progression milestones (`v0_baseline.ipynb` `0.00953` -> `v1_triple_v2safe.ipynb` `0.00949` -> `v2_v2safe_cleandrift.ipynb` `0.00928` -> `v3_dualzero_base.ipynb` `0.00920` -> `v4_dualzero_preheat06.ipynb` `0.00916` -> `v5_v12_safe.ipynb` **`0.00913`**).
- `submissions/selected/` — LB-winning pure parent (`v11_pure.ipynb` **`0.00915`**), `dualzero_gainclamp.ipynb` (`0.00919`), and the selected core ancestors (`long_setback.ipynb` `0.00951`, `heat_economy.ipynb` `0.00949`, `cd_super.ipynb` `0.00923`, `stablecoolingeconomizer.ipynb` `0.00922`).
- `submissions/rejected/` — Non-milestone intermediate checkpoints, negative-result ablations (`v10_pure.ipynb` `0.00918`, `v12_alt60.ipynb` `0.00925`, `v12_max.ipynb`, `dualzero_adapt_preheat.ipynb` `0.00918`, `dualzero_safestack.ipynb` `0.00923`, `v5_precharge_clean.ipynb`, `v7_*`), and retired branches, preserved for reproducibility.
- `baselines/` — Public reference notebooks (`Heat-Balance Dispatch_Thermal Occupancy Sensing.ipynb`, `sbx-ctrl-y.ipynb`, `alifeofavibecoder.ipynb`, `smart-buildings-cpu-b-occupancy-explained.ipynb`, `smart-buildings-competition-beginner-friendly.ipynb`).
- `experiments/` — Shared experiment log (`EXPERIMENT_LOG.md`), controller source modules (`dispatch_experiments/core_v5..v12.py`, `rc_mpc_core.py`, `breakthrough_experiments.py`, `combined_experiments.py`), `lb_canary_panel.json`, verification harness (`verify_kaggle_notebook.py`), and cached 30-day / 10-day evaluation JSONs (`dispatch_experiments/breakthrough_results_ood/`).
- `experiments/colab/` — Google Colab parallel experiment runner and bundler.
- `data/` — Generated 36+36 OOD panel (`expanded_panel/`) and external 2023 weather validation strips (`observed_weather_2023/`).
- `docs/` — [VERSION_LINEAGE.md](docs/VERSION_LINEAGE.md) (full inheritance mindmap & 5-layer summary), technical reports, and dataset notes.
- `2. Simulator kit/` & `neurips-2026-smart-buildings/` — Competition simulator, `.venv`, and evaluation data (gitignored).

---

## Selected Pure-Stack Progression & Final Submission Batch

All notebooks in `submissions/selected/` exclude the LB-regressing `CpuBHotWater`/`PrechargeCleanHotWater` + `StrictHolidayConfirm` (`+0.00005` to `+0.00006`) and `/lead_scale` preheat attenuation (`+0.00002`), and run with `guarded = 0` across every validation case.

| Notebook (`submissions/selected/` & `submissions/milestones/`) | 30d 6-OOD (PDH) | 30d 2-Fairbanks (PDH) | 10d LB-Canary (PDH) | Kaggle Public LB |
| :--- | :---: | :---: | :---: | :---: |
| **`v5_v12_safe.ipynb`** (`milestones/`) | **`0.011882`** (`17.44`) | `0.030411` (`38.22`) | `0.016746` (`37.60`, `4W/0L`) | **`0.00913`** |
| `v11_pure.ipynb` (`selected/`) | `0.011888` (**`17.05`**) | `0.030436` (`38.09`) | `0.016755` (`37.53`, `4W/0L`) | **`0.00915`** |
| `v4_dualzero_preheat06.ipynb` (`milestones/`) | `0.012012` (`21.81`) | `0.030615` (`39.49`) | `0.016846` (`38.87`) | **`0.00916`** |
| `dualzero_gainclamp.ipynb` (`selected/`) | `0.011931` (`14.41`) | `0.030542` (`24.00`) | — | **`0.00919`** |
| `v3_dualzero_base.ipynb` (`milestones/`) | `0.012071` (`17.54`) | `0.030648` (`31.81`) | `0.016872` (`28.80`) | **`0.00920`** |

## Key Negative Results (`submissions/rejected/`)

- **Weakening / dividing preheat by `lead_scale`** (`dualzero_adapt_preheat.ipynb` `0.00918`, `dualzero_preheat40_drain.ipynb` `0.00918`, `v7_afternoon_cooling.ipynb` `0.00924` vs `v7_preheat06.ipynb` `0.00922`): costs **`+0.00002`** on LB by shrinking preheat back-loading on slow/cold buildings.
- **`CpuBHotWater` / `PrechargeCleanHotWater` + `StrictHolidayConfirm (0.50 h)`** (`dualzero_safestack.ipynb` `0.00923`, `v5_precharge_clean.ipynb` `0.00924`, `v7_afternoon_cooling.ipynb` `0.00924`, `v7_preheat06.ipynb` `0.00922`): costs **`+0.00005` to `+0.00006`** on LB due to unbilled tank cooling + morning recharge overcharge and premature morning shutoff. Caught offline by `experiments/dispatch_experiments/lb_canary_panel.json`.

---

## Validation Data (`data/`)

- `expanded_panel/` & `export_expanded_panel.py` — Generated 36-training + 36-validation unseen OOD panel (`manifest_6x6.json`, `training/`, `validation/`, `results/`, `overlapguard_peer_comparisons.csv`).
- `observed_weather_2023/` — External 2023 observed weather strips (`raw/`, `csv/`, `presets/`, `prepare.py`, `manifest.json`) and Colab runners for out-of-kit weather validation.
- `remaining_occupant/` — Occupancy-attribution and `GuardedLikelyOccupant` test cases/comparisons across buildings `961900` and `972800`–`973300`.
- `slowest_room_december/` — December cold/slow-building startup tests (`albuquerque_2023-12-01`, `boston_2023-12-01`, buildings `842622`, `842921`).
- `unseen_feb_sep/` — Unseen February (`boston`) and September (`miami`) scenarios for cooling airflow (`airflow_ablation/`) and occupancy (`attribution/`) ablations.
- `december_delay_dose/`, `short_heat_screen/`, `cooling_rate_screen/`, `cold_margin_hold/` — Targeted diagnostic and sensitivity screens.

---

## Provenance, Baselines Explored & Self-Built vs. Reused

- **Baselines & Algorithms Surveyed (`baselines/` & `experiments/`):**
  - `HeatBalanceDispatchPolicy` (`baselines/Heat-Balance Dispatch_Thermal Occupancy Sensing.ipynb`, adapted from `nmindui`'s Apache-2.0 notebook, LB `0.00953`) — **selected as our foundation** for its analytical AHU/VAV/coil dispatch and `guarded = 0` stability.
  - Public community baselines tested for comparison & ideas: `alifeofavibecoder.ipynb` (`0.00946`), `smart-buildings-cpu-b-occupancy-explained.ipynb` (`0.00953`, whose `GatedRelease`/tank-cooling ideas were tested and rejected on LB), `smart-buildings-competition-beginner-friendly.ipynb` (`0.00963`), and `sbx-ctrl-y.ipynb` (`0.00981`).
  - Explicit RC-identification + multi-step MPC prototype (`experiments/dispatch_experiments/rc_mpc_core.py`) — tested as an alternative core architecture before focusing on the faster, analytical `HeatBalanceDispatchPolicy` lineage.
- **Reused Upstream vs. Team-Built Code:**
  - **Reused upstream:** Official `smart-buildings-2026/starter-kit` simulator/inference wrapper and `Cell 2` (`HeatBalanceDispatchPolicy`, Apache-2.0) in the milestone notebooks.
  - **Team-built:** All controller layers from `v1` through `v5` (`GroupPolicy`, `HeatingEconomy`, `TripleCombinedV2Safe`, `V2CD_SuperV3`, `StableCoolingEconomizer`, `ArrivalCapDualZeroMixin`, `PontryaginPreheatMixin`, `GainClampMixin`, `AfternoonCoolingMixin`, `BoilerTankDrainMixin`, `NarrowHalfHMixin`, `Pump1001Mixin`), plus the 30-day unseen OOD & `lb_canary_panel.json` evaluation harness and negative-result ablations.
- **AI Tooling & Verification:** AI coding assistants helped refactor modular ablation scripts, automate parallel 30-day evaluations, and draft documentation. Every physical mechanism, hyperparameter, and submitted notebook was independently verified by the team via exact code-parity checks (`diff = 0.000e+00`), `verify_kaggle_notebook.py` (`guarded = 0`), 30-day unseen OOD + LB-Canary benchmarks, and live Kaggle Leaderboard grading.

---

## Quick Verification

```powershell
& "2. Simulator kit\starter-kit-main\.venv\Scripts\python.exe" -c "import sys; sys.path.insert(0, 'experiments/dispatch_experiments'); import core_v12; print(list(core_v12.build_policies().keys()))"
& "2. Simulator kit\starter-kit-main\.venv\Scripts\python.exe" "experiments\dispatch_experiments\verify_kaggle_notebook.py" "submissions\milestones\v5_v12_safe.ipynb" --steps 48
```
