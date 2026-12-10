# NeurIPS 2026 Smart Buildings — Organized Workspace

Clean directory layout containing only essential baselines, milestone LB submissions, top active candidates, core evaluation harnesses, and active validation datasets.

## Folder Map

### `1. Baselines/` — Original Reference Baseline
- `Heat-Balance Dispatch_Thermal Occupancy Sensing.ipynb` — Original 3-layer Physics-MPC baseline (**LB `0.00951`**).

### `2. Simulator kit/` & `neurips-2026-smart-buildings/`
- Official competition simulator (`.venv` Python environment) and Kaggle evaluation gateway/data.

### `3. Our Solutions/` — Current LB Leaders & Active Top Candidates
| Notebook | Role / Status | Kaggle LB |
| :--- | :--- | ---: |
| `StableCoolingEconomizer - Kaggle submission.ipynb` | **Tied #1 LB leader** (`PersistentDeparture` + stable cooling airflow) | **`0.00922`** |
| `GuardedDepartureEconomizer - Kaggle submission.ipynb` | **Tied #1 LB leader** (`ForecastEconomizer` + heating-guarded departures) | **`0.00922`** |
| `V2CD_SuperV3 - Kaggle submission.ipynb` | Core all-weather `CleanMax` + `SafeRLS` + `PerAHULead` parent | **`0.00923`** |
| `OverlapEconomizer - Kaggle submission.ipynb` | Best 36+36 fresh-panel hybrid (`OverlapGuard` + `ForecastEconomizer` + `StableCooling`) | Pending |
| `V2CD_SuperV4c_C7_OverlapGuard - Kaggle submission.ipynb` | Patched `MultiStepV2` + `ColdSeventhHour` (`OverlapGuard` parent) | `0.00924` |
| `ConfirmedFanEconomizer - Kaggle submission.ipynb` | Cleanest `FanAware` repair (fixes room 27 FP on Denver blend) | Pending |
| `GuardedLikelyOccupant - Kaggle submission.ipynb` | Strong `GuardedDeparture` cold-repair (`-6.06%` Minneapolis, `-5.25%` Albuquerque) | Pending |
| `GuardedColdMargin - Kaggle submission.ipynb` | Latest `GuardedLikelyOccupant` refinement (`0.20 K` cold-deficit gate) | Pending |
| `QuorumStorageEconomizer - Kaggle submission.ipynb` | Latest targeted storage/quorum candidate | Pending |
| `LastOccupantQuorumEconomizer - Kaggle submission.ipynb` | Latest last-occupant quorum candidate | Pending |
| `Fan reset - Kaggle submission.ipynb` | Base class loader required by `combined_experiments.py` (`SUBMISSION_NB`) | Base |

### `4. Submission/` — Milestone LB Archive
- `heat-balance-dispatch-heating-economy.ipynb` — **`LB 0.00949`** (`HeatingEconomy` baseline)
- `TripleCombinedV2Safe.ipynb` — **`LB 0.00949`** (`V2Safe` foundation)
- `V2Safe_HotCD_Final - Kaggle submission.ipynb` — **`LB 0.00928`** (`CleanDrift` + `HotOpt` milestone)
- `CleanDriftRecoveryFloor_v1.ipynb` — **`LB 0.00925`** (`WinterCleanDrift` + `PerAHULead` + `RecoveryFloor`)

### `5. Experiment/` — Shared Log & Active Harnesses
- `EXPERIMENT_LOG.md` — Single source of truth for all experiments, LB scores, and DO NOT RETRY rules.
- `DATASET_5X6_GENERALIZATION_NOTES.md` — Dataset structure and generalization audit.
- `dispatch_experiments/` — Core runners (`combined_experiments.py`, `cold_shoulder_experiments.py`, `fresh_panel_dec09.py`, `combined_economizer_panel.py`, `verify_kaggle_notebook.py`, `validate_against_lb.py`, `validation_set.json`) + cached 30-day baselines (`combined_results/`, `random_scenarios/`, `fresh_panel_dec09/`, `public_proxy/`).

### `6. Data/` — Active Fresh & Unseen-Weather Validation Data
- `expanded_panel/` — 36+36 fresh generated training & validation layouts/weathers.
- `observed_weather_2023/` — Unseen 2023 station weather (Seattle, Albuquerque, Boston, Miami) & Colab bundles.
- `remaining_occupant/` & `short_heat_screen/` — Latest Dec 10 `GuardedLikelyOccupant` / `GuardedColdMargin` results.

### Root Documentation
- `Bao_Cao_Ky_Thuat_Smart_Buildings_HVAC.docx` — Full Vietnamese technical report (baseline + every version + experiments).
- `Cách hoạt động.docx` & `version_evolution_lineage.md` — Architecture notes & version lineage.
- `AGENTS.md` — Shared experiment logging contract.
