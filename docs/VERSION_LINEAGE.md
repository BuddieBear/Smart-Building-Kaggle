# Controller Version Lineage

Inheritance hierarchy and 5-layer architecture from `[version 0]` (`v0_baseline`, `LB 0.00953`) through `[version 4]` (`v4_dualzero_preheat06`, `LB 0.00916`) to the final pure-stack batch (`v12_safe.ipynb`, `v12_alt60.ipynb`, `v12_max.ipynb`, `v11_pure.ipynb`, `v10_pure.ipynb`).

## Inheritance Mindmap

```mermaid
flowchart TD
    HBD["[v0] HeatBalanceDispatchPolicy (v0_baseline, 0.00953)"]
    GP["GroupPolicy (long_setback, 0.00951)"]
    HE["HeatingEconomy (heat_economy, 0.00949)"]
    TC["[v1] TripleCombinedV2Safe (v1_triple_v2safe, 0.00949)"]
    CD["[v2] V2Safe_CleanDrift (v2_v2safe_cleandrift, 0.00928)"]
    HCD["V2Safe_HotCD_Final (v2safe_hotcd, 0.00928)"]
    CRF["CleanDriftRecoveryFloor (cleandrift_recovery_floor, 0.00925)"]
    V3["V2CD_SuperV3 (cd_super, 0.00923)"]

    HBD --> GP --> HE --> TC
    TC --> CD
    TC --> HCD
    TC --> CRF
    TC --> V3

    %% Rejected Overlap branch
    V4C["superv4c_overlap_guard (0.00924)"]
    OE["overlap_economizer (0.00924) -> overlap_arrival_cap (0.00925)"]
    V3 --> V4C --> OE

    %% StableCooling -> DualZero branch
    GD["guarded_departure (0.00922)"]
    SCE["stablecoolingeconomizer (0.00922)"]
    AZ["[v3] dualzero_base (v3_dualzero_base, 0.00920)"]
    V3 --> GD
    V3 --> SCE --> AZ

    %% DualZero children
    GC["dualzero_gainclamp (0.00919)"]
    DP40["dualzero_preheat40_drain (0.00918)"]
    AP["dualzero_adapt_preheat (0.00918)"]
    P06["[v4] dualzero_preheat06 (v4_dualzero_preheat06, 0.00916)"]

    AZ --> GC
    AZ --> DP40
    AZ --> AP
    AZ --> P06

    %% Retired SafeStack / V5 / V7 / V8 branches
    SS["dualzero_safestack (0.00923)"]
    V5["v5_precharge_clean (0.00924) -> v7_afternoon_cooling (0.00924)"]
    V7P["v7_preheat06 (0.00922) -> v8_champion / v8_best_combo (retired)"]
    AP --> SS
    AP --> V5
    P06 --> V7P

    %% Pure LB-Proven Stack (Final 5-Notebook Batch)
    V10["v10_pure (Batch #5 | OOD 0.011906)"]
    V11["v11_pure (Batch #4 | OOD 0.011888 | PDH 17.05)"]
    V12S["v12_safe (Batch #1 | OOD 0.011882 #1)"]
    V12A["v12_alt60 (Batch #2 | FB 0.030375 #1 / Canary #1)"]
    V12M["v12_max (Batch #3 | OOD 0.011886)"]

    P06 --> V10 --> V11
    V11 --> V12S
    V11 --> V12A
    V11 --> V12M

    style P06 fill:#d4edda,stroke:#28a745,stroke-width:2px
    style GC fill:#d4edda,stroke:#28a745
    style V10 fill:#cce5ff,stroke:#004085,stroke-width:2px
    style V11 fill:#cce5ff,stroke:#004085,stroke-width:2px
    style V12S fill:#b8daff,stroke:#004085,stroke-width:3px
    style V12A fill:#b8daff,stroke:#004085,stroke-width:3px
    style V12M fill:#cce5ff,stroke:#004085,stroke-width:2px
    style SS fill:#f8d7da,stroke:#dc3545
    style V5 fill:#f8d7da,stroke:#dc3545
    style V7P fill:#f8d7da,stroke:#dc3545
    style AP fill:#f8d7da,stroke:#dc3545
    style DP40 fill:#f8d7da,stroke:#dc3545
    style V4C fill:#f8d7da,stroke:#dc3545
    style OE fill:#f8d7da,stroke:#dc3545
```

## 5-Layer Architectural Summary

- **Layer 1 — Heat-Balance Dispatch Core** (`v0_baseline` → `v1_triple_v2safe`, `0.00953 → 0.00949`): Online RC observer, closed-form AHU/VAV dispatch, fan static-pressure reset, 8-point economizer, and 5-min closing coast.
- **Layer 2 — Thermal Occupancy Inference** (`v2_v2safe_cleandrift` → `cd_super` → `stablecoolingeconomizer` → `v3_dualzero_base`, `0.00928 → 0.00920`): CleanDrift + separation-guarded RoomHeatObserver departure attribution, mild-weather cooling airflow sizing, and exact-zero-FP morning arrival capacity bounds.
- **Layer 3 — Back-Loaded Morning Preheat** (`v4_dualzero_preheat06`, `0.00920 → 0.00916`): Constant-slope `PontryaginPreheatMixin` (`K = 0.60–0.70, SAFE_H = 0.35`) cutting early-morning envelope heat loss.
- **Layer 4 — Bounded Online Gain Identification** (`dualzero_gainclamp`, `0.00920 → 0.00919`): `GainClampMixin` prevents disturbance noise from dragging `self.gain` down to `0.35 * gain0` (`0.55–0.60 * gain0` floor in `V10`/`V11`/`V12`).
- **Layer 5 — Pure-Stack Plant & Margin Refinements** (`v10_pure` → `v12_safe` / `v12_alt60` / `v12_max`): `AfternoonCoolingMixin`, `BoilerTankDrainMixin` (off-hours/closing only), `HOT_WATER_ACTIVE = 322 K`, `1 K` cooling grid, `0.5 h` daytime margin narrowing (`NarrowHalfHMixin`), and `1.005x` pump sizing (`Pump1001Mixin`).
