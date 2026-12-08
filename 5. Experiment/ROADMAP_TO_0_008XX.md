# From 0.00928 to 0.008xx

Research handoff · 7 December 2026

**First priority: measure how much avoidable HVAC runtime remains on original CleanDrift.** The largest uncertainty is whether knowing the last departure and next arrival for each air handler would save enough energy *after paying for recovery*. Resolve that before building another occupancy estimator or tuning dispatch weights.

## The gap to close

CleanDrift and unmodified HotCD share the user-reported public score of 0.00928 at displayed precision. HotCD improved the official 30-case local mean by 0.775% over CleanDrift (0.00652807 versus 0.00657904), so this local improvement did not produce a visible public gain. Lower is better. The third column translates the target into an equivalent relative improvement on CleanDrift’s local 30-case mean of 0.00657904. It is a research benchmark, not a Kaggle prediction.

| Public target | Required reduction | Equivalent local mean |
|---|---:|---:|
| 0.00899 | 3.13% | 0.00637 |
| 0.00880 | 5.17% | 0.00624 |
| 0.00850 | 8.41% | 0.00603 |
| 0.00837 | 9.81% | 0.00593 |

## What currently limits progress

| Problem | Evidence and implication |
|---|---|
| The objective is dominated by energy and carbon | Across CleanDrift’s 30 official months, electricity accounts for about 48.64% of score and gas 50.67%, including their carbon terms. Direct discomfort contributes 0.69%. The fuel split is estimated from monthly bills and tariff bounds. Eliminating existing discomfort alone cannot supply the first 3.13%. New false releases can still create large penalties. |
| The biggest gas opportunity is also the hardest heating case | Fairbanks contributes 41.26% of local score, of which about 93.81% is gas. An 8.1% reduction in that gas contribution alone would reach the first target on this mix, *if everything else stayed equal*. Building 1’s cold month cost $3,207 in gas. Building 2 had more discomfort despite warmer weather. Separate heat loss, reheat and opening recovery before changing start times. |
| The controls couple neighboring rooms through shared equipment | Emptying one room can save reheat while its air handler still runs for another room. In Fairbanks building 1, V2Safe was already at maximum recirculation during its expensive hours. A damper trim removed only 0.047% of outdoor air in those hours and worsened comfort. Flow above the equipment minimum is not automatically recoverable. |
| Departure inference has two costly errors | Missed final departures waste energy. Premature releases can overheat occupied rooms. The Denver building 7 A5D-margin hybrid left one occupant in a released room as it reached 5.44°C above the limit. Thermal transients from fans, valves and shared walls can resemble a departure. Count errors by event and measure the energy or discomfort each error causes. |
| Existing safeguards can spend more than they save | In extreme Phoenix, unmodified HotCD’s 16,961 released room-intervals were all empty. The broad veto restored conditioning in 645 empty intervals and raised electricity cost 1.54%. The selective cool-weather veto gained 0.064% in score over HotCD across all 30, and only 0.00085% outside its two development cases. It is a targeted comfort measure. |
| A small average can hide a severe excursion | CleanDrift + A5D’s cooling margin won 24/30 but lost on overall mean score. Occupied time outside the band rose from 956 to 2,422 person-hours. Conversely, HotCD roughly halved discomfort severity while doubling out-of-band time relative to CleanDrift. Track both duration and severity, plus the worst room and time. |
| A weather label or building size is an unreliable proxy for load | Official Fairbanks monthly means span −21.4°C to +18.9°C. Building 2 was largest but cost about $9 per 100 occupied person-hours; smaller building 7 cost about $18. Different buildings receive different weather windows. The public score cannot establish that hidden weather is skewed toward extremes. |
| Current tests can overstate transferable gains | Three-day tests miss Monday recovery, holidays and multiweek estimator drift. A win on the case used to design a trigger is development evidence. Different controller parents, weather panels and simulator versions can also change rankings. Compare paired full months and reserve unseen buildings and occupancy seeds for validation. |
| Optimistic models leave out real constraints | A whole-building ideal-load model with perfect foresight gave large savings under low assumed ventilation. Its average temperature, unlimited delivery and omitted fan and pump costs make it unsuitable as a certified bound on the multi-zone simulator. Physical feasibility and observability are separate hurdles. |

[Weather, building, occupancy and cost measurements](dispatch_experiments/weather_building_cost_comfort.json) · [Full-month margin comparison](dispatch_experiments/cleandrift_a5d_month) · [Selective veto traces](dispatch_experiments/hotcd_selective_results)

## Experiments in priority order

| Order | Experiment | Decision it resolves |
|---|---|---|
| 1 | **Measure remaining departure headroom.** Replay exact CleanDrift against a diagnostic variant given each room’s true final departure. Keep its dispatch and morning recovery fixed. Add a second arm allowed to stop an air handler after its last room empties. Charge the entire month, including next-day recovery. | The difference between arms measures the extra value of coordinating rooms. Earlier perfect-departure probes gained 4.88–7.43% over Heating Economy on four short cases. CleanDrift already captures some of that benefit. If the full-month diagnostic falls short of 3.13%, that particular release strategy alone is insufficient on the training mix. |
| 2 | **Measure morning headroom separately.** Give a diagnostic scheduler the next first arrival per handler. Test feasible start times with the actual plant, holding afternoon decisions fixed. Split overnight, pre-opening and occupied energy. Inspect the earliest occupied rooms. | If morning savings dominate, learn recovery time from weather, recent temperatures, closure length and observed heating rate. A blanket long warm-up improved Fairbanks comfort but worsened score 1.85–2.79% in the five-day CleanDrift screen. |
| 3 | **Build only the predictor justified by those measurements.** For evening shutdown, estimate the probability anyone on the handler still needs conditioning before close. Compare building headcount, room residuals and a thermal model that accounts for adjacent rooms. Evaluate energy-weighted missed shutdowns and false releases. | Retain additional model complexity only when it improves full-month score and survives fresh buildings. Train with simulator occupancy labels; evaluate the deployable policy using only permitted observations. |
| 4 | **If timing is insufficient, investigate plant losses.** Trace Fairbanks gas by pre-opening recovery, central heating and terminal reheat wherever the kit exposes those flows. In Singapore and Phoenix, separate fan and cooling electricity, outdoor-air load, and simultaneous cooling and reheat. Compare periods serving just one occupied zone against fully occupied operation. | Rank opportunities by measured contribution to *score* and by controllable fraction. Apply one targeted change to the dominant loss before combining changes. Do not infer attainable savings from utility bills alone. |

## Where to look first

- **Fairbanks 1 and 2:** gas and morning capacity. Inspect valve saturation, delivered heat, occupied arrivals and thermal recovery. Earlier start helps only if recovery is late and capacity is available.
- **Singapore:** electricity dominates roughly 99.6% of CleanDrift’s score. Out-of-band time is already low. Measure the cost of keeping partly empty handlers on late in the day.
- **Phoenix 8 and Denver 7:** comfort stress tests. Check room-level peaks, occupied false releases and recovery after an incorrect decision. Extreme Phoenix 1 is also a negative control for unnecessary release vetoes.
- **Atlanta and held-out buildings:** check for regressions in ordinary weather and sensitivity to unfamiliar floor plans. Keep the development cases visible separately when reporting aggregate performance.

## Avoid repeating these unchanged

The experiment log covers broad damper trims, pulse/coast, heavier time-of-use weighting, fine cooling grids, global margin relaxation, generic earlier start, and vetoing all questionable releases. Their observed gains were small, reversed over a month, or cost comfort. A new test should identify what has changed in the parent, trigger, physical mechanism or evidence. Keep A5D + CleanDrift out of the promotion path. Use both tied public baselines when assessing transfer. Compare each candidate with its own parent on matched cases and report fresh-building results separately.

For every candidate, record the exact policy and kit revision, matched scenario and seed, mean score, electricity and gas cost, score components where available, outside person-hours, person-degree-hours, and worst occupied excursion. Report all 30 cases by weather, then repeat the chosen policy on fresh scenarios without retuning. Treat 0.00837 as a target requiring a separate 9.81% demonstration; crossing 0.00899 says little about whether the deeper target is reachable.

[Detailed experiment history and failed variants](EXPERIMENT_LOG.md) · [Dataset and generalization notes](DATASET_5X6_GENERALIZATION_NOTES.md)
