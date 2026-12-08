# Improving CleanDrift on the Smart Buildings simulator

## V1 release and complete training results

The frozen v1 notebook is [CleanDriftRecoveryFloor_v1.ipynb](../4.%20Submission/CleanDriftRecoveryFloor_v1.ipynb). Its SHA-256 digest is `434c2b01b4636962b6fab5002d09d3d5999a35df4866db69657b27cd3346f119`. Its bytes match the notebook verified through the local Kaggle gateway and a 2,400-step replay. On 8 December 2026 the user reported a public Kaggle score of **0.00925** for CD_RecoveryFloor. The displayed score is **0.32% lower** than the reported 0.00928 for CleanDrift and HotCD. The public result gives no component or case breakdown. The final private score is unknown.

Across the 30 official months, v1 won 28 against original CleanDrift. Its mean score was 0.00651250 versus 0.00657904 (1.012% lower). Discomfort severity fell from 181.10 to 72.02 person-degree-hours, outside time from 955.67 to 913.00 person-hours, and peak occupied excursion from 5.06 K to 4.07 K. Electricity cost fell 0.228% and gas cost fell 1.114%. All pairs have matching occupancy digests. Three severe-cold cases used dedicated v1 simulations and 27 use the identical Staged trajectory where the weather rules out activation. Against HotCD the 30-case score fell 0.239% and severity fell 19.77%. HotCD had the lower score in 18 individual cases.

| Weather | Cases | CleanDrift score | Candidate score | Score change | Electricity | Gas | Outside person-hours | Person-degree-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Atlanta | 6 | 0.00415879 | 0.00413893 | -0.48% | -0.25% | -0.32% | -1.24% | -60.82% |
| Denver | 6 | 0.00328859 | 0.00324247 | -1.40% | -0.85% | -1.18% | +5.86% | -45.01% |
| Fairbanks | 6 | 0.01357099 | 0.01343800 | -0.98% | +2.67% | -1.22% | -5.88% | -41.23% |
| Phoenix | 6 | 0.00643404 | 0.00632979 | -1.62% | -0.42% | -0.42% | -14.54% | -87.89% |
| Singapore | 6 | 0.00544280 | 0.00541329 | -0.54% | -0.31% | +0.00% | -20.15% | -94.50% |
| All | 30 | 0.00657904 | 0.00651250 | -1.01% | -0.23% | -1.11% | -4.46% | -60.23% |

The score improvement was 1.012 percentage points relative to original CleanDrift. Of that, 0.418 points came from reduced productivity regret and 0.594 from combined energy and carbon costs, using the simulator's configured reward weights. V1 improved mean score in all six buildings. Aggregate discomfort severity increased 23.56% in building 4 and 10.07% in building 5, even though the pooled severity decreased. The two case-level score losses were building 1/Denver 7 (+0.11%) and building 5/Fairbanks 5 (+0.45%).

[Training results against CleanDrift](dispatch_experiments/staged_cleandrift_results/CleanDriftRecoveryFloor_vs_V2Safe_CleanDrift_training_8640.json) · [Training results against HotCD](dispatch_experiments/staged_cleandrift_results/CleanDriftRecoveryFloor_vs_V2Safe_HotCD_Final_training_8640.json)

## Transfer to five generated buildings

All five 8,640-step months are complete. V1 lowered the mean score 0.496% against original CleanDrift (0.01175376 to 0.01169550). It won in Fairbanks and Phoenix. Pooled discomfort severity increased from 224.77 to 249.39 person-degree-hours (+10.95%), and outside time increased from 310.58 to 355.00 person-hours (+14.30%). Gas cost fell 1.81% and electricity cost rose 0.33%. For each pair, the seed, weather month and total person-hours match. The new Singapore baseline also matches the per-room occupancy digest. The four older baseline files omit both the digest and peak excursion.

| Generated layout / weather | Original CleanDrift | V1 | Score change | Discomfort severity change | Outside person-hours change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5739 / Atlanta 4 | 0.00788120 | 0.00788142 | +0.003% | +9.60% | −9.89% |
| 7158 / Denver 5 | 0.00506728 | 0.00507562 | +0.165% | −43.73% | +5.88% |
| 1457 / Fairbanks 8 | 0.02746776 | 0.02704404 | −1.543% | +11.89% | +8.69% |
| 6776 / Phoenix 7 | 0.00405806 | 0.00404358 | −0.357% | −12.57% | −22.03% |
| 1337 / Singapore 1 | 0.01429451 | 0.01443282 | +0.968% | +10.81% | +17.39% |

Singapore layout 1337 accounts for 20.64 of the 24.62 additional person-degree-hours (83.84%). At 06:50 on 21 February both policies recorded their largest occupied cooling excursion in room 38. Original CleanDrift was 2.55 K above the upper limit and v1 was 3.66 K above. The configured comfort day begins at 06:00. Tracing this handler's cooling command and delivered airflow from before opening through 06:50 would distinguish a late start from a capacity or allocation problem. On the official six Singapore months v1 reduced severity 94.50%. These results show how strongly the building layout and month affect transfer. [Five matched results](dispatch_experiments/staged_cleandrift_results/CleanDriftRecoveryFloor_vs_V2Safe_CleanDrift_validation_8640.json)

## Follow-up experiments against the frozen v1

The first three comparisons cover the official 30 months. For the cold morning rules, three months reached the outdoor trigger and used dedicated simulations. The other 27 reproduce v1 exactly. The learned departure test uses six full months. All changes in the table are relative to v1 on the same cases. Lower is better in every column.

| Control change | Cases | Mean score change | Discomfort severity | Outside person-hours | Score wins / ties / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Use HotCD for a month if the first outdoor reading exceeds the occupied cooling limit | 30 | −0.115% | +4.79% | +39.07% | 9 / 21 / 0 |
| Restore baseline warm-up on ordinary severely cold mornings | 30 | +0.120% | −3.00% | +0.64% | 0 / 27 / 3 |
| Only restore an air handler's ordinary warm-up after its last sampled opening missed the heating limit | 30 | +0.029% | −1.61% | −0.80% | 1 / 27 / 2 |
| Learn individual room departures on original CleanDrift | 6 | +0.384% | +19.98% | +6.15% | 4 / 0 / 2 |
| Reconstruct return-air and valve heat when estimating room occupancy | 3 | −0.060% | +2.25% | +2.73% | 2 / 1 / 0 |

The hot-start selector switched in nine cases. Each switch increased occupied discomfort severity and outside time. Opening-miss memory restored 394 five-minute air-handler intervals in Fairbanks building 1, 126 in building 2 and 13 in building 8. Building 2 recorded the only score gain, 0.039%, with severity up 3.80%. In building 1 severity fell 3.84% but score rose 0.131%. Keep v1's existing long-closure rule. Against its own original CleanDrift parent, the learned-departure controller won six of six scores (−0.292% pooled) but increased severity 7.45%.

Even choosing the lowest-scoring controller independently after seeing each month's results among CleanDrift, HotCD and v1 would give a mean of 0.00650338. That is only 0.140% below v1. This is a hindsight bound for choosing among these three complete monthly trajectories. Achieving a materially larger improvement requires changes within the month or a different controller.

The return-air experiment used delayed room temperatures plus commanded airflow, recirculation and valve positions to correct the occupancy estimate. Denver building 7 and Fairbanks building 8 saved 0.183% and 0.064% in score respectively, with occupied severity up 2.42% and 2.55%. Phoenix building 8 tied v1. The average absolute heat correction was 0.35 W, 2.44 W and 0.0012 W per corrected room interval respectively. These results do not justify changing the released notebook. [Three matched months](dispatch_experiments/staged_cleandrift_results/CleanDriftReturnAir_vs_CleanDriftRecoveryFloor_training_8640.json)

On the generated panel only Fairbanks activated the two ordinary-opening rules. Relative to v1 there, restoring warm-up on every severely cold morning raised the score 0.772% and severity 1.34%. Restricting it to previously missed openings raised the score 0.095%, lowered severity 0.33%, and raised outside time 0.98%. The hot-start selector used v1 on every generated layout. [Opening-miss results](dispatch_experiments/staged_cleandrift_results/CleanDriftOpeningMiss_vs_CleanDriftRecoveryFloor_validation_8640.json) · [Unrestricted morning warm-up](dispatch_experiments/staged_cleandrift_results/CleanDriftFrozenStarts_vs_CleanDriftRecoveryFloor_validation_8640.json)

## Historical pause checkpoint, 8 December 2026

**Paused at the user's request. All experiment workers were stopped after saving the results.** The leading candidate is CleanDriftRecoveryFloor. On 28 of 30 official training months it won 26 cases, reducing score from 0.00652478 to 0.00646573 (0.905%), occupied discomfort severity from 147.24 to 71.60 person-degree-hours (51.37%), and outside time from 933.25 to 908.67 person-hours (2.63%). Electricity cost fell 0.25% and gas cost fell 1.11%. On the same 28 months it also lowered score 0.292% and severity 19.29% versus HotCD. Three severe-cold training cases were simulated with the fix; the other 25 use the identical Staged trajectory because the outdoor trigger cannot activate. All 28 training comparisons have matching room occupancy digests.

| Weather | Cases | CleanDrift score | Candidate score | Score change | Electricity | Gas | Outside person-hours | Person-degree-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Atlanta | 6 | 0.00415879 | 0.00413893 | -0.48% | -0.25% | -0.32% | -1.24% | -60.82% |
| Denver | 6 | 0.00328859 | 0.00324247 | -1.40% | -0.85% | -1.18% | +5.86% | -45.01% |
| Fairbanks | 6 | 0.01357099 | 0.01343800 | -0.98% | +2.67% | -1.22% | -5.88% | -41.23% |
| Phoenix | 5 | 0.00583180 | 0.00575511 | -1.31% | -0.52% | -0.42% | -6.85% | -79.58% |
| Singapore | 5 | 0.00548490 | 0.00546969 | -0.28% | -0.33% | +0.00% | +3.13% | +16.25% |
| All | 28 | 0.00652478 | 0.00646573 | -0.90% | -0.25% | -1.11% | -2.63% | -51.37% |

The worst occupied excursion fell from 4.794 K to 4.071 K. In Fairbanks building 1 the unguarded staged warm-up had produced a 5.054 K shortfall at 06:35 on January 9. In building 2 the safeguard improved score 3.98% and reduced discomfort severity 79.24%, but its peak rose from 3.257 to 3.705 K. On the two completed generated layouts (Fairbanks and Denver), mean score improved 1.277%, with 11.87% higher severity and 8.63% more time outside the band. No hidden Kaggle result has been measured. A 3.125% hidden-score reduction would be needed for 0.00899.

**Remaining full months for the leading candidate:** building 8 with Phoenix 4 and Singapore 7. The generated Atlanta 4, Phoenix 7 and Singapore 1 layouts are also pending. Several auxiliary experiments have unfinished cases. The [paused result inventory](dispatch_experiments/staged_cleandrift_results/paused_checkpoint.json) records every complete raw case and all matched comparisons.

| Other experiment | Completed comparison against original CleanDrift |
| --- | --- |
| Staged recovery without the severe-cold safeguard | 28 months. Score down 0.795%, severity down 41.35%, worst excursion up 5.44%. |
| Temperature-based selection on the first observation | All 30 months, using the exact rollout of the selected branch. Score down 0.389%, severity down 13.28%. Eight wins, 21 ties, one loss. |
| Apply the safeguard on ordinary mornings as well | 27 available matched months. Score down 0.605% and severity down 41.67%. |
| Learned departure detector | Five of six selected full months. Score down 0.290%, severity up 7.45%. |
| Conservative morning arrival estimate | Three full months. Zero extra room interventions beyond Staged. |
| Probability-based room release and economizer variants | Five-day screen results below, including the failed lower-confidence release. |

### Resuming without repeating runs

First inspect the running simulator processes and count the JSON files in the result directory by policy and episode length. Each completed case is written atomically. The jobs in this checkpoint were stopped. A later chat may have restarted them. The runner reuses complete files, but two concurrent invocations for the same unfinished case can both start it. Only start a missing job once the previous invocation is gone.

From the workspace root in PowerShell, use these paths:

```powershell
$simPython = './2. Simulator kit/starter-kit-main/.venv/Scripts/python.exe'
$run = './5. Experiment/dispatch_experiments/staged_cleandrift.py'
$compare = './5. Experiment/dispatch_experiments/compare_staged_cleandrift.py'
$cold = @('building_train_1/fairbanks_1', 'building_train_2/fairbanks_2', 'building_train_8/fairbanks_8', 'random/building_rand_1457/fairbanks_8')
```

| Work | Resume command if interrupted |
| --- | --- |
| All 30 Staged training months | `& $simPython $run --policies CleanDriftStaged --workers 8` |
| Five generated layouts | `& $simPython $run --policies CleanDriftStaged --panel validation --workers 2` |
| Missing generated-layout baseline | `& $simPython $run --policies V2Safe_CleanDrift --cases random/building_rand_1337/singapore_1 --workers 1` |
| Long-closure and ordinary-morning safeguards | `& $simPython $run --policies CleanDriftRecoveryFloor CleanDriftFrozenStarts --cases @cold --workers 3` |
| Six learned-departure months | `& $simPython $run --policies CleanDriftLearnedDeparture --cases building_train_1/fairbanks_1 building_train_8/fairbanks_8 building_train_7/denver_5 building_train_1/atlanta_2 building_train_4/phoenix_8 building_train_2/singapore_1 --workers 2` |
| Recompute a training comparison | `& $simPython $compare CleanDriftRecoveryFloor --save` |
| Recompute a generated-layout comparison | `& $simPython $compare CleanDriftRecoveryFloor --panel validation --save` |

Use `--base V2Safe_HotCD_Final` for the second baseline. First-reading branch checks are finished on all 35 layouts and weather strips. Both probability screens, the afternoon room-count diagnostic, the economizer screen, and all three month-long arrival-bound runs are complete. Notebook verification is described below. No submission to Kaggle was made.

## Question and comparison

The reported Kaggle score for V2Safe_CleanDrift is 0.00928. Reaching 0.00899 requires a 3.125% reduction on the same hidden cases. The simulator's training score averages the absolute mean per-step reward across equally weighted building–weather pairs. A local score below 0.009 has no special significance because the local and hidden cases differ.

Full-month comparisons use 8,640 five-minute steps and seed 42. The official manifest comprises six buildings and five weather stations. For training cases we check the replay's per-room occupancy digest against the saved baseline. Outside person-hours count occupied time beyond the comfort band, person-degree-hours also weight the size of the excursion, and peak excursion records the worst occupied room at any step. Electricity and gas are simulator costs. The score also incorporates emissions and productivity regret.

## Hypotheses tested

| Candidate | Parent and change |
| --- | --- |
| CleanDriftStaged | Combines the earlier winter departure detector, independently learned air-handler start times, an 8 K heating and 7 K cooling setback for inferred-empty rooms, and a lower water-temperature command in the last 25 minutes of the scheduled day. The original empty-room setbacks were 3 K for heating and 10 K for cooling. |
| CleanDriftColdStart | Before the first action, selects Staged if the median outdoor sensor reads below 5°C. Otherwise it uses original CleanDrift. This is the original controller's cold-ambient threshold. The selection persists for that episode and uses no weather labels or future observations. Its exact monthly result can therefore be taken from the selected parent's matched rollout. |
| CleanDriftArrivalBound | Adds a conservative morning room-occupancy estimate to Staged. A clear arrival signal elsewhere can rule out a room when its own signal is clean. In the afternoon, confirmed departures can justify a 1 K setback for a room that never reached full capacity. |
| CleanDriftLearnedDeparture | Adds a per-room recursive regression to original CleanDrift. It learns how changes in airflow and valve heat affect temperature during unchanged building headcount. Extra high-confidence departures authorize up to 1 K of setback. |
| CleanDriftDepartureProbability | Tracks a distribution of possible remaining headcounts in each room. Thermal evidence changes the likelihood of a departure, and a shared multiplier matches the sum of expected departures to the measured building count. Below half peak occupancy, a room estimated at least 97.5% likely empty can receive a 1 K setback. The evaluation separately counts the occupied rooms that actually received this change. |
| CleanDriftEconomizerStorage | Adds a damper adjustment to original CleanDrift. When the fan is already at minimum pressure and using cold outdoor air, give additional airflow to near-limit rooms with positive estimated heat loads. It does not request a fan start, reheat or mechanical cooling. |
| CleanDriftRecoveryFloor | Changes Staged's morning control after a long closure. When outdoor temperature is at most −15°C and an air handler serves a room more than 2 K below the comfort band, preserves the warm-up target original CleanDrift would have applied to that handler. Other handlers keep their independent starts. |
| CleanDriftDepartureReference | Diagnostic comparison on original CleanDrift. During departures it substitutes the previous interval's simulator-measured room occupancy and applies an 8 K heating or 10 K cooling setback to empty rooms. It measures the value of this particular control change, including thermal carryover. It is neither deployable nor a theoretical optimum. |

The five-day screen reuses matched four-case CleanDrift results. Five additional generated building layouts, one per weather station, form a separate transfer panel. These layouts were used in earlier project experiments. They are held out of this experiment's official training mean.

## Research and short screens

Two energy-saving mechanisms motivated the tests. PNNL describes learning how long each air handler needs to bring rooms to setpoint and using room occupancy to reset VAV airflow. The simulator comparisons below use this project's own stronger baseline. [PNNL optimal-start study](https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-25985.pdf#page=78) · [PNNL occupancy-based VAV study](https://www.pnnl.gov/publications/performance-simulation-and-analysis-occupancy-based-control-office-buildings-variable)

### Five-day results

Percentages below give changes relative to original CleanDrift on the same cases. Negative values mean lower costs or less discomfort. The four-case panel covers Atlanta 2, Denver 5 and Fairbanks 1 and 8. The economizer screen uses Atlanta and Denver.

| Change | Cases | Score | Outside person-hours | Person-degree-hours | Electricity | Gas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Simulator-measured afternoon occupancy | 4 | −2.616% | +88.19% | +349.88% | −2.36% | −2.95% |
| Learned departure detector | 4 | −0.418% | +3.15% | −13.84% | −0.10% | −0.46% |
| Daytime economizer storage | 2 | +0.453% | +31.58% | −28.82% | +0.19% | +5.65% |
| 97.5% estimated-empty threshold, 1 K setback | 4 | 0.000% | 0.00% | 0.00% | 0.00% | 0.00% |
| 80% estimated-empty threshold, 0.5 K setback | 4 | +1.016% | +32.68% | +701.38% | −0.36% | −0.07% |

Denver's economizer score improved 0.314%, but Atlanta's worsened 2.276%; the two-case result argues against using the change everywhere. The learned detector cut the severity of occupied deviations overall, with a small increase in their duration. Even granting access to measured afternoon room counts did not yield the required 3.125% on the four-case mix with this dispatch and setback.

The 97.5% probability threshold authorized zero extra room releases. Reducing it to 80% while halving the setback authorized 958 five-minute room intervals. Of those, 85 were occupied (8.87%). Energy savings were small and discomfort rose from 0.403 to 3.229 person-degree-hours. All four case scores worsened.

## Verification and reproduction

The unmodified Staged notebook passed the local competition gateway in remote-server mode on 24 steps. A separate four-day Fairbanks replay matched every continuous and discrete notebook action to the research policy over 1,152 steps.

The RecoveryFloor notebook passed the same gateway check and matched all 2,400 consecutive actions in a Fairbanks replay that included an actual safeguard activation. The arrival-bound controller made zero additional room changes across three complete months (Fairbanks 1, Denver 5, Phoenix 8). Its results therefore measure the behavior of Staged on those cases.

For the targeted recovery fix, Fairbanks buildings 1, 2, and 8 and the generated Fairbanks building receive separate full-month replays. The other weather windows never reach −15°C. Their unchanged Staged results can be reused exactly because no safeguard action can activate. The analysis checks the minimum hourly reading over the whole month plus an extra day at each end. The kit linearly interpolates between these readings. This equivalence check uses weather files only in the evaluator.

Fairbanks makes up 41.26% of the original 30-case score, followed by Phoenix at 19.56%, Singapore at 16.55%, Atlanta at 12.64% and Denver at 10.00%. If other scores stayed constant, a Fairbanks-only strategy would need a 7.57% reduction across the six Fairbanks months to move the overall training mean by 3.125%. The equivalent Phoenix-only reduction is 15.98%. These shares describe the training manifest.

Original CleanDrift's productivity penalty contributes 0.688% of the total local score. This uses each case's normalized productivity regret multiplied by its configured productivity weight and divided by the sum of all reward weights. Even eliminating that penalty at the same energy use would leave 2.437 percentage points of the 3.125% target to come from electricity, gas and their carbon costs.

Run `dispatch_experiments/staged_cleandrift.py` with the simulator kit's Python. It defaults to the complete training manifest. Use `--panel validation` for generated buildings or specify `--policies`, `--cases` and `--steps` for individual comparisons. The policy receives competition observations and metadata. Only the explicitly labeled diagnostic receives simulator room counts. The evaluator writes a case result after it verifies the step count and checks for fallback actions.

The first 16 hexadecimal digits of the input SHA-256 hashes are `D3B7D54345F3534D` for training_set.yaml, `947C968CE3A891DA` for evaluate.py, `7346E8029B8909FF` for combined_experiments.py, `951B46567E52B99B` for hot_cleandrift_experiments.py and `42285C88A6E5CCFD` for cold_shoulder_experiments.py.

[Experiment runner](dispatch_experiments/staged_cleandrift.py) · [Comparison script](dispatch_experiments/compare_staged_cleandrift.py) · [Raw case results](dispatch_experiments/staged_cleandrift_results/) · [Baseline results](dispatch_experiments/cleandrift_a5d_month/)
