# Dang-PC local experiment records

This is the PC's experiment supplement to [the shared experiment log](../EXPERIMENT_LOG.md). Cross-reference [Dung-PC at 12443b0](https://github.com/BuddieBear/Smart-Building-Kaggle/tree/12443b03ac67dab13511c1c19858bd5054f61ed8/5.%20Experiment) for team runs. A PC rerun on the same scenario is kept when it adds evidence, such as decision traces, or was a separate execution. Retries, smoke tests and partial runs remain in the archive and must not be counted as independent full-month pairs.

| What to open | Contents |
|---|---|
| [Research log](research.md) | Run history, baselines, windows, results and decisions |
| [Hypotheses](hypotheses.md) · [Insights](insights.md) · [References](references.md) | Tested and deferred ideas, local findings and outside sources |
| [Artifact index](artifact-index.csv) · [Read failures](excluded.json) | Exact original relative path, byte count, SHA-256 and storage location |
| [Generated layouts and related diagnostics](generated-panel/) | The retained 12 generated configurations plus separately logged experiments. See the [separate index](generated-panel/artifact-index.csv). |
| [288-scenario data panel](../../6.%20Data/local-test-288/) | Original ZIP and extracted manifest |

Small files open directly. For an index row of type `tar`, download the named archive and extract it from this directory with `tar -xf <archive>`. Repeat in `generated-panel/` for its index. Type `duplicate` points to the canonical relative path in the same index. Type `git` points to an identical blob at the recorded branch revision and path. Per-step traces and fitted weights can be large after extraction. Original manifests, logs and runners retain the recorded machine paths. Resolve those paths for your machine when reproducing runs.

Reading score tables: score is lower-is-better. In the SuperV4c_C7 table in the shared log, negative score change favors B. The three component columns are raw differences of normalized totals. In these simulator logs, normalized productivity regret is signed, so a more negative value means worse comfort. Energy and carbon totals use the opposite direction. The reward weights are 0.6 comfort, 0.2 energy, 0.2 carbon. Raw component totals are not weighted score contributions.
