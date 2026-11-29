# Results and evidence index

| Study | Scope and status | Report | Local raw evidence |
|---|---|---|---|
| Short-decision sharing | Completed: 30 audited conditions across the original single-question public and controlled short workloads | [Results](short-decision-sharing/README.md) | [Frozen run bundle](../runs/short-decision-sharing/20261129-short-sharing-02/) |
| Adaptive scheduling | Completed: 28 accepted conditions and 140 measured replays | [Results](adaptive-scheduling/20261129-benchmark-performance-01/chunk-13/README.md) | [Final raw collection](../runs/adaptive-scheduling/20261129-benchmark-performance-01/chunks/13/) |
| Real-decision sharing | Completed pilot: eight audited conditions and two OOM outcomes | [Results](real-decision-sharing/README.md) | [State-first](../runs/real-decision-sharing/20261127-real-sharing-pipeline-01/evaluation-state-first/), [question-first](../runs/real-decision-sharing/20261127-real-sharing-question-first-02/) |
| October 31 cross-request matrix | Cross-request-only; 76 accepted configurations, six setup OOMs | [Summary](cross-request-only/summary.md) | [Frozen run bundle](../runs/cross-request-only/cross-request-study-20261031/) |
| Jev Decisions long-context pilot | Cross-request-only; documented measurements and correctness checks | [Detailed report](cross-request-only/evaluated-workloads.md#jev-decisions-long-context-pilot) | **Not present locally**; recover before reanalysis or reuse |
| November 9 synthetic state-length sweep | Within-request-only; seven accepted length comparisons | [Report and evidence](intra-request-state-length/README.md) | [Accepted checkpoint](../runs/intra-request-state-length/checkpoints/20261109-gpu26063/) and [attempts](../runs/intra-request-state-length/attempts/) |

Historical scopes remain separate. The completed combined-sharing measurements do not establish adaptive-scheduling performance. Raw files, including failed attempts and manifests, were moved without changing contents; see the [migration manifest](../docs/history/workspace-migration.json). Frozen reports inside run bundles may contain original paths; use this index to locate relocated evidence. Regenerated reports and figures belong here and must identify their input run hashes.

The small November 9 checkpoint bundle was already versioned before migration and remains eligible for Git under its new `runs/intra-request-state-length/checkpoints/20261109-gpu26063/` path. Other bulk run output stays ignored.
