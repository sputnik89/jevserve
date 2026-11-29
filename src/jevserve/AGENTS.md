# Adaptive scheduling scope

Schedule complete decision requests across independent trajectories. The model,
prompt order, FP32 precision, execution strategy, retention limit, and eviction
policy are fixed for a run. There is no execution planner or strategy router.

The backend uses within-request sharing and historical sharing from the previous
successful request of the SAME trajectory. Interleaving is not a trajectory reset.
Freeze history at dispatch; publish only after response validation. Never share
candidate-private suffixes or history between trajectories. Failure clears all
resident history and terminates the failed trajectory; replay reset clears all
queue, history, and estimator state.

Only ready requests are visible to scheduling. Future trajectory requests and
gold labels must not enter features or priorities. Fixed LRU eviction is identical
across policies. Include admission, scheduling, execution, and cleanup in measured
replay time. Separate CPU fixture evidence from CUDA performance results.

Keep earlier studies and frozen evidence unchanged. New evidence belongs in
`runs/adaptive-scheduling/`; readable results belong in `reports/adaptive-scheduling/`.
