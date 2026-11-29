# Scheduler benchmark scope

Evaluate the scheduler implemented in `src/jevserve/`; do not change serving
strategy between policies. Run only policy comparison and cache pressure with
the frozen configuration. Preserve trajectory dependencies and isolated history.
Use shared source identities for independent references and measured workers.
Keep existing frozen plans and run evidence unchanged. New outputs belong in
`runs/adaptive-scheduling/`; reports belong in `reports/adaptive-scheduling/`.
