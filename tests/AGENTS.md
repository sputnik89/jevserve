# Test scopes

Keep the sharing contracts separate. `jevbench/` tests preserve the historical
cross-request-only executors. `short-decision-sharing/` and
`real-decision-sharing/` test within-request and combined sharing under their
study contracts. `scheduler/` tests ready-request scheduling with isolated
per-trajectory history over the fixed combined-sharing backend.

Run the suites in separate processes using `scripts/test_local.sh`. Tiny CPU
transformer fixtures establish correctness, not GPU performance.
