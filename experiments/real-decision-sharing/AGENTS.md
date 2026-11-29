# Real decision sharing study

The user authorized within-request and combined within-/cross-request sharing
for this study. One request includes one choice question and its complete
candidate set. Share only identical encoded common-prefix tokens; keep each
candidate suffix private and apply the original head to all candidate features.

In combined execution, history must come from completed requests, be frozen at
request entry, and be published only on full success. Clear history at trajectory
and replay boundaries and on failure. Validate both request-local sharing and
historical origins in forward tests and saved traces.

Do not weaken the existing cross-request-only harness gates. This study needs
explicitly separate execution metadata and validation. No historical result is
a measurement of the new combined strategy. Synthetic data is for correctness
fixtures, not this study's performance evaluation.

Use the strategy names in configs/experiment-matrix.json. Keep raw outputs under
runs/real-decision-sharing/ and readable analysis under reports/real-decision-sharing/.
