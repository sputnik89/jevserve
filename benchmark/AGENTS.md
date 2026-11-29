# Prefix-sharing experiments

Prefix sharing is exclusively across different completed requests. Never reuse
newly computed KV between paths, candidates, questions, or states of the same
request. Freeze eligible history at request entry and publish new KV only after
the entire request succeeds. Keep this invariant in forward-level tests and
saved provenance checks. Historical within-request P1 and mixed-scope ordering
results are not evidence for the cross-request-only study.

These rules apply to the existing cross-request-only executors and acceptance gates. Do not relax them for the new combined-sharing study; implement and validate its separate scope explicitly. Shared utilities may support multiple scopes without changing existing contracts.
