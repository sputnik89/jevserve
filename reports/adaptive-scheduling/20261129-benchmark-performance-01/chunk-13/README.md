# Scheduler policy comparison and cache pressure

Fixed state-first FP32 combined-sharing backend, 16 closed-loop sessions, five paired admission-order seeds.
Short = independent public questions; long = real trajectory segments. Mixed contains both.
No deadlines, predictor-fitting study, concurrency sweep, or heuristic ablation. Timing priors and waiting threshold are fixed configuration.
Budget labels denote configured levels; interpret pressure using observed eviction and lost reuse.

| Workload | History budget | Policy | Status | Requests/s | p95 latency (s) | Max wait (s) | Short p95 (s) | Long p95 (s) | Reused tokens | Evictions | Peak allocated GiB |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| long | generous | adaptive | accepted | 0.3291 | 58.8952 | 70.1407 | — | 58.8952 | 162523.0000 | 51.0000 | 12.2193 |
| long | generous | cache-first | accepted | 0.3861 | 162.1770 | 189.7923 | — | 162.1770 | 498465.0000 | 0.0000 | 10.4007 |
| long | generous | fifo | accepted | 0.3093 | 54.5266 | 57.4503 | — | 54.5266 | 27573.0000 | 71.0000 | 12.3297 |
| long | generous | sjf | accepted | 0.3863 | 131.7380 | 227.6782 | — | 131.7380 | 491644.0000 | 1.0000 | 12.5017 |
| long | moderate | adaptive | accepted | 0.3244 | 60.5303 | 68.4158 | — | 60.5303 | 129107.0000 | 55.0000 | 10.3922 |
| long | moderate | cache-first | accepted | 0.3857 | 162.3650 | 189.9113 | — | 162.3650 | 498465.0000 | 0.0000 | 10.4007 |
| long | moderate | fifo | accepted | 0.3082 | 55.4238 | 57.4012 | — | 55.4238 | 13415.0000 | 73.0000 | 10.2989 |
| long | moderate | sjf | accepted | 0.3823 | 127.7828 | 231.0230 | — | 127.7828 | 468991.0000 | 5.0000 | 10.4030 |
| long | tight | adaptive | accepted | 0.3074 | 57.8970 | 64.8108 | — | 57.8970 | 0.0000 | 0.0000 | 8.7088 |
| long | tight | cache-first | accepted | 0.3064 | 56.3226 | 57.6682 | — | 56.3226 | 0.0000 | 0.0000 | 8.7142 |
| long | tight | fifo | accepted | 0.3073 | 56.2435 | 57.4632 | — | 56.2435 | 0.0000 | 0.0000 | 8.7142 |
| long | tight | sjf | accepted | 0.3059 | 114.7896 | 292.4188 | — | 114.7896 | 0.0000 | 0.0000 | 8.7188 |
| mixed | generous | adaptive | accepted | 0.7318 | 54.7859 | 67.4064 | 32.9958 | 57.1969 | 197615.0000 | 45.0000 | 11.7746 |
| mixed | generous | cache-first | accepted | 0.8748 | 50.9348 | 97.5124 | 57.9119 | 30.7897 | 498465.0000 | 0.0000 | 10.4115 |
| mixed | generous | fifo | accepted | 0.6983 | 29.0736 | 42.8163 | 28.9355 | 29.1924 | 19857.0000 | 72.0000 | 12.2758 |
| mixed | generous | sjf | accepted | 0.8478 | 86.5707 | 236.7920 | 1.2067 | 144.5909 | 498465.0000 | 0.0000 | 11.3954 |
| mixed | moderate | adaptive | accepted | 0.7270 | 54.8058 | 67.4246 | 33.9195 | 57.3291 | 179244.0000 | 48.0000 | 10.4174 |
| mixed | moderate | cache-first | accepted | 0.8723 | 51.0539 | 97.8513 | 58.0791 | 30.8696 | 498465.0000 | 0.0000 | 10.4115 |
| mixed | moderate | fifo | accepted | 0.6997 | 28.8769 | 42.5095 | 28.7330 | 28.9896 | 7389.0000 | 74.0000 | 10.3096 |
| mixed | moderate | sjf | accepted | 0.8491 | 88.5137 | 236.2743 | 1.1657 | 144.0700 | 498465.0000 | 0.0000 | 10.4254 |
| mixed | tight | adaptive | accepted | 0.6778 | 51.4636 | 58.2830 | 41.6640 | 51.9960 | 0.0000 | 0.0000 | 8.7249 |
| mixed | tight | cache-first | accepted | 0.6954 | 28.9588 | 42.6450 | 28.8241 | 29.0722 | 0.0000 | 0.0000 | 8.7257 |
| mixed | tight | fifo | accepted | 0.6942 | 29.0221 | 42.7072 | 28.8732 | 29.1346 | 0.0000 | 0.0000 | 8.7257 |
| mixed | tight | sjf | accepted | 0.6775 | 78.4117 | 301.0609 | 1.1995 | 149.0023 | 0.0000 | 0.0000 | 8.7334 |
| short | moderate | adaptive | accepted | 19.4927 | 4.0015 | 6.3370 | 4.0015 | — | 0.0000 | 0.0000 | 2.5503 |
| short | moderate | cache-first | accepted | 19.5849 | 0.8257 | 0.7854 | 0.8257 | — | 0.0000 | 0.0000 | 2.5503 |
| short | moderate | fifo | accepted | 19.8552 | 0.8170 | 0.7753 | 0.8170 | — | 0.0000 | 0.0000 | 2.5503 |
| short | moderate | sjf | accepted | 20.0983 | 3.8649 | 6.1492 | 3.8649 | — | 0.0000 | 0.0000 | 2.5503 |

Detailed accuracy, per-source and per-cohort latency, trajectory completion, token accounting,
paired replay metrics, failures, and numerical audits are in [metrics.json](metrics.json).
Moderate-budget long/mixed conditions are shared between the two experiments, not repeated.
