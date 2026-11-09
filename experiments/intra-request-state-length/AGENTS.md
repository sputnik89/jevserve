# Scope of this experiment

The user explicitly requested a new, separate **intra-request** experiment after
distinguishing it from the existing inter-request study. Within this folder,
compare full-path batching with one state prefill shared by the four candidate
paths of that same request. Never retain usable KV between requests.

Keep request batch size 1, one state, one choice question, four candidates,
question batch size 1, and identical tokenized suffixes across state lengths.
Do not modify or relax `benchmark/jevbench`'s cross-request-only acceptance gates.
Results from this folder are not evidence for the inter-request study.
