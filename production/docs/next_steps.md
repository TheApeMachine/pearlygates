# Next steps beyond this finish line

The project is now a residual-stream causal-subspace program, not a benchmark collection. Additional benchmark breadth should be secondary to tests that tighten or falsify the central claim.

The highest-value next experiment is held-out semantic-family transfer: fit the residual delta basis on one semantic family or a factual-recall family group, hold out different families, and report full-vs-subspace-vs-random recovery. The harness now exports raw rows in `frontier_cross_domain_transfer.csv` and domain aggregates in `frontier_cross_domain_summary.csv`; the next scientific step is to run it across model families and interpret where transfer collapses.

The second is causal-band falsification. The harness now exports `frontier_layer_band_reroute.csv` and `frontier_layer_band_reroute_rows.csv` for contiguous layer ablations around the focal layer. Use these to measure reroute emergence curves, entropy changes, and subspace stability under layer removal.

The third is causal path separation. The harness now exports `attention_path_interventions.csv` for pattern-only, value-only, Q-only, K-only, QK, QKV, pattern-plus-value, and final attention-output patches. The next refinement is head-subset and cross-layer attention-path transfer. The question is how much of mediation is routing and how much is content transport.

The fourth is pretrained SAE transfer with a hook-compatible SAE. Run `milestone.saelens=true` with a release/id or disk path whose `hook_name` and input dimension match the loaded model. Compare feature-level causal transfer against the toy SAE, full residual patch, contrast subspace, and random subspace controls.

The fifth is decomposition hardening. Track shared-vs-local residual geometry over held-out families, not only related paraphrases. A strong result would show a stable shared component plus interpretable local residuals; a failure would usefully bound the theory.

The sixth is benchmark hardening. Each benchmark should have factual verification, tokenizer validation, minimum clean/corrupt gap checks, and an explicit semantic-family label before it enters aggregate analysis.

The worldline scaffold remains a useful stress test: use the filter-style causal-state extractor as a generator of clean/corrupt contrasts, then ask whether the same low-rank residual directions found for factual recall also appear for event-to-state updates. The immediate upgrade is to learn or generate richer event/fact labels for GLiNER/NuNER and expand the corrupt-candidate bank, while keeping the current audit cases and patch-surface selection as regression tests.
