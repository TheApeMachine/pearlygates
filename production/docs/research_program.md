# Research program hardening

PearlyGates should now be treated as a controlled falsification program for residual-stream causal geometry.

The central claim remains narrow:

> Causal mediation is concentrated in partially shared low-dimensional residual subspaces that are robust across related surfaces but reroutable under intervention.

The next experiments should try to break that claim before expanding the benchmark suite.

## Pillar 1: Cross-domain held-out transfer

Question: does a residual subspace learned in one semantic regime transfer to another?

The production frontier config now enables:

```yaml
frontier:
  cross_domain_transfer: true
  cross_domain_fit_domains: [geography, literature, sports_inference]
  cross_domain_fit_groups:
    - [geography, literature, sports_inference]
  cross_domain_rank: 8
  cross_domain_include_fit_domain_tests: false
```

This exports raw rows in `frontier_cross_domain_transfer.csv` and aggregate fit-domain/test-domain summaries in `frontier_cross_domain_summary.csv`.

For a focused run that prioritizes these falsification artifacts while skipping SAELens and the broad stress suite, use `examples/cross_domain.yaml`.

Interpretation:

- strong transfer across domains supports general causal residual geometry;
- partial transfer supports a shared backbone plus domain-local residuals;
- collapse outside the fit domain bounds the theory to local semantic families.

Always compare against the random orthonormal controls. The random baseline is the credibility anchor.

## Pillar 2: Layer-band rerouting

Question: are mediation bands redundant and reroutable, or merely high-scoring by correlation?

The production frontier config now enables:

```yaml
frontier:
  layer_band_reroute: true
  layer_band_half_width: 2
```

For a focal layer such as L12 this creates ablations:

- L12
- L11-L12
- L10-L12
- L10-L14

It exports:

- `frontier_layer_band_reroute.csv`
- `frontier_layer_band_reroute_rows.csv`

Track the new best layer, best nt/nm, entropy, effective layer count, and top-3 mass after each ablation.

## Pillar 3: Attention routing versus content transport

The frozen-attention result is now expanded into first-class attention-path controls:

- pattern-only grafts;
- value-only grafts;
- Q/K/V split interventions;
- attention plus residual subspace interactions.

These export to `attention_path_interventions.csv`. The next attention refinement is head-subset attention freezing and cross-layer path transfer.

The expected failure mode is that frozen patterns recover only part of the margin while residual subspace transfer carries most of the causal content.

## Pillar 4: Sparse feature mediation

The toy SAE result is a feasibility check, not a feature-level claim.

The next SAE milestone is:

- load hook-compatible pretrained SAEs;
- compare feature transfer to full residual, learned subspace, and random subspace;
- measure whether low-rank causal subspaces are sparse-feature-composable.

## Pillar 5: Worldline causal-state geometry

Worldline probes separate symbolic coherence from patchability.

Near-term controls:

- richer corrupt-candidate generation;
- learned event/fact extraction;
- contradiction-sensitive patching surfaces;
- cross-domain transfer from factual recall to worldline state updates.

The key discipline: do not claim stable world models yet. The present evidence supports causal-state surfaces and residual geometry probes, not universal semantic manifolds.

## Epistemic guardrails

Subspace patching can produce behavior-changing interventions without faithfully identifying the represented feature. The program should therefore keep every subspace result paired with:

- rank-matched random controls;
- held-out semantic-family transfer;
- reroute or fingerprint-drift tests;
- explicit skip reasons for thin or inverted clean/corrupt gaps.

Worldline probes stay exploratory until they enter this same control stack as held-out causal-state transfer surfaces.

## Replication standard

Before strong claims, every main figure should be replicated across:

- at least two model families;
- at least two random seeds for random controls;
- held-out semantic families;
- positive and inverted/thin-gap filters;
- both target-logit and margin metrics.
