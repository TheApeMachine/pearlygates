# PearlyGates finished-run report

This report summarizes the uploaded `code.txt` run and the conclusions that the finished package is designed to reproduce and extend.

## Executive conclusion

The strongest canonical France result is a late-residual mediation pattern, not a clean isolated “Paris neuron” story. On the default clean/corrupt pair, competitive residual denoising peaks at L12 while necessity-style noising peaks at L14. The asymmetry matters: L12 is the best clean-signal injector, while L14 is the strongest corrupt-trajectory bottleneck near readout. MLP and single-head patches contribute, but they are weaker alone; their joint effect can restore target logit strongly while leaving the target-minus-distractor margin much less repaired than a late residual patch.

The most impressive frontier result is the contrast-subspace patch: at L12, a rank≤8 SVD basis built from prompt-surface clean−corrupt residual deltas recovers almost the same denoise effect as full residual donor patching, while random rank-matched subspaces recover essentially nothing. That upgrades the project from “we found a layer” to “we found a low-dimensional contrast direction family.”

## Canonical France defaults

Uploaded baseline values:

- clean target `" Paris"` logit: 19.0625
- corrupt target logit: 16.0312
- clean target-minus-`" Rome"` margin: 6.5000
- corrupt margin: -4.7656
- target-gap denominator: 3.0312
- margin-gap denominator: 11.2656

Top competitive residual denoise rows exclude final-block `hook_resid_post`, because that row is an analytical readout upper bound. In the uploaded run, top denoise was L12 with `nt=1.196` and `nm=0.786`. Top residual noise was L14 with `nt=1.152` and `nm=0.859`.

The best MLP-only denoise site was L8 with `nt=0.845` and `nm=0.320`. The best isolated attention head was L6H22 with `nt=0.330` and `nm=0.093`. The best head plus best MLP joint patch reached `nt=1.015` but only `nm=0.361`, meaning it strongly lifted the target logit while failing to repair the distractor contrast as cleanly as the late residual stream.

## Robustness across falsification surfaces

Eligible surfaces in the uploaded run were `default`, `france_alt`, `wh_question`, `distractor_london`, and `german_sentence`. Excluded surfaces had inverted target gaps or too-small target gaps. Among eligible surfaces, mean top-5 layer-set Jaccard was 0.434. L12 was the only layer appearing in the top-5 set for every eligible surface. Layers 10, 12, 13, and 14 appeared in a majority of eligible top-5 sets.

That is enough to support a restrained conclusion: the late residual region is robust across several reasonable surface changes, but the exact winning layer is prompt-sensitive.

## Knockout and reroute

Zeroing final-position residual after L12 dropped the corrupt target logit from 16.0312 to 11.3984, while the margin changed from -4.7656 to 2.2891. A re-sweep under the same knockout found L13 as the best survivor with `nt=1.144`, and L13/L14 both rose above the knockout target floor. The right interpretation is redundancy/rerouting, not a single mandatory bottleneck.

## Frontier probes

At the focal L12 residual site:

- full donor patch: `nt=1.196`, `nm=0.786`
- rank≤8 contrast-subspace patch: `nt=1.191`, `nm=0.784`
- random rank≤8 orthonormal baseline: `nt≈0.000±0.027`, `nm≈0.000±0.010`

Toy sparse-AE latent coordinate transfer at L12 achieved `nt=0.902`, `nm=0.517`, weaker than full/subspace patching but strong enough to show that some sparse coordinate transfer can carry useful causal signal.

The heuristic fingerprint attack shifted the best residual argmax from L12 to L14 with a mutation of the corrupt prompt. The shifted patch still produced a strong denoise effect (`nt=1.176`, `nm=0.610`). This is a useful warning: explanation fingerprints are not invariant under semantically similar prompt edits.

## Milestone probes

Frozen attention-pattern grafting at L6 on the corrupt forward had a small target effect (`nt=0.026`) and a larger but still partial margin effect (`nm=0.221`). This suggests that directly grafting attention patterns is not the main route for the canonical effect in this setup. SAELens transfer was configured but skipped in the uploaded run because no SAE release/id or disk path was provided.

## Methodological limits

The project answers a task-local causal question about differences between two scripted forward passes. It does not localize all factual knowledge about Paris, and it does not establish a fully identified Pearl causal graph. The reported normalized effects can exceed 1 because the corrupt prompt can add “capital-answer” priming while the clean donor activation adds Paris-specific signal. Thin/inverted target gaps are correctly flagged and excluded from pooled robustness metrics.

## One corrected benchmark issue

The uploaded benchmark suite used `" Sydney"` for the capital of Australia. The finished source corrects this to `" Canberra"`. Because the uploaded run was generated with the old target, the parsed uploaded-run artifacts preserve that historical output, while the package source uses the corrected benchmark.
