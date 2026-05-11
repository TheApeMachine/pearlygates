# Next steps beyond this finish line

The project is now at the point where additional progress should come from new experiments, not more script cleanup.

The highest-value next experiment is a held-out contrast-subspace validation: fit the residual delta basis on some prompt surfaces, hold out several others, and report full-vs-subspace-vs-random recovery on held-out prompts. The config already exposes `subspace_holdout_pairs` for this.

The second is causal path separation. The current head+MLP patch is a same-run intervention, not frozen-attention path patching. Use frozen attention plus MLP routing to separate direct attention contribution, MLP-mediated contribution, and late residual overwrite.

The third is pretrained SAE transfer with a hook-compatible SAE. Run `milestone.saelens=true` with a release/id or disk path whose `hook_name` and input dimension match the loaded model. Compare top-k latent transfer against the toy SAE, full residual patch, and contrast subspace.

The fourth is benchmark hardening. Each benchmark should have factual verification, tokenizer validation, and minimum clean/corrupt gap checks before it enters aggregate analysis.
