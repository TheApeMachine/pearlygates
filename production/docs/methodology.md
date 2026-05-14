# Methodology

PearlyGates uses activation patching on paired prompts. A clean prompt asks for the desired completion. A corrupt prompt asserts or frames an incorrect completion and then asks for correction. The main scored quantities are the target-token logit and the target-minus-distractor margin at the final sequence position.

For denoising, a clean activation is patched into a corrupt run. The normalized target effect is `(patched_tgt - corrupt_tgt) / (clean_tgt - corrupt_tgt)`. For noising, a corrupt activation is patched into a clean run. The normalized target effect is `(clean_tgt - patched_tgt) / (clean_tgt - corrupt_tgt)`. The margin-normalized versions use the same formula over the target-minus-distractor margin.

The last block's final `hook_resid_post` is treated as a readout upper bound, because replacing it effectively supplies the donor residual directly to the unembedding. It is still recorded, but it is excluded from competitive causal rankings.

The baseline suite uses residual-stream sweeps across multiple domains. The canonical France run adds MLP-out sweeps and single attention-head `hook_z` sweeps. Falsification surfaces test paraphrases, multilingual variants, and distractor changes. Template stress mutates capitalization, spacing, and corruption phrasing.

The frontier probes treat residual-stream causal subspaces as the central object. The working claim is that causal mediation lives in partially shared low-dimensional residual subspaces that are robust across related surfaces but reroutable under intervention.

The low-rank contrast-subspace patch fits an SVD basis to clean−corrupt residual deltas across prompt surfaces and patches only the projection of the current residual delta onto that basis. Random orthonormal subspaces of the same rank provide a sanity baseline. Transfer efficiency is reported as `nt_subspace / nt_full_donor` and `nm_subspace / nm_full_donor`, so low-rank recovery is always interpreted relative to the matching full residual donor intervention.

Shared/local decomposition quantifies whether surface deltas can be written as `Delta_i = Q_shared Q_shared^T Delta_i + epsilon_i`. The reported shared-energy fraction is the mean squared delta energy captured by the shared basis; the local-energy fraction is the residual complement. Residual pairwise cosine measures whether the surface-specific leftovers are still aligned after removing the shared component.

Layer-profile metrics avoid reducing a run to a single argmax layer. For each residual denoise sweep, positive normalized effects are converted into a layer distribution. The runner reports the peak layer, mean layer, layer standard deviation, normalized entropy, effective layer count, and top-3 mass. Distances between the canonical profile and falsification profiles use symmetric KL divergence and one-dimensional Earth mover distance over ordered layer bins.

Cross-domain held-out transfer fits the residual contrast basis on one semantic family, then evaluates full-vs-subspace-vs-random recovery on other families. The default frontier config fits on `geography` and tests all other tokenizer-valid benchmark domains. Rows with inverted or thin clean/corrupt gaps are retained with a `skipped_reason`, so failures of patchability do not silently disappear from the falsification record.

Layer-band rerouting ablates contiguous residual bands before rerunning the residual patch sweep. Around a focal layer such as L12, the default bands are L12, L11-L12, L10-L12, and L10-L14. The exported summary tracks the new best layer, best nt/nm, entropy, effective layer count, and top-3 mass. This turns the observed broad mediation band into an explicit causal stress test.

A tiny sparse autoencoder provides a deliberately lightweight latent-coordinate transfer experiment, not a replacement for pretrained SAE analysis.

Milestone probes include frozen attention-pattern patching, attention-path interventions, and optional SAELens top-k latent transfer. Frozen attention uses suffix alignment when clean and corrupt sequence lengths differ, so the final scoring position remains aligned. Attention-path interventions export `attention_path_interventions.csv` and separate routing/content hypotheses with pattern-only, value-only, Q-only, K-only, QK, QKV, pattern-plus-value, and final `hook_z` patches. Q and Z patches target the final destination position; K and V patch suffix-aligned source positions.

The worldline probes adapt the separate `filter/` experiment into the production harness. They define clean/corrupt contrasts around causal state updates such as dropped glass becoming broken, fire becoming hot, freezing becoming cold, and alive/dead contradictions. The companion `worldline-audit` command first scores whether the world-state prior prefers each target completion over its distractor, then runs fixed signed audit transitions. The default extractor is a deterministic lexicon for stable tests, but the same scoring layer can consume GLiNER/NuNER spans through `--extractor gliner`. Both paths emit the same fact/event stream, penalize contradictory world states, and score novel events under the same style of Hawkes branching prior used by the filter prototype.

`worldline-compare` loads the configured model and compares each symbolic worldline preference margin with the model's target-minus-distractor logit margin at the same prompt. Agreement means the model and the temporal prior prefer the same completion; disagreement marks a high-value surface for later patching and subspace analysis.

For activation patching, worldline surfaces get one extra guardrail: before the sweep, the runner evaluates a small bank of corrupt prompt candidates for each case and selects the one with the strongest usable clean-to-corrupt target gap. If none clears `sweep.min_abs_target_gap`, that case is reported in `worldline_patch_surfaces.csv` and skipped for patching. This keeps the symbolic audit separate from the mechanistic intervention: a case can be semantically coherent but still not provide a usable patching contrast for the active model.
