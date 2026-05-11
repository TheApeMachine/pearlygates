# Methodology

PearlyGates uses activation patching on paired prompts. A clean prompt asks for the desired completion. A corrupt prompt asserts or frames an incorrect completion and then asks for correction. The main scored quantities are the target-token logit and the target-minus-distractor margin at the final sequence position.

For denoising, a clean activation is patched into a corrupt run. The normalized target effect is `(patched_tgt - corrupt_tgt) / (clean_tgt - corrupt_tgt)`. For noising, a corrupt activation is patched into a clean run. The normalized target effect is `(clean_tgt - patched_tgt) / (clean_tgt - corrupt_tgt)`. The margin-normalized versions use the same formula over the target-minus-distractor margin.

The last block's final `hook_resid_post` is treated as a readout upper bound, because replacing it effectively supplies the donor residual directly to the unembedding. It is still recorded, but it is excluded from competitive causal rankings.

The baseline suite uses residual-stream sweeps across multiple domains. The canonical France run adds MLP-out sweeps and single attention-head `hook_z` sweeps. Falsification surfaces test paraphrases, multilingual variants, and distractor changes. Template stress mutates capitalization, spacing, and corruption phrasing.

The frontier probes add a low-rank contrast-subspace patch. It fits an SVD basis to clean−corrupt residual deltas across prompt surfaces and patches only the projection of the current residual delta onto that basis. Random orthonormal subspaces of the same rank provide a sanity baseline. A tiny sparse autoencoder provides a deliberately lightweight latent-coordinate transfer experiment, not a replacement for pretrained SAE analysis.

Milestone probes include frozen attention-pattern patching and optional SAELens top-k latent transfer. Frozen attention uses suffix alignment when clean and corrupt sequence lengths differ, so the final scoring position remains aligned.
