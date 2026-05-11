# Known issues and guardrails

- The uploaded prototype used `" Sydney"` as the target for the Australia capital benchmark. The finished source corrects this to `" Canberra"`; uploaded-log artifacts preserve the original run for provenance.
- Single-token targets are model-tokenizer dependent. Always run `pearlygates validate-tokens` when changing model, benchmark, or language.
- Thin or inverted target gaps make target-normalized effects unstable. They are flagged and excluded from pooled robustness summaries.
- The final residual row is a readout upper bound, not a competitive site. It is recorded but excluded from top-layer causal rankings.
- The toy SAE is a probe of latent-coordinate transfer mechanics, not evidence about a pretrained SAE feature ontology.
- Frozen attention-pattern patching with suffix alignment is a pragmatic approximation when clean/corrupt sequence lengths differ.
- SAELens APIs have changed across versions; the finished code handles both object and tuple return conventions for `SAE.from_pretrained`, but real SAE compatibility still depends on `hook_name` and `d_in` matching the active TransformerLens model.
