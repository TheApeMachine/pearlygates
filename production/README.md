# PearlyGates

PearlyGates is a compact research harness for residual-stream causal subspaces in transformer language models. The core claim under test is:

> Causal mediation lives in partially shared low-dimensional residual subspaces that are robust across related surfaces but reroutable under intervention.

The code still starts from a narrow clean/corrupt patching question: which final-position activations causally move the next-token target and target-minus-distractor margin? The frontier path then asks whether those effects are better described as residual-stream subspaces, layer-profile distributions, and shared-vs-local geometry than as isolated top layers. It does **not** claim to discover a universal “Paris fact module.” The final residual stream of the last block is treated as a readout upper bound and excluded from competitive causal rankings.

## What changed from the prototype

The uploaded code was a monolithic script that loaded the model at import time and printed results directly. This package splits the work into reusable modules, adds a CLI, writes JSON/CSV artifacts, validates tokenizer assumptions, includes tests, preserves the legacy files, and documents the experimental interpretation.

One factual benchmark was corrected: the prototype used `" Sydney"` as the target for “The capital of Australia is”. The finished suite uses `" Canberra"`; tokenizer validation will skip it on a model where that answer is not a single token.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

For optional pretrained SAE transfer:

```bash
pip install -e '.[sae,dev]'
```

The paper Makefile invokes `uv run --extra sae` for model runs, so the locked
SAELens dependency is installed automatically when the pretrained-SAE block is
enabled by a config.

Llama-family checkpoints may require Hugging Face access/authentication. Set your Hugging Face token in the usual environment before running gated models.

## Use

Inspect the configuration without loading a model:

```bash
pearlygates inspect --config examples/france.yaml
```

Run the baseline suite:

```bash
pearlygates run --config examples/france.yaml --mode baseline
```

Run the frontier probes:

```bash
pearlygates run --config examples/frontier.yaml --mode frontier
```

Run the final, fully featured paper pipeline from the repository root:

```bash
make paper
```

This is the canonical final command. It runs the main frontier suite, regenerates
visualizations, runs the required alternate-model replication tier, regenerates all paper
tables, and compiles the PDF. For faster single-model iteration, use:

```bash
make paper-main
```

Run alternate-model replication configs directly:

```bash
make model-validate MODEL_CONFIG=examples/models/gpt_oss_20b.yaml
make model-smoke MODEL_CONFIG=examples/models/gpt_oss_20b.yaml
make paper-models
make paper-models-experimental
make paper-models-bridge
```

`make paper` and `paper-models` currently run the Llama 3.2 1B baseline config, the custom
GPT-OSS-20B safetensors loader, and the text-only Gemma 2 2B-it config. The Gemma
2 2B-it config also runs a pretrained Gemma Scope residual SAE at the calibrated
primary layer and exports `saelens_transfer.csv` for the paper table. `make
paper-models-experimental` keeps an extra text-only Gemma 3 1B-it probe available without adding a
second 1B-class model to the default paper tier. TransformerBridge Gemma configs remain behind
`make paper-models-bridge` because multimodal Gemma/SigLIP bridge adapters can fail before
PearlyGates hooks are available in some TransformerLens installs. Gemma checkpoints are gated on
Hugging Face and require accepted licenses plus `HF_TOKEN`/`huggingface-cli login`.

Run the focused cross-domain falsification pass:

```bash
pearlygates run --config examples/cross_domain.yaml --mode frontier
```

Run the model-free causal-worldline preference/audit inspired by the filter prototype:

```bash
pearlygates worldline-audit
```

Inspect the extracted facts/events for a piece of text:

```bash
pearlygates worldline-extract "John dropped the glass and it shattered."
```

The default extractor is the deterministic lexicon used by tests. To replace the hard-coded language layer with learned spans, install GLiNER and select the NuNER-style extractor:

```bash
pip install gliner
pearlygates worldline-extract "John dropped the glass and it shattered." --extractor gliner
pearlygates worldline-audit --extractor gliner
```

Compare the worldline prior against the loaded model's target/distractor logits:

```bash
pearlygates worldline-compare --config examples/france.yaml
```

When `run_worldline_suite` is enabled, the runner now scores several corrupt prompt
candidates per worldline case and only activation-patches the selected surface if it
actually suppresses the target logit by the configured minimum gap. Weak or inverted
surfaces are skipped instead of being folded into the patching table.

Print the relevant code/config first, then the result tables in one stream:

```bash
pearlygates worldline-audit --dump-source
pearlygates run --config examples/france.yaml --mode baseline --dump-source
```

Validate that each target/distractor is a single token for the active model:

```bash
pearlygates validate-tokens --config examples/france.yaml
```

Outputs are written under the configured `output_dir`, including `run.json`, `benchmarks.csv`, residual sweep CSVs, worldline preference/alignment/surface-selection CSVs, falsification tables, and template-stress tables.

Frontier runs also export causal-geometry and falsification summaries: `frontier_subspace.csv`, `frontier_subspace_holdout.csv`, `frontier_shared_local.csv`, `frontier_cross_domain_transfer.csv`, `frontier_cross_domain_summary.csv`, `frontier_layer_band_reroute.csv`, `frontier_layer_band_reroute_rows.csv`, `frontier_pairwise_cosines.csv`, `frontier_layer_profiles.csv`, `frontier_layer_profile_distances.csv`, `frontier_residual_ranking.csv`, and `attention_path_interventions.csv`. The JSON run record includes the same full-vs-subspace transfer efficiency, shared/local residual decomposition, and attention-path intervention results.

## Project layout

`pearlygates/specs.py` contains the declarative clean/corrupt benchmark suite and falsification surfaces. `pearlygates/patching.py` has the core sweeps. `pearlygates/frontier.py` contains the contrast-subspace, cross-domain transfer, layer-band reroute ablations, shared/local decomposition, layer-profile distribution metrics, toy-SAE, ranking, and fingerprint attack probes. `pearlygates/worldline.py` adds causal-state contrasts and a deterministic event-prior audit inspired by the `filter/` experiment. `pearlygates/milestone.py` contains frozen-attention, Q/K/V attention-path interventions, and optional SAELens transfer. `pearlygates/runner.py` orchestrates a complete run. `legacy/` preserves the uploaded source files exactly as extracted from `code.txt`.

## Uploaded-run artifacts

The project includes parsed artifacts from the provided `code.txt` under `artifacts/uploaded_log/`. The parser can be rerun with:

```bash
python scripts/parse_uploaded_log.py /path/to/code.txt artifacts/uploaded_log
```

## Tests

```bash
pytest
```

The tests avoid loading TransformerLens or a model. They cover normalization logic, robustness filters, subspace-basis geometry, and log parsing.
