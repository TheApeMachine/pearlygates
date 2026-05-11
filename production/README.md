# PearlyGates

PearlyGates is a compact activation-patching harness for scripted clean/corrupt prompt contrasts. The prototype in the upload already had a strong experimental arc: residual patching, noise/denoise symmetry checks, falsification surfaces, subspace patching, toy SAE transfer, fingerprint drift, frozen attention, and optional SAELens transfer. This version turns that prototype into a runnable project.

The central question is deliberately narrow: given a clean prompt and a corrupt prompt, which final-position activations causally move the next-token target and target-minus-distractor margin? It does **not** claim to discover a universal “Paris fact module.” The code treats the final residual stream of the last block as a readout upper bound and excludes it from competitive causal rankings.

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

Validate that each target/distractor is a single token for the active model:

```bash
pearlygates validate-tokens --config examples/france.yaml
```

Outputs are written under the configured `output_dir`, including `run.json`, `benchmarks.csv`, residual sweep CSVs, falsification tables, and template-stress tables.

## Project layout

`pearlygates/specs.py` contains the declarative clean/corrupt benchmark suite and falsification surfaces. `pearlygates/patching.py` has the core sweeps. `pearlygates/frontier.py` contains the contrast-subspace, toy-SAE, ranking, and fingerprint attack probes. `pearlygates/milestone.py` contains frozen-attention and optional SAELens transfer. `pearlygates/runner.py` orchestrates a complete run. `legacy/` preserves the uploaded source files exactly as extracted from `code.txt`.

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
