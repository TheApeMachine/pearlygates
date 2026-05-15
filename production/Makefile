SOURCE_DUMP ?= 1
SOURCE_DUMP_FLAG :=
ifeq ($(SOURCE_DUMP),1)
SOURCE_DUMP_FLAG := --dump-source-stdout
endif
UV_RUN ?= uv run
UV_RUN_SAE ?= uv run --extra sae

RUN_DIR ?= runs/frontier
PAPER_RUN_CONFIG ?= examples/frontier.yaml
MODEL_CONFIG ?= examples/models/llama_3_2_1b_instruct.yaml
MODEL_CONFIGS ?= examples/models/llama_3_2_1b_instruct.yaml examples/models/gpt_oss_20b.yaml examples/models/gemma2_2b_it.yaml
EXPERIMENTAL_MODEL_CONFIGS ?= examples/models/gemma3_1b_it.yaml
BRIDGE_MODEL_CONFIGS ?= examples/models/gemma3_4b_it_bridge.yaml examples/models/gemma4_31b_it.yaml

.PHONY: run paper paper-main paper-models paper-models-experimental paper-models-bridge paper-basis-alignment paper-adversarial-scramble model-validate model-smoke test smoke baseline frontier milestone worldline worldline-compare parse-uploaded

run:
	$(UV_RUN_SAE) pearlygates run --config examples/frontier.yaml --mode all $(SOURCE_DUMP_FLAG)

paper:
	$(UV_RUN_SAE) pearlygates run --config $(PAPER_RUN_CONFIG) --mode all $(SOURCE_DUMP_FLAG)
	$(UV_RUN) python scripts/visualize_results.py $(RUN_DIR)
	$(MAKE) paper-models SOURCE_DUMP=0
	$(MAKE) paper-basis-alignment
	$(MAKE) paper-adversarial-scramble
	$(MAKE) -C paper all RUN_DIR=$(RUN_DIR) MODEL_RUN_DIR=runs/models

paper-main:
	$(UV_RUN_SAE) pearlygates run --config $(PAPER_RUN_CONFIG) --mode all $(SOURCE_DUMP_FLAG)
	$(UV_RUN) python scripts/visualize_results.py $(RUN_DIR)
	$(MAKE) paper-adversarial-scramble
	$(MAKE) -C paper all RUN_DIR=$(RUN_DIR) MODEL_RUN_DIR=runs/models

paper-models:
	@set -e; \
	for cfg in $(MODEL_CONFIGS); do \
	  echo ""; \
	  echo "################################################################"; \
	  echo "# pearlygates model replication — $$cfg"; \
	  echo "################################################################"; \
	  $(MAKE) model-smoke MODEL_CONFIG=$$cfg SOURCE_DUMP=0; \
	done

paper-models-experimental:
	@$(MAKE) paper-models MODEL_CONFIGS="$(EXPERIMENTAL_MODEL_CONFIGS)"

paper-models-bridge:
	@$(MAKE) paper-models MODEL_CONFIGS="$(BRIDGE_MODEL_CONFIGS)"

paper-basis-alignment:
	$(UV_RUN) python scripts/cross_model_basis_alignment.py runs/models --out-dir paper/tables

paper-adversarial-scramble:
	$(UV_RUN) python scripts/adversarial_basis_scramble.py $(RUN_DIR) --out-dir paper/tables

model-validate:
	$(UV_RUN_SAE) pearlygates inspect --config $(MODEL_CONFIG)
	$(UV_RUN_SAE) pearlygates validate-tokens --config $(MODEL_CONFIG)

model-smoke:
	$(UV_RUN_SAE) pearlygates run --config $(MODEL_CONFIG) --mode frontier $(SOURCE_DUMP_FLAG)

test:
	uv run pytest

smoke:
	uv run pearlygates inspect --config examples/france.yaml $(SOURCE_DUMP_FLAG)

baseline:
	uv run pearlygates run --config examples/france.yaml --mode baseline $(SOURCE_DUMP_FLAG)

frontier:
	uv run pearlygates run --config examples/frontier.yaml --mode frontier $(SOURCE_DUMP_FLAG)

milestone:
	uv run pearlygates run --config examples/frontier.yaml --mode milestone $(SOURCE_DUMP_FLAG)

worldline:
	uv run pearlygates worldline-audit $(SOURCE_DUMP_FLAG)

worldline-compare:
	uv run pearlygates worldline-compare --config examples/france.yaml $(SOURCE_DUMP_FLAG)

parse-uploaded:
	uv run python scripts/parse_uploaded_log.py /mnt/data/code.txt artifacts/uploaded_log
