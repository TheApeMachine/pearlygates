# One command runs the whole scripted harness (slow: 3× model load).
#   make                  # default — baseline + frontier + milestone_all
#   make quick             # baseline only (faster, one load)
#   make paper             # production full suite + visualizations + paper PDF
#   make paper-main        # production single-model paper build, skips model replications
#   make paper-models      # production required alternate-model replications
#   make paper-models-experimental  # opt-in text-only Gemma replication configs
#   make paper-models-bridge  # opt-in Bridge/Gemma configs
#   make paper-basis-alignment  # regenerate cross-model basis CCA table
#   make paper-adversarial-scramble  # regenerate adversarial basis-scramble table
#
# Overrides (optional): RUN_MODES="baseline frontier", SOURCE_DUMP_ONCE=0 …

SHELL := /bin/bash
.DEFAULT_GOAL := run

PY := $(abspath $(CURDIR)/.venv/bin/python)
ifeq ($(wildcard $(PY)),)
  PY := $(shell command -v python3 2>/dev/null || command -v python 2>/dev/null || echo python3)
endif

MAIN := $(abspath $(CURDIR)/main.py)
export PYTHONUNBUFFERED := 1
export TRANSFORMERLENS_ALLOW_MPS ?= 1

# Full suite: baseline harness, frontier kit, milestone (frozen attn + SAELens slot).
RUN_MODES ?= baseline frontier milestone_all

# Snapshot repo sources on subprocess 1 only (benchmark_specs, main, frontier_lab, milestone_interp).
SOURCE_DUMP_ONCE ?= 1

.PHONY: help install run quick paper paper-main paper-models paper-models-experimental paper-models-bridge paper-basis-alignment paper-adversarial-scramble model-smoke model-validate run-full run-all run-baseline run-frontier run-milestone-attn run-milestone-all

help:
	@echo "pearlygates"
	@echo "  make               — full run (baseline + frontier + milestone_all), sources dumped once"
	@echo "  make quick         — baseline only, one subprocess"
	@echo "  make paper         — final production paper run, all diagnostics, and PDF"
	@echo "  make paper-main    — production single-model paper build, skips model replications"
	@echo "  make paper-models  — production required alternate-model replications only"
	@echo "  make paper-models-experimental — opt-in text-only Gemma replication configs"
	@echo "  make paper-models-bridge — opt-in Bridge/Gemma configs"
	@echo "  make paper-basis-alignment — regenerate cross-model basis CCA table"
	@echo "  make paper-adversarial-scramble — regenerate adversarial basis-scramble table"
	@echo "  make install        — create .venv + pip install -r requirements.txt"
	@echo ""
	@echo "advanced: RUN_MODES=\"baseline frontier milestone_attn\" make run  (omit SAELens pass)"
	@echo "          RUN_MODES=\"baseline frontier\" … (custom slices)"
	@echo "SAELens: PG_SAE_RELEASE=… PG_SAE_ID=… make   (otherwise SAELens block prints skip)"

install:
	python3 -m venv .venv
	.venv/bin/pip install -U pip
	.venv/bin/pip install -r requirements.txt

run:
	@set -e; \
	mods="$(strip $(RUN_MODES))"; \
	if [ -z "$$mods" ]; then mods="baseline frontier milestone_all"; fi; \
	i=0; \
	for m in $$mods; do \
	  i=$$((i + 1)); \
	  skip=; \
	  if [ "$(strip $(SOURCE_DUMP_ONCE))" = "1" ] && [ $$i -gt 1 ]; then \
	    skip="PG_SKIP_SOURCE_DUMP=1"; \
	  fi; \
	  echo ""; \
	  echo "################################################################"; \
	  echo "# pearlygates — mode=$$m"; \
	  echo "################################################################"; \
	  case $$m in \
	    baseline) \
	      env $$skip "$(PY)" "$(MAIN)" ;; \
	    frontier) \
	      env $$skip PG_FRONTIER=1 "$(PY)" "$(MAIN)" ;; \
	    milestone_attn) \
	      env $$skip PG_FROZEN_ATTN=1 "$(PY)" "$(MAIN)" ;; \
	    milestone_all) \
	      env $$skip PG_MILESTONE=1 "$(PY)" "$(MAIN)" ;; \
	    *) \
	      echo "Unknown RUN_MODE: $$m" >&2; \
	      echo "Use: baseline | frontier | milestone_attn | milestone_all" >&2; \
	      exit 1 ;; \
	  esac; \
	done

quick:
	@$(MAKE) run RUN_MODES=baseline SOURCE_DUMP_ONCE=0

paper:
	@$(MAKE) -C production paper

paper-main:
	@$(MAKE) -C production paper-main

paper-models:
	@$(MAKE) -C production paper-models

paper-models-experimental:
	@$(MAKE) -C production paper-models-experimental

paper-models-bridge:
	@$(MAKE) -C production paper-models-bridge

paper-basis-alignment:
	@$(MAKE) -C production paper-basis-alignment

paper-adversarial-scramble:
	@$(MAKE) -C production paper-adversarial-scramble

model-smoke:
	@$(MAKE) -C production model-smoke

model-validate:
	@$(MAKE) -C production model-validate

# Aliases — same as `make` / `make run`
run-full run-all:
	@$(MAKE) run

run-baseline:
	@$(MAKE) run RUN_MODES=baseline SOURCE_DUMP_ONCE=0

run-frontier:
	@$(MAKE) run RUN_MODES=frontier SOURCE_DUMP_ONCE=0

run-milestone-attn:
	@$(MAKE) run RUN_MODES=milestone_attn SOURCE_DUMP_ONCE=0

run-milestone-all:
	@$(MAKE) run RUN_MODES=milestone_all SOURCE_DUMP_ONCE=0
