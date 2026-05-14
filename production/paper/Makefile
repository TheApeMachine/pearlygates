.PHONY: all tables model-tables clean

RUN_DIR ?= runs/frontier
MODEL_RUN_DIR ?= runs/models

all: tables model-tables
	pdflatex main
	bibtex main
	pdflatex main
	pdflatex main
	pdflatex main

tables:
	cd .. && uv run python scripts/generate_paper_tables.py $(RUN_DIR) --out-dir paper/tables

model-tables:
	cd .. && uv run python scripts/generate_model_summary.py $(MODEL_RUN_DIR) --out-dir paper/tables

clean:
	rm -f main.aux main.bbl main.blg main.log main.out
