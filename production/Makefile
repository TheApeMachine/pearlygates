SOURCE_DUMP ?= 1
SOURCE_DUMP_FLAG :=
ifeq ($(SOURCE_DUMP),1)
SOURCE_DUMP_FLAG := --dump-source-stdout
endif

.PHONY: run test smoke baseline frontier milestone worldline worldline-compare parse-uploaded

run:
	uv run pearlygates run --config examples/frontier.yaml --mode all $(SOURCE_DUMP_FLAG)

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
