.PHONY: test smoke baseline frontier milestone parse-uploaded

test:
	pytest

smoke:
	python -m pearlygates.cli inspect --config examples/france.yaml

baseline:
	pearlygates run --config examples/france.yaml --mode baseline

frontier:
	pearlygates run --config examples/frontier.yaml --mode frontier

milestone:
	pearlygates run --config examples/frontier.yaml --mode milestone

parse-uploaded:
	python scripts/parse_uploaded_log.py /mnt/data/code.txt artifacts/uploaded_log
