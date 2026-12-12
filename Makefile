.PHONY: install test lint format run eval crosstest data train docker clean

install:
	pip install -e ".[dev,agents]"

test:
	python -m pytest -q

lint:
	ruff check src tests

format:
	ruff check --fix src tests

run:
	uvicorn promptshield.api:app --reload --port 8000

eval:
	python -m promptshield.evaluate

crosstest:
	python -m promptshield.crosstest

data:
	promptshield gen-data --out-dir data

train:
	promptshield train

docker:
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache logs models build dist *.egg-info
