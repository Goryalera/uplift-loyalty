.PHONY: test lint typecheck check run

test:
	python -m pytest tests -q

lint:
	python -m ruff check .

typecheck:
	python -m mypy src

check: lint typecheck test

run:
	python experiments/run_pipeline.py --data-config configs/data.yaml
