check: format-check lint test

format:
	python -m black .

format-check:
	python -m black --check .

lint:
	python -m pyflakes hpc_benchmark scripts tests

test:
	python -m unittest discover -s tests
