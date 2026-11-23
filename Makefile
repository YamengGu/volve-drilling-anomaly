.PHONY: install benchmark figures test all

install:
	pip install -r requirements.txt

benchmark:
	python scripts/run_benchmark.py --trials 30

figures:
	python scripts/make_figures.py

test:
	python -m pytest -q tests

all: test benchmark figures
