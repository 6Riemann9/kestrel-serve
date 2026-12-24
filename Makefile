PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest

.PHONY: install test bench plots server demo clean

install:
	uv pip install --python $(PYTHON) -e .

test:
	$(PYTEST) tests/ -v

bench:
	$(PYTHON) -m benchmarks.run_ablation --output results/ablation_results.json

plots: bench
	$(PYTHON) -m benchmarks.plot_results --input results/ablation_results.json --out-dir docs/assets

server:
	$(PYTHON) -m kestrel.cli serve --host 0.0.0.0 --port 8080 --workers 3

demo:
	$(PYTHON) -m kestrel.cli demo

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
