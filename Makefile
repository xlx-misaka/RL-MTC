PYTHON ?= .venv/bin/python
ENV = HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src

.PHONY: test lint typecheck qa check check-weights smoke-turn smoke-cpu dry-run kit kit-check demo clean

test:
	$(ENV) $(PYTHON) -m unittest discover -s tests -t . -v

lint:
	uvx ruff check src tests scripts

typecheck:
	uvx pyright --pythonpath $(PYTHON)

qa: lint typecheck test

check:
	$(ENV) $(PYTHON) scripts/check_dataset.py --swift

check-weights:
	$(ENV) $(PYTHON) scripts/check_weights.py

smoke-turn:
	$(ENV) $(PYTHON) scripts/smoke_turn.py

smoke-cpu:
	$(ENV) $(PYTHON) scripts/smoke_cpu_step.py

dry-run:
	PATH="$(CURDIR)/.venv/bin:$$PATH" bash scripts/train.sh smoke --dry-run

kit:
	PYTHONPATH=src $(PYTHON) -m rlmtc.data.package

kit-check:
	PYTHONPATH=src $(PYTHON) -m rlmtc.data.package --check

demo:
	$(ENV) $(PYTHON) -m rlmtc.demo.server

clean:
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
	rm -rf .ruff_cache .pytest_cache .mypy_cache
