PYTHON ?= .venv/bin/python
ENV = HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src

.PHONY: test check check-weights smoke-turn smoke-cpu dry-run kit kit-check clean

test:
	$(ENV) $(PYTHON) -m unittest discover -s tests -t . -v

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

clean:
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
	rm -rf .ruff_cache .pytest_cache .mypy_cache
