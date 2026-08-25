PYTHON ?= python3
export PYTHONPATH := $(CURDIR)

.PHONY: test verify verify-quick clean

test:
	$(PYTHON) tests/run_all.py

verify:
	$(PYTHON) -m spsolver.verify --full

verify-quick:
	$(PYTHON) -m spsolver.verify --quick

clean:
	rm -rf results/*.json results/*.txt
	find . -name __pycache__ -type d -exec rm -rf {} +
