PYTHON ?= python

.PHONY: run
run:
	$(PYTHON) make_run.py --run

DENOISING_DB ?= database/playground.db
DENOISING_OUTPUT ?= denoising_report/runner

.PHONY: denoising-report
denoising-report:
	$(PYTHON) -m experiments.denoising.evaluate report --database "$(DENOISING_DB)" --output "$(DENOISING_OUTPUT)"
