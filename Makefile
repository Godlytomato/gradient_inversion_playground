PYTHON ?= python

.PHONY: run
run:
	$(PYTHON) make_run.py --run

DENOISING_MANIFEST ?= experiments/denoising/archive_example.csv
DENOISING_OUTPUT ?= denoising_report

.PHONY: denoising-report
denoising-report:
	$(PYTHON) -m experiments.denoising.evaluate report "$(DENOISING_MANIFEST)" "$(DENOISING_OUTPUT)"
