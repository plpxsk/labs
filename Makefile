# Pipeline entry points. Run `make` to list them.
# Order: data -> test -> run -> report. Scripts write generated reports to docs/reports/. `run` fetches its outputs; use `fetch` only for an earlier run.

PYTHON := .venv/bin/python
MODAL := .venv/bin/modal
RUNS := data/runs
# Newest fetched run unless given, as in `make report RUN=<id>`.
RUN ?= $(shell ls -t $(RUNS) 2>/dev/null | head -1)
REPORTS := docs/reports

.PHONY: help data summary test smoke run fetch report clean clean-report clean-runs

help:
	@echo "make data          download the open extract, build the input tables and summarize them"
	@echo "make summary       describe the input tables in $(REPORTS)/summary*.md"
	@echo "make test          run the unit tests (fast, local)"
	@echo "make muse-data     prepare the reusable day-30 predictor tables locally"
	@echo "make muse          check and score with Muse, then report if a local run exists"
	@echo "make muse-preview  inspect the day-30 payload locally"
	@echo "make muse-smoke    test Muse with three prepared day-30 patients"
	@echo "make muse-holdout  submit the day-30 holdout to Muse"
	@echo "make muse-report   report day-30 weighted AUC and risks using saved Muse scores (or RUN=id)"
	@echo "make tabpfn        score the day-30 holdout with TabPFN-4, explain it, then report (or RUN=id)"
	@echo "make tabpfn-smoke  test the TabPFN-4 API with a few patients"
	@echo "make tabpfn-report rebuild the TabPFN-4 report from saved scores (or RUN=id, TABPFN_RUN=id)"
	@echo "make smoke         fit and score one fold and seed on Modal with short training"
	@echo "make run           fit and score on Modal, then fetch outputs to $(RUNS)/<run>/"
	@echo "make fetch RUN=id  fetch an earlier run's outputs from the Modal volume"
	@echo "make report        build $(REPORTS)/results* and interpret* from the newest fetched run (or RUN=id)"
	@echo "make clean         remove Python caches"
	@echo "make clean-report  remove everything in $(REPORTS)/"
	@echo "make clean-runs    remove all fetched runs from $(RUNS)/ (they stay on Modal)"

data:
	$(PYTHON) -m labs.data.download
	$(PYTHON) -m labs.data.build
	$(MAKE) summary

summary:
	$(PYTHON) -m labs.data.summary

test:
	$(PYTHON) -m unittest discover -s tests

smoke: test
	MODAL_IMAGE_BUILDER_VERSION=2025.06 $(MODAL) run -m labs.model.jobs --smoke

run: test
	MODAL_IMAGE_BUILDER_VERSION=2025.06 $(MODAL) run -m labs.model.jobs

fetch:
	@test "$(origin RUN)" = "command line" || { echo "Give the run id: make fetch RUN=<id>"; exit 1; }
	$(PYTHON) -m labs.model.fetch $(RUN)

report:
	@test -n "$(RUN)" || { echo "No fetched run in $(RUNS)/; run 'make run' or 'make fetch RUN=<id>'"; exit 1; }
	rm -f $(REPORTS)/results* $(REPORTS)/interpret*
	$(PYTHON) -m labs.model.results $(RUNS)/$(RUN)

clean:
	find labs tests -name __pycache__ -type d -prune -exec rm -rf {} +

clean-report:
	rm -rf $(REPORTS)

clean-runs:
	rm -rf $(RUNS)

.PHONY: muse muse-data muse-preview muse-smoke muse-holdout muse-report
muse:
	@$(PYTHON) -m scripts.muse_holdout all $(if $(strip $(RUN)),"$(RUNS)/$(RUN)")

muse-data:
	@$(PYTHON) -m scripts.muse_data

muse-preview:
	@$(PYTHON) -m scripts.muse_holdout preview

muse-smoke:
	@$(PYTHON) -m scripts.muse_holdout smoke

muse-holdout:
	@$(PYTHON) -m scripts.muse_holdout score

muse-report:
	@$(PYTHON) -m scripts.muse_holdout report $(if $(strip $(RUN)),"$(RUNS)/$(RUN)")

.PHONY: tabpfn tabpfn-smoke tabpfn-report
tabpfn:
	@$(PYTHON) -m scripts.tabpfn_holdout all "$(RUNS)/$(RUN)"

tabpfn-smoke:
	@$(PYTHON) -m scripts.tabpfn_holdout smoke "$(RUNS)/$(RUN)"

tabpfn-report:
	@$(PYTHON) -m scripts.tabpfn_holdout report "$(RUNS)/$(RUN)"
