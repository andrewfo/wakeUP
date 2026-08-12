# wakeUp — reproducible pipeline targets.
# On Windows without `make`, run the underlying `python` commands directly
# (see README "Reproduce in one command").

PYTHON ?= python

.PHONY: help install data features train eval figures milestone milestone-jump transformer ablation dashboard test lint clean

help:
	@echo "Targets:"
	@echo "  install   install package + dev deps (editable)"
	@echo "  milestone run end-to-end first-milestone slice (data+attacks+baseline+figures)"
	@echo "  transformer  run the Transformer, held-out protocol ([learned] extra)"
	@echo "  ablation  features-vs-learned-vs-supervision 2x2 + hybrid, held-out ([learned] extra)"
	@echo "  dashboard render the self-contained HTML dashboard (figures/dashboard.html)"
	@echo "  test      run the test suite"
	@echo "  figures   regenerate figures from the last run"
	@echo "  clean     remove generated data/figures/caches"

install:
	$(PYTHON) -m pip install -e ".[dev]"

# Phase-scoped targets (thin wrappers over the milestone runner for now;
# split into standalone stages as later phases land).
data:
	$(PYTHON) scripts/run_milestone.py --config configs/default.yaml

features: data

train: data

eval: data

figures: milestone

milestone:
	$(PYTHON) scripts/run_milestone.py --config configs/default.yaml

# Defensible single-attack slice from the plan's "First milestone".
milestone-jump:
	$(PYTHON) scripts/run_milestone.py --config configs/default.yaml --single-attack position_jump

# Transformer, supervised on held-out vessels (Phase 4). Needs [learned].
transformer:
	$(PYTHON) scripts/run_milestone.py --config configs/default.yaml --transformer

# Features-vs-learned-vs-supervision ablation (Phase 5): the 2x2 grid over
# representation x supervision, held-out by vessel. Add --hybrid for the
# fifth cell. Needs [learned].
ablation:
	$(PYTHON) scripts/run_ablation.py --config configs/default.yaml --hybrid

# Self-contained offline HTML dashboard (Phase 6): tracks + attacks map and
# held-out detector scores.
dashboard:
	$(PYTHON) scripts/run_dashboard.py --config configs/default.yaml

# Stage the dashboard for GitHub Pages (served from main:/docs). Commit and
# push docs/index.html after running this to update the public page.
pages: dashboard
	cp figures/dashboard.html docs/index.html

test:
	$(PYTHON) -m pytest

lint:
	ruff check src tests scripts

clean:
	rm -rf data/raw/* data/interim/* data/processed/* figures/*.png
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
