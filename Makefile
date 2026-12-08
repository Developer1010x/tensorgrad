UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)

.PHONY: setup data test train lint clean

setup:            ## create .venv with numpy + dev deps (pytest, torch)
	$(UV) sync

data: data/optdigits.tra data/optdigits.tes

data/optdigits.tra data/optdigits.tes:
	$(UV) run python scripts/download_digits.py

test:             ## finite-difference + torch-oracle gradient tests
	$(UV) run pytest -q

train: data       ## train an MLP on UCI 8x8 digits, print test accuracy and time
	$(UV) run python scripts/train_digits.py

lint:             ## ruff, run via uvx so it is not a project dependency
	$(UV)x ruff check src tests scripts

clean:
	rm -rf .pytest_cache .ruff_cache data
