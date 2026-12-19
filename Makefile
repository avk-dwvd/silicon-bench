SHELL := /bin/bash
.DEFAULT_GOAL := run

PYTHON_VERSION := 3.14
VENV := .venv314
VENV_PYTHON := $(VENV)/bin/python
DEPS_STAMP := $(VENV)/.benchmark-deps-installed
COREML_STAMP := .build/coremltools-py314-bindings-built

RUN_TAG := $(shell date +%Y%m%d-%H%M%S)
RAW ?= results/run-$(RUN_TAG).jsonl
SUMMARY ?= results/summary-$(RUN_TAG).json
HTML ?= results/summary-$(RUN_TAG).html

.PHONY: run setup benchmark report clean check-platform coreml-bindings

run: check-platform $(COREML_STAMP)
	@mkdir -p "$(dir $(RAW))" "$(dir $(SUMMARY))" "$(dir $(HTML))"
	@"$(VENV_PYTHON)" benchmark_mlx.py --all --verbose --output "$(RAW)" --report "$(SUMMARY)" --html "$(HTML)"

setup: check-platform $(COREML_STAMP)

benchmark: run

report: $(DEPS_STAMP)
	@"$(VENV_PYTHON)" report_mlx.py "$(RAW)" --json "$(SUMMARY)" --html "$(HTML)"

check-platform:
	@if [[ "$$(uname -s)" != "Darwin" || "$$(uname -m)" != "arm64" ]]; then \
		echo "This Makefile's full setup expects an Apple Silicon Mac running macOS." >&2; exit 1; \
	fi
	@if ! command -v brew >/dev/null 2>&1; then \
		echo "Homebrew is required to install Python 3.14. Install Homebrew, then run make run again." >&2; exit 1; \
	fi
	@if ! xcode-select -p >/dev/null 2>&1; then \
		echo "Xcode Command Line Tools are required. Run: xcode-select --install" >&2; exit 1; \
	fi

$(VENV_PYTHON):
	@if ! command -v brew >/dev/null 2>&1; then \
		echo "Homebrew is required to install Python 3.14." >&2; exit 1; \
	fi
	@if ! brew list --versions python@$(PYTHON_VERSION) >/dev/null 2>&1; then brew install python@$(PYTHON_VERSION); fi
	@PYTHON314="$$(brew --prefix python@$(PYTHON_VERSION))/bin/python$(PYTHON_VERSION)"; \
	if [[ ! -x "$$PYTHON314" ]]; then echo "Python $(PYTHON_VERSION) was not found at $$PYTHON314" >&2; exit 1; fi; \
	"$$PYTHON314" -m venv "$(VENV)"

$(DEPS_STAMP): pyproject.toml $(VENV_PYTHON)
	@"$(VENV_PYTHON)" -m pip install -e .
	@touch "$@"

$(COREML_STAMP): $(DEPS_STAMP) Makefile silicon_bench/setup.py
	@"$(VENV_PYTHON)" -m silicon_bench.setup
	@mkdir -p "$(dir $@)"
	@touch "$@"

coreml-bindings: $(COREML_STAMP)

clean:
	rm -rf "$(VENV)" .build
