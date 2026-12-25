export PATH := $(HOME)/.cargo/bin:$(HOME)/.local/bin:$(PATH)

.DEFAULT_GOAL := help
.PHONY: help build release test clippy fmt convert-models bench chart audit serve dashboard install-daemon uninstall-daemon clean clean-ane-cache

BIN_NAME        := ane-sidecar
RELEASE_BIN     := target/release/$(BIN_NAME)
VENV_DIR        := converter/.venv
VENV_PY         := $(VENV_DIR)/bin/python
HOST            ?= 127.0.0.1
PORT            ?= 8765
EMBED_MODEL     ?= bge-small-en-v1.5
RERANK_MODEL    ?= ms-marco-minilm-l6

PLIST_LABEL     := com.ane-sidecar.daemon
PLIST_TEMPLATE  := scripts/$(PLIST_LABEL).plist
PLIST_DEST      := $(HOME)/Library/LaunchAgents/$(PLIST_LABEL).plist
LOG_DIR         := $(HOME)/Library/Logs

help: ## Show available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

build: ## Build all workspace crates (debug)
	cargo build --workspace

release: ## Build release ane-sidecar binary
	cargo build --release --bin $(BIN_NAME)

test: ## Run workspace tests (auto-cleans ANE test caches afterwards)
	@cargo test --workspace; status=$$?; bash scripts/clean_ane_test_cache.sh; exit $$status

clippy: ## Run clippy across all targets with warnings denied
	cargo clippy --workspace --all-targets -- -D warnings

fmt: ## Format all Rust code with rustfmt
	cargo fmt --all

convert-models: ## Set up converter/.venv via uv and convert starter ANE models
	@command -v uv >/dev/null 2>&1 || { echo "ERROR: uv not found. Install: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
	@if [ ! -x "$(VENV_PY)" ]; then \
		uv venv "$(VENV_DIR)" --python 3.12 || uv venv "$(VENV_DIR)"; \
	fi
	uv pip install --python "$(VENV_PY)" -e converter
	"$(VENV_PY)" converter/convert.py --model $(EMBED_MODEL)
	"$(VENV_PY)" converter/convert.py --model $(RERANK_MODEL)

bench: release ## Run Apple Silicon benchmark suite
	"$(VENV_PY)" bench/run_benchmark.py

chart: ## Generate benchmark SVG chart from bench/results/m4_benchmark.json
	"$(VENV_PY)" bench/generate_charts.py

audit: release ## Audit MLComputePlan ANE placement for EMBED_MODEL
	./$(RELEASE_BIN) audit --model $(EMBED_MODEL) --compute ane

serve: release ## Start OpenAI-compatible ANE HTTP server
	./$(RELEASE_BIN) serve --host $(HOST) --port $(PORT)

dashboard: ## Open local web dashboard in browser
	@echo "Opening http://$(HOST):$(PORT)/dashboard"
	@open "http://$(HOST):$(PORT)/dashboard"

install-daemon: ## Install and load LaunchAgent daemon (uses installed ane-sidecar or target/release)
	@BIN_PATH="$$(command -v $(BIN_NAME) || true)"; \
	if [ -z "$$BIN_PATH" ]; then \
		$(MAKE) release; \
		BIN_PATH="$(CURDIR)/$(RELEASE_BIN)"; \
	fi; \
	mkdir -p "$(HOME)/Library/LaunchAgents" "$(LOG_DIR)"; \
	sed -e "s|__BIN_PATH__|$$BIN_PATH|g" -e "s|__HOME__|$(HOME)|g" "$(PLIST_TEMPLATE)" > "$(PLIST_DEST)"; \
	plutil -lint "$(PLIST_DEST)"; \
	launchctl unload "$(PLIST_DEST)" >/dev/null 2>&1 || true; \
	launchctl load -w "$(PLIST_DEST)"; \
	echo "Installed and loaded $(PLIST_DEST) (binary: $$BIN_PATH)"; \
	echo "Logs: $(LOG_DIR)/ane-sidecar.log"

uninstall-daemon: ## Unload and remove LaunchAgent daemon
	@if [ -f "$(PLIST_DEST)" ]; then \
		launchctl unload -w "$(PLIST_DEST)" >/dev/null 2>&1 || true; \
		rm -f "$(PLIST_DEST)"; \
		echo "Unloaded and removed $(PLIST_DEST)"; \
	else \
		echo "No LaunchAgent installed at $(PLIST_DEST)"; \
	fi

clean: ## Remove Cargo build artifacts
	cargo clean

clean-ane-cache: ## Remove stale CoreML/ANE test caches and temp model bundles older than 24h
	@bash scripts/clean_ane_test_cache.sh
