-include runner.mk

RUNNER ?= raglab-runner
RUNNER_DIR ?= agent-pipeline
LLMS ?= qwen2.5:3b qwen2.5:7b
Q ?= What techniques reduce hallucinations in retrieval-augmented generation?

.PHONY: setup test lint corpus bench bench-3b bench-claude all ask report graph \
	runner-sync runner-setup runner-pull

setup:
	uv sync --extra anthropic

test:
	uv run pytest

lint:
	uv run ruff check .

corpus:
	uv run agentpipe fetch-arxiv --out datasets/arxiv.jsonl

bench:
	uv run agentpipe bench configs/chaos-qwen7b.yaml

bench-3b:
	uv run agentpipe bench configs/chaos-qwen3b.yaml

bench-claude:
	uv run agentpipe bench configs/chaos-claude.yaml

all: corpus bench bench-3b

ask:
	uv run agentpipe run "$(Q)"

report:
	uv run agentpipe report --update-readme

graph:
	uv run agentpipe graph

REMOTE = export PATH=$$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$$PATH; cd $(RUNNER_DIR) &&

runner-sync:
	rsync -az --delete --exclude .git --exclude .venv --exclude results --exclude datasets \
		--exclude runner.mk ./ $(RUNNER):$(RUNNER_DIR)/

runner-pull:
	-rsync -az $(RUNNER):$(RUNNER_DIR)/results/ ./results/
	-rsync -az $(RUNNER):$(RUNNER_DIR)/datasets/ ./datasets/

runner-setup: runner-sync
	ssh $(RUNNER) '$(REMOTE) make setup && for m in $(LLMS); do ollama pull $$m; done'

runner-%: runner-sync
	caffeinate -i ssh -t $(RUNNER) '$(REMOTE) caffeinate -i make $* Q="$(Q)"'; \
		status=$$?; $(MAKE) runner-pull; exit $$status
