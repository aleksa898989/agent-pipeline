# agent-pipeline

**What happens to a multi-agent pipeline when its tools and models start failing?** A LangGraph research
pipeline that plans, researches sub-questions in parallel, writes a brief and reviews it with a judge. Its
benchmark injects faults and compares a naive pipeline with a resilient one.

It works with any model: local models through Ollama, any OpenAI-compatible server, or Claude through the
official SDK. You switch with one flag.

## Results

<!-- results:start -->
_No results yet. Run `make bench`._
<!-- results:end -->

## The pipeline

```mermaid
graph TD;
	start([start]) --> plan
	plan -. "one branch per sub-question (parallel)" .-> research
	research --> synthesize
	synthesize --> judge
	judge -. pass .-> finish([end])
	judge -. "failed sub-questions" .-> research
	judge -. "revise with feedback" .-> synthesize
```

| Node | Job | Code |
|---|---|---|
| **plan** | Splits the question into up to 3 sub-questions (JSON output) | [`graph.py`](src/agentpipe/graph.py) |
| **research** | One parallel branch per sub-question via LangGraph `Send`. Each searches the corpus (BM25) and answers from the sources it found, with citations. Citations to papers it never retrieved are dropped. | [`graph.py`](src/agentpipe/graph.py) |
| **synthesize** | Writes a cited brief from the findings and openly lists sub-questions that could not be researched | [`graph.py`](src/agentpipe/graph.py) |
| **judge** | An LLM review plus a programmatic check that every citation is real. It can accept the brief, send it back for revision, or re-run the sub-questions that failed. | [`graph.py`](src/agentpipe/graph.py) |

Findings from parallel branches merge through a reducer (`Annotated[list, operator.add]`). When a sub-question
is retried, its newest finding wins.

## Failure handling

[`chaos.py`](src/agentpipe/chaos.py) wraps the model and the search tool. Each call fails with probability
*p*, in one of these ways:

| Fault | What it simulates |
|---|---|
| `tool_error` | The search backend returns a 503 |
| `tool_timeout` | Search times out |
| `llm_error` | The model server is down or overloaded |
| `malformed_output` | The model ignores the JSON format (common with small models) |

The **resilient** pipeline answers with the techniques in [`resilience.py`](src/agentpipe/resilience.py)
and [`graph.py`](src/agentpipe/graph.py):

| Mechanism | Where |
|---|---|
| Retry with exponential backoff for transient errors; permanent errors (bad request, refusal, missing model) are not retried | every tool and model call |
| Repair prompt: a malformed answer is retried with the parse error quoted back to the model | every JSON call |
| Planner fallback: research the whole question as a single task | plan |
| Graceful degradation: a failed branch becomes a `failed` finding instead of crashing the run | research |
| Second chance: the judge sends failed sub-questions back for research | judge → research |
| Extractive fallback: if writing fails, stitch the findings together verbatim | synthesize |
| Judge outage: accept the brief instead of looping | judge |

The **naive** pipeline uses the same graph with one attempt per call and no fallbacks, which is how most
tutorial agents are written. The first fault ends the run.

The failure handling is written in the nodes rather than with LangGraph's `RetryPolicy`. Once retries run
out, `RetryPolicy` fails the whole graph, whereas here each branch can fail gracefully and every retry,
recovery and fallback is recorded in the trace.

## The benchmark

- **Corpus:** about 2,000 recent arXiv abstracts from cs.IR and cs.CL (`make corpus`).
- **Questions:** 10 research questions in [`configs/questions.yaml`](configs/questions.yaml).
- **Grid:** each question runs in both modes at each fault rate (0%, 15%, 30%). Seeds are fixed, so both
  modes face the same random draws.
- **Grading:** a separate grader model, which never has faults injected, scores each brief from 1 to 5 and
  checks whether it is grounded in the sources it cites.
- **Per run:** completion, grade, grounding, citation validity (computed, not judged), sub-tasks completed,
  faults, retries, recoveries, fallbacks, model calls, tokens and time. Every run's full event trace is in
  `results/<name>/runs.jsonl`.

## Pick a model

```bash
uv run agentpipe run "How do LLMs rerank search results?" --llm ollama:qwen2.5:7b
uv run agentpipe run "..." --llm anthropic:claude-opus-5-5   # needs ANTHROPIC_API_KEY or `ant auth login`
OPENAI_BASE_URL=http://localhost:1234/v1 uv run agentpipe run "..." --llm openai:my-local-model
```

Every provider implements one method, `complete(prompt, system, schema)` ([`llm/`](src/agentpipe/llm)).
JSON output is enforced natively by each provider: Ollama's `format`, OpenAI's `response_format` and Claude's
`output_config.format`. The Claude provider also enables server-side refusal fallbacks
(`fallbacks: "default"`) for the models that support them.

## Quickstart

```bash
make setup         # uv sync (Anthropic SDK included, optional)
make test          # 27 unit tests with a scripted fake model: no Ollama or network needed
make corpus        # fetch arXiv abstracts
make bench         # fault-injection benchmark with qwen2.5:7b
make bench-3b      # the same with qwen2.5:3b
make report        # refresh tables and charts
make ask Q="What are the weaknesses of LLM judges?"
uv run agentpipe run "..." --fault-rate 0.3          # watch it recover
uv run agentpipe run "..." --fault-rate 0.3 --naive  # watch it crash
```

## How I run this

I develop on a MacBook Air (M3, 16 GB) and keep it cool. All model work runs on a second Mac (M1 Pro, 16 GB)
that acts as a headless runner:

- **This laptop:** editing, unit tests (fake models, about 1 second) and drawing charts.
- **The runner:** Ollama with `qwen2.5:3b` and `qwen2.5:7b`, the benchmarks, and the arXiv download.
- **The link:** `make runner-<target>` copies the code over SSH, runs `make <target>` there, keeps both
  machines awake while it runs, and copies `results/` and `datasets/` back, even if the run fails.
- **Cost:** no API keys and nothing paid. Claude is optional, through the same interface.
- **Load:** models run with capped threads (`num_thread: 4`) and at most 2 parallel branches.

```bash
echo 'RUNNER = user@runner.local' > runner.mk   # git-ignored
make runner-setup    # install dependencies there and pull the Ollama models
make runner-all      # or runner-bench, runner-ask Q="..."
make report          # locally
```

The same setup runs my other two projects, **rag-lab** and **browser-agent**.

## Limitations

- Faults are injected at random, one call at a time. Real outages tend to cluster (a server stays down for
  minutes), so this grid is gentler than production in that respect.
- Parallel branches draw from one shared random stream, so the exact fault order can differ between the two
  modes. The fault rate is the same.
- The grader is a 7B local model. Its scores are useful for comparing runs, not as absolute quality. My
  rag-lab project measures how far such a judge agrees with humans.
