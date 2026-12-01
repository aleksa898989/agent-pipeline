import json

import pytest
from fakes import CORPUS, FakeResearchLLM

from agentpipe.bench import BenchConfig, grade, run_one, summarize
from agentpipe.chaos import ToolError
from agentpipe.corpus import BM25Search
from agentpipe.graph import Deps, latest_findings, run_pipeline
from agentpipe.llm import LLMOutputError
from agentpipe.report import render
from agentpipe.resilience import NAIVE, Policy
from agentpipe.trace import Tracer

FAST = Policy(enabled=True, backoff_seconds=0)
QUESTION = "How do retrieval and reranking help RAG?"


def deps(llm, policy=FAST, search=None, **kwargs):
    return Deps(llm=llm, search=search or BM25Search(CORPUS), policy=policy, tracer=Tracer(), **kwargs)


def test_happy_path_plans_researches_in_parallel_and_passes_judge():
    llm = FakeResearchLLM()
    d = deps(llm)
    state = run_pipeline(QUESTION, d)
    findings = latest_findings(state)
    assert [f["status"] for f in findings] == ["ok", "ok"]
    assert all("made-up-id" not in f["citations"] for f in findings)
    assert d.tracer.count("invalid_citations") == 2
    assert "[doc:p1]" in state["report"] and state["verdict"]["pass"]
    assert state["revisions"] == 1


def test_judge_revise_loops_back_to_synthesize_once():
    llm = FakeResearchLLM(judge_verdict="revise")
    state = run_pipeline(QUESTION, deps(llm, max_revisions=1))
    assert state["revisions"] == 2
    synth_prompts = [p for p in llm.prompts if FakeResearchLLM.role(p) == "synthesize"]
    assert len(synth_prompts) == 2 and "tighten wording" in synth_prompts[1]


def test_planner_failure_falls_back_to_single_task():
    llm = FakeResearchLLM(broken={"plan"})
    d = deps(llm)
    state = run_pipeline(QUESTION, d)
    assert [s["question"] for s in state["subtasks"]] == [QUESTION]
    assert d.tracer.count("fallback") == 1


def test_naive_policy_crashes_on_planner_failure():
    with pytest.raises(LLMOutputError):
        run_pipeline(QUESTION, deps(FakeResearchLLM(broken={"plan"}), policy=NAIVE))


def test_failed_subtask_is_reported_and_retried_after_judge():
    calls = {"n": 0}

    def search(query, k):
        calls["n"] += 1
        if "rerank" in query and calls["n"] <= 4:
            raise ToolError("503")
        return BM25Search(CORPUS)(query, k)

    llm = FakeResearchLLM(judge_verdict="revise")
    d = deps(llm, search=search, max_revisions=1)
    state = run_pipeline(QUESTION, d)
    statuses = [f["status"] for f in state["findings"]]
    assert "failed" in statuses
    assert [f["status"] for f in latest_findings(state)] == ["ok", "ok"]
    assert d.tracer.count("retry_failed_subtasks") == 1
    first_synth = next(p for p in llm.prompts if FakeResearchLLM.role(p) == "synthesize")
    assert "could not be researched" in first_synth


def test_extractive_fallback_when_synthesis_keeps_failing():
    llm = FakeResearchLLM()
    original = llm.complete

    def complete(prompt, *, system="", schema=None):
        if FakeResearchLLM.role(prompt) == "synthesize":
            from agentpipe.llm import LLMError

            raise LLMError("down")
        return original(prompt, system=system, schema=schema)

    llm.complete = complete
    state = run_pipeline(QUESTION, deps(llm))
    assert state["report"].startswith("**") and "[doc:" in state["report"]


def test_bench_rows_summary_and_report(tmp_path):
    config = BenchConfig(name="toy", corpus="unused", questions=[QUESTION], fault_rates=(0.0, 0.5))
    llm = FakeResearchLLM()
    search = BM25Search(CORPUS)
    rows = []
    for mode in config.modes:
        for rate in config.fault_rates:
            row = run_one(QUESTION, llm, search, mode, rate, seed=7, config=config)
            row.update(grade(row, llm, CORPUS))
            rows.append(row)
    clean = [r for r in rows if r["fault_rate"] == 0.0]
    assert all(r["completed"] and r["citation_validity"] == 1.0 and r["grade"] == 4 for r in clean)
    assert any(r["faults"] > 0 for r in rows if r["fault_rate"] == 0.5)

    summary = summarize(rows)
    assert {(s["mode"], s["fault_rate"]) for s in summary} == {(m, r) for m in config.modes for r in config.fault_rates}
    out = tmp_path / "results" / "toy"
    out.mkdir(parents=True)
    meta = {"name": "toy", "llm": "fake", "eval_llm": "fake", "questions": 1, "groups": summary}
    (out / "summary.json").write_text(json.dumps(meta))
    text = render(tmp_path / "results")
    assert "### toy" in text and "`resilient`" in text
    assert (out / "resilience.png").exists()
