import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agentpipe import prompts
from agentpipe.chaos import ToolError
from agentpipe.corpus import Document
from agentpipe.llm import LLM, LLMError, LLMOutputError
from agentpipe.resilience import Policy, complete_json, with_retries
from agentpipe.trace import Tracer

CITATION = re.compile(r"\[doc:([^\]\s]+)\]")


class Subtask(TypedDict):
    id: str
    question: str


class Finding(TypedDict):
    subtask_id: str
    question: str
    status: str
    answer: str
    citations: list[str]
    error: str | None


class State(TypedDict, total=False):
    question: str
    subtasks: list[Subtask]
    findings: Annotated[list[Finding], operator.add]
    report: str
    verdict: dict
    revisions: int


class ResearchTask(TypedDict):
    question: str
    subtask: Subtask


@dataclass
class Deps:
    llm: LLM
    search: Callable[[str, int], list[Document]]
    policy: Policy
    tracer: Tracer
    max_subtasks: int = 3
    max_revisions: int = 1
    docs_per_subtask: int = 5
    max_doc_chars: int = 700


def latest_findings(state: State) -> list[Finding]:
    """Findings accumulate across retry rounds; the newest one per sub-task wins, in plan order."""
    latest = {f["subtask_id"]: f for f in state.get("findings", [])}
    return [latest[s["id"]] for s in state.get("subtasks", []) if s["id"] in latest]


def format_findings(findings: list[Finding]) -> str:
    lines = []
    for f in findings:
        if f["status"] == "ok":
            refs = " ".join(f"[doc:{c}]" for c in f["citations"]) or "(no sources)"
            lines.append(f"- {f['question']}\n  {f['answer']} {refs}")
        else:
            lines.append(f"- {f['question']}\n  NOT RESEARCHED: {f['error']}")
    return "\n".join(lines)


def build_graph(deps: Deps):
    def failed(subtask: Subtask, error: str) -> dict:
        finding = Finding(
            subtask_id=subtask["id"],
            question=subtask["question"],
            status="failed",
            answer="",
            citations=[],
            error=error,
        )
        return {"findings": [finding]}

    def plan(state: State) -> dict:
        try:
            data = complete_json(
                deps.llm,
                prompts.PLAN.format(question=state["question"], max_subtasks=deps.max_subtasks),
                prompts.PLAN_SCHEMA,
                deps.policy,
                deps.tracer,
                "plan",
                system=prompts.SYSTEM,
            )
            raw = data["subtasks"] if isinstance(data["subtasks"], list) else []
            questions = list(dict.fromkeys(q.strip() for q in raw if isinstance(q, str) and q.strip()))
            if not questions:
                raise LLMOutputError("planner returned no sub-questions")
        except LLMError:
            if not deps.policy.enabled:
                raise
            deps.tracer.event("plan", "fallback", detail="research the question as a single task")
            questions = [state["question"]]
        subtasks = [Subtask(id=f"s{i}", question=q) for i, q in enumerate(questions[: deps.max_subtasks], 1)]
        deps.tracer.event("plan", "planned", subtasks=len(subtasks))
        return {"subtasks": subtasks}

    def fan_out(state: State) -> list[Send]:
        return [Send("research", ResearchTask(question=state["question"], subtask=s)) for s in state["subtasks"]]

    def research(task: ResearchTask) -> dict:
        subtask = task["subtask"]
        label = f"research:{subtask['id']}"
        try:
            docs = with_retries(
                lambda: deps.search(subtask["question"], deps.docs_per_subtask), deps.policy, deps.tracer, label
            )
            if not docs:
                return failed(subtask, "search found no documents")
            sources = "\n\n".join(f"[{d.id}] {d.title}\n{d.text[: deps.max_doc_chars]}" for d in docs)
            data = complete_json(
                deps.llm,
                prompts.RESEARCH.format(question=subtask["question"], sources=sources),
                prompts.RESEARCH_SCHEMA,
                deps.policy,
                deps.tracer,
                label,
                system=prompts.SYSTEM,
            )
        except (ToolError, LLMError) as e:
            if not deps.policy.enabled:
                raise
            return failed(subtask, f"{type(e).__name__}: {e}")

        retrieved = {d.id for d in docs}
        claimed = [str(c).strip("[] ").removeprefix("doc:") for c in data["citations"] if isinstance(c, str | int)]
        citations = [c for c in dict.fromkeys(claimed) if c in retrieved]
        if len(citations) < len(set(claimed)):
            deps.tracer.event(label, "invalid_citations", dropped=len(set(claimed)) - len(citations))
        answer = str(data["answer"]).strip()
        if not answer:
            return failed(subtask, "empty answer")
        finding = Finding(
            subtask_id=subtask["id"],
            question=subtask["question"],
            status="ok",
            answer=answer,
            citations=citations,
            error=None,
        )
        return {"findings": [finding]}

    def synthesize(state: State) -> dict:
        findings = latest_findings(state)
        ok = [f for f in findings if f["status"] == "ok"]
        gaps = [f["question"] for f in findings if f["status"] != "ok"]
        gap_note = (
            f"Some sub-questions could not be researched: {'; '.join(gaps)}. Say so briefly instead of guessing.\n"
            if gaps
            else ""
        )
        issues = state.get("verdict", {}).get("issues") or []
        feedback = f"A reviewer asked for these fixes: {'; '.join(issues)}\n" if issues else ""
        if not ok:
            deps.tracer.event("synthesize", "no_findings")
            return {"report": "No sub-question could be researched, so no brief was written."}
        prompt = prompts.SYNTHESIZE.format(
            question=state["question"], findings=format_findings(findings), gaps=gap_note, feedback=feedback
        )
        try:
            report = with_retries(
                lambda: deps.llm.complete(prompt, system=prompts.SYSTEM).text, deps.policy, deps.tracer, "synthesize"
            )
        except LLMError:
            if not deps.policy.enabled:
                raise
            deps.tracer.event("synthesize", "fallback", detail="extractive brief from findings")
            report = "\n\n".join(
                f"**{f['question']}** {f['answer']} " + " ".join(f"[doc:{c}]" for c in f["citations"]) for f in ok
            )
        return {"report": report.strip()}

    def judge(state: State) -> dict:
        findings = latest_findings(state)
        allowed = {c for f in findings for c in f["citations"]}
        invalid = sorted({c for c in CITATION.findall(state["report"]) if c not in allowed})
        try:
            data = complete_json(
                deps.llm,
                prompts.JUDGE.format(
                    question=state["question"], report=state["report"], findings=format_findings(findings)
                ),
                prompts.JUDGE_SCHEMA,
                deps.policy,
                deps.tracer,
                "judge",
                system=prompts.SYSTEM,
            )
            verdict = {
                "score": data["score"],
                "pass": data["verdict"] == "pass",
                "issues": [str(i) for i in data["issues"]][:5],
            }
        except LLMError:
            if not deps.policy.enabled:
                raise
            deps.tracer.event("judge", "fallback", detail="judge unavailable, accepting brief")
            verdict = {"score": None, "pass": True, "issues": []}
        if invalid:
            verdict["pass"] = False
            verdict["issues"].append(f"cites sources that were never retrieved: {', '.join(invalid)}")
        revisions = state.get("revisions", 0) + 1
        deps.tracer.event("judge", "verdict", passed=verdict["pass"], score=verdict["score"], round=revisions)
        return {"verdict": verdict, "revisions": revisions}

    def route(state: State):
        if state["verdict"]["pass"] or state["revisions"] > deps.max_revisions:
            return END
        failed_subtasks = [
            Subtask(id=f["subtask_id"], question=f["question"]) for f in latest_findings(state) if f["status"] != "ok"
        ]
        if failed_subtasks and deps.policy.enabled:
            deps.tracer.event("judge", "retry_failed_subtasks", count=len(failed_subtasks))
            return [Send("research", ResearchTask(question=state["question"], subtask=s)) for s in failed_subtasks]
        return "synthesize"

    builder = StateGraph(State)
    builder.add_node("plan", plan)
    builder.add_node("research", research)
    builder.add_node("synthesize", synthesize)
    builder.add_node("judge", judge)
    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", fan_out, ["research"])
    builder.add_edge("research", "synthesize")
    builder.add_edge("synthesize", "judge")
    builder.add_conditional_edges("judge", route, ["research", "synthesize", END])
    return builder.compile()


def run_pipeline(question: str, deps: Deps, max_concurrency: int = 2) -> State:
    graph = build_graph(deps)
    return graph.invoke(
        {"question": question, "findings": [], "revisions": 0},
        config={"max_concurrency": max_concurrency, "recursion_limit": 30},
    )
