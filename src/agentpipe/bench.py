import json
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import yaml
from tqdm import tqdm

from agentpipe import prompts
from agentpipe.chaos import Chaos, ChaosLLM, ChaosSearch
from agentpipe.corpus import BM25Search, Document, load_corpus
from agentpipe.graph import CITATION, Deps, latest_findings, run_pipeline
from agentpipe.llm import LLM, LLMError, make_llm
from agentpipe.resilience import NAIVE, RESILIENT, complete_json
from agentpipe.trace import MeteredLLM, Tracer

MODES = {"naive": NAIVE, "resilient": RESILIENT}


@dataclass
class BenchConfig:
    name: str
    corpus: str
    questions: list[str]
    llm: str = "ollama:qwen2.5:7b"
    eval_llm: str | None = None
    modes: tuple[str, ...] = ("naive", "resilient")
    fault_rates: tuple[float, ...] = (0.0, 0.15, 0.3)
    max_subtasks: int = 3
    max_revisions: int = 1
    max_concurrency: int = 2
    seed: int = 0

    @classmethod
    def load(cls, path: str | Path) -> "BenchConfig":
        path = Path(path)
        raw = yaml.safe_load(path.read_text())
        raw.setdefault("name", path.stem)
        questions = raw.pop("questions")
        if isinstance(questions, str):
            questions = yaml.safe_load((path.parent / questions).read_text())
        return cls(questions=list(questions), **raw)


def run_one(
    question: str,
    llm: LLM,
    search: BM25Search,
    mode: str,
    fault_rate: float,
    seed: int,
    config: BenchConfig,
) -> dict:
    tracer = Tracer()
    chaos = Chaos(fault_rate, seed)
    deps = Deps(
        llm=MeteredLLM(ChaosLLM(llm, chaos, tracer), tracer),
        search=ChaosSearch(search, chaos, tracer),
        policy=MODES[mode],
        tracer=tracer,
        max_subtasks=config.max_subtasks,
        max_revisions=config.max_revisions,
    )
    start = time.perf_counter()
    try:
        state, error = run_pipeline(question, deps, config.max_concurrency), None
    except Exception as e:
        state, error = None, f"{type(e).__name__}: {e}"
    seconds = time.perf_counter() - start

    findings = latest_findings(state) if state else []
    ok = [f for f in findings if f["status"] == "ok"]
    report = state.get("report") if state else None
    cited = CITATION.findall(report) if report else []
    allowed = {c for f in ok for c in f["citations"]}
    return {
        "question": question,
        "mode": mode,
        "fault_rate": fault_rate,
        "completed": bool(report) and bool(ok),
        "error": error,
        "subtasks": len(findings),
        "subtasks_ok": len(ok),
        "report_citations": len(cited),
        "citation_validity": (sum(c in allowed for c in cited) / len(cited)) if cited else None,
        "faults": tracer.count("fault"),
        "retries": tracer.count("retry"),
        "recoveries": tracer.count("recovered"),
        "fallbacks": tracer.count("fallback"),
        "llm_calls": tracer.count("llm_call"),
        "tokens": tracer.total("input_tokens") + tracer.total("output_tokens"),
        "revisions": state.get("revisions", 0) if state else 0,
        "seconds": round(seconds, 2),
        "report": report,
        "events": tracer.events,
    }


def grade(row: dict, eval_llm: LLM, corpus: dict[str, Document]) -> dict:
    if not row["completed"]:
        return {"grade": None, "grounded": None}
    cited = list(dict.fromkeys(CITATION.findall(row["report"])))
    sources = "\n\n".join(f"[{d}] {corpus[d].title}\n{corpus[d].text[:700]}" for d in cited if d in corpus)
    try:
        data = complete_json(
            eval_llm,
            prompts.GRADE.format(question=row["question"], report=row["report"], sources=sources or "(none)"),
            prompts.GRADE_SCHEMA,
            RESILIENT,
            Tracer(),
            "grade",
        )
    except LLMError:
        return {"grade": None, "grounded": None}
    return {"grade": max(1, min(5, int(data["score"]))), "grounded": bool(data["grounded"])}


def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return round(mean(values), 3) if values else None


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, float], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["mode"], row["fault_rate"]), []).append(row)
    summary = []
    for (mode, rate), group in sorted(groups.items()):
        completed = [r for r in group if r["completed"]]
        summary.append(
            {
                "mode": mode,
                "fault_rate": rate,
                "runs": len(group),
                "completion_rate": round(len(completed) / len(group), 3),
                "grade": _mean([r["grade"] for r in completed]),
                "grade_incl_failures": _mean([r["grade"] or 0 for r in group]),
                "grounded_rate": _mean([float(r["grounded"]) for r in completed if r["grounded"] is not None]),
                "citation_validity": _mean([r["citation_validity"] for r in completed]),
                "subtask_success": round(
                    sum(r["subtasks_ok"] for r in group) / max(1, sum(r["subtasks"] for r in group)), 3
                ),
                "faults_per_run": _mean([r["faults"] for r in group]),
                "recoveries_per_run": _mean([r["recoveries"] for r in group]),
                "llm_calls_per_run": _mean([r["llm_calls"] for r in group]),
                "seconds_per_run": _mean([r["seconds"] for r in group]),
            }
        )
    return summary


def run_bench(config: BenchConfig, results_dir: str | Path = "results", limit: int | None = None) -> list[dict]:
    corpus = load_corpus(config.corpus)
    search = BM25Search(corpus)
    llm = make_llm(config.llm)
    eval_llm = make_llm(config.eval_llm) if config.eval_llm else llm
    questions = config.questions[:limit] if limit else config.questions
    out_dir = Path(results_dir) / config.name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    grid = [(m, r, i, q) for m in config.modes for r in config.fault_rates for i, q in enumerate(questions)]
    with (out_dir / "runs.jsonl").open("w") as f:
        for mode, rate, i, question in tqdm(grid, desc="runs"):
            seed = config.seed + 1000 * i + int(rate * 100)
            row = run_one(question, llm, search, mode, rate, seed, config)
            row.update(grade(row, eval_llm, corpus))
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)

    summary = summarize(rows)
    meta = {"name": config.name, "llm": llm.name, "eval_llm": eval_llm.name, "questions": len(questions)}
    (out_dir / "summary.json").write_text(json.dumps({**meta, "groups": summary}, indent=2) + "\n")
    for s in summary:
        print(f"{s['mode']:<10} faults={s['fault_rate']:<5} completed={s['completion_rate']:.0%} grade={s['grade']}")
    return summary
