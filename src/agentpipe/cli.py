import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="agentpipe")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Research one question and print the brief and a trace summary")
    run.add_argument("question")
    run.add_argument("--corpus", default="datasets/arxiv.jsonl")
    run.add_argument("--llm", default="ollama:qwen2.5:7b", help="provider:model, e.g. anthropic:claude-opus-5-5")
    run.add_argument("--fault-rate", type=float, default=0.0)
    run.add_argument("--naive", action="store_true", help="Disable retries, repair and fallbacks")

    bench = sub.add_parser("bench", help="Run the fault-injection benchmark from a config")
    bench.add_argument("config")
    bench.add_argument("--limit", type=int, help="Only the first N questions")

    report = sub.add_parser("report", help="Print the results tables and draw charts")
    report.add_argument("--update-readme", action="store_true")

    sub.add_parser("graph", help="Print the pipeline graph as Mermaid")

    fetch = sub.add_parser("fetch-arxiv", help="Download arXiv abstracts as the search corpus")
    fetch.add_argument("--out", default="datasets/arxiv.jsonl")
    fetch.add_argument("--categories", nargs="+", default=["cs.IR", "cs.CL"])
    fetch.add_argument("--per-category", type=int, default=1000)

    args = parser.parse_args()

    if args.command == "run":
        from agentpipe.bench import BenchConfig, run_one
        from agentpipe.corpus import BM25Search, load_corpus
        from agentpipe.llm import make_llm

        mode = "naive" if args.naive else "resilient"
        config = BenchConfig(name="cli", corpus=args.corpus, questions=[args.question], llm=args.llm)
        row = run_one(
            args.question, make_llm(args.llm), BM25Search(load_corpus(args.corpus)), mode, args.fault_rate, 0, config
        )
        print(row["report"] or f"Run failed: {row['error']}")
        print(
            f"\n[{mode}] sub-tasks ok {row['subtasks_ok']}/{row['subtasks']} · faults {row['faults']} · "
            f"retries {row['retries']} · recovered {row['recoveries']} · fallbacks {row['fallbacks']} · "
            f"LLM calls {row['llm_calls']} · {row['seconds']}s"
        )
    elif args.command == "bench":
        from agentpipe.bench import BenchConfig, run_bench

        run_bench(BenchConfig.load(args.config), limit=args.limit)
    elif args.command == "report":
        from agentpipe.report import render, update_readme

        content = render()
        print(content)
        if args.update_readme:
            update_readme(content)
    elif args.command == "graph":
        from agentpipe.graph import Deps, build_graph
        from agentpipe.resilience import RESILIENT
        from agentpipe.trace import Tracer

        deps = Deps(llm=None, search=lambda q, k: [], policy=RESILIENT, tracer=Tracer())
        print(build_graph(deps).get_graph().draw_mermaid())
    elif args.command == "fetch-arxiv":
        from agentpipe.corpus import fetch_arxiv

        count = fetch_arxiv(args.categories, args.per_category, Path(args.out))
        print(f"Wrote {count} abstracts to {args.out}")


if __name__ == "__main__":
    main()
