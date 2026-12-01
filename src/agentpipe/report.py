import json
from pathlib import Path

START = "<!-- results:start -->"
END = "<!-- results:end -->"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = {"resilient": "#2a78d6", "naive": "#eb6834"}


def _fmt(value, pct: bool = False) -> str:
    if value is None:
        return "–"
    return f"{value:.0%}" if pct else f"{value:.2f}"


def table(summary: dict) -> str:
    header = [
        "Mode",
        "Fault rate",
        "Completed",
        "Grade (1-5)",
        "Grade incl. failures",
        "Grounded",
        "Citation validity",
        "Sub-tasks ok",
        "Faults/run",
        "Recovered/run",
        "LLM calls/run",
        "Seconds/run",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for g in summary["groups"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{g['mode']}`",
                    f"{g['fault_rate']:.0%}",
                    _fmt(g["completion_rate"], pct=True),
                    _fmt(g["grade"]),
                    _fmt(g["grade_incl_failures"]),
                    _fmt(g["grounded_rate"], pct=True),
                    _fmt(g["citation_validity"], pct=True),
                    _fmt(g["subtask_success"], pct=True),
                    _fmt(g["faults_per_run"]),
                    _fmt(g["recoveries_per_run"]),
                    _fmt(g["llm_calls_per_run"]),
                    _fmt(g["seconds_per_run"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def chart(summary: dict, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("completion_rate", "Runs that produced a brief"), ("grade_incl_failures", "Mean grade (failed run = 0)")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    for ax, (metric, title) in zip(axes, panels, strict=True):
        ax.set_facecolor(SURFACE)
        for mode, color in SERIES.items():
            points = sorted((g["fault_rate"], g[metric] or 0) for g in summary["groups"] if g["mode"] == mode)
            if not points:
                continue
            xs, ys = zip(*points, strict=True)
            ax.plot(
                xs,
                ys,
                color=color,
                linewidth=2,
                marker="o",
                markersize=6,
                label=mode,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
            )
            ax.annotate(
                mode,
                (xs[-1], ys[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                fontsize=8,
                color=INK_SECONDARY,
                va="center",
            )
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Injected fault rate per call", fontsize=8, color=INK_SECONDARY)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        if metric == "completion_rate":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.set_ylim(0, 1.05)
        else:
            ax.set_ylim(0, 5.2)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.margins(x=0.15)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def render(results_dir: str | Path = "results", charts: bool = True) -> str:
    sections = []
    for path in sorted(Path(results_dir).glob("*/summary.json")):
        summary = json.loads(path.read_text())
        block = (
            f"### {summary['name']}\n\n"
            f"{summary['questions']} questions, pipeline `{summary['llm']}`, graded by `{summary['eval_llm']}`.\n\n"
            f"{table(summary)}"
        )
        if charts:
            image = chart(summary, path.parent / "resilience.png")
            block += f"\n\n![{summary['name']}: completion and quality vs fault rate]({image.as_posix()})"
        sections.append(block)
    return "\n\n".join(sections) or "_No results yet. Run `make bench`._"


def update_readme(content: str, readme: str | Path = "README.md") -> None:
    path = Path(readme)
    text = path.read_text()
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    path.write_text(f"{before}{START}\n{content}\n{END}{after}")
