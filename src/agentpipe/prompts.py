SYSTEM = "You are part of a research pipeline over a library of scientific paper abstracts. Be precise and concise."

PLAN = """Break this research question into at most {max_subtasks} focused sub-questions that can each be
answered by searching paper abstracts. Each sub-question must stand on its own.

Research question: {question}

Return JSON: {{"subtasks": ["sub-question 1", "sub-question 2"]}}"""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {"subtasks": {"type": "array", "items": {"type": "string"}}},
    "required": ["subtasks"],
    "additionalProperties": False,
}

RESEARCH = """Answer the sub-question using only the sources below. Cite the source ids you rely on.
If the sources do not answer it, say so in the answer and cite nothing.

Sub-question: {question}

Sources:
{sources}

Return JSON: {{"answer": "2-4 sentences", "citations": ["source id", "..."]}}"""

RESEARCH_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "string"}}},
    "required": ["answer", "citations"],
    "additionalProperties": False,
}

SYNTHESIZE = """Write a short research brief (150-300 words, markdown) answering the question below,
using only these findings. Cite sources inline exactly as given, like [doc:2401.01234].
{gaps}{feedback}
Question: {question}

Findings:
{findings}"""

JUDGE = """You are reviewing a research brief before it is published.

Question: {question}

Brief:
{report}

Findings the brief was written from:
{findings}

Check that the brief answers the question, that its claims match the findings, and that it cites sources.
Return JSON: {{"score": 1-5, "verdict": "pass" or "revise", "issues": ["specific problem", "..."]}}"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer"},
        "verdict": {"type": "string", "enum": ["pass", "revise"]},
        "issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["score", "verdict", "issues"],
    "additionalProperties": False,
}

GRADE = """Grade this research brief as an expert reviewer would.

Question: {question}

Brief:
{report}

Sources it cites:
{sources}

score: 1 (useless) to 5 (complete, accurate, well supported).
grounded: true only if every factual claim is supported by the cited sources.
Return JSON: {{"score": 1-5, "grounded": true or false}}"""

GRADE_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer"}, "grounded": {"type": "boolean"}},
    "required": ["score", "grounded"],
    "additionalProperties": False,
}
