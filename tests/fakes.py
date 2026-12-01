import json
import re
import threading

from agentpipe.corpus import Document
from agentpipe.llm import Completion

CORPUS = {
    "p1": Document(
        "p1", "Retrieval reduces hallucination", "Grounding answers in retrieved passages reduces hallucination."
    ),
    "p2": Document("p2", "Reranking with LLMs", "Large language models can rerank passages listwise for search."),
    "p3": Document("p3", "Evaluating RAG", "RAG systems are evaluated on faithfulness and answer relevance."),
}


class FakeResearchLLM:
    """Answers each pipeline prompt by its role, so parallel calls can arrive in any order."""

    name = "fake"

    def __init__(self, plan: list[str] | None = None, judge_verdict: str = "pass", broken: set[str] | None = None):
        self.plan = plan or ["How does retrieval reduce hallucination?", "How do LLMs rerank passages?"]
        self.judge_verdict = judge_verdict
        self.broken = broken or set()
        self.prompts: list[str] = []
        self._lock = threading.Lock()

    def complete(self, prompt: str, *, system: str = "", schema: dict | None = None) -> Completion:
        with self._lock:
            self.prompts.append(prompt)
        role = self.role(prompt)
        if role in self.broken:
            return Completion("not json at all")
        if role == "plan":
            return Completion(json.dumps({"subtasks": self.plan}))
        if role == "research":
            first = re.search(r"^\[(\w+)\]", prompt, re.MULTILINE).group(1)
            return Completion(json.dumps({"answer": f"Evidence from {first}.", "citations": [first, "made-up-id"]}))
        if role == "synthesize":
            ids = sorted(set(re.findall(r"\[doc:(\w+)\]", prompt)))
            return Completion("Brief. " + " ".join(f"Claim [doc:{i}]." for i in ids), 10, 5)
        if role == "judge":
            return Completion(json.dumps({"score": 4, "verdict": self.judge_verdict, "issues": ["tighten wording"]}))
        if role == "grade":
            return Completion(json.dumps({"score": 4, "grounded": True}))
        raise AssertionError(f"unexpected prompt: {prompt[:80]}")

    @staticmethod
    def role(prompt: str) -> str:
        for marker, role in (
            ("Break this research question", "plan"),
            ("Answer the sub-question", "research"),
            ("Write a short research brief", "synthesize"),
            ("You are reviewing", "judge"),
            ("Grade this research brief", "grade"),
        ):
            if prompt.startswith(marker):
                return role
        return "unknown"
