import heapq
import json
import math
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import httpx

_TOKEN = re.compile(r"\w+")
_VERSION = re.compile(r"v\d+$")
ATOM = {"a": "http://www.w3.org/2005/Atom"}


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def load_corpus(path: str | Path) -> dict[str, Document]:
    docs = {}
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                docs[row["_id"]] = Document(row["_id"], row.get("title", ""), row.get("text", ""))
    return docs


class BM25Search:
    def __init__(self, corpus: dict[str, Document], k1: float = 1.2, b: float = 0.75):
        self.corpus = corpus
        self.k1 = k1
        postings: dict[str, dict[str, int]] = defaultdict(dict)
        lengths = {}
        for doc_id, doc in corpus.items():
            tokens = tokenize(f"{doc.title} {doc.text}")
            lengths[doc_id] = len(tokens)
            for term, tf in Counter(tokens).items():
                postings[term][doc_id] = tf
        n, avgdl = len(corpus), (sum(lengths.values()) / len(corpus)) if corpus else 1.0
        self.postings = dict(postings)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in postings.items()}
        self.norm = {d: k1 * (1 - b + b * length / avgdl) for d, length in lengths.items()}

    def __call__(self, query: str, k: int = 5) -> list[Document]:
        scores: dict[str, float] = defaultdict(float)
        for term in set(tokenize(query)):
            for doc_id, tf in self.postings.get(term, {}).items():
                scores[doc_id] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm[doc_id])
        top = heapq.nlargest(k, scores.items(), key=lambda item: item[1])
        return [self.corpus[doc_id] for doc_id, _ in top]


def parse_arxiv_feed(xml_text: str) -> list[Document]:
    docs = []
    for entry in ET.fromstring(xml_text).findall("a:entry", ATOM):
        arxiv_id = _VERSION.sub("", entry.findtext("a:id", default="", namespaces=ATOM).rsplit("/abs/", 1)[-1])
        title = " ".join(entry.findtext("a:title", default="", namespaces=ATOM).split())
        summary = " ".join(entry.findtext("a:summary", default="", namespaces=ATOM).split())
        if arxiv_id and summary:
            docs.append(Document(arxiv_id, title, summary))
    return docs


def fetch_arxiv(categories: list[str], per_category: int, out: Path, page_size: int = 200) -> int:
    docs: dict[str, Document] = {}
    with httpx.Client(timeout=60, headers={"User-Agent": "agentpipe-benchmark"}) as client:
        for category in categories:
            for start in range(0, per_category, page_size):
                response = client.get(
                    "https://export.arxiv.org/api/query",
                    params={
                        "search_query": f"cat:{category}",
                        "start": start,
                        "max_results": min(page_size, per_category - start),
                        "sortBy": "submittedDate",
                        "sortOrder": "descending",
                    },
                )
                response.raise_for_status()
                page = parse_arxiv_feed(response.text)
                for doc in page:
                    docs.setdefault(doc.id, doc)
                time.sleep(3.0)
                if not page:
                    break
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for doc in sorted(docs.values(), key=lambda d: d.id):
            f.write(json.dumps({"_id": doc.id, "title": doc.title, "text": doc.text}) + "\n")
    return len(docs)
