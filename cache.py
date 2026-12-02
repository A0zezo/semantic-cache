"""Semantic cache: exact-match fast path plus TF-IDF similarity lookup with TTL and LRU eviction."""
from __future__ import annotations
import hashlib, math, re, time
from collections import Counter, OrderedDict


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class SemanticCache:
    def __init__(self, threshold: float = 0.85, maxsize: int = 1000, ttl: float | None = None):
        if not 0 <= threshold <= 1 or maxsize < 1:
            raise ValueError("threshold in [0,1], maxsize >= 1")
        self.threshold, self.maxsize, self.ttl = threshold, maxsize, ttl
        self._store: OrderedDict[str, dict] = OrderedDict()
        self._df: Counter = Counter()
        self.hits = self.misses = 0

    @staticmethod
    def _key(q: str) -> str:
        return hashlib.sha256(" ".join(tokenize(q)).encode()).hexdigest()

    def _vec(self, q: str) -> Counter:
        return Counter(tokenize(q))

    def _expired(self, e: dict) -> bool:
        return self.ttl is not None and time.monotonic() - e["ts"] > self.ttl

    def _tfidf_cosine(self, qa: str, qb: str) -> float:
        n = len(self._store) or 1
        va, vb = self._vec(qa), self._vec(qb)
        vocab = set(va) | set(vb)
        def w(v, t):
            return (v.get(t, 0) / max(sum(v.values()), 1)) * (math.log((1 + n) / (1 + self._df.get(t, 0))) + 1)
        dot = sum(w(va, t) * w(vb, t) for t in vocab)
        na = math.sqrt(sum(w(va, t) ** 2 for t in vocab))
        nb = math.sqrt(sum(w(vb, t) ** 2 for t in vocab))
        return dot / (na * nb) if na and nb else 0.0

    def get(self, query: str):
        k = self._key(query)
        e = self._store.get(k)
        if e is not None and not self._expired(e):
            self._store.move_to_end(k)
            self.hits += 1
            return e["value"], "exact", 1.0
        best, best_k, best_sim = None, None, 0.0
        for kk, ee in self._store.items():
            if self._expired(ee):
                continue
            s = self._tfidf_cosine(query, ee["query"])
            if s > best_sim:
                best, best_k, best_sim = ee, kk, s
        if best is not None and best_sim >= self.threshold:
            self._store.move_to_end(best_k)
            self.hits += 1
            return best["value"], "semantic", best_sim
        self.misses += 1
        return None, "miss", best_sim

    def put(self, query: str, value) -> None:
        k = self._key(query)
        if k not in self._store:
            self._df.update(set(tokenize(query)))
        self._store[k] = {"query": query, "value": value, "ts": time.monotonic()}
        self._store.move_to_end(k)
        while len(self._store) > self.maxsize:
            old, e = self._store.popitem(last=False)
            self._df.subtract(set(tokenize(e["query"])))

    def __len__(self):
        return len(self._store)
