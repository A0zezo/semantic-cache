from cache import SemanticCache

c = SemanticCache(threshold=0.75, maxsize=100)
queries = ["how do i reset my password", "what is the refund policy", "how to change my email address"]
for q in queries:
    v, kind, _ = c.get(q)
    if kind == "miss":
        v = f"answer[{q[:24]}]"; c.put(q, v)
    print(f"seed {kind:<5} {q}")

probes = ["how do i reset my password",          # exact
          "how can i reset my password",          # 1 word different
          "what is the refund policy exactly",    # trailing words
          "reset password how",                   # reordered
          "best pizza in town"]                   # unrelated
for q in probes:
    v, kind, sim = c.get(q)
    print(f"{kind:<9} sim={sim:.3f}  {q!r}")
print(f"cache size {len(c)}, hits {c.hits}, misses {c.misses}")
