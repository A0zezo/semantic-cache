# semantic-cache

A cache for LLM-style query/answer pairs with two lookup paths: exact match (SHA-256 over normalized tokens) and a semantic path that scores the query against every cached query with TF-IDF cosine and serves the best one above a threshold. TTL expiry and LRU eviction included.

## Real output (python demo.py)

3 seed queries are cached. Then 5 probes:

```
seed miss  how do i reset my password
seed miss  what is the refund policy
seed miss  how to change my email address
exact     sim=1.000  'how do i reset my password'
miss      sim=0.739  'how can i reset my password'
semantic  sim=0.846  'what is the refund policy exactly'
miss      sim=0.000  'best pizza in town'
cache size 3, hits 2, misses 6
```

## Honest limits

- "what is the refund policy exactly" hits semantically (sim 0.846 >= 0.75), but "how can i reset my password" (sim 0.739) and the reordered "reset password how" (sim 0.707) miss. TF-IDF cosine is a bag-of-words proxy: near-paraphrases often fall under the threshold. Real semantic caches use embedding models; this one is dependency-free and demonstrates the mechanics (threshold tuning, TTL, LRU), not state-of-the-art similarity.
- A wrong paraphrase hit would serve a stale answer. Keep the threshold high or treat hits as suggestions.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 9 tests
```
