import time, pytest
from cache import SemanticCache, tokenize


def test_tokenize():
    assert tokenize("Hello, World! 42") == ["hello", "world", "42"]


def test_exact_hit():
    c = SemanticCache(); c.put("reset my password", 1)
    assert c.get("reset my password")[:2] == (1, "exact")


def test_case_punctuation_normalized():
    c = SemanticCache(); c.put("Reset my Password!", 2)
    assert c.get("reset my password")[1] == "exact"


def test_semantic_hit_close_paraphrase():
    c = SemanticCache(threshold=0.5); c.put("how to reset password", 3)
    v, kind, sim = c.get("how to reset my password")
    assert v == 3 and kind == "semantic" and sim >= 0.5


def test_unrelated_misses():
    c = SemanticCache(threshold=0.9); c.put("how to reset password", 4)
    assert c.get("recipe for chocolate cake")[1] == "miss"


def test_threshold_bounds():
    with pytest.raises(ValueError):
        SemanticCache(threshold=1.5)
    with pytest.raises(ValueError):
        SemanticCache(maxsize=0)


def test_ttl_expiry():
    c = SemanticCache(ttl=0.05); c.put("a b c", 5)
    time.sleep(0.06)
    assert c.get("a b c")[1] == "miss"


def test_lru_eviction():
    c = SemanticCache(maxsize=2)
    c.put("one two", 1); c.put("three four", 2)
    c.get("one two")                     # touch, "three four" is now oldest
    c.put("five six", 3)
    assert len(c) == 2
    assert c.get("three four")[1] == "miss"
    assert c.get("one two")[1] == "exact"


def test_counters():
    c = SemanticCache(); c.put("x y", 1)
    c.get("x y"); c.get("z w")
    assert c.hits == 1 and c.misses == 1
