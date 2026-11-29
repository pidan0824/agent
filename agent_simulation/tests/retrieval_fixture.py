"""Deterministic retrieval for contract tests; never loads neural model weights."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from agent_simulation.agents.retrieval.vector_cache import VectorCache


class FixtureEncoder:
    identity = "contract-fixture-character-v1"

    def __init__(self, cache_path):
        self.cache = VectorCache(cache_path, self.identity, max_bytes=1024 * 1024,
                                 reserve_bytes=0)

    @staticmethod
    def vector(text):
        # A transparent, bounded character histogram, not a semantic quality model.
        counts = Counter(ord(c) % 64 for c in str(text))
        return [float(counts.get(i, 0)) for i in range(64)]

    def encode_many(self, texts, *, query=False):
        keys = [(query, text) for text in texts]
        values = self.cache.read(keys)
        missing = {key: self.vector(key[1]) for key in keys if key not in values}
        self.cache.write(missing)
        values.update(missing)
        return [values[key] for key in keys]

    def __call__(self, text):
        return self.encode_many([text])[0]

    def encode_query(self, text):
        return self.encode_many([text], query=True)[0]

    def close(self):
        if "connection" in self.cache.__dict__:
            self.cache.connection.close()


def fixture_retrieval(owner, root, *, class_scope=False):
    encoder = FixtureEncoder(Path(root) / "fixture-vectors-v2.sqlite3")
    mocked = patch("agent_simulation.agents.retrieval.bge_encoder.default_encoder",
                   return_value=(encoder, encoder.identity))
    mocked.start()
    (owner.addClassCleanup if class_scope else owner.addCleanup)(mocked.stop)
    return encoder
