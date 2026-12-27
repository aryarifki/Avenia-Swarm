"""Cache-shape compatibility for LatentEngine._cache_to_layers.

Regression test for the Kaggle v7 pilot failure (28 Dec 2026): current
transformers DynamicCache exposes per-layer objects with .keys/.values,
has no key_cache list, and is not subscriptable into (keys, values)
tuples, so the engine fell into the legacy branch and raised TypeError
on the first agent.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avenia_swarm.engine import LatentEngine


class FakeTensor:
    def __init__(self, name):
        self.name = name

    def detach(self):
        return self


def make_engine(layers=2):
    engine = object.__new__(LatentEngine)
    engine.config = SimpleNamespace(model=SimpleNamespace(layers=layers))
    return engine


def names(layers):
    return [(k.name, v.name) for k, v in layers]


EXPECTED = [("k0", "v0"), ("k1", "v1")]


class TestCacheShapes(unittest.TestCase):
    def test_current_dynamic_cache_layers_shape(self):
        cache = SimpleNamespace(
            layers=[
                SimpleNamespace(keys=FakeTensor("k0"), values=FakeTensor("v0")),
                SimpleNamespace(keys=FakeTensor("k1"), values=FakeTensor("v1")),
            ]
        )
        self.assertEqual(names(make_engine()._cache_to_layers(cache)), EXPECTED)

    def test_older_dynamic_cache_key_cache_shape(self):
        cache = SimpleNamespace(
            key_cache=[FakeTensor("k0"), FakeTensor("k1")],
            value_cache=[FakeTensor("v0"), FakeTensor("v1")],
        )
        self.assertEqual(names(make_engine()._cache_to_layers(cache)), EXPECTED)

    def test_legacy_tuple_shape(self):
        cache = (
            (FakeTensor("k0"), FakeTensor("v0")),
            (FakeTensor("k1"), FakeTensor("v1")),
        )
        self.assertEqual(names(make_engine()._cache_to_layers(cache)), EXPECTED)


if __name__ == "__main__":
    unittest.main()
