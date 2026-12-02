"""Smoke tests for design space, adapter, objectives and fast-weight core."""

import numpy as np

from push_pull_fwp import (
    DesignSpace,
    GridAdapter,
    sequence_memorization_capacity,
    associative_recall_score,
    composite_objective,
    FastWeightMatrix,
    LinearAttentionHead,
)


def test_space_size():
    space = DesignSpace().shrink()
    assert space.size() == len(list(space.enumerate()))
    assert space.size() > 0


def test_adapter_keys_unique():
    adapter = GridAdapter(DesignSpace().shrink())
    keys = [k for k, _ in adapter.materialize()]
    assert len(keys) == len(set(keys))


def test_objective_ordering():
    small = {
        "fast.d_model": 64, "fast.n_heads": 1, "fast.kv_dim": 16,
        "fast.normalize": True, "programmer.update_rule": "outer_product",
    }
    large = {
        "fast.d_model": 256, "fast.n_heads": 8, "fast.kv_dim": 64,
        "fast.normalize": True, "programmer.update_rule": "push_pull_dual",
    }
    assert sequence_memorization_capacity(large) > sequence_memorization_capacity(small)


def test_associative_recall_runs():
    cfg = {
        "fast.kv_dim": 24, "fast.normalize": True, "fast.kernel": "elu+1",
        "programmer.update_rule": "delta_rule",
    }
    score = associative_recall_score(cfg, n_pairs=12, seed=1)
    assert 0.0 <= score <= 1.0


def test_fast_weight_matrix_roundtrip():
    fw = FastWeightMatrix(16, 16, normalize=True, kernel="elu+1")
    k = np.random.randn(16)
    v = np.random.randn(16)
    fw.update(k, v, rule="outer_product")
    out = fw.read(k)
    assert np.dot(out, v) > 0


def test_linear_attention_shape():
    head = LinearAttentionHead(32, 16, normalize=True, update_rule="outer_product")
    x = np.random.randn(8, 32)
    y = head(x)
    assert y.shape == (8, 16)


def test_composite_objective():
    cfg = {
        "fast.d_model": 64, "fast.n_heads": 2, "fast.kv_dim": 16,
        "fast.normalize": True, "fast.kernel": "elu+1",
        "programmer.update_rule": "delta_rule",
    }
    s = composite_objective(cfg)
    assert 0.0 <= s <= 1.0
