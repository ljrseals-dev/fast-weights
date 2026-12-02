"""Basic smoke tests for the design space and adapter."""

from push_pull_fwp import DesignSpace, GridAdapter, sequence_memorization_capacity


def test_space_size():
    space = DesignSpace()
    assert space.size() == len(list(space.enumerate()))
    assert space.size() > 0


def test_adapter_keys_unique():
    adapter = GridAdapter()
    keys = [k for k, _ in adapter.materialize()]
    assert len(keys) == len(set(keys))


def test_objective_monotonic_in_capacity_proxy():
    # larger effective rank should not decrease the proxy
    small = {"fast.d_model": 64, "fast.n_heads": 1, "fast.kv_dim": 16,
             "fast.normalize": True, "programmer.update_rule": "outer_product"}
    large = {"fast.d_model": 256, "fast.n_heads": 8, "fast.kv_dim": 64,
             "fast.normalize": True, "programmer.update_rule": "push_pull_dual"}
    assert sequence_memorization_capacity(large) > sequence_memorization_capacity(small)
