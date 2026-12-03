"""v0.3 tests: semantics, reference-vs-vectorised equivalence, benchmark sanity."""
import numpy as np

from push_pull_fwp import (FastWeightMatrix, apply_kernel, evaluate, analysis,
                           DesignSpace, GridAdapter, phi_dim)
from push_pull_fwp.bench import write_chunk, DEFAULTS
from push_pull_fwp.fast_weights import l2_normalize

RULES = ["outer_product", "delta_rule", "gated_outer_product", "push_pull_dual"]
KERNELS = ["identity", "elu+1", "relu", "dpfp2"]


def test_identity_kernel_is_identity():
    x = np.random.default_rng(0).standard_normal((4, 7))
    assert np.array_equal(apply_kernel(x, "identity"), x)


def test_dpfp2_width_and_nonnegative():
    x = np.random.default_rng(1).standard_normal((3, 10))
    f = apply_kernel(x, "dpfp2")
    assert f.shape == (3, phi_dim("dpfp2", 10)) == (3, 40) and (f >= 0).all()


def test_delta_rule_overwrites_exactly_with_l2_keys():
    rng = np.random.default_rng(2)
    fw = FastWeightMatrix(16, 8, normalize=True, kernel="identity")
    k, v1, v2 = rng.standard_normal(16), rng.standard_normal(8), rng.standard_normal(8)
    fw.update(k, v1, "delta_rule")
    fw.update(k, v2, "delta_rule")          # beta=1: second write replaces the first
    assert np.allclose(fw.read(k), v2)
    fo = FastWeightMatrix(16, 8, normalize=True, kernel="identity")
    fo.update(k, v1, "outer_product"); fo.update(k, v2, "outer_product")
    assert np.allclose(fo.read(k), v1 + v2)  # outer product superposes instead


def test_push_pull_family_endpoints():
    rng = np.random.default_rng(3)
    ks, vs = rng.standard_normal((6, 12)), rng.standard_normal((6, 5))

    def run(rule, pull=0.5):
        fw = FastWeightMatrix(12, 5, normalize=True, kernel="relu")
        for k, v in zip(ks, vs):
            fw.update(k, v, rule, pull=pull)
        return fw.W
    assert np.allclose(run("push_pull_dual", 0.0), run("outer_product"))
    assert np.allclose(run("push_pull_dual", 1.0), run("delta_rule"))
    assert not np.allclose(run("push_pull_dual", 0.5), run("delta_rule"))


def test_gate_is_not_a_noop_anymore():
    rng = np.random.default_rng(4)
    ks, vs = rng.standard_normal((6, 12)), rng.standard_normal((6, 5))
    a = FastWeightMatrix(12, 5, True, "relu"); b = FastWeightMatrix(12, 5, True, "relu")
    for k, v in zip(ks, vs):
        a.update(k, v, "gated_outer_product"); b.update(k, v, "outer_product")
    assert not np.allclose(a.W, b.W)


def test_vectorised_write_matches_reference_class():
    rng = np.random.default_rng(5)
    dh, dv, n = 12, 6, 10
    for kernel in KERNELS:
        for rule in RULES:
            for sched, beta in (("constant", lambda t: 1.0), ("annealed", lambda t: 1 / np.sqrt(t + 1))):
                ks, vs = rng.standard_normal((n, dh)), rng.standard_normal((n, dv))
                ref = FastWeightMatrix(dh, dv, normalize=True, kernel=kernel)
                W = np.zeros((1, dv, phi_dim(kernel, dh)))
                for t in range(n):
                    ref.update(ks[t], vs[t], rule, lr=beta(t), pull=0.3, decay=0.9)
                    f = l2_normalize(apply_kernel(ks[t], kernel))[None, None, :]
                    W = write_chunk(W, f, vs[t][None, None, :], np.array([t]), rule, sched, 0.3, 0.9)
                assert np.allclose(W[0], ref.W), (kernel, rule, sched)


def test_batched_chunk_equals_sequential_for_outer_product():
    rng = np.random.default_rng(6)
    f = rng.random((8, 1, 9)); v = rng.standard_normal((8, 1, 4)); t = np.arange(8)
    seq = np.zeros((1, 4, 9))
    for i in range(8):
        seq = write_chunk(seq, f[i:i + 1], v[i:i + 1], t[i:i + 1], "outer_product", "constant", .5, .9)
    assert np.allclose(seq, write_chunk(np.zeros((1, 4, 9)), f, v, t, "outer_product", "constant", .5, .9))


def test_every_axis_changes_the_score():
    base = dict(DEFAULTS, **{"fast.kernel": "identity", "fast.kv_dim": 32, "programmer.update_rule": "push_pull_dual"})
    variants = {"fast.d_model": 256, "fast.n_heads": 4, "fast.kv_dim": 64, "fast.normalize": False,
                "fast.kernel": "dpfp2", "programmer.update_rule": "outer_product",
                "programmer.learning_rate_schedule": "annealed", "programmer.write_mode": "batched",
                "programmer.pull": 0.0}
    b = evaluate(base, seeds=(0, 1))
    for k, v in variants.items():
        m = evaluate({**base, k: v}, seeds=(0, 1))
        assert (m.recall_auc, m.recent_acc) != (b.recall_auc, b.recent_acc), f"axis {k} is inert"


def test_unnormalised_delta_diverges_is_reported_not_hidden():
    m = evaluate(dict(DEFAULTS, **{"fast.kernel": "relu", "fast.normalize": False,
                                   "programmer.update_rule": "delta_rule"}), seeds=(0,))
    assert 0.0 <= m.recall_auc <= 1.0 and m.notes


def test_evaluate_is_deterministic_and_chance_bounded():
    c = dict(DEFAULTS)
    a, b = evaluate(c, seeds=(3,)), evaluate(c, seeds=(3,))
    assert a.recall_acc == b.recall_acc
    chance = np.mean([1 / n for n in a.recall_acc])
    assert a.recall_auc >= 0.5 * chance


def test_pareto_front_basic():
    rows = [dict(recall_auc=.9, recent_acc=.9, state=10, params=10),
            dict(recall_auc=.8, recent_acc=.8, state=20, params=20),   # dominated
            dict(recall_auc=.7, recent_acc=.9, state=5, params=5)]
    assert len(analysis.pareto_front(rows)) == 2


def test_default_grid_size_and_unique_ids():
    g = GridAdapter(DesignSpace()).materialize()
    assert len(g) == 8192 and len({k for k, _ in g}) == 8192


def test_pull_argument_and_config_key_both_reach_the_benchmark():
    c = dict(DEFAULTS, **{"fast.kernel": "relu", "fast.kv_dim": 16, "programmer.update_rule": "push_pull_dual"})
    c.pop("programmer.pull")
    a0 = evaluate(c, seeds=(0,), pull=0.0, loads=(64,), recent_n=-1).recall_auc
    a1 = evaluate(c, seeds=(0,), pull=1.0, loads=(64,), recent_n=-1).recall_auc
    assert a0 != a1                                            # argument path
    k0 = evaluate({**c, "programmer.pull": 0.0}, seeds=(0,), pull=1.0, loads=(64,), recent_n=-1).recall_auc
    assert k0 == a0                                            # config key overrides argument
    o = evaluate({**c, "programmer.update_rule": "outer_product"}, seeds=(0,), loads=(64,), recent_n=-1).recall_auc
    assert a0 == o                                             # pull=0 == outer product, end to end
