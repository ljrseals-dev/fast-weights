import numpy as np
import pytest

from push_pull_fwp import (BUILTIN_RULES, CompileError, FastWeightMatrix, compile_rule,
                           evaluate)
from push_pull_fwp.bench import write_chunk

CFG = {"fast.d_model": 64, "fast.n_heads": 2, "fast.kv_dim": 16, "fast.normalize": True,
       "fast.kernel": "dpfp2", "programmer.update_rule": "write_erase",
       "programmer.learning_rate_schedule": "annealed", "programmer.write_mode": "online"}
KW = dict(seeds=(0, 1), loads=(16, 32), recent_n=-1)


@pytest.mark.parametrize("rule", ["outer_product", "delta_rule", "gated_outer_product", "write_erase"])
def test_compiled_builtins_match_reference_write(rule):
    rng = np.random.default_rng(0)
    W = rng.standard_normal((3, 5, 7)); f = rng.standard_normal((3, 7)); v = rng.standard_normal((3, 5))
    ref = write_chunk(W, f[None], v[None], np.array([4]), rule, "annealed", 0.3, 0.9)
    got = compile_rule(BUILTIN_RULES[rule], rule).step(W, f, v, beta=1 / np.sqrt(5), erase=0.3, decay=0.9)
    assert np.allclose(ref, got, atol=1e-12)


def test_step_does_not_mutate_inputs():
    W = np.ones((1, 2, 3)); f = np.ones((1, 3)); v = np.ones((1, 2))
    W0 = W.copy()
    compile_rule(BUILTIN_RULES["delta_rule"]).step(W, f, v)
    assert np.array_equal(W, W0)


@pytest.mark.parametrize("rule", ["outer_product", "delta_rule", "gated_outer_product", "write_erase"])
def test_evaluate_compiled_equals_builtin(rule):
    cfg = {**CFG, "programmer.update_rule": rule}
    a = evaluate(cfg, erase=0.2, **KW).recall_auc
    b = evaluate(cfg, erase=0.2, program=compile_rule(BUILTIN_RULES[rule]), **KW).recall_auc
    assert a == pytest.approx(b, abs=1e-9)


def test_custom_rule_runs_and_is_deterministic():
    r = compile_rule("err = v - erase * read(W, f)\nW = decay * W + beta * outer(err, f)")
    a = evaluate(CFG, program=r, **KW).recall_auc
    assert a == evaluate(CFG, program=r, **KW).recall_auc and 0.0 <= a <= 1.0


def test_source_order_is_kept():
    r = compile_rule("a = v\nW = W + outer(a, f)")
    lines = [op.line for op in r.ops]
    assert lines == sorted(lines)
    assert "np.einsum" in r.to_numpy_source() and "exec" not in r.to_numpy_source()


@pytest.mark.parametrize("src", [
    "W = W + beta * outer(v, g)",            # undefined name
    "W = v * f",                              # V*V not allowed
    "v = f",                                  # assigning an input
    "x = W + v",                              # M + V
    "x = v",                                  # never assigns W
    "W = f",                                  # W must stay a matrix
    "W = W + foo(v, f)",                      # unknown function
    "W = W + outer(v)",                       # arity
    "W = W ** 2",                             # unsupported operator
    "W = __import__('os')",                   # no escape hatch
    "",                                       # empty
])
def test_compile_errors(src):
    with pytest.raises(CompileError):
        compile_rule(src)


def test_error_has_line_number():
    with pytest.raises(CompileError) as e:
        compile_rule("a = v\nW = W + outer(a, nope)")
    assert e.value.line == 2


def test_warnings():
    r = compile_rule("unused = v\nW = outer(v, f)")
    assert any("unused" in w for w in r.warnings) and any("never read" in w for w in r.warnings)


def test_compiled_rule_needs_online_mode():
    with pytest.raises(ValueError):
        evaluate({**CFG, "programmer.write_mode": "batched"}, program=compile_rule(BUILTIN_RULES["delta_rule"]), **KW)


def test_new_names_equal_old_names():
    old = {**CFG, "programmer.update_rule": "push_pull_dual"}
    assert evaluate(old, pull=0.25, **KW).recall_auc == evaluate(CFG, erase=0.25, **KW).recall_auc
    assert evaluate({**old, "programmer.pull": 0.25}, **KW).recall_auc == \
        evaluate({**CFG, "programmer.erase": 0.25}, **KW).recall_auc
    with pytest.raises(ValueError):
        evaluate({**CFG, "programmer.erase": 0.1, "programmer.pull": 0.2}, **KW)


def test_fast_weight_matrix_accepts_write_erase_and_erase_kwarg():
    k, v = np.arange(1.0, 5.0), np.arange(1.0, 4.0)
    a, b = FastWeightMatrix(4, 3, normalize=True, kernel="identity"), FastWeightMatrix(4, 3, normalize=True, kernel="identity")
    a.update(k, v, rule="push_pull_dual", pull=0.3)
    b.update(k, v, rule="write_erase", erase=0.3)
    assert np.array_equal(a.W, b.W)
