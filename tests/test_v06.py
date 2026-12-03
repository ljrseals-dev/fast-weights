import json

import numpy as np
import pytest

from push_pull_fwp import BUILTIN_RULES, CompileError, CompiledModel, compile_rule, evaluate

CFG = {"fast.d_model": 64, "fast.n_heads": 2, "fast.kv_dim": 16, "fast.normalize": True,
       "fast.kernel": "dpfp2", "programmer.update_rule": "write_erase",
       "programmer.learning_rate_schedule": "constant", "programmer.write_mode": "online"}


def _data(seed, n, dm, noise=0.1):
    """Replays bench._run's random draws after P and Vp."""
    H, dh = CFG["fast.n_heads"], CFG["fast.kv_dim"]
    rng = np.random.default_rng(seed)
    rng.standard_normal((H, dh, dm)); rng.standard_normal((H, dh, dm))      # P, Vp
    K, V = rng.standard_normal((n, dm)), rng.standard_normal((n, dm))
    return K, V, K + noise * rng.standard_normal((n, dm))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_model_matches_benchmark(seed):
    n = 32
    m = CompiledModel.from_seed(CFG, seed=seed, erase=0.2)
    K, V, Q = _data(seed, n, CFG["fast.d_model"])
    m.write(K, V)
    acc = float(np.mean(m.identify(Q) == np.arange(n)))
    ref = evaluate(CFG, seeds=(seed,), loads=(n,), recent_n=-1, erase=0.2).recall_acc[n]
    assert acc == pytest.approx(ref, abs=1e-12)


def test_save_load_roundtrip(tmp_path):
    m = CompiledModel.from_seed(CFG, seed=3, erase=0.3)
    K, V, Q = _data(3, 16, 64)
    m.write(K, V)
    path = str(tmp_path / "m.npz")
    m.save(path)
    m2 = CompiledModel.load(path)
    assert np.array_equal(m.W, m2.W) and np.array_equal(m.P, m2.P) and m2.t == 16
    assert np.array_equal(m.identify(Q), m2.identify(Q))
    m2.write(K[:2], V[:2])                         # loaded model keeps working
    assert m2.t == 18


def _resave(path, out, **override):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    meta = json.loads(str(d["meta"]))
    meta.update(override.pop("meta", {}))
    d["meta"] = np.array(json.dumps(meta))
    d.update(override)
    np.savez(out, **d)


def test_load_revalidates_rule_source(tmp_path):
    m = CompiledModel.from_seed(CFG); p = str(tmp_path / "a.npz"); m.save(p)
    _resave(p, str(tmp_path / "b.npz"), meta={"rule_source": "W = __import__('os')"})
    with pytest.raises(CompileError):
        CompiledModel.load(str(tmp_path / "b.npz"))


def test_load_rejects_bad_files(tmp_path):
    m = CompiledModel.from_seed(CFG); p = str(tmp_path / "a.npz"); m.save(p)
    _resave(p, str(tmp_path / "fmt.npz"), meta={"format": "other/9"})
    _resave(p, str(tmp_path / "shape.npz"), W=np.zeros((1, 2, 3)))
    _resave(p, str(tmp_path / "nan.npz"), P=np.full_like(m.P, np.nan))
    _resave(p, str(tmp_path / "t.npz"), meta={"t": 5})
    for name in ("fmt", "shape", "nan", "t"):
        with pytest.raises(ValueError):
            CompiledModel.load(str(tmp_path / f"{name}.npz"))
    np.savez(str(tmp_path / "junk.npz"), x=np.zeros(3))
    with pytest.raises(ValueError):
        CompiledModel.load(str(tmp_path / "junk.npz"))


def test_pickled_object_arrays_refused(tmp_path):
    p = str(tmp_path / "evil.npz")
    np.savez(p, meta=np.array([{"a": 1}], dtype=object), P=np.zeros(1), Vp=np.zeros(1), W=np.zeros(1), targets=np.zeros(1))
    with pytest.raises(ValueError):
        CompiledModel.load(p)


def test_custom_rule_and_guards():
    r = compile_rule("err = v - erase * read(W, f)\nW = decay * W + beta * outer(err, f)", "forgetful")
    m = CompiledModel.from_seed(CFG, r, erase=0.2, decay=0.99)
    K, V, Q = _data(0, 16, 64); m.write(K, V)
    assert m.identify(Q).shape == (16,)
    m.reset(); assert m.t == 0 and not m.W.any()
    with pytest.raises(ValueError):
        CompiledModel.from_seed({**CFG, "programmer.write_mode": "batched"})
    with pytest.raises(ValueError):
        m.write(np.zeros((2, 7)), np.zeros((2, 7)))
