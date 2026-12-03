import gzip, json, os, random

import numpy as np
import pytest

from push_pull_fwp import evaluate

HERE = os.path.dirname(__file__)
CFG = {"fast.d_model": 64, "fast.n_heads": 1, "fast.kv_dim": 32, "fast.normalize": True,
       "fast.kernel": "dpfp2", "programmer.update_rule": "push_pull_dual",
       "programmer.learning_rate_schedule": "constant", "programmer.write_mode": "online"}


def test_key_corr_zero_is_v03_bit_for_bit():
    """key_corr=0 must reproduce the scores shipped in results/results.jsonl.gz exactly."""
    path = os.path.join(HERE, "..", "results", "results.jsonl.gz")
    rows = [json.loads(l) for l in gzip.open(path, "rt")]
    random.Random(3).shuffle(rows)
    for r in rows[:6]:
        cfg = {k: v for k, v in r.items() if k.startswith(("fast.", "programmer."))}
        m = evaluate(cfg, key_corr=0.0)
        assert m.recall_auc == pytest.approx(r["recall_auc"], abs=1e-12)
        assert m.recent_acc == pytest.approx(r["recent_acc"], abs=1e-12)


def test_key_corr_changes_scores_and_hurts_recall():
    a = evaluate(CFG, seeds=(0, 1), loads=(32, 64), recent_n=-1, key_corr=0.0).recall_auc
    b = evaluate(CFG, seeds=(0, 1), loads=(32, 64), recent_n=-1, key_corr=0.9).recall_auc
    assert b < a


def test_key_corr_deterministic():
    kw = dict(seeds=(5,), loads=(16, 32), recent_n=-1, key_corr=0.5)
    assert evaluate(CFG, **kw).recall_auc == evaluate(CFG, **kw).recall_auc


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_key_corr_validated(bad):
    with pytest.raises(ValueError):
        evaluate(CFG, seeds=(0,), loads=(16,), recent_n=-1, key_corr=bad)
