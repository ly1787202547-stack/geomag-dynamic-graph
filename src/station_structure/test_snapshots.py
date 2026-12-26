"""Check epoch boundaries, parameter isolation, prediction averaging and cache locks."""
import numpy as np
import pytest
import torch

from dual import Dual, fit_gate, SEEDS
from common_field import NEW_SEEDS
from pulse import fold_arrays, fit
from snapshots import average, trajectory, evaluate_fold


def rows():
    rng = np.random.default_rng(42)
    return [dict(year=y, views={'real_rotate': rng.normal(size=(64, 88)).astype('float32')},
                 y=np.tile([-1, 0, 1, 2], 16)) for y in range(2012, 2015)]


def test_independent_average():
    models = [Dual() for _ in range(4)]
    with torch.no_grad():
        for i, m in enumerate(models):
            for p in m.parameters():
                p.fill_(i+5.)
    averaged = average(models)
    with torch.no_grad():
        for p in models[0].parameters():
            p.zero_()
    assert all(torch.all(p == 6.5) for p in averaged.parameters())
    assert all(torch.all(p == 8.) for p in models[-1].parameters())


def test_same_trajectory():
    torch.set_num_threads(1)
    data, val, test = rows()
    arr = fold_arrays([data], val, test, 'real_rotate')
    expected = fit_gate(*arr, 17)
    state = torch.get_rng_state()
    scores = trajectory(arr, 17, True)
    assert torch.equal(state, torch.get_rng_state())
    np.testing.assert_array_equal(scores['last'], expected)
    records = {}

    def record(epoch, model):
        records[epoch] = {k: v.clone() for k, v in model.state_dict().items()}

    fit_gate(*arr, 17, capture=record)
    assert list(records) == list(range(1, 9))
    model = Dual().eval()
    x = torch.from_numpy(arr[-1])
    preds = []
    with torch.no_grad():
        for i in range(5, 9):
            model.load_state_dict(records[i])
            preds.append(model(x).sigmoid())
        model.load_state_dict({k: sum(records[i][k] for i in range(5, 9))/4 for k in records[5]})
        torch.testing.assert_close(torch.from_numpy(scores['weight']), model(x).sigmoid())
        torch.testing.assert_close(torch.from_numpy(scores['prob']), sum(preds)/4)
    assert not np.array_equal(scores['weight'], scores['prob'])


def test_cache_guard(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    data, val, test = rows()
    args = ([data], val, test, 'real_rotate')
    baseline = tmp_path/'fold_2014_real_rotate.npz'
    np.savez(baseline, old=fit(*args, seeds=SEEDS), new=fit(*args, seeds=NEW_SEEDS))
    call = ([data], val, test, tmp_path, tmp_path, 'real')
    val['y'][:] = 0
    test['y'][:] = 0
    a = dict(evaluate_fold(*call))
    monkeypatch.setattr('snapshots.trajectory', None)
    b = dict(evaluate_fold(*call))
    for group in ('old', 'new'):
        for view in ('real_weight', 'real_last', 'real_prob'):
            np.testing.assert_array_equal(a[group][view], b[group][view])
    np.savez(baseline, old=np.zeros(128), new=np.zeros(128))
    with pytest.raises(AssertionError):
        dict(evaluate_fold(*call))
