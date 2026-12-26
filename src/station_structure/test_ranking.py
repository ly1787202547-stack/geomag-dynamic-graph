import numpy as np
import pytest

import ranking
from low_rank import logistic


def test_missing_zero_and_annual_separation():
    a = dict(issue=[5, 6, 7, 40], events=[7, 42])
    b = dict(issue=[42, 69, 70], events=[42, 70])
    early, zero, weight = ranking.pairs([a, b])
    np.testing.assert_array_equal(early, [1, 0, 5])
    np.testing.assert_array_equal(zero, [2, 2, 6])
    np.testing.assert_array_equal(weight, [.5, .5, 1.])


def test_orientation_and_penalized_constant():
    x = np.array([[-8., 1.], [8., 1.], [0., 0.]])
    indices = ranking.pairs([dict(issue=[1, 2, 10], events=[2])])
    rows, labels, weights = ranking.design(x, np.array([1., 1., 0.]), indices)
    np.testing.assert_array_equal(rows[-1], [-16., 0., 0.])
    np.testing.assert_array_equal(rows[:-1, -1], 1.)
    np.testing.assert_array_equal(labels, [1., 1., 0., 1.])
    np.testing.assert_array_equal(weights, 1.)
    with pytest.raises(AssertionError):
        ranking.design(x, np.array([1., 0., 0.]), indices)


def test_no_pair_reduces_to_window_model():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(120, 10)).astype('float32')
    z = rng.normal(size=(40, 10)).astype('float32')
    y = (x[:, 0] > 0).astype('float32')
    p = ranking.predict(x, y, z, ranking.pairs([]))
    np.testing.assert_allclose(p, logistic(x, y, np.ones_like(y), z), atol=1e-12, rtol=0)


def test_future_targets_do_not_change_scores(tmp_path):
    rng = np.random.default_rng(42)

    def block(year):
        y = np.full(50, -1)
        y[8:11] = [2, 1, 0]
        return dict(year=year, issue=np.arange(50), events=np.array([10]), y=y,
                    views={'real_state': rng.normal(size=(50, 88)).astype('float32')})

    history, val, test = map(block, (2013, 2014, 2015))
    p = rng.random(100)
    np.savez(tmp_path/'fold_2015_state.npz', p=p, window=p)
    a = ranking.fit([history], val, test, 'state', previous=tmp_path)
    for block in (val, test):
        block['y'][:] = -1
        block['events'] = np.array([], int)
        block['issue'] += 2
    b = ranking.fit([history], val, test, 'state', previous=tmp_path)
    np.testing.assert_array_equal(a['rank'], b['rank'])
    np.testing.assert_array_equal(a['window'], p)
