import numpy as np
import pytest

import hazards


def test_unseen_crossing_and_offsets():
    b = dict(issue=np.arange(98, 103), events=np.array([100]), y=np.array([2, 1, 0, -1, -1]))
    np.testing.assert_array_equal(hazards.targets(b), [3, 2, 1, 0, 4])
    b['events'] = np.array([100, 101])
    with pytest.raises(AssertionError):
        hazards.targets(b)


def test_conditional_sets():
    t = np.arange(5)
    sets = list(hazards.risk_sets(t))
    for j, (keep, event) in enumerate(sets[:4]):
        np.testing.assert_array_equal(t[keep], np.arange(j, 5))
        np.testing.assert_array_equal(t[event], [j])
    np.testing.assert_array_equal(t[sets[4][0]], [2, 3, 4])
    np.testing.assert_array_equal(t[sets[4][1]], [2, 3])


def test_survival_and_duplicate_risk():
    result = hazards.combine(.1, .2, .3, .4, .58)
    np.testing.assert_allclose([result['pool'], result['split']], [.4176, .4176])
    assert hazards.combine(1., 0., 1., 1., 1.)['split'] == 0.
    assert hazards.combine(0., 1., 1., 1., 1.)['pool'] == 0.
    assert hazards.combine(0., 0., 1., 1., 1.)['split'] == 1.


def test_held_out_truth_does_not_filter_predictions():
    rng = np.random.default_rng(42)

    def block(year):
        x = rng.normal(size=(50, 88)).astype('float32')
        return dict(year=year, issue=np.arange(50), events=np.array([10, 40]),
                    y=np.tile([2, 1, 0, -1, -1], 10), views={'real_state': x})

    history, val, test = map(block, (2013, 2014, 2015))
    history['y'][:] = -1
    for t in history['events']:
        history['y'][t-2:t+1] = [2, 1, 0]
    scores = hazards.fit([history], val, test, 'state')
    for b in (val, test):
        b['events'] = np.array([], dtype=int)
        b['y'][:] = -1
        b['issue'] += 10
    other = hazards.fit([history], val, test, 'state')
    for key, x in scores.items():
        assert x.shape == (100,) and np.all((0 <= x) & (x <= 1))
        np.testing.assert_array_equal(x, other[key])
