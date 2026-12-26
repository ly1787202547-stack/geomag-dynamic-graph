"""Structural controls for separate station activations."""
import numpy as np
import torch

from common_field import NEW_SEEDS, split_fold
from dual import Dual, SEEDS
from pulse import fit
from split_station import Split, Sham, VIEWS


def test_identical_start_and_batches():
    for seed in SEEDS + NEW_SEEDS:
        torch.manual_seed(seed)
        ref = Dual()
        batch = torch.randperm(513)
        for factory in (Split, Sham):
            torch.manual_seed(seed)
            m = factory()
            assert ref.state_dict().keys() == m.state_dict().keys()
            for a, b in zip(ref.parameters(), m.parameters(), strict=True):
                assert torch.equal(a, b)
            assert torch.equal(torch.randperm(513), batch)


def test_separate_projections():
    torch.manual_seed(7)
    ref = Dual()
    x = torch.randn(4, 3, 21)
    for factory, first in [(Split, list(range(9))), (Sham, [0, 1, 2, 3, 4, 11, 12, 19, 20])]:
        other = sorted(set(range(21)) - set(first))
        m = factory()
        m.load_state_dict(ref.state_dict())
        h = ref.station[0]
        a = x[:, :, first] @ h.weight[:, first].T + h.bias
        b = x[:, :, other] @ h.weight[:, other].T
        y = m.station(x)
        torch.testing.assert_close(y, a*torch.sigmoid(a)+b*torch.sigmoid(b))
        assert not torch.allclose(y, ref.station(x))
        y.sum().backward()
        assert (m.station[0].weight.grad.abs().sum(0) > 0).all()
        single = x.clone()
        single[:, :, other] = 0
        torch.testing.assert_close(m.station(single), ref.station(single))


def test_split_folds(tmp_path, monkeypatch):
    import common_field
    calls = []

    def spy(data, val, test, key, seeds, factory):
        calls.append((key, seeds, factory))
        return np.full(5, seeds[0])

    monkeypatch.setattr(common_field, 'fit', spy)
    for i, family in enumerate(('real', 'perm')):
        np.savez(tmp_path/f'fold_2015_{family}_rotate.npz', old=np.full(5, i), new=np.full(5, i+2))
    for view in VIEWS:
        calls.clear()
        family, kind = view.split('_')
        z = split_fold(tmp_path, [], {}, dict(year=2015), view)
        if kind == 'joint':
            assert not calls
            i = int(family == 'perm')
            np.testing.assert_array_equal(z['old'], i)
            np.testing.assert_array_equal(z['new'], i+2)
        else:
            factory = Sham if kind == 'sham' else Split
            assert calls == [(family+'_rotate', seeds, factory) for seeds in (SEEDS, NEW_SEEDS)]


def test_same_random_stream():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    rows = [dict(year=y, views={'v': rng.normal(size=(64, 88)).astype('float32')},
                 y=np.tile([-1, 0, 1, 2], 16)) for y in range(2012, 2015)]
    args = ([rows[0]], rows[1], rows[2], 'v')
    ref = fit(*args)
    end = torch.get_rng_state()
    for factory in (Split, Sham):
        y = fit(*args, factory=factory)
        assert torch.equal(torch.get_rng_state(), end)
        assert np.isfinite(y).all() and not np.array_equal(ref, y)
        rows[1]['y'] *= 0
        rows[2]['y'] *= 0
        np.testing.assert_array_equal(y, fit(*args, factory=factory))
