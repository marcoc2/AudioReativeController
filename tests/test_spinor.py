"""The spinor: a core held by six cables, which turns for ever without tangling them (core/spinor.py)."""
import numpy as np
import pytest

from core import spinor as P

TURNS = np.arange(0.0, 2.0, 0.1)


def test_the_cables_are_back_after_two_turns_and_not_after_one():
    start = P.cables(0.3)[0]
    size = lambda a: np.linalg.norm(a, axis=-1).max()                     # noqa: E731
    assert size(P.cables(2.3)[0] - start) < 1e-5
    assert size(P.cables(1.3)[0] - start) > 0.5
    # the core itself is back after each turn: it is the cables that tell one from two
    assert np.allclose(P.shell(0.0, 1.3), P.shell(0.0, 0.3)) and not np.allclose(P.shell(0.0, 0.8), P.shell(0.0, 0.3))


def test_the_far_ends_never_move_and_the_core_turns_evenly():
    still = P.paths(0.0)[0]
    out = np.linalg.norm(still[0], axis=-1) > 1.65
    for t in TURNS:
        assert np.abs(P.paths(t)[0][:, out] - still[:, out]).max() < 1e-9
        step = P.shell(0.0, t).T @ P.shell(0.0, t + 0.01)
        assert np.degrees(np.arccos((np.trace(step) - 1) / 2)) == pytest.approx(3.6, abs=1e-6)


def test_the_cables_never_touch_nor_fold_into_themselves():
    for t in TURNS:
        line = P.paths(t)[0]
        r = np.linalg.norm(line[0], axis=-1)
        near = line[:, (r > 2 * P.CORE) & (r < 2.2)][:, ::3]              # nearer the core they stand side by side in it
        for i in range(P.CABLES):
            for j in range(i):
                assert np.linalg.norm(near[i][:, None] - near[j][None], axis=-1).min() > 1.5 * 2 * P.RING
        step = np.diff(line, axis=1)
        long_ = np.linalg.norm(step, axis=-1)
        turn = np.linalg.norm(np.diff(step / long_[..., None], axis=1), axis=-1)
        assert (0.5 * (long_[:, 1:] + long_[:, :-1]) / np.maximum(turn, 1e-9)).min() > 1.5 * P.RING


def test_the_rings_are_even_and_round_whatever_the_bends():
    for t in (0.0, 0.4, 1.1):
        p, n = P.cables(t)
        assert np.isfinite(p).all() and np.isfinite(n).all()
        assert (p[:, P.CABLES * P.ROUND:] == 0).all()                     # the two spare cables are a point
        p, n = (a[:, :P.CABLES * P.ROUND].reshape(P.ALONG + 1, P.CABLES, P.ROUND, 3) for a in (p, n))
        middle = p.mean(axis=2)
        out = np.linalg.norm(p - middle[:, :, None], axis=-1)
        rows = np.arange(P.ALONG + 1) % 16
        assert np.allclose(out[rows == 9], P.RING, atol=1e-4) and np.allclose(out[rows == 2], P.TUBE, atol=1e-4)
        beyond = slice(16 * 2 + 9, 16 * 14, 16)
        gaps = np.linalg.norm(np.diff(middle[beyond], axis=0), axis=-1)   # straight across the bends, so a little less than along them
        assert gaps.max() < P.PITCH + 1e-3 and gaps.min() > 0.9 * P.PITCH
        assert np.allclose(np.linalg.norm(n, axis=-1), 1.0, atol=1e-4)
        assert ((p - middle[:, :, None]) * n).sum(-1).min() > -1e-4       # outward


def test_it_draws_the_core_and_a_round_that_closes():
    pytest.importorskip("moderngl")
    s = P.Spinor(120, 213, 1)
    shot = lambda t: s.render(turn=t).astype(int)                         # noqa: E731
    a = shot(0.35)
    assert a.shape == (213, 120, 3) and (a.min(axis=2) > 240).sum() > 60  # the core
    assert np.abs(shot(2.35) - a).max() <= 2 and np.abs(shot(1.35) - a).mean() > 5


def test_only_the_core_is_a_light_and_the_tubes_are_black_before_it():
    r = P.Spinor(270, 480)
    im = r.render(turn=0.27).astype(int)
    assert (im.min(-1) > 245).sum() > 300                                     # the core
    assert np.median(im) < 14                                                 # round it there is nothing
    lit, dark = r.render(turn=0.27, core=6.0).astype(int), r.render(turn=0.27, core=0.0).astype(int)
    assert (lit - dark).min() > -12 and (lit - dark).max() > 200


def test_the_lamps_colour_the_glass_and_the_film_makes_it_iridescent():
    r = P.Spinor(270, 480)
    one = dict(turn=0.27, core=0.0, bloom=0.0)
    blue = r.render(lamp_a=(0.2, 0.4, 1.0), lamp_b=(0.2, 0.4, 1.0), **one).reshape(-1, 3).mean(0)
    red = r.render(lamp_a=(1.0, 0.4, 0.2), lamp_b=(1.0, 0.4, 0.2), **one).reshape(-1, 3).mean(0)
    assert blue[2] > 1.2 * blue[0] and red[0] > 1.2 * red[2]
    white = dict(one, lamp_a=(1, 1, 1), lamp_b=(1, 1, 1), spark=(0, 0, 0), split=0.0, dispersion=0.0)
    colour = lambda im: np.ptp(im.astype(int), axis=-1).mean()                # noqa: E731
    assert colour(r.render(film=1.0, **white)) > 2.0 * colour(r.render(film=0.0, **white))


def test_the_lens_blurs_only_the_top_and_the_bottom():
    r = P.Spinor(270, 480)
    a, b = (r.render(turn=0.27, edge=e).astype(int) for e in (0.0, 1.0))
    assert (a[100:380] == b[100:380]).all() and (a[:30] != b[:30]).any()
