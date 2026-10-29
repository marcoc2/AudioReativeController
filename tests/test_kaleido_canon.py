"""kaleido_canon: a fractal kaleidoscope whose generations are the picture a note later
(numpy reference, GPU checked)."""
import numpy as np
import pytest

from core.video.kaleido_canon import KaleidoCanon, canon_map

W, H = 96, 64
FPS = 10


def _flat(i: int) -> np.ndarray:
    """Frame ``i``: one grey level that says which frame it is."""
    return np.full((H, W, 3), 10 + 20 * i, np.uint8)


def _textured(i: int) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    f = np.zeros((H, W, 3), np.uint8)
    f[..., 0] = (xx * 4 + 9 * i) % 256
    f[..., 1] = (yy * 6) % 256
    f[..., 2] = ((xx // 8 + yy // 8 + i) % 2) * 200
    return f


def _child_pixel(canon: KaleidoCanon, t: float = 0.0):
    """The centre of the first generation's branch at angle 0 (the spin is 0)."""
    _, scale, _, _, _ = canon.state(t)
    reach = 1.0 + canon.gap + scale
    return H // 2, int(round(W / 2 + reach * canon.zoom * min(W, H)))


def test_no_amount_leaves_the_picture_and_keeps_listening():
    kc = KaleidoCanon({"amount": 0.0, "step": 0.1}, [], W, H, FPS)
    for i in range(3):
        f = _flat(i)
        assert kc.process(f, i / FPS) is f
    assert kc._filled == 3                                      # the ring still filled: the canon opens with a past


def test_each_generation_is_a_step_later():
    kc = KaleidoCanon({"step": 0.2, "levels": 2, "branches": 6}, [], W, H, FPS)   # 2 frames a generation
    for i in range(6):
        out = kc.process(_flat(i), i / FPS)
    y, x = _child_pixel(kc)
    assert out[H // 2, W // 2, 0] == 10 + 20 * 5                 # the middle: now
    assert out[y, x, 0] == 10 + 20 * 3                           # its branch: two frames back
    assert out[0, 0].max() == 0                                  # what no generation reaches is black


def test_before_the_ring_fills_a_generation_shows_the_oldest_frame():
    kc = KaleidoCanon({"step": 0.5, "levels": 1}, [], W, H, FPS)                   # 5 frames back
    kc.process(_flat(0), 0.0)
    out = kc.process(_flat(1), 0.1)
    y, x = _child_pixel(kc)
    assert out[y, x, 0] == 10                                    # frame 0, the oldest it has


def test_delays_set_each_generation():
    kc = KaleidoCanon({"delays": [0, 0.1, 0.4]}, [], W, H, FPS)
    assert kc.levels == 2 and kc.back == [0, 1, 4] and kc.n == 5
    with pytest.raises(ValueError):
        KaleidoCanon({"delays": [0]}, [], W, H, FPS)
    with pytest.raises(ValueError):
        KaleidoCanon({"levels": 9}, [], W, H, FPS)


def test_branches_scale_and_twist_reshape_the_figure():
    base = canon_map(W, H, 3, 6, 0.45, 0.0, 0.0, 0.38, 0.08)[0]
    for other in (canon_map(W, H, 3, 3, 0.45, 0.0, 0.0, 0.38, 0.08)[0],
                  canon_map(W, H, 3, 6, 0.3, 0.0, 0.0, 0.38, 0.08)[0],
                  canon_map(W, H, 3, 6, 0.45, 0.6, 0.0, 0.38, 0.08)[0]):
        assert (other != base).mean() > 0.02
    assert set(np.unique(base)) == {-1, 0, 1, 2, 3}              # every generation shows somewhere


def test_branches_follow_a_knob_rounded_and_clamped():
    assert KaleidoCanon({"branches": 3.6}, [], W, H, FPS).state(0.0)[0] == 4
    assert KaleidoCanon({"branches": 40}, [], W, H, FPS).state(0.0)[0] == 12
    assert KaleidoCanon({"branches": 0}, [], W, H, FPS).state(0.0)[0] == 2


def _gpu(w, h):
    try:
        from core.video.gpu_compose import GpuComposer
        return GpuComposer(w, h)
    except Exception as e:
        if "context" in str(e).lower() or "moderngl" in str(e).lower():
            pytest.skip("no GPU/moderngl context available")
        raise


@pytest.mark.parametrize("spec", [
    {"step": 0.1, "levels": 3},
    {"delays": [0, 0.2, 0.3], "branches": 4, "twist": 0.5, "spin": 0.3},
    {"step": 0.1, "levels": 6, "branches": 5, "scale": 0.35, "amount": 0.6, "zoom": 0.3}])
def test_the_gpu_matches_numpy_frame_by_frame(spec):
    from core.video.gpu_compose import Frame
    g = _gpu(W, H)
    cpu, gpu = KaleidoCanon(spec, [], W, H, FPS), KaleidoCanon(spec, [], W, H, FPS)
    for i in range(8):
        f = _textured(i)
        want = cpu.process(f, i / FPS)
        g.begin()
        got = gpu.process_gpu(Frame(g, cpu=f), i / FPS, g).cpu()
        d = np.abs(got.astype(int) - want.astype(int))
        assert (d > 2).mean() < 0.005 and (d > 0).mean() < 0.05, (i, (d > 2).mean(), (d > 0).mean(), d.max())


def test_built_from_a_scene():
    from core.video.layers import LAYER_SOURCES, build_compositor
    assert "kaleido_canon" in LAYER_SOURCES
    comp = build_compositor(None, {"layers": [{"source": "solid", "color": [200, 40, 40]},
                                              {"source": "kaleido_canon", "step": 0.1}]},
                            [], W, H, fps=FPS)
    out = comp.frame_at(0.0)
    assert out[H // 2, W // 2, 0] > 150 and out[0, 0].max() == 0
