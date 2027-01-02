"""The layer dive (shaders/shadertoy/layer_dive_arc): an endless fall into pits of thin layers, and what the song does to it."""
import numpy as np
import pytest

pytest.importorskip("moderngl")
cv2 = pytest.importorskip("cv2")

from core.shadertoy import BUFFERS, load, uniforms_of  # noqa: E402
from core.video.layers import pack_chord  # noqa: E402
from tests.test_shadertoy import _toy  # noqa: E402

PATH = "shaders/shadertoy/layer_dive_arc"
W = H = 480
HOME, OTHER = pack_chord([48, 52, 55]), pack_chord([54, 58, 61])
STILL = {"u_key": 0.0, "u_chord": HOME, "u_sway": 0.0}


def _play(bars, size=(W, H), every=False, **kw):
    """The picture after ``bars`` were drawn, or all of them; a knob may be a function of the bar."""
    knobs = {u["name"]: u["default"] for u in uniforms_of(PATH)}
    assert set(kw) <= set(knobs)
    sh = load(PATH)
    toy = _toy(sh["image"], size=size, extra=tuple(knobs), common=sh["common"], channels=sh["channels"], buffers={b: sh.get(b) for b in BUFFERS})
    out = []
    for i, bar in enumerate(bars):
        img = toy.render(i / 30, 1 / 30, **{**knobs, **STILL, **{k: v(bar) if callable(v) else v for k, v in kw.items()}, "u_bar": bar})
        out.append(img[..., :3].astype(int).copy())
    return out if every else out[-1]


diff = lambda a, b: np.abs(a - b).mean()                                  # noqa: E731
at = lambda bar: [bar - 1 / 64, bar]                                      # noqa: E731
colour = lambda img: img.max(2) - img.min(2)                     # noqa: E731
gray = lambda i: cv2.cvtColor(i.astype(np.uint8), cv2.COLOR_RGB2GRAY)     # noqa: E731


def _fronts(img):
    """Where the red of a ring is, as waves about 0."""
    return (img[..., 0] - img[..., 2]).astype(np.float32)


def test_every_knob_says_what_it_does():
    assert all(u["about"] for u in uniforms_of(PATH))


def _periods(img):
    """The width of a turn of the colours, in points, in windows all over the picture."""
    f, n, out = _fronts(img), 96, []
    w = np.hanning(n)[:, None] * np.hanning(n)[None]
    for y in range(0, H - n + 1, 48):
        for x in range(0, W - n + 1, 48):
            p = np.abs(np.fft.fft2((f[y:y + n, x:x + n] - f[y:y + n, x:x + n].mean()) * w, (384, 384)))
            k = np.hypot(*np.meshgrid(np.fft.fftfreq(384), np.fft.fftfreq(384)))
            p[k < 0.04] = 0
            out.append(1 / k.flat[p.argmax()])
    return np.array(out)


@pytest.mark.parametrize("bar", [21.3, 25.8, 71.2])
def test_the_rings_are_as_wide_as_in_the_video_it_was_made_after(bar):
    low, mid, high = np.percentile(_periods(_play(at(bar))), [10, 50, 90])
    assert 11.0 < mid < 13.2 and low > 9.0 and high < 15.5                # there: 12.2 at the same size, 10.4 to 13.4


def test_the_ground_comes_nearer():
    """Seen from far off (waves and rings blurred away) the pits go outwards."""
    far_off = lambda b: cv2.GaussianBlur(gray(_play(at(b))).astype(np.float32), (0, 0), 14)  # noqa: E731
    a, b = far_off(71.2), far_off(71.3)
    y, x = np.mgrid[:H, :W]
    grown = {}
    for s in (0.95, 0.975, 1.0, 1.025, 1.05):                             # which size of the first is most like the second
        m = np.float32([[s, 0, W / 2 * (1 - s)], [0, s, H / 2 * (1 - s)]])
        c = cv2.warpAffine(a, m, (W, H), borderMode=cv2.BORDER_REFLECT)[40:-40, 40:-40]
        grown[s] = np.corrcoef(c.ravel(), b[40:-40, 40:-40].ravel())[0, 1]
    assert max(grown, key=grown.get) > 1.0


def test_the_fall_is_steady_and_has_no_seam():
    f = _play(np.arange(39.8, 40.2, 1 / 113), every=True)                 # over the turn of bar 40, as a video shows it
    steps = [diff(a, b) for a, b in zip(f, f[1:])][1:]
    assert max(steps) < 1.25 * np.median(steps)


def test_a_chord_comes_out_of_the_pits():
    bars = np.arange(20.0, 21.0, 1 / 32)
    same, new = _play(bars), _play(bars, u_span=0.5, u_chord=lambda b: OTHER if b > 20.5 else HOME)
    d = cv2.GaussianBlur(np.abs(same - new).mean(2).astype(np.float32), (0, 0), 6)
    assert d.max() > 25 and np.median(d) < 2 and 0.02 < (d > 10).mean() < 0.4


def test_the_drums_and_the_bass():
    calm = _play(at(20.3))
    assert _play(at(20.3), u_kick_t=0.0).mean() > 1.08 * calm.mean()
    assert diff(calm, _play(at(20.3), u_kick_t=0.0, u_kick=0.0)) < 0.01
    assert _play(at(20.3), u_snare_t=0.0).mean() > 1.04 * calm.mean()
    assert diff(calm, _play(at(20.3), u_hat_t=0.0)) > 0.2
    assert diff(calm, _play(at(20.3), u_low=1.0)) > 3


def test_a_crash_takes_the_colour_and_it_comes_back_out_of_the_pits():
    full = colour(_play(at(20.3))).mean()
    seen = [colour(_play(at(20.3), u_crash_t=t)).mean() / full for t in (0.0, 0.3, 0.7, 3.0)]
    assert seen[0] < 0.25 and seen[0] < seen[1] < seen[2] < seen[3] and seen[3] > 0.99
