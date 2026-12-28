"""Glyph ticker: a poster's frame of geometric letters that the song writes, over any picture.

Two columns of glyphs run up and down the sides. One is a text, a glyph a beat: the beat now is at
the bottom, a line marks each bar, a beat with a snare in it is printed in negative. The other is
the harmony, a name a chord. Below the picture stands the chord now, huge, in a rainbow that
starts from its note's colour, beside a QR code that can be read (the link, or the title), and
under them the bar's groove in binary: a row a drum, a 1 on every step it hits. The bar and the
beat are counted at the top; registration marks in the corners beat with the kick. When the clip
cuts, the two sides change places. Motif: the borders of Pai Lactobacillus's posters; the
letters are our own, five modules square.

    - source: glyph_ticker
      title: UNI                    # at the top (its letters and digits; accents are dropped)
      text: "UNI - KHAPIWARA - "    # what the column writes, a glyph a beat; empty: the title
      link: "https://..."           # what the QR code says; empty: the text; none: no code
      chords: {score: input/uni/harmony, snap: "off"}   # the harmony column and the big chord
      steps:                        # up to four rows of the bar in binary, a trigger each
        - {track: drums, notes: [36]}
        - {track: drums, notes: [38]}
      flip: {track: drums, notes: [38]}    # the beats printed in negative
      mark: {track: drums, notes: [36]}    # what the registration marks beat with
      key: C#                       # the tonic, for the colours; empty: the score's key
      hue: 0.95                     # the tonic's colour, 0..1 round the wheel (a fifth up is a twelfth on)
      flats: false                  # black notes as flats (Bb), not sharps (A#)
      swap: true                    # the sides change places when the clip cuts
      band: 1.0                     # 0..1: how solid the black under the letters is
      size: 1.0                     # how big the glyphs are

What is left out of the spec is left out of the frame. Put it last, above the picture. CPU (numpy).
"""
from __future__ import annotations

import unicodedata
from typing import Optional, Sequence

import numpy as np

N = 5                                       # modules to a glyph's side
_ROWS = {                                   # five rows of five modules, top first
    "A": "11111 10001 11111 10001 10001", "B": "11110 10001 11110 10001 11110", "C": "11111 10000 10000 10000 11111",
    "D": "11110 10001 10001 10001 11110", "E": "11111 10000 11110 10000 11111", "F": "11111 10000 11110 10000 10000",
    "G": "11111 10000 10011 10001 11111", "H": "10001 10001 11111 10001 10001", "I": "11111 00100 00100 00100 11111",
    "J": "00111 00001 00001 10001 11111", "K": "10001 10010 11100 10010 10001", "L": "10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10001 10001", "N": "10001 11001 10101 10011 10001", "P": "11111 10001 11111 10000 10000",
    "Q": "11111 10001 10101 10011 11111", "R": "11110 10001 11110 10010 10001", "S": "11111 10000 11111 00001 11111",
    "T": "11111 00100 00100 00100 00100", "U": "10001 10001 10001 10001 11111", "V": "10001 10001 10001 01010 00100",
    "W": "10101 10101 10101 10101 11111", "Y": "10001 01010 00100 00100 00100", "Z": "11111 00010 00100 01000 11111",
    "0": "11111 10001 10001 10001 11111", "1": "01100 00100 00100 00100 01110", "2": "11111 00001 11111 10000 11111",
    "3": "11111 00001 01111 00001 11111", "4": "10001 10001 11111 00001 00001", "5": "11111 10000 11110 00001 11110",
    "6": "11111 10000 11111 10001 11111", "7": "11111 00001 00010 00100 00100", "8": "11111 10001 11111 10001 11111",
    "9": "11111 10001 11111 00001 11111", ".": "00000 00000 00000 00000 00100", "-": "00000 00000 11111 00000 00000",
    "+": "00100 00100 11111 00100 00100", "/": "00001 00010 00100 01000 10000", ":": "00000 00100 00000 00100 00000",
    "!": "00100 00100 00100 00000 00100", "&": "01100 10010 01101 10010 01101",
    "#": "01010 11111 01010 11111 01010",
    # in a chord's name only: m, b (flat), s, u, o (diminished), a half-diminished o
    "m": "11111 10101 10101 10101 10101", "b": "10000 10000 11110 10010 11110", "s": "01111 10000 01110 00001 11110",
    "bar": "01110 01110 01110 01110 01110",         # the groove's 1, a solid stroke
    "u": "00000 10010 10010 10010 01110", "o": "01110 01010 01110 00000 00000", "h": "01111 01010 01110 01000 10000",
}
_KINDS = {                                  # how a chord's kind is written after its root
    "maj": "", "min": "m", "dim": "o", "aug": "+", "sus2": "sus2", "sus4": "sus4", "5": "5", "1": "", "7": "7",
    "maj7": "7M", "min7": "m7", "minmaj7": "m7M", "dim7": "o7", "hdim7": "h7", "maj6": "6", "min6": "m6", "9": "9",
    "maj9": "9M", "min9": "m9", "11": "11", "13": "13",
}
_SHARPS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLATS = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
WHITE = np.array([255, 255, 255], np.float32)


def glyph(char: str, p: int) -> np.ndarray:
    """A glyph as a mask (0..1, 5p square), p pixels to a module. O is a target and X a cross."""
    side = N * p
    if char in ("O", "X"):
        y, x = (np.mgrid[0:side, 0:side] + 0.5) / p - N / 2.0
        if char == "O":
            r = np.hypot(x, y)
            d = np.minimum(np.abs(r - 2.0) - 0.5, r - 0.62)
        else:
            d = np.maximum(np.minimum(np.abs(x - y), np.abs(x + y)) / np.sqrt(2.0) - 0.5, np.maximum(abs(x), abs(y)) - 2.5)
        return np.clip(0.5 - d * p, 0.0, 1.0).astype(np.float32)
    rows = _ROWS.get(char)
    if rows is None:
        return np.zeros((side, side), np.float32)
    m = np.array([[c == "1" for c in r] for r in rows.split()], np.float32)
    return np.kron(m, np.ones((p, p), np.float32))


def letters(text: str) -> str:
    """The text in the letters there are: capitals, no accents, a space for what has no glyph."""
    plain = unicodedata.normalize("NFD", str(text))
    plain = "".join(c for c in plain if not unicodedata.combining(c)).upper()
    return "".join(c if c in _ROWS or c in "OX" else " " for c in plain)


def chord_name(label: str, flats: bool = False) -> str:
    """'G#:min' -> 'G#m', 'D:maj7' -> 'D7M', no chord -> ''."""
    from core.score.sheetsage_reader import parse_chord
    root, kind, _ = parse_chord(label)
    if root is None:
        return ""
    return (_FLATS if flats else _SHARPS)[root] + _KINDS.get(kind, "m" if kind.startswith("min") else "")


def qr(text: str) -> Optional[np.ndarray]:
    """The QR code of a text, a module a pixel, 1 white, with its white border."""
    if not text:
        return None
    import cv2
    code = cv2.QRCodeEncoder.create().encode(text)
    if code is None or not code.size:
        raise ValueError(f"glyph_ticker: {text!r} does not fit a QR code")
    ink = np.argwhere(code < 128)
    (y0, x0), (y1, x1) = ink.min(0), ink.max(0) + 1
    return np.pad((code[y0:y1, x0:x1] >= 128).astype(np.float32), 4, constant_values=1.0)


def _hue(h) -> np.ndarray:
    """Hues (0..1) to bright colours, 0..255."""
    h = np.asarray(h, np.float32)[..., None]
    c = np.clip(np.abs((h + np.array([0.0, 2 / 3, 1 / 3], np.float32)) % 1.0 * 6.0 - 3.0) - 1.0, 0.0, 1.0)
    return (0.10 + 0.90 * c) * 255.0


class _Canvas:
    """Draws on a frame in place; with ``alpha``, also keeps how solid what it drew is."""

    def __init__(self, rgb: np.ndarray, alpha: Optional[np.ndarray] = None):
        self.rgb, self.alpha = rgb, alpha
        self.H, self.W = rgb.shape[:2]

    def _clip(self, x, y, w, h):
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, self.W), min(y + h, self.H)
        return None if x1 <= x0 or y1 <= y0 else (x0, y0, x1, y1)

    def rect(self, x, y, w, h, color=(0, 0, 0), a: float = 1.0) -> None:
        box = self._clip(int(x), int(y), int(w), int(h))
        if box is None or a <= 0.0:
            return
        s = np.s_[box[1]:box[3], box[0]:box[2]]
        if a >= 1.0:
            self.rgb[s] = np.asarray(color, np.float32).astype(np.uint8)
        else:
            self.rgb[s] = (self.rgb[s] * (1.0 - a) + np.asarray(color, np.float32) * a + 0.5).astype(np.uint8)
        if self.alpha is not None:
            self.alpha[s] = a + self.alpha[s] * (1.0 - a)

    def mask(self, x, y, m: np.ndarray, color=WHITE, a: float = 1.0, top: Optional[int] = None,
             bottom: Optional[int] = None) -> None:
        """``m`` in ``color`` (one, or one a pixel) at x, y; nothing above ``top`` or below ``bottom``."""
        x, y = int(x), int(y)
        box = self._clip(x, y, m.shape[1], m.shape[0])
        if box is None or a <= 0.0:
            return
        x0, y0, x1, y1 = box
        y0, y1 = max(y0, top if top is not None else y0), min(y1, bottom if bottom is not None else y1)
        if y1 <= y0:
            return
        k = (m[y0 - y:y1 - y, x0 - x:x1 - x] * a)[..., None]
        color = np.asarray(color, np.float32)
        if color.ndim == 3:
            color = color[y0 - y:y1 - y, x0 - x:x1 - x]
        s = np.s_[y0:y1, x0:x1]
        self.rgb[s] = (self.rgb[s] * (1.0 - k) + color * k + 0.5).astype(np.uint8)
        if self.alpha is not None:
            self.alpha[s] = k[..., 0] + self.alpha[s] * (1.0 - k[..., 0])


class GlyphTicker:
    """A poster's frame of geometric letters that the song writes, over any picture."""

    def __init__(self, spec: dict, notes: Sequence, width: int, height: int, fps: float,
                 onset_loader=None, grid=None, cuts=None):
        from core.video.layers import _layer_hits
        self.W, self.H = int(width), int(height)
        if grid is None:
            raise ValueError("glyph_ticker needs the song's tempo (its bars and beats)")
        self.grid, self._cuts = grid, cuts
        self.title = letters(spec.get("title", "")).strip()
        self.text = letters(spec.get("text", "")) or (self.title + "  " if self.title else "")
        link = spec.get("link", "")
        self.code = None if str(link).lower() in ("none", "false") else qr(str(link or self.text.strip(" -") or ""))
        self.flats, self.swap = bool(spec.get("flats", False)), bool(spec.get("swap", True))
        self.band = float(np.clip(spec.get("band", 1.0), 0.0, 1.0))
        self.hue0 = float(spec.get("hue", 0.95))
        k = min(self.W, self.H) / 1080.0 * float(spec.get("size", 1.0))
        self.p = max(1, int(round(13 * k)))                 # pixels to a module in the columns
        self.small = max(1, int(round(8 * k)))              # .. in the groove
        self.pad = max(2, int(round(15 * k)))
        self.thin = max(1, int(round(3 * k)))
        hits = lambda how: np.array(sorted(_layer_hits(how, notes, onset_loader, grid)), dtype=float)   # noqa: E731
        rows = spec.get("steps") or []
        if len(rows) > 4:
            raise ValueError("glyph_ticker: steps takes up to four rows")
        self.rows = [hits(r) for r in rows]
        self.marks = hits(spec["mark"]) if spec.get("mark") else np.zeros(0)
        self.flips = {self._beat(t) for t in hits(spec["flip"])} if spec.get("flip") else set()
        self.chords, self.key = [], 0
        if spec.get("chords"):
            self._read_chords(spec["chords"], spec.get("key", ""))
        self.starts = np.array([c[0] for c in self.chords], dtype=float)
        self._known = (-np.inf, np.zeros(0))
        self._glyphs: dict = {}

    # ------------------------------------------------------------------ the song

    def _read_chords(self, spec: dict, key) -> None:
        from core.score.sheetsage_reader import parse_chord
        from core.video.composer import load_score
        score = load_score(spec, self.grid)
        for span in score.chords:
            name = chord_name(span.label, self.flats)
            if name:
                self.chords.append((span.start, name, parse_chord(span.label)[0]))
        if not key and score.keys:
            key = score.keys[0].label
        root = parse_chord(str(key))[0] if key else None
        self.key = root if root is not None else 0

    def _count(self, bar: int) -> int:
        """The beats before a bar (0-based)."""
        if not hasattr(self, "_beats"):
            self._beats = [0]
        while len(self._beats) <= bar:
            self._beats.append(self._beats[-1] + self.grid.beats_in_bar(len(self._beats) - 1))
        return self._beats[bar] if bar >= 0 else bar * self.grid.beats_in_bar(0)

    def _beat(self, t: float) -> int:
        """The song's beat a moment is in, a hair early counting as the next."""
        t += 0.045
        bar = self.grid.bar_index(t)
        a, b, n = self.grid.bar_start(bar), self.grid.bar_start(bar + 1), self.grid.beats_in_bar(bar)
        return self._count(bar) + min(n - 1, int((t - a) / (b - a) * n))

    def _cut_count(self, t: float) -> int:
        if self._cuts is None or not self.swap:
            return 0
        if t + 600.0 > self._known[0]:
            self._known = (t + 3600.0, np.sort(np.asarray(self._cuts(t + 3600.0), dtype=float)))
        return int(np.searchsorted(self._known[1], t + 1e-6, side="right"))

    def _tint(self, root: int) -> float:
        return (self.hue0 + (7 * (root - self.key)) % 12 / 12.0) % 1.0

    # ------------------------------------------------------------------ drawing

    def _g(self, char: str, p: int) -> np.ndarray:
        got = self._glyphs.get((char, p))
        if got is None:
            got = self._glyphs[(char, p)] = glyph(char, p)
        return got

    def _word(self, word: str, p: int) -> np.ndarray:
        """A word in a row, a module between its glyphs."""
        got = self._glyphs.get((word, p, "row"))
        if got is None:
            parts = []
            for c in word:
                parts += [self._g(c, p), np.zeros((N * p, p), np.float32)]
            got = self._glyphs[(word, p, "row")] = np.concatenate(parts[:-1], 1) if parts else np.zeros((N * p, 0), np.float32)
        return got

    def _draw(self, c: _Canvas, t: float) -> None:
        g, p, pad, W, H = self.grid, self.p, self.pad, self.W, self.H
        bar = g.bar_index(t)
        a, b, beats = g.bar_start(bar), g.bar_start(bar + 1), g.beats_in_bar(bar)
        into = (t - a) / (b - a)
        beat, since = int(into * beats), (into * beats % 1.0) * (b - a) / beats
        flipped = self._cut_count(t) % 2 == 1
        side = N * p + 2 * pad                                              # a column's width, the top band's height
        now = int(np.searchsorted(self.starts, t + 1e-6, side="right")) - 1
        root = self.chords[now][2] if now >= 0 else self.key
        tint = _hue(self._tint(root))
        groove = len(self.rows) * (N * self.small + pad) + (pad if self.rows else 0)
        big = side * 2 + pad if self.chords or self.code is not None else 0
        floor = H - groove - big                                            # where the picture ends
        left, right = bool(self.text), bool(self.chords)
        if flipped:
            left, right = right, left
        # the black the letters stand on
        c.rect(0, 0, W, side, a=self.band)
        c.rect(0, floor, W, H - floor, a=self.band)
        if left:
            c.rect(0, side, side, floor - side, a=self.band)
        if right:
            c.rect(W - side, side, side, floor - side, a=self.band)
        x_text, x_chords = (W - side, 0) if flipped else (0, W - side)
        if self.text:
            self._text_column(c, x_text + pad, side, floor, bar, beat, since, tint)
        if self.chords:
            self._chord_column(c, x_chords + pad, side, floor, t, now)
        self._top(c, side, bar, beat, flipped, tint)
        self._marks(c, t, side, floor, left, right)
        if big:
            self._big(c, floor, big, t, now, flipped)
        if self.rows:
            self._groove(c, H - groove, bar, a, b, into, t, tint)

    def _text_column(self, c, x, top, floor, bar, beat, since, tint) -> None:
        """A glyph a beat, the beat now at the bottom; each new one pushes the rest up."""
        p, pitch = self.p, (N + 1) * self.p
        n = self._count(bar) + beat
        slide = int(round(pitch * max(0.0, 1.0 - since / 0.09) ** 2))
        y, k = floor - pitch - p + slide, 0
        first, at_bar = self._count(bar), bar
        while y + pitch > top:
            i = n - k
            char = self.text[i % len(self.text)]
            m, box = self._g(char, p), np.ones((pitch, N * p + 2 * p), np.float32)
            color = tint if k == 0 else WHITE
            if i in self.flips and (k > 0 or char != " "):                  # a snare: in negative
                c.mask(x - p, y - p // 2, box, color, top=top, bottom=floor)
                c.mask(x, y, m, (0, 0, 0), top=top, bottom=floor)
            else:
                c.mask(x, y, m, color, top=top, bottom=floor)
            if i == first:                                                  # the bar begins here
                c.mask(x - self.pad, y - p // 2 - self.thin // 2, np.ones((self.thin, N * p + 2 * self.pad), np.float32),
                       WHITE, top=top, bottom=floor)
                at_bar -= 1
                first = self._count(at_bar)
            y -= pitch
            k += 1

    def _chord_column(self, c, x, top, floor, t, now) -> None:
        """A name a chord, its glyphs one under another, the chord now at the top, pushing the rest down."""
        p, pitch = self.p, (N + 1) * self.p
        if now < 0:
            return
        tall = lambda i: len(self.chords[i][1]) * pitch + p                 # noqa: E731
        slide = int(round(tall(now) * max(0.0, 1.0 - (t - self.starts[now]) / 0.16) ** 2))
        y, i = top + p - slide, now
        while y < floor and i >= 0:
            for j, char in enumerate(self.chords[i][1]):
                color = _hue(self._tint(self.chords[i][2])) if i == now else WHITE
                c.mask(x, y + j * pitch, self._g(char, p), color, top=top, bottom=floor)
            y += tall(i)
            c.mask(x - self.pad, y - p - self.thin // 2, np.ones((self.thin, N * p + 2 * self.pad), np.float32), WHITE,
                   top=top, bottom=floor)
            i -= 1

    def _top(self, c, side, bar, beat, flipped, tint) -> None:
        count = f"{max(bar + 1, 0)}.{beat + 1}"
        p = self.p
        number = self._word(count, p)
        room = self.W - number.shape[1] - 5 * self.pad
        q = p
        while q > 1 and self.title and (len(self.title) * (N + 1) - 1) * q > room:
            q -= 1                                                          # a long title is set smaller
        title = self._word(self.title, q)
        xs = (self.W - self.pad - title.shape[1], self.pad) if flipped else (self.pad, self.W - self.pad - number.shape[1])
        c.mask(xs[0], (side - title.shape[0]) // 2, title)
        c.mask(xs[1], (side - number.shape[0]) // 2, number, tint if beat == 0 else WHITE)

    def _marks(self, c, t, top, floor, left, right) -> None:
        """A registration mark in each corner of the picture; it closes on the kick."""
        i = int(np.searchsorted(self.marks, t, side="right")) - 1
        hit = float(np.exp(-(t - self.marks[i]) * 9.0)) if i >= 0 else 0.0
        r = 1.9 * self.p
        n = int(r * 3.4) | 1
        y, x = np.mgrid[0:n, 0:n] - (n - 1) / 2.0
        d = np.hypot(x, y)
        w = self.thin / 2.0
        arm = np.minimum(np.abs(x), np.abs(y)) - w
        line = np.minimum(np.abs(d - r * (1.0 - 0.35 * hit)) - w, np.maximum(arm, np.maximum(abs(x), abs(y)) - r * 1.6))
        line = np.minimum(line, d - r * 0.62 * hit)                         # filled while the kick rings
        ink, halo = np.clip(0.5 - line, 0, 1).astype(np.float32), np.clip(0.5 - (line - 2.5 * w), 0, 1).astype(np.float32)
        gap = self.pad
        side = N * self.p + 2 * self.pad
        x0, x1 = (side if left else 0) + gap, self.W - (side if right else 0) - gap - n
        for mx in (x0, x1):
            for my in (top + gap, floor - gap - n):
                c.mask(mx, my, halo, (0, 0, 0), a=0.8)
                c.mask(mx, my, ink)

    def _big(self, c, floor, tall, t, now, flipped) -> None:
        room = self.W - 2 * self.pad
        if self.code is not None:
            q = max(1, (tall - 2 * self.pad) // self.code.shape[0])
            m = np.kron(self.code, np.ones((q, q), np.float32))
            x = self.pad if flipped else self.W - self.pad - m.shape[1]
            y = floor + (tall - m.shape[0]) // 2
            c.rect(x, y, m.shape[1], m.shape[0], (0, 0, 0))
            c.mask(x, y, m)
            room -= m.shape[1] + 2 * self.pad
        if now < 0:
            return
        name, root = self.chords[now][1], self.chords[now][2]
        p = max(1, min((tall - 2 * self.pad) // N, room // (len(name) * (N + 1) - 1)))
        m = self._word(name, p)
        age = t - self.starts[now]
        h, w = m.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / (N * p)
        run = 0.16 + 0.34 * np.exp(-age * 2.2)                              # a whole rainbow, then its own colour's neighbours
        color = _hue(self._tint(root) + run * (xx * 0.55 + yy * 0.45 - 0.35))
        if age < 0.14:                                                      # it is set module by module
            order = np.random.default_rng(now).random((N, w // p + 1))
            m = m * (np.kron(order, np.ones((p, p)))[:h, :w] < age / 0.14 + 0.25)
        x = self.W - self.pad - w if flipped else self.pad
        c.mask(x, floor + (tall - h) // 2, m, color)

    def _groove(self, c, y, bar, a, b, into, t, tint) -> None:
        """The bar in binary: a row a drum, a cell a sixteenth, a 1 where it hits."""
        num, den = self.grid.time_signature
        steps = max(1, int(round(self.grid.beats_in_bar(bar) * 16 / den)))
        q, cell = self.small, (self.W - 2 * self.pad) / steps
        here, step = int(into * steps), (b - a) / steps
        for hits in self.rows:
            at = hits[(hits >= a - step / 2) & (hits < b - step / 2)]
            on = {int(round((h - a) / step)): h for h in at}
            for k in range(steps):
                m = self._g("bar" if k in on else "0", q)
                x = int(self.pad + cell * k + (cell - N * q) / 2)
                rung = float(np.exp(-max(t - on[k], 0.0) * 5.0)) if k in on and t >= on[k] else 0.0
                box = np.ones((N * q + self.pad, max(1, int(cell) - self.thin)), np.float32)
                bx, by = int(self.pad + cell * k + self.thin / 2), y - self.pad // 2
                if rung > 0.02:                                             # it sounds: lit in the chord's colour
                    c.mask(bx, by, box, tint, a=rung)
                    color, solid = WHITE * (1.0 - rung), 1.0
                else:
                    color, solid = WHITE, (1.0 if k <= here else 0.8) if k in on else 0.30
                if k == here:                                               # where the bar is
                    c.mask(bx, by, box, WHITE, a=0.22)
                c.mask(x, y, m, color, a=solid)
            y += N * q + self.pad

    # ------------------------------------------------------------------ frames

    def frame_at_over(self, below: np.ndarray, t: float) -> np.ndarray:
        out = below.copy()
        self._draw(_Canvas(out), t)
        return out

    def frame_at(self, t: float) -> np.ndarray:
        return self.frame_at_over(np.zeros((self.H, self.W, 3), np.uint8), t)

    def frame_rgba(self, t: float):
        """(the frame on black, its alpha 0..1 (H, W)): what a track's own FX work on."""
        rgb, alpha = np.zeros((self.H, self.W, 3), np.uint8), np.zeros((self.H, self.W), np.float32)
        self._draw(_Canvas(rgb, alpha), t)
        return rgb, alpha
