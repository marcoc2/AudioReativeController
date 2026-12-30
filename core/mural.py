"""A flat picture as a wall with no end that a camera flies over.

The wall is the plane z = 0, x right and y up, its units the picture's cells. ``window`` finds the piece of it a
camera sees (core/flight.py's ``View``), so that only that piece is drawn, as finely as it is seen; ``MURAL_FS`` then looks at
that piece from where the camera stands: in perspective, over the relief (what stands out hides what is
behind it), out of focus away from the middle.
"""
from __future__ import annotations

import numpy as np

SHALLOW = 0.16                 # a ray that hardly falls is taken to meet the wall no further than this slope puts it


def window(view, aspect: float, tall: float = 0.6, margin: float = 0.25) -> tuple:
    """((x, y) its middle, its height) of the piece of the wall in sight, of the picture's shape.
    ``aspect`` the picture's width / height, ``tall`` how far the relief stands out."""
    r, u, f = view.axes()
    short = min(aspect, 1.0)
    points = []
    for x in (-1.0, 0.0, 1.0):
        for y in (-1.0, 0.0, 1.0):
            d = f * view.lens + r * x * aspect / short + u * y / short
            d = d / np.linalg.norm(d)
            fall = max(-d[2], SHALLOW)
            for z in (0.0, tall):
                points.append(np.array(view.eye[:2]) + d[:2] * max(view.eye[2] - z, 0.05) / fall)
    lo, hi = np.min(points, 0) - margin, np.max(points, 0) + margin
    size = hi - lo
    return tuple((lo + hi) / 2.0), float(max(size[1], size[0] / aspect))


MURAL_FS = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_pic, u_relief;           // the piece of wall: its picture; its height in x
uniform vec3 u_eye, u_right, u_up, u_ahead;
uniform vec2 u_mid, u_span;                  // the piece: its middle, its width and height
uniform float u_lens, u_tall, u_deep, u_blur, u_frame;
uniform float u_mirror;                      // 1: past its edges the piece goes on mirrored, into the dark

vec2 on(vec2 p) { vec2 uv = (p - u_mid) / u_span + 0.5; return u_mirror > 0.5 ? 1.0 - abs(1.0 - mod(uv, 2.0)) : uv; }
float H(vec2 p) { return textureLod(u_relief, on(p), 0.0).x; }

float fineH(vec2 p) {                        // between its points too: no steps along what stands out
    vec2 at = on(p) * vec2(textureSize(u_relief, 0)) - 0.5, f = fract(at); ivec2 i = ivec2(floor(at)), top = textureSize(u_relief, 0) - 1;
    float a = texelFetch(u_relief, clamp(i, ivec2(0), top), 0).x, b = texelFetch(u_relief, clamp(i + ivec2(1, 0), ivec2(0), top), 0).x;
    float c = texelFetch(u_relief, clamp(i + ivec2(0, 1), ivec2(0), top), 0).x, d = texelFetch(u_relief, clamp(i + 1, ivec2(0), top), 0).x;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

void main() {
    vec2 size = vec2(u_frame, 1.0) / min(u_frame, 1.0);
    vec3 rd = normalize(u_ahead * u_lens + u_right * (v_uv.x * 2.0 - 1.0) * size.x + u_up * (v_uv.y * 2.0 - 1.0) * size.y);
    float dark = mix(1.0, smoothstep(@SHALLOW@, 2.4 * @SHALLOW@, -rd.z), u_mirror);
    rd.z = min(rd.z, -@SHALLOW@);
    float t0 = max((u_tall - u_eye.z) / rd.z, 0.0), t1 = (u_deep - u_eye.z) / rd.z, t = t0, before = t0;
    for (int i = 0; i < 90; i++) {            // down through the relief, then to where it is met
        t = mix(t0, t1, (float(i) + 1.0) / 90.0);
        vec3 p = u_eye + rd * t;
        if (p.z < H(p.xy)) break;
        before = t;
    }
    for (int i = 0; i < 10; i++) {
        float m = 0.5 * (before + t); vec3 p = u_eye + rd * m;
        if (p.z < fineH(p.xy)) t = m; else before = m;
    }
    vec2 flat_ = ((u_eye + rd * t).xy - u_mid) / u_span + 0.5, uv = on((u_eye + rd * t).xy);
    float sharp = -u_eye.z / min(u_ahead.z, -@SHALLOW@), off = abs(1.0 - sharp / t);                       // in focus where it looks
    float r = u_blur * min(max(off - 0.22, 0.0), 0.6);
    vec2 g = vec2(r) * vec2(1.0 / u_span.x, 1.0 / u_span.y) * sharp;
    vec3 c = textureGrad(u_pic, uv, dFdx(flat_), dFdy(flat_)).rgb;
    if (r > 1e-4) {
        c = vec3(0.0); float w = 0.0, lod = max(log2(length(g * vec2(textureSize(u_pic, 0))) / 5.0), 0.0);
        for (int i = 0; i < 40; i++) {
            float a = 2.3999632 * float(i), k = sqrt((float(i) + 0.5) / 40.0);
            vec3 s = pow(textureLod(u_pic, uv + g * k * vec2(cos(a), sin(a)), lod).rgb, vec3(2.2)); float b = 1.0 + 3.0 * dot(s, s);
            c += s * b; w += b;
        }
        c = pow(c / w, vec3(1.0 / 2.2));
    }
    float far = clamp(t / max(sharp, 1e-3) - 1.0, 0.0, 3.0);
    vec2 v = v_uv - 0.5;
    f_color = vec4(c * dark * exp(-0.34 * far) * (1.0 - 0.55 * dot(v, v)), 1.0);                      // the light falls off
}
""".replace("@SHALLOW@", repr(SHALLOW))
