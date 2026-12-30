"""Eyes: a Voronoi wall of eyes. GPU (moderngl), three passes, lit like a scene and not painted.

Random seeds tile the frame into cells (about ``rows`` down the height, more across). Every
cell is a patch of somebody's skin with one eye in it, and the patches press against each
other in deep folds.

    form        how high every point stands and what it is made of. The skin is lids stretched
                over a ball, the fold above the upper lid, the bag under the lower one, brow and
                cheek, creases, pores. The lids have a thickness: a wet pink rim the lashes
                grow from. The corner towards the nose has its pink flesh, the other none
                (that end of the eye is lower, the outer one a little higher)
    eyeball     a sphere, and the cornea a smaller one that bulges out of it. The iris is a flat
                disc behind the cornea, seen through it by refraction: fibres that weave, dark
                crypts, the frill round the pupil, furrows, a soft dark ring at its edge
    light       a window up on the left, a dim cold one on the right, the room. The window casts
                real shadows over the form (the lid on the eye, the lashes on both), hollows get
                less of the room, and what enters the skin comes out a little further on, red
                the furthest: the glow that makes it flesh
    wet         the window is reflected in the cornea, in the tear line along the lower lid and,
                broken up, in the white of the eye; the skin has a thin oily sheen

All eyes look at one point in front of the screen (each with its own small deviation and
tremor, and no further than an eye can turn). The lids go up and down with the gaze:

    gaze        -> where the eyes look (screen units), glided in Python
    saccade     -> every eye rerolls its deviation (a hit)
    pupil       -> dilation 0..1 (loudness, a kick)
    blink       -> 0..1 closes every lid at once (a hit); eyes also blink on their own
    hue         -> the iris colour (the chord)
    variety     -> 0 everybody has the same light skin, 1 all the skins there are
    pores       -> how deep the skin's pores and tiny creases are (0 smooth, 1 as skin, 3 rough)
    scatter     -> how far light travels inside the skin (0 clay, 1 flesh, 3 wax)
    light       -> overall brightness

Everything an eye owns (place, size, tilt, lids, skin, iris, veins, blink timing) comes from a
hash of its cell, so the same seed gives the same wall. The skin, the light and the glow are
``core/skin``'s, the same as the mouths'.
"""
from __future__ import annotations

import numpy as np

from core.skin import SkinWall

# ---------------------------------------------------------------- the form, and what it is made of
# (o_form's "what": 0 skin, 1 the white, 2 the iris)
_FORM = """
uniform float u_saccade, u_settle, u_pupil, u_blink, u_hue, u_depth;
uniform vec2 u_gaze;
uniform float u_unit;                 // a cell in the gaze's units

const float R = 0.92;                     // the eyeball's radius, in halves of the eye's width
const float LIMB = 0.480;                 // the iris' angular radius on the ball
const float CR = 0.600, CD = 0.5040;      // the cornea: its radius and how far forward its centre is (in R)

// Everything below lives in the eye's own frame: x = -1 the outer corner, +1 the one by the nose.
struct Eye { float id, up, lo, crease, fold, bag, lid, age; vec4 h; };
float cornerLine(float x){ return mix(0.050, -0.085, 0.5 + 0.5 * x); }
float upAt(float x, Eye E){                // the upper lid's edge when the eye is open
    float s = max(0.0, 1.0 - x * x);
    return cornerLine(x) + E.up * pow(s, 0.62) * (1.0 + 0.15 * x) * (1.0 - 0.55 * smoothstep(0.70, 1.0, x));
}
float loAt(float x, Eye E){
    float s = max(0.0, 1.0 - x * x);
    return cornerLine(x) - E.lo * pow(s, 0.80) * (1.0 - 0.20 * x) * (1.0 - 0.45 * smoothstep(0.70, 1.0, x));
}
vec2 lidsAt(float x, Eye E){               // now: a blink brings the upper lid down on the lower one
    float u = upAt(x, E), l = loAt(x, E), l2 = mix(l, u, 0.10 * E.lid);
    return vec2(mix(u, l2, E.lid), l2);
}
// ---- the skin's height, in halves of the eye's width; dU, dL: how far from the lids' edges
// pit: how deep in a pore or a crease (0..1), where neither light nor shine gets to
float skinH(vec2 w, Eye E, float dU, float dL, float side, float px, out float pit){
    vec2 c = w - vec2(-0.04, -0.02);
    float r2 = dot(c, c);
    float ball = sqrt(max(sq(R + 0.075) - r2, 0.0));
    float face = 0.50 + 0.26 * smoothstep(0.45, 1.5, w.y) + 0.10 * smoothstep(-0.55, -1.4, w.y)
               + 0.26 * smoothstep(0.95, 1.9, w.x) - 0.16 * smoothstep(-0.9, -1.9, w.x);
    face += 0.07 * (fbm(w * 0.7 + E.id * 31.0) - 0.5);
    float h = smax(ball, face, 0.20);
    float x = clamp(w.x, -1.0, 1.0), s = max(0.0, 1.0 - x * x);
    // the fold above the upper lid: the skin of the brow comes down over the lid and ends in a lip
    float yk = upAt(x, E) + E.crease * (0.45 + 0.55 * s) + 0.012 * (gn(vec2(w.x * 3.0, E.id * 50.0)) - 0.5);
    float t = w.y - yk - 0.16 * max(0.0, -1.0 - w.x), along = smoothstep(1.25, 0.72, w.x) * smoothstep(-1.75, -0.95, w.x);
    float amt = E.fold * along * (1.0 - 0.88 * E.lid);
    h += amt * (1.0 - exp(-max(t, 0.0) / mix(0.045, 0.16, E.lid))) - 0.030 * along * exp(-sq(t / 0.030)) * (1.0 - 0.85 * E.lid);
    h -= 0.018 * along * exp(-sq((t + 0.055 + 0.02 * gn(w * 4.0 + E.id * 9.0)) / 0.012)) * E.age;      // a second, finer one
    // under the eye: the roll of the lower lid, then the trough that runs from the nose, and the bag
    float under = -(w.y - loAt(x, E));
    float lowside = smoothstep(1.5, 0.8, abs(w.x));
    h += 0.040 * lowside * exp(-sq((under - 0.13) / 0.075));
    float tr = under - 0.42 - 0.10 * w.x;
    h += E.bag * lowside * (exp(-sq((tr + 0.13) / 0.12)) * 0.055 - exp(-sq(tr / 0.075)) * 0.070);
    // creases: they follow the lids, fan out of the outer corner, and there are more with age
    float near = side > 0.0 ? dU : dL;
    vec2 lp = vec2(w.x * 2.6 + 0.8 * gn(w * 2.0 + E.id * 5.0), near * 15.0 + 1.2 * gn(w * 1.7 + E.id * 8.0));
    float lines = pow(ridge(gn(lp + E.id * 23.0)), 5.0);
    h -= 0.021 * lines * (0.35 + E.age) * smoothstep(0.95, 0.12, near) * smoothstep(0.02, 0.08, near) * fine(15.0, px);
    vec2 o = w - vec2(-1.03, cornerLine(-1.0));
    float rr = length(o), an = atan(o.y, -o.x);
    float feet = pow(ridge(gn(vec2(an * 3.6 + 0.5 * gn(o * 3.0 + E.id), rr * 0.9 + E.id * 19.0))), 7.0);
    h -= 0.030 * E.age * feet * smoothstep(0.75, 0.25, rr) * smoothstep(0.03, 0.14, rr) * smoothstep(1.5, 0.9, abs(an));
    // the grain: a net of tiny creases drawn out along the lids, and pores further off
    h += grain(w, vec2(15.0, 21.0), E.id, smoothstep(0.30, 0.95, near), px, pit);
    pit = clamp(pit + 0.5 * lines * smoothstep(0.95, 0.12, near), 0.0, 1.0);
    return h;
}

// ---- the iris laid flat. a: the turn 0..1; rho 0 the middle .. 1 its edge; pR the pupil's radius
float fibres(float a, float s, float id){
    float wv = (pn(vec2(a * 17.0, s * 2.6 + id * 30.0), 17.0) - 0.5) * 0.011 + (pn(vec2(a * 41.0, s * 5.0 + id * 12.0), 41.0) - 0.5) * 0.0028;
    float b = fract(a + wv * smoothstep(0.0, 0.4, s) + 1.0);
    float f = 0.42 * pow(ridge(pn(vec2(b * 61.0, s * 1.3 + id * 60.0), 61.0)), 1.3);
    f += 0.33 * pow(ridge(pn(vec2(b * 139.0, s * 2.2 + id * 90.0), 139.0)), 1.2);
    f += 0.25 * pn(vec2(b * 283.0, s * 3.5 + id * 20.0), 283.0);
    return f;
}
vec3 irisColour(vec2 dir, float rho, float pR, float id, vec4 hh, vec2 lxy){
    float a = atan(dir.y, dir.x) / 6.2831853 + 0.5;
    float s = clamp((rho - pR) / (1.0 - pR), 0.0, 1.0);
    float hue = u_hue + 0.030 * (hh.x - 0.5);
    float cold = smoothstep(0.10, 0.45, u_hue) * smoothstep(1.0, 0.8, u_hue);       // amber is deep, blue is pale: scattered light
    float leaf = exp(-sq((u_hue - 0.32) / 0.15));                                    // nobody's eyes are grass green: hazel, grey-green
    vec3 base = pow(hsv(hue - 0.06 * leaf, mix(0.78, 0.40, cold) - 0.24 * leaf, mix(0.44, 0.49, cold) * (0.82 + 0.36 * hh.y) - 0.05 * leaf), vec3(2.2));
    vec3 pale = mix(base * 1.75, vec3(dot(base, vec3(0.333))) * 1.9 + 0.015, 0.40);
    vec3 brown = vec3(0.150, 0.062, 0.020) * (0.8 + 0.5 * hh.z);
    float e = 0.004, f = fibres(a, s, id), slope = fibres(fract(a + e), s, id) - f;
    // the frill: a crooked ring a third of the way out; inside it the fibres are finer and browner
    float frill = 0.30 + 0.07 * (pn(vec2(a * 23.0, id * 9.0), 23.0) - 0.5) + 0.05 * (pn(vec2(a * 7.0, id * 5.0), 7.0) - 0.5);
    vec3 c = mix(base * 0.42, mix(base, pale, smoothstep(0.40, 0.90, f)), smoothstep(0.15, 0.70, f));
    float patchy = pn(vec2(a * 5.0, s * 1.5 + id * 44.0), 5.0);
    float pig = smoothstep(frill + 0.16, frill - 0.06, s) * (0.30 + 0.65 * hh.w) + 0.35 * smoothstep(0.70, 0.95, patchy) * hh.z;
    c = mix(c, brown * (0.5 + 1.3 * f), clamp(pig, 0.0, 0.9));
    c *= 1.0 + 0.55 * exp(-sq((s - frill) / 0.035)) - 0.35 * exp(-sq((s - frill - 0.055) / 0.03));
    // crypts: lozenges where the front layer is missing, darker and with a lit lower rim
    float k = pn(vec2(a * 15.0, s * 2.9 + id * 71.0), 15.0), zone = smoothstep(frill - 0.02, frill + 0.08, s) * smoothstep(0.88, 0.62, s);
    c *= 1.0 - 0.68 * smoothstep(0.64, 0.74, k) * zone;
    c *= 1.0 + 0.35 * exp(-sq((k - 0.62) / 0.03)) * zone;
    // furrows: broken arcs where it folds as the pupil opens
    float arc = pow(ridge(pn(vec2(a * 6.0, s * 13.0 + 2.0 * pn(vec2(a * 9.0, id * 3.0), 9.0)), 6.0)), 8.0);
    c *= 1.0 - 0.34 * arc * smoothstep(0.45, 0.65, s) * smoothstep(1.0, 0.85, s) * (0.4 + u_pupil);
    // light: it comes in through the cornea and gathers on the side away from the window
    vec2 tang = vec2(-dir.y, dir.x);
    c *= clamp(1.0 - 1.5 * slope * dot(tang, lxy) / 0.55, 0.55, 1.45);
    c *= 0.74 + 0.95 * smoothstep(0.05, 1.0, dot(dir, -lxy)) * smoothstep(pR, 0.95, rho) * smoothstep(1.02, 0.85, rho);
    c *= mix(1.0, 0.13, smoothstep(0.76, 1.0, rho + 0.03 * (pn(vec2(a * 60.0, id), 60.0) - 0.5)));
    // the pupil, with its beaded brown rim
    float edge = pR + 0.010 * (pn(vec2(a * 31.0, id * 8.0), 31.0) - 0.5);
    c = mix(c, vec3(0.020, 0.009, 0.004), smoothstep(0.055, 0.010, rho - edge));
    return mix(vec3(0.0012), c, smoothstep(-0.012, 0.014, rho - edge));
}

// ---- the white: ivory, yellower or bluer here and there, veins that wander in from the corners
float vein(vec2 p, float w){ vec2 q = p + 0.55 * vec2(fbm(p * 1.1) - 0.5, fbm(p * 1.1 + 31.0) - 0.5); return exp(-abs(gn(q) - 0.5) / w); }
vec3 whiteColour(vec2 c, float id, vec4 hh, float ang){
    vec3 col = mix(vec3(0.47, 0.385, 0.320), vec3(0.42, 0.385, 0.365), hh.x);
    col = mix(col, vec3(0.50, 0.37, 0.22), 0.42 * fbm(c * 2.4 + id * 9.0));
    float s = smoothstep(0.42, 0.98, abs(c.x)), tired = 0.45 + 0.75 * hh.y;
    col = mix(col, vec3(0.50, 0.17, 0.13), 0.62 * s * tired);
    vec2 vp = vec2(c.x * 1.7, c.y * 4.2) + id * 40.0;
    float v = 1.25 * vein(vp, 0.011) * smoothstep(0.25, 0.7, abs(c.x)) + 0.70 * vein(vp * 2.3 + 7.0, 0.014) * (0.10 + s) + 0.30 * vein(vp * 4.7 + 3.0, 0.02) * s;
    v *= smoothstep(0.30, 0.62, gn(c * 3.3 + id * 15.0)) * smoothstep(LIMB + 0.05, LIMB + 0.30, ang);
    col = mix(col, vec3(0.42, 0.035, 0.028), clamp(v * tired * 1.05, 0.0, 0.8));
    return mix(col, vec3(0.18, 0.19, 0.21), 0.55 * smoothstep(LIMB + 0.10, LIMB, ang));        // it greys into the iris
}

// ---- the lashes: curved hairs in two staggered rows, bunched, leaning out towards the corners
float lashes(vec2 w, Eye E, float px, float blur){
    float acc = 0.0;
    float open = 1.0 - smoothstep(0.15, 0.85, E.lid);
    for (int row = 0; row < 3; row++){
        bool up = row < 2; float n = up ? 29.0 : 21.0;
        float id = E.id * 91.0 + float(row) * 13.0, k0 = floor(w.x * n);
        int reach = up ? 11 : 5;
        for (int k = -reach; k <= reach; k++){
            float kk = k0 + float(k); vec2 r = rnd2(ivec2(int(kk) + 500, int(id * 7.0))), r2 = rnd2(ivec2(int(kk) + 900, int(id * 7.0)));
            float x0 = (kk + 0.5 + 0.75 * (r.x - 0.5)) / n;
            if (x0 < -0.985 || x0 > (up ? 0.80 : 0.70)) continue;
            vec2 L = lidsAt(x0, E);
            float out_ = -x0 + 0.10, grow = smoothstep(0.82, 0.45, x0) * (0.75 + 0.35 * smoothstep(0.3, -0.7, x0));
            float bunch = (floor(kk / 3.0) * 3.0 + 1.5 - kk) / n;                         // three by three towards one tip
            vec2 a, b, c; float wd;
            if (up){
                float len = (0.17 + 0.20 * r.y) * grow * (0.85 + 0.35 * E.h.z);
                float lean = -0.62 * out_ - 0.22 * out_ * abs(out_) + 0.46 * (r2.x - 0.5);
                float rise = mix(-0.62, 0.92 + 0.12 * r2.y, open);
                a = vec2(x0, L.x + 0.006);
                b = a + len * vec2(lean * 0.55, mix(-0.55, 0.10 - 0.16 * r2.y, open));
                c = a + len * vec2(lean * 1.15, rise) + vec2(bunch * 0.65 * r2.y, 0.0);
                wd = 0.0058 + 0.0028 * r2.y;
            } else {
                float len = (0.065 + 0.105 * r.y * r.y) * grow;
                float lean = -0.75 * out_ + 1.1 * (r2.x - 0.5);
                a = vec2(x0, L.y - 0.052);
                b = a + len * vec2(lean * 0.4, -0.65);
                c = a + len * vec2(lean * 1.1, -0.95) + vec2(bunch * 0.9 * r2.y, 0.0);
                wd = 0.0036 + 0.0016 * r2.y;
            }
            if (any(greaterThan(abs(w - 0.5 * (a + c)), vec2(0.34)))) continue;
            acc = 1.0 - (1.0 - acc) * (1.0 - hair(w, a, b, c, wd + blur * 0.5, max(px, blur)) * (blur > 0.0 ? 0.55 : 1.0));
        }
    }
    return acc;
}

// ---- the brow: short hairs lying outwards, thick by the nose and thinning to the temple
float brow(vec2 w, Eye E, float px){
    float x = w.x, arch = 0.90 + 0.16 * E.h.x + 0.10 * (1.0 - sq((x + 0.35) / 0.95)) - 0.10 * smoothstep(-0.6, -1.4, x);
    if (abs(w.y - arch) > 0.36 || x < -1.65 || x > 1.15) return 0.0;
    vec2 g = vec2(21.0, 26.0), p = vec2(x, w.y - arch) * g; ivec2 c = ivec2(floor(p)); float acc = 0.0;
    for (int j = -3; j <= 3; j++) for (int i = -3; i <= 3; i++){
        ivec2 k = c + ivec2(i, j); vec2 r = rnd2(k + ivec2(300, int(E.id * 9999.0))), r2 = rnd2(k + ivec2(700, int(E.id * 9999.0)));
        vec2 at = (vec2(k) + r) / g;
        float half_ = mix(0.055, 0.125, smoothstep(-1.45, 0.45, at.x)) * (0.8 + 0.5 * E.h.y);
        float dense = smoothstep(half_, half_ * 0.35, abs(at.y)) * smoothstep(-1.50, -1.0, at.x) * smoothstep(1.02, 0.72, at.x);
        if (r2.x > dense * 0.95) continue;
        float up = mix(0.35, 1.25, smoothstep(-0.3, 0.9, at.x)) - 7.0 * at.y + 0.5 * (r2.y - 0.5), len = 0.13 * (0.6 + 0.6 * r.x);
        vec2 d = normalize(vec2(-1.0, up)), a = vec2(at.x, at.y + arch), b = a + d * len * 0.5, e = a + len * normalize(vec2(-1.0, up * 0.35));
        acc = 1.0 - (1.0 - acc) * (1.0 - 0.9 * hair(w, a, b, e, 0.0050 + 0.0022 * r2.y, px));
    }
    return acc;
}

void main(){
    Cell P = cellAt(); vec2 q = P.q, best = P.best, cell = P.cell; float dn = P.dn, e = P.e;

    Eye E;
    E.id = hash1(cell * 3.7 + u_seed);
    vec4 hh = vec4(hash1(cell + 1.3), hash1(cell + 2.9), hash1(cell + 4.1), hash1(cell + 6.7));
    E.h = hh;
    float a = 0.415 * dn * (0.92 + 0.14 * hh.x), th = (hh.y - 0.5) * 0.24, ns = hh.z < 0.5 ? -1.0 : 1.0;
    mat2 rot = mat2(cos(th), sin(th), -sin(th), cos(th));
    vec2 w = rot * (q - best) / a; w.x *= ns;
    float eL = e / a, px = u_px / a;

    // where it looks: the shared point plus its own deviation (which a saccade throws again) and a
    // tremor, as far as an eye can turn
    vec2 devA = hash2(cell + 5.0 * floor(u_saccade - 1.0) + u_seed), devB = hash2(cell + 5.0 * floor(u_saccade) + u_seed);
    vec2 dev = (mix(devA, devB, u_settle) - 0.5) * 0.35;
    float tk = u_time * 1.7 + E.id * 20.0;
    vec2 jump = mix(rnd2(ivec2(int(floor(tk)), int(E.id * 9999.0))), rnd2(ivec2(int(floor(tk)) + 1, int(E.id * 9999.0))), smoothstep(0.94, 1.0, fract(tk)));
    dev += (jump - 0.5) * 0.045;
    vec3 g = normalize(vec3((u_gaze + dev - best * u_unit) * 0.7, u_depth));
    vec2 turn = g.xy / vec2(0.54, 0.36); float far = length(turn);
    g.xy *= far > 0.0 ? tanh(far) / far : 1.0; g.z = sqrt(max(0.0, 1.0 - dot(g.xy, g.xy)));
    g.xy = rot * g.xy; g.x *= ns;

    // the lids: how open this one is, and up and down with the gaze (the iris stays under the upper one)
    float gy = g.y * R;
    E.up = clamp(0.270 + 0.11 * hh.w + 0.82 * gy, 0.09, 0.70);
    E.lo = clamp(0.335 + 0.05 * hh.x - 0.45 * gy, 0.20, 0.56);
    E.crease = 0.150 + 0.15 * hash1(cell + 8.3); E.fold = 0.100 + 0.080 * hash1(cell + 9.7);
    E.age = pow(hash1(cell + 12.1), 1.3); E.bag = 0.35 + 0.85 * hash1(cell + 13.9);
    float period = 3.5 + 4.0 * hash1(cell + 11.0), ph = fract(u_time / period + E.id) * period;
    float own = smoothstep(0.0, 0.08, ph) * smoothstep(0.34, 0.11, ph);                      // shut in 80 ms, open in 230
    E.lid = clamp(max(own, u_blink), 0.0, 1.0);

    // how far to the edges of the lids (measured, not guessed: the corners are sharp)
    float dU = 9.0, dL = 9.0; vec2 pu = vec2(-1.0, cornerLine(-1.0)), pl = pu;
    for (int i = 1; i <= 18; i++){
        float x = -cos(PI * float(i) / 18.0); vec2 L = lidsAt(x, E), nu = vec2(x, L.x), nl = vec2(x, L.y);
        dU = min(dU, seg(w, pu, nu)); dL = min(dL, seg(w, pl, nl)); pu = nu; pl = nl;
    }
    vec2 lids = lidsAt(clamp(w.x, -1.0, 1.0), E);
    bool open = abs(w.x) < 1.0 && w.y < lids.x && w.y > lids.y;
    float side = w.y > 0.5 * (lids.x + lids.y) ? 1.0 : -1.0, edge = min(dU, dL);

    float height, what = 0.0, wet = 0.0, thin = 0.0; vec3 n = vec3(0.0, 0.0, 1.0), col, gloss = vec3(0.0);
    vec2 c = w - vec2(-0.04, -0.02); float rb = length(c);
    if (open){
        float zs = sqrt(max(R * R - rb * rb, 0.0));
        vec3 N = vec3(c, zs) / R; if (rb > R) N = normalize(vec3(c, 0.02));
        float ang = acos(clamp(dot(N, g), -1.0, 1.0));
        vec3 cc = g * CD * R; float zz = sq(CR * R) - dot(c - cc.xy, c - cc.xy);
        float zc = zz > 0.0 ? cc.z + sqrt(zz) : -9.0, on = smoothstep(-0.004, 0.016, zc - zs);
        what = 1.0; wet = 1.0; height = max(zs, zc);
        col = whiteColour(c, E.id, hh, ang) * mix(0.50, 1.0, smoothstep(0.15, 0.95, N.z));
        vec3 bump = vec3(gn(c * 13.0 + E.id * 9.0) - 0.5, gn(c * 13.0 + 50.0) - 0.5, 0.0) * 0.10
                  + vec3(gn(c * 37.0 + E.id * 9.0) - 0.5, gn(c * 37.0 + 50.0) - 0.5, 0.0) * 0.05;
        vec3 Nw = normalize(N + bump); n = N;
        gloss = mirrored(Nw, 0.10) * 0.8;
        if (on > 0.0){
            vec3 P = vec3(c, zc), Nc = normalize(P - cc);
            vec3 Rr = refract(vec3(0.0, 0.0, -1.0), Nc, 1.0 / 1.336);
            vec3 X = P + Rr * (0.862 * R - dot(P, g)) / min(dot(Rr, g), -1e-3);
            vec3 t1 = normalize(cross(vec3(0.0, 1.0, 0.0), g)), t2 = cross(g, t1);
            vec2 ip = vec2(dot(X, t1), dot(X, t2)); float rho = length(ip) / (sin(LIMB) * R);
            vec3 lw = vec3(KEY.xy, KEY.z); lw.xy = rot * lw.xy; lw.x *= ns;
            vec2 lxy = normalize(vec2(dot(lw, t1), dot(lw, t2)));
            vec3 ic = irisColour(rho > 1e-4 ? normalize(ip) : vec2(1.0, 0.0), rho, 0.20 + 0.40 * u_pupil, E.id, hh, lxy);
            float seen = smoothstep(LIMB + 0.045, LIMB - 0.050, ang);
            col = mix(col, ic, seen); n = normalize(mix(N, g, seen));
            if (seen > 0.5) what = 2.0;
            vec3 nf = Nc; nf.x *= ns; nf.xy = nf.xy * rot;
            gloss = mix(gloss, mirrored(normalize(nf), 0.012), on);
        }
        // towards the nose: the fold of the white, then the wet pink flesh of the corner
        float lump = fbm(w * 9.0 + E.id * 33.0), car = smoothstep(0.735, 0.80, w.x + 0.05 * (lump - 0.5));
        col = mix(col, vec3(0.50, 0.17, 0.14), 0.75 * smoothstep(0.62, 0.74, w.x + 0.03 * (lump - 0.5)));
        if (car > 0.0){
            vec3 nb = normalize(vec3((gn(w * 16.0 + E.id) - 0.5) * 1.1 + (w.x - 0.87) * 2.5, (gn(w * 16.0 + 60.0) - 0.5) * 1.1 + (w.y + 0.07) * 3.0, 1.0));
            col = mix(col, mix(vec3(0.52, 0.15, 0.12), vec3(0.62, 0.30, 0.24), lump), car);
            n = normalize(mix(n, nb, car)); what = car > 0.5 ? 1.0 : what;
            vec3 nf = nb; nf.x *= ns; nf.xy = nf.xy * rot; gloss = mix(gloss, mirrored(nf, 0.09), car);
            height = mix(height, max(height, 0.42) + 0.05 * (1.0 - sq((w.x - 0.88) / 0.12)), car);
        }
        // the outer corner turns away into the dark
        col *= mix(vec3(0.42, 0.24, 0.20), vec3(1.0), smoothstep(-1.0, -0.80, w.x));
        // the tear line: water heaped against the lower lid, so it faces up and finds the window
        float tear = smoothstep(0.034, 0.006, dL) * smoothstep(0.92, 0.7, abs(w.x));
        vec3 nt = normalize(vec3(n.x * 0.6 + 0.25 * (gn(vec2(w.x * 9.0, E.id * 30.0)) - 0.5), 0.10 + 1.0 * smoothstep(0.034, 0.0, dL), 0.9));
        nt.x *= ns; nt.xy = nt.xy * rot;
        gloss = mix(gloss, mirrored(nt, 0.10) * 0.9, 0.85 * tear);
        // the lid and its lashes stand in the way of the upper part of the room
        gloss *= smoothstep(0.0, 0.11, dU) * 0.92 + 0.08;
        col *= mix(vec3(0.42, 0.24, 0.21), vec3(1.0), smoothstep(0.0, 0.09, edge)) * (1.0 - 0.45 * exp(-dU / 0.10));               // light that went through the lids
    } else {
        float pit; height = skinH(w, E, dU, dL, side, px, pit);
        gloss = vec3(pit, smoothstep(0.25, 0.75, fbm(w * 1.9 + E.id * 45.0)), 0.0);          // skin mirrors no window: pits, and where it is oily
        // the lids' rim: rounded off, wet inside, wider on the lower lid (the upper one's faces down)
        float rim = side > 0.0 ? 0.020 : 0.056, k = clamp(edge / rim, 0.0, 1.0);
        float inn = smoothstep(rim * 1.25, rim * 0.75, edge) * smoothstep(1.04, 0.96, abs(w.x));
        height -= side > 0.0 ? 0.055 * exp(-edge / 0.022) : 0.060 * sq(1.0 - k) + 0.012 * exp(-sq((edge - rim) / 0.010));
        wet = inn;
        // the skin's colour: whose it is, blood where it is thin, blue-brown under the eye, spots
        float tone = u_variety * hash1(cell + 15.7);
        col = skinTone(tone);
        vec3 own_ = col;
        thin = exp(-edge / 0.20);
        col *= mix(vec3(1.0), vec3(1.02, 0.66, 0.62), 0.62 * thin);
        float under = exp(-sq((-(w.y - loAt(clamp(w.x, -1.0, 1.0), E)) - 0.24) / 0.17)) * smoothstep(1.25, 0.5, abs(w.x - 0.15));
        col *= mix(vec3(1.0), vec3(0.72, 0.60, 0.70), under * (0.20 + 0.65 * hh.y));
        float socket = smoothstep(0.05, 0.30, dU) * exp(-sq((w.y - upAt(clamp(w.x, -1.0, 1.0), E) - 0.22) / 0.20)) * step(0.0, side);
        col *= mix(vec3(1.0), vec3(0.88, 0.70, 0.66), 0.40 * socket * smoothstep(1.3, 0.8, abs(w.x)));
        float blotch = fbm(w * 2.6 + E.id * 60.0);
        col *= mix(vec3(0.99, 0.87, 0.85), vec3(1.03, 1.05, 1.05), smoothstep(0.30, 0.70, blotch));
        col *= 0.86 + 0.28 * gn(w * 21.0 + E.id * 17.0);
        col = mix(col, col * vec3(0.72, 0.80, 0.98), 0.35 * vein(w * vec2(1.5, 1.1) + E.id * 80.0, 0.018) * smoothstep(0.55, 0.2, dU) * (1.0 - tone));
        vec2 fr = cells(w * 7.0 + E.id * 25.0);
        col = mix(col, own_ * vec3(0.50, 0.36, 0.28), 0.55 * smoothstep(0.17, 0.08, fr.x) * smoothstep(0.62, 0.8, rnd(ivec2(floor(w * 7.0 + E.id * 25.0)) + 77)) * hh.w * (1.0 - tone));
        // the rim: pink and moist, with the pale dots of its glands
        vec3 pink = mix(vec3(0.60, 0.27, 0.22), own_ * vec3(1.0, 0.55, 0.50), 0.35 + 0.45 * tone);
        pink = mix(pink, vec3(0.66, 0.46, 0.36), 0.5 * smoothstep(0.35, 0.10, abs(fract(w.x * 13.0) - 0.5)) * exp(-sq((k - 0.72) / 0.14)));
        col = mix(col, side > 0.0 ? pink * 0.55 : pink, inn);
        // where the patches press together: red, and it closes
        col = mix(col, vec3(0.17, 0.035, 0.028), 0.88 * exp(-eL / 0.075));
    }
    // away from the eye the skin rounds off and goes down between its neighbours
    float sh = 1.0 - pow(1.0 - clamp(eL / 0.52, 0.0, 1.0), 2.5);
    float H = mix(-0.07, height * a, sh);
    if (!open){
        float cr = cells(vec2(eL * 9.0, dot(w, vec2(2.3, 1.7)) * 2.0) + E.id * 6.0).y;       // it creases as it goes
        H -= 0.006 * a * (1.0 - smoothstep(0.0, 0.25, cr)) * exp(-sq((eL - 0.16) / 0.13));
    }

    float lash = 0.0, shade = 0.0;
    if (edge < 0.62){
        lash = lashes(w, E, px, 0.0);
        vec2 off = vec2(0.075 * ns, -0.115); // where the window throws a lash's shadow
        shade = lashes(w - off, E, px, 0.020) * smoothstep(0.60, 0.25, edge);
    }
    if (!open && w.y > 0.45){
        float room_ = smoothstep(0.06, 0.26, eL);                 // it thins out where the patch folds away
        lash = max(lash, brow(w, E, px) * room_ * 0.92);
        shade = max(shade, brow(w - vec2(0.012 * ns, -0.018), E, px * 2.0) * room_ * 0.7);
    }
    n.x *= ns; n.xy = n.xy * rot;
    o_form = vec4(H, what, wet, a);
    o_normal = vec4(n, thin);
    o_colour = vec4(col, lash);
    o_gloss = vec4(gloss, shade);
}
"""

class EyesSystem:
    def __init__(self, width: int, height: int, rows: float = 5.0, seed: int = 0,
                 supersample: int = 2, depth: float = 0.9, variety: float = 0.45,
                 pores: float = 1.0, scatter: float = 1.0):
        self.W, self.H = int(width), int(height)
        self.depth, self.variety, self.pores, self.scatter = float(depth), float(variety), float(pores), float(scatter)
        self._wall = SkinWall(_FORM, width, height, rows=rows, seed=seed, supersample=supersample)

    def render(self, time: float, gaze=(0.0, 0.0), saccade: int = 0, pupil: float = 0.3,
               blink: float = 0.0, hue: float = 0.55, light: float = 1.0, settle: float = 1.0, view=None) -> np.ndarray:
        """One frame (uint8, H x W x 3). ``time`` drives the eyes' own blinks and tremor;
        ``settle`` 0..1 is how far the eyes have got to where the latest saccade sends them. ``view``: a camera
        (core/flight.py) that flies over the wall, its units the eyes' (one is about 1 across); without it the wall fills the picture."""
        if view is not None:                   # they look at the camera, and a snare throws the gaze off it
            unit = 2.0 / self._wall.rows
            gaze = (view.eye[0] * unit + 0.35 * gaze[0], view.eye[1] * unit + 0.35 * gaze[1])
        self._wall.view = view
        return self._wall.draw(
            u_light=float(light), u_time=float(time), u_gaze=(float(gaze[0]), float(gaze[1])), u_depth=self.depth,
            u_saccade=float(int(saccade)), u_settle=float(np.clip(settle, 0.0, 1.0)), u_pupil=float(np.clip(pupil, 0.0, 1.0)),
            u_blink=float(np.clip(blink, 0.0, 1.0)), u_hue=float(hue) % 1.0, u_variety=float(np.clip(self.variety, 0.0, 1.0)),
            u_pores=float(np.clip(self.pores, 0.0, 3.0)), u_scatter=float(np.clip(self.scatter, 0.0, 3.0)))
