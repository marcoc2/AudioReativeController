"""Mouths: a Voronoi wall of singing mouths, the companion of ``eyes``. GPU (moderngl).

Built on ``core/skin`` (its skin, its light, its glow): every cell is a patch of somebody's
face with one mouth in it, seen from the front:

    lips        an upper lip with its bow and its middle pad, a fuller lower lip with two,
                rolling in towards the opening; creases that run across them and stretch flat
                as they open; dry outside, wet inside, the window mirrored in the wet
    teeth       incisors, canines, the ones behind them turning away along the arch; rounded,
                clear at the biting edge, yellower towards the scalloped gum; nobody's are
                quite straight. The upper row is fixed to the skull, the lower one rides the jaw
    inside      a tongue behind the lower teeth, gums, strands of saliva, the dark. All of it
                stands behind the lips, so it is the lips that shade it
    face        the two columns of the philtrum, the folds from the nose, the pits at the
                corners, the groove under the lower lip, the chin; stubble on some. The skin
                is pulled along when the jaw drops

Controls (all the mouths sing together, each a little differently):

    jaw         0..1 how far the jaw drops (voice level and F1, see ``core/voice``)
    spread      -1..1 round and pouting ("o", "u") .. wide ("i", "e") (F2)
    clench      0..1 lips pull back, teeth bared and shut (a hit)
    tremble     0..1 the lips quiver (a hit)
    tint        0..1 lip colour, rosy .. bruised (the chord)
    variety     0 everybody has the same light skin, 1 all the skins there are
    pores       how deep the skin's pores and tiny creases are (0 smooth, 1 as skin, 3 rough)
    scatter     how far light travels inside the skin (0 clay, 1 flesh, 3 wax)
    light       overall brightness
"""
from __future__ import annotations

import numpy as np

from core.skin import SkinWall

_FORM = """
uniform float u_jaw, u_spread, u_clench, u_tremble, u_tint;

// The mouth's own frame: x = +-1 at the corners of a relaxed mouth, y = 0 where the lips meet.
struct Mouth { float id, J, S, C, w, H, q, up, lo, age; vec4 h; };
float across(float x, Mouth M){ return clamp(abs(x) / M.w, 0.0, 1.0); }
float meet(float x, Mouth M){              // where the lips meet: a shallow bow, the corners up when it is wide
    float s = across(x, M);
    return 0.030 * exp(-sq(x / 0.16)) - 0.016 * exp(-sq((abs(x) - 0.42) / 0.22)) + (0.085 * M.S + 0.05 * M.C - 0.030 + 0.05 * (M.h.z - 0.5)) * s * s;
}
float shake(float x, Mouth M){ return M.q * sin(u_time * 70.0 + x * 9.0 + M.id * 20.0); }
float inUp(float x, Mouth M){              // the upper lip's edge at the opening
    float s = across(x, M), k = max(0.0, 1.0 - s * s);
    return meet(x, M) + (0.44 * M.H + 0.21 * M.C) * pow(k, mix(0.62, 0.42, max(-M.S, 0.0))) + 0.020 * shake(x, M) * k;
}
float inLo(float x, Mouth M){
    float s = across(x, M), k = max(0.0, 1.0 - s * s);
    return meet(x, M) - (0.70 * M.H + 0.19 * M.C) * pow(k, mix(0.56, 0.40, max(-M.S, 0.0))) - 0.015 * shake(x + 3.0, M) * k;
}
float outUp(float x, Mouth M){             // and at the skin: two peaks, a dip, then almost straight down to the corners
    float s = across(x, M), bow = pow(1.0 - s, 0.82) * (1.0 + 0.55 * s);
    bow += 0.13 * exp(-sq((abs(x) - 0.20) / 0.10)) - 0.30 * (0.5 + 0.8 * M.h.x) * exp(-sq(x / 0.105));
    return inUp(x, M) + M.up * bow;
}
float outLo(float x, Mouth M){
    float s = across(x, M);
    return inLo(x, M) - M.lo * pow(max(0.0, 1.0 - pow(s, 2.1)), 0.80);
}

// ---- the face round the mouth, in halves of its width; dV: how far from the lips' border
float faceH(vec2 v, vec2 t, Mouth M, float dV, float px, out float pit){
    float ax = abs(v.x), top = outUp(0.0, M), low = outLo(0.0, M);
    float h = 0.52 + 0.30 * exp(-dot(v * vec2(0.72, 0.85), v * vec2(0.72, 0.85)));          // the teeth push it forward
    h += 0.09 * (fbm(t * 0.7 + M.id * 31.0) - 0.5);
    // up there the nose begins: its tip, the wings, the nostrils under them
    float ny = v.y - 0.98 - 0.16 * M.h.y, wing = 0.40 + 0.10 * M.h.w;
    float up_ = max(ny - 0.34, 0.0), tipw = 0.37 - 0.16 * min(up_, 0.6);
    float nose = sqrt(max(0.0, 1.0 - sq(v.x / tipw) - sq(min(ny - 0.34, 0.0) / 0.38))), ala = sqrt(max(0.0, 1.0 - sq((ax - wing + 0.55 * max(ny - 0.22, 0.0)) / 0.19) - sq(min(ny - 0.22, 0.0) / 0.22))) * smoothstep(0.75, 0.2, ny);
    h = smax(h, 0.50 + smax(0.42 * nose, 0.27 * ala, 0.16), 0.13);
    h -= 0.24 * exp(-sq((ax - 0.215) / 0.095) - sq((ny - 0.045 - 0.25 * (ax - 0.2)) / 0.050));
    // the philtrum: two columns from the peaks of the bow, a groove between them
    float above = smoothstep(top - 0.10, top + 0.06, v.y) * smoothstep(1.35, 0.95, v.y), cx = 0.20 - 0.07 * smoothstep(top, 1.1, v.y);
    h += above * (0.036 * exp(-sq((ax - cx) / 0.095)) - 0.028 * exp(-sq(v.x / 0.13)));
    // a pale ridge runs along the lips' border
    h += 0.013 * exp(-sq((dV - 0.035) / 0.032));
    // the folds from the nose to past the corners; the cheek is higher beyond them
    float xf = M.w + 0.30 - 0.52 * (v.y - 0.02) + 0.13 * sq(v.y - 0.3), f = ax - xf, on = smoothstep(1.35, 0.6, v.y) * smoothstep(-0.55, 0.30, v.y);
    float deep = 0.30 + 0.80 * M.age + 0.55 * max(M.S, 0.0) + 0.50 * M.C;
    h += deep * on * (0.125 * smoothstep(-0.10, 0.34, f) * smoothstep(1.1, 0.45, f) - 0.022 * M.age * exp(-sq((f + 0.02) / 0.075)));
    // the corners: a pit, and the knot of muscle beside it
    vec2 c = vec2(ax - M.w, v.y - meet(M.w, M));
    h += 0.045 * exp(-dot(c - vec2(0.15, -0.02), c - vec2(0.15, -0.02)) / 0.016) - 0.075 * exp(-dot(c - vec2(0.035, 0.0), c - vec2(0.035, 0.0)) / 0.0035);
    float mar = c.x - 0.03 + 0.38 * (c.y + 0.10);                                              // the line that runs down from there
    h -= 0.030 * M.age * exp(-sq(mar / 0.035)) * smoothstep(-0.65, -0.15, c.y) * smoothstep(0.02, -0.08, c.y);
    // under the lower lip a groove, then the chin
    float under = low - v.y;
    h -= 0.125 * exp(-sq((under - 0.17) / 0.125)) * exp(-sq(v.x / 0.66));
    h += 0.170 * exp(-sq((under - 0.64) / 0.32)) * exp(-sq(v.x / 0.55));
    // creases: they stand on the lips like rays, more with age
    float rays = pow(ridge(gn(vec2(v.x * 9.0 / (1.0 + 0.5 * dV), dV * 1.6 + M.id * 40.0))), 5.0) * smoothstep(0.42, 0.06, dV) * smoothstep(0.0, 0.04, dV);
    h -= 0.024 * rays * (0.12 + M.age);
    vec2 bent = t * vec2(2.2, 4.4) + 0.9 * gn(t * 1.7 + M.id * 8.0);
    float lines = pow(ridge(gn(bent * 2.0 + M.id * 23.0)), 6.0);
    h -= 0.011 * lines * (0.15 + M.age);
    h += 0.82 * grain(t, vec2(17.0, 15.0), M.id, smoothstep(0.02, 0.30, dV), px, pit);
    return h;
}

// ---- a lip. s: 0 at the opening .. 1 at the skin; T: how thick it is there
float lipH(vec2 v, float s, float T, bool upper, Mouth M, float px, out float pit){
    float ax = abs(v.x), crown = upper ? 0.36 : 0.50;
    float inn = clamp(s / crown, 0.0, 1.0), roll = sqrt(max(0.0, 1.0 - sq(1.0 - inn)));     // round, and gone behind at the opening
    float body = roll * mix(1.0, upper ? 0.30 : 0.10, smoothstep(crown, 1.0, s));
    float pads = upper ? 1.0 + 0.22 * exp(-sq(v.x / 0.14)) - 0.08 * exp(-sq((ax - 0.30) / 0.12)) : 1.0 + 0.13 * exp(-sq((ax - 0.24) / 0.17)) - 0.07 * exp(-sq(v.x / 0.07));
    float h = (upper ? 0.60 : 0.66) * T * body * pads * (1.0 + 0.40 * max(-M.S, 0.0) - 0.25 * max(M.S, 0.0) - 0.3 * M.C);
    // the creases run from the opening to the skin, fanning out; an open or a wide mouth pulls them flat
    float x = v.x / M.w, slack = 1.0 - 0.45 * M.H - 0.30 * max(M.S, 0.0) + 0.5 * max(-M.S, 0.0);
    float fan = x * (1.0 - 0.16 * s) + 0.020 * (gn(vec2(x * 7.0, s * 1.5) + M.id * 9.0) - 0.5);
    float a = pow(ridge(gn(vec2(fan * 15.0 + M.id * 50.0, s * 0.9 + (upper ? 3.0 : 9.0)))), 5.0), b = pow(ridge(gn(vec2(fan * 34.0 + M.id * 20.0, s * 1.6 + (upper ? 3.0 : 9.0)))), 3.5);
    float where_ = smoothstep(0.02, 0.22, s) * smoothstep(1.05, 0.75, s);
    float cross_ = 1.0 - smoothstep(0.0, 0.30, cells(vec2(fan * 44.0, s * 9.0) + M.id * 7.0).y);
    h -= u_pores * slack * where_ * (0.020 * a + 0.009 * b * fine(34.0, px) + 0.0035 * cross_ * fine(40.0, px)) * mix(0.35, 1.0, smoothstep(0.12, 0.50, s));
    h += u_pores * 0.006 * (gn(v * 38.0 + M.id * 5.0) - 0.5) * fine(38.0, px);
    pit = clamp(u_pores * slack * where_ * (0.75 * a + 0.45 * b + 0.15 * cross_), 0.0, 1.0);
    return h;
}

// ---- a row of teeth. y0: the biting edge; dir +1 the upper row (its crowns go up), -1 the lower.
// what: 0 nothing there, 1 a tooth, 2 gum
struct Bite { float what, z; vec3 n, col; float soft; };
Bite teeth(vec2 v, float y0, float dir, Mouth M){
    Bite b = Bite(0.0, 0.0, vec3(0, 0, 1), vec3(0), 0.05);
    float ax = abs(v.x), sgn = v.x < 0.0 ? -1.0 : 1.0, id = M.id * 37.0 + dir * 5.0;
    float wd[6] = dir > 0.0 ? float[6](0.335, 0.265, 0.265, 0.185, 0.145, 0.10) : float[6](0.205, 0.225, 0.240, 0.200, 0.160, 0.12);
    float x0 = 0.0, x1 = 0.0; int k = 0;
    for (int i = 0; i < 6; i++){ x1 = x0 + wd[i]; k = i; if (ax < x1) break; x0 = x1; }
    float mess = 0.35 + 1.1 * M.h.w;                                       // how crooked this mouth's teeth are
    vec2 r = rnd2(ivec2(k * 2 + (sgn > 0.0 ? 1 : 0), int(id * 100.0) + 4000)), r2 = rnd2(ivec2(k * 2 + (sgn > 0.0 ? 1 : 0), int(id * 100.0) + 9000));
    float hw = 0.5 * (x1 - x0), u = (ax - x0 - hw) / hw, lean = (r.x - 0.5) * 0.09 * mess;
    float len = (dir > 0.0 ? (k == 0 ? 0.42 : k == 1 ? 0.37 : k == 2 ? 0.42 : 0.34) : 0.34) * (0.95 + 0.1 * r2.x);
    float at = (v.y - y0) * dir - 0.018 * (r.y - 0.5) * mess - (dir > 0.0 && k == 1 ? 0.016 : 0.0);   // up the crown
    u += lean * (at - 0.2) / hw;
    float point = k == 2 ? 0.045 * abs(u + 0.15) : k > 2 ? 0.020 * abs(u) : 0.006 * u * u;
    float edge = at - point - (k > 2 ? 0.012 : 0.0) - 0.040 * pow(abs(u), 8.0) - 0.004 * gn(vec2(v.x * 22.0, id));
    float gum = len - 0.075 * u * u * (dir > 0.0 ? 1.0 : 0.8) - 0.020 * smoothstep(0.6, 1.0, abs(u)) + 0.012 * (gn(vec2(v.x * 9.0, id)) - 0.5);     // scalloped, a point between each two
    if (edge < 0.0) return b;
    float arch = 0.62 * ax * ax;                                            // the row curves away
    vec3 turn = vec3(sgn * 1.05 * ax, 0.0, 1.0);
    float narrow = 0.995 - 0.13 * sq(clamp(at / len, 0.0, 1.2)), side = abs(u) / narrow;
    if (at < gum){
        if (side > 1.0){ b.what = 1.0; b.z = -0.17 - arch; b.n = normalize(turn); b.col = vec3(0.050, 0.018, 0.012); b.soft = 0.3; return b; }     // between two
        float along = clamp(at / len, 0.0, 1.0), bulge = sqrt(1.0 - 0.80 * pow(side, 3.2));
        b.what = 1.0; b.z = -0.085 - arch + 0.085 * bulge * (0.72 + 0.28 * sin(PI * (0.15 + 0.75 * along))) + 0.030 * (r2.y - 0.5) * mess;
        vec3 n = turn + vec3(sgn * (0.75 * u * u * u + lean * 3.0 + 0.10 * u), dir * (0.75 * (along - 0.52) + 0.55 * smoothstep(0.10, 0.0, edge) * -1.0), 0.0);
        n.xy += 0.10 * (vec2(gn(vec2(v.x * 26.0, v.y * 7.0) + id), gn(v * 15.0 + id + 5.0)) - 0.5) + 0.05 * sin(vec2(u * 5.5, 0.0) + r.x * 6.0) * smoothstep(0.7, 0.1, along);
        b.n = normalize(n);
        float shade = 0.65 * M.h.x + 0.35 * r.y;
        vec3 body = mix(vec3(0.60, 0.520, 0.395), vec3(0.50, 0.375, 0.215), shade);
        body = mix(body, body * vec3(0.86, 0.70, 0.46), smoothstep(0.35, 1.0, along) * (0.45 + 0.4 * shade));
        if (k == 2) body *= vec3(0.93, 0.87, 0.76);
        float clear_ = smoothstep(0.085, 0.012, edge + 0.018 * gn(vec2(v.x * 40.0, id)) * 1.5) * (k < 3 ? 1.0 : 0.3);
        body = mix(body, vec3(0.30, 0.315, 0.335), 0.62 * clear_);
        body = mix(body, vec3(0.70, 0.65, 0.55), (k < 3 ? 0.5 : 0.0) * smoothstep(0.012, 0.0, edge));
        body *= 0.93 + 0.12 * gn(vec2(v.x * 48.0, v.y * 5.0) + id);
        body = mix(body, vec3(0.27, 0.15, 0.07), 0.40 * M.h.w * smoothstep(0.55, 1.0, max(side, smoothstep(0.045, 0.0, gum - at))));
        b.col = body * mix(vec3(0.55, 0.36, 0.28), vec3(1.0), smoothstep(1.0, 0.86, side));
        b.soft = 0.035;
    } else {
        float over = at - gum;
        b.what = 2.0; b.z = -0.045 - arch + 0.030 * smoothstep(0.0, 0.05, over) - 0.045 * abs(u) * smoothstep(0.35, 0.0, over);
        vec2 st = vec2(gn(v * 34.0 + id), gn(v * 34.0 + id + 40.0)) - 0.5;
        b.n = normalize(turn + vec3(-sgn * 0.35 * u, -dir * 0.9 * smoothstep(0.07, 0.0, over), 0.0) + vec3(0.55 * st, 0.0));
        b.col = mix(vec3(0.50, 0.185, 0.165), vec3(0.40, 0.095, 0.085), smoothstep(0.03, 0.22, over)) * (0.85 + 0.3 * gn(v * 9.0 + id));
        b.col = mix(b.col, vec3(0.42, 0.06, 0.06), 0.5 * exp(-abs(gn(v * vec2(8.0, 5.0) + id) - 0.5) / 0.012));
        b.soft = 0.10;
    }
    return b;
}

// ---- stubble: short hairs, thick on the lip and the chin, thin on the cheek
float stubble(vec2 t, float amount, Mouth M, float dV, float px){
    vec2 g = vec2(31.0, 31.0), p = t * g; ivec2 c = ivec2(floor(p)); float acc = 0.0;
    float wx = abs(t.x) + 0.45 * (gn(t * 2.6 + M.id * 6.0) - 0.5), wy = t.y + 0.30 * (gn(t * 3.1 + M.id * 9.0) - 0.5);
    float where_ = max(smoothstep(0.05, 0.16, t.y) * smoothstep(1.15, 0.55, wx) * smoothstep(1.02, 0.70, wy), smoothstep(-0.10, -0.40, wy) * smoothstep(1.40, 0.6, wx));
    where_ = max(where_, 0.35 * smoothstep(1.7, 1.2, abs(t.x)) * smoothstep(0.75, 0.2, t.y)) * smoothstep(0.02, 0.09, dV);
    if (where_ * amount < 0.02) return 0.0;
    for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++){
        ivec2 k = c + ivec2(i, j); vec2 r = rnd2(k + ivec2(1300, int(M.id * 9999.0))), r2 = rnd2(k + ivec2(1700, int(M.id * 9999.0)));
        if (r2.x > where_ * amount) continue;
        vec2 a = (vec2(k) + r) / g, d = normalize(vec2(1.1 * a.x + 0.7 * (r2.y - 0.5), -1.0)); float len = 0.018 + 0.030 * r.y;
        acc = 1.0 - (1.0 - acc) * (1.0 - 0.85 * hair(t, a, a + 0.5 * len * d, a + len * (d + vec2(0.25 * (r.x - 0.5), 0.0)), 0.0036 + 0.0014 * r2.y, px));
    }
    return acc;
}

void main(){
    Cell P = cellAt(); vec2 q = P.q, cell = P.cell; float dn = P.dn, e = P.e;
    Mouth M;
    M.id = hash1(cell * 3.7 + u_seed);
    vec4 hh = vec4(hash1(cell + 1.3), hash1(cell + 2.9), hash1(cell + 4.1), hash1(cell + 6.7)); M.h = hh;
    float a = 0.365 * dn * (0.92 + 0.14 * hh.x), th = (hh.y - 0.5) * 0.18;
    mat2 rot = mat2(cos(th), sin(th), -sin(th), cos(th));
    vec2 v = rot * (q - P.best) / a; v.y -= 0.04;
    float eL = e / a, px = u_px / a;

    // each mouth sings the same line its own way: a little more or less open, wider or rounder
    float idle = 0.012 + 0.012 * sin(u_time * 1.7 + M.id * 6.28);
    M.J = clamp(u_jaw * (0.78 + 0.44 * hh.x) + idle, 0.0, 1.0);
    M.S = clamp(u_spread * (0.7 + 0.6 * hh.w), -1.0, 1.0);
    M.C = clamp(u_clench * (0.8 + 0.4 * hh.z), 0.0, 1.0);
    M.w = 0.97 + 0.15 * max(M.S, 0.0) - 0.30 * max(-M.S, 0.0) + 0.12 * (hh.z - 0.5) + 0.07 * M.C - 0.05 * M.J;
    M.H = M.J * (0.88 - 0.25 * max(M.S, 0.0));
    M.q = u_tremble * (0.6 + 0.8 * hh.y);
    M.age = pow(hash1(cell + 12.1), 1.3);
    float pout = 1.0 + 0.30 * max(-M.S, 0.0), thin_ = (1.06 - 0.20 * M.J - 0.28 * M.C - 0.12 * max(M.S, 0.0)) * (1.0 - 0.25 * M.age);
    M.up = (0.225 + 0.115 * hash1(cell + 8.3)) * pout * thin_; M.lo = (0.315 + 0.125 * hash1(cell + 9.7)) * pout * thin_;

    // how far to the opening and to the lips' border, measured
    float dI = 9.0, dU = 9.0, dL = 9.0; vec2 iu = vec2(-M.w, meet(-M.w, M)), il = iu, ou = iu, ol = iu;
    for (int i = 1; i <= 24; i++){
        float x = -M.w * cos(PI * float(i) / 24.0);
        vec2 nu = vec2(x, inUp(x, M)), nl = vec2(x, inLo(x, M)), mu = vec2(x, outUp(x, M)), ml = vec2(x, outLo(x, M));
        dI = min(dI, min(seg(v, iu, nu), seg(v, il, nl))); dU = min(dU, seg(v, ou, mu)); dL = min(dL, seg(v, ol, ml));
        iu = nu; il = nl; ou = mu; ol = ml;
    }
    float x = clamp(v.x, -M.w, M.w), yU = inUp(x, M), yL = inLo(x, M), oU = outUp(x, M), oL = outLo(x, M);
    bool in_ = abs(v.x) < M.w, inside = in_ && v.y < yU && v.y > yL, upper = v.y > 0.5 * (yU + yL);
    bool lip = in_ && !inside && v.y < oU && v.y > oL;
    float dV = min(dU, dL);

    // the skin is pulled along by the lips: its grain is looked up where it was at rest
    float fall = inLo(0.0, M) - meet(0.0, M), rise = inUp(0.0, M) - meet(0.0, M), free_ = smoothstep(0.0, 0.55, eL);
    vec2 t = v; t.x -= sign(v.x) * (M.w - 0.97) * 0.8 * free_ * smoothstep(0.0, 0.8, abs(v.x)) * exp(-sq(max(abs(v.x) - M.w, 0.0) / 0.55) - v.y * v.y);
    t.y -= free_ * (upper ? rise * exp(-sq(max(v.y - oU, 0.0) / 0.7)) : fall * exp(-sq(max(oL - v.y, 0.0) / 0.9)));

    float height, what = 0.0, wet = 0.0, thin = 0.0, lash = 0.0, shade = 0.0, pit = 0.0; vec3 n = vec3(0.0, 0.0, 1.0), col, gloss = vec3(0.0);
    float pit2, base = faceH(v, t, M, inside || lip ? 0.0 : dV, px, pit2);
    float front = 0.52 + 0.30 * exp(-dot(v * vec2(0.72, 0.85), v * vec2(0.72, 0.85)));                   // where the teeth stand
    float tone = u_variety * hash1(cell + 15.7);
    vec3 own_ = skinTone(tone);
    if (inside){
        // the dark at the back, then what stands in front of it
        what = 1.0; wet = 1.0; height = front - 0.9; col = vec3(0.30, 0.050, 0.040); n = normalize(vec3(-v.x * 0.8, 0.3, 1.0));
        float yT = -0.045 + 0.055 * v.x * v.x, yB = yT - 0.012 - 0.50 * M.J * (1.0 - M.C) + 0.03 * v.x * v.x;
        // the tongue lies behind the lower teeth, and comes up as the mouth shuts
        float tw = 0.70 * M.w, k = 1.0 - sq(v.x / tw), top = yB + (0.03 + 0.24 * M.J) * sqrt(max(k, 0.0)) + 0.012 * (gn(vec2(v.x * 5.0, M.id * 30.0)) - 0.5);
        if (k > 0.0 && v.y < top){
            float down = (top - v.y) / (0.10 + 0.24 * M.J), furrow = exp(-sq(v.x / 0.030)) * smoothstep(0.0, 0.5, down);
            vec2 bud = cells(v * vec2(30.0, 22.0) + M.id * 9.0);
            height = front - 0.36 - 0.35 * sq(v.x / tw) - 0.16 * exp(-down * 3.0) - 0.03 * furrow;
            vec2 bump = vec2(gn(v * 30.0 + M.id), gn(v * 30.0 + 60.0)) - 0.5;
            n = normalize(vec3(v.x * 1.1 / tw - sign(v.x) * 0.5 * furrow * smoothstep(0.0, 0.02, abs(v.x)) + 0.65 * bump.x, 1.25 * exp(-down * 2.2) + 0.12 + 0.65 * bump.y, 1.0));
            col = mix(vec3(0.46, 0.145, 0.130), vec3(0.56, 0.290, 0.250), smoothstep(0.35, 0.05, bud.x) * 0.55 + 0.25 * fbm(v * 5.0 + M.id * 4.0)) * (1.0 - 0.35 * furrow);
            vec3 nf = n; nf.xy = nf.xy * rot; gloss = mirrored(nf, 0.16) * 0.7;
        }
        Bite lo = teeth(v, yB, -1.0, M), up = teeth(v, yT, 1.0, M);
        if (lo.what > 0.0 && abs(v.x) < 1.0){ height = front - 0.050 + lo.z; col = lo.col; n = lo.n; vec3 nf = n; nf.xy = nf.xy * rot; gloss = mirrored(nf, lo.soft) * (lo.soft < 0.2 ? 0.95 : 0.1); }
        if (up.what > 0.0 && abs(v.x) < 1.1){ height = front - 0.010 + up.z; col = up.col; n = up.n; vec3 nf = n; nf.xy = nf.xy * rot; gloss = mirrored(nf, up.soft) * (up.soft < 0.2 ? 1.0 : 0.1); }
        // strands of saliva, stretched between the lips; they thin and snap as the jaw opens
        float span = max(yU - yL, 1e-3), y = clamp((v.y - yL) / span, 0.0, 1.0);
        for (int s = 0; s < 4; s++){
            float hs = hash1(vec2(float(s) + 0.5, M.id * 13.0)); if (hs < 0.30) continue;
            float side = hash1(vec2(float(s), M.id * 5.0)) - 0.5, xs = (0.52 + 0.30 * abs(side) * 2.0) * sign(side) * M.w;
            float cx = xs + 0.05 * sin(y * PI) * (hs - 0.6), wd = (0.0035 + 0.020 * pow(abs(y - 0.45) * 2.0, 3.0)) * smoothstep(0.75, 0.30, M.J) * smoothstep(0.02, 0.09, M.J), d = abs(v.x - cx);
            if (wd < 5e-4 || d > wd) continue;
            float f = (v.x - cx) / wd; vec3 ns = normalize(vec3(f * 1.4, (y - 0.5) * 0.3, 1.0)), nf = ns; nf.xy = nf.xy * rot;
            col = mix(col, vec3(0.42, 0.30, 0.27), 0.35); n = normalize(mix(n, ns, 0.6)); gloss += mirrored(nf, 0.05) * 2.2 + vec3(0.05) * (1.0 - f * f); height = max(height, front - 0.06);
        }
        gloss += col * vec3(0.52, 0.22, 0.18) * smoothstep(1.05, 0.45, abs(v.x) / M.w);
        // the lips and the cheeks take the room's light away; at the corners it is dark
        float open_ = smoothstep(0.0, 0.05, span);
        col *= mix(vec3(0.30, 0.13, 0.11), vec3(1.0), smoothstep(0.0, 0.10, yU - v.y) * smoothstep(0.0, 0.045, v.y - yL)) * mix(vec3(0.34, 0.17, 0.14), vec3(1.0), smoothstep(1.0, 0.70, abs(v.x) / M.w)) * open_;
        gloss *= smoothstep(0.0, 0.09, yU - v.y) * open_ * smoothstep(1.0, 0.75, abs(v.x) / M.w);
    } else if (lip){
        float T = upper ? oU - yU : yL - oL, dO = upper ? dU : dL, s = dI / max(dI + dO, 1e-4);
        height = mix(base, faceH(vec2(v.x, upper ? oU : oL), t, M, 0.0, px, pit2), 0.0) + lipH(v, s, T, upper, M, px, pit) - 0.030 * exp(-dI / 0.020);
        height -= 0.05 * smoothstep(0.80, 1.0, abs(v.x) / M.w);
        float inner = smoothstep(0.42, 0.10, s + 0.10 * (gn(v * vec2(14.0, 5.0) + M.id) - 0.5));
        vec3 rosy = mix(mix(vec3(0.350, 0.098, 0.088), vec3(0.390, 0.150, 0.128), hh.y), own_ * vec3(0.82, 0.46, 0.47), 0.25 + 0.60 * tone), bruised = mix(vec3(0.200, 0.058, 0.110), own_ * vec3(0.55, 0.32, 0.55), 0.35 * tone);
        col = mix(rosy, bruised, u_tint) * (0.78 + 0.44 * fbm(v * 4.5 + M.id * 3.0));
        col = mix(col, vec3(0.46, 0.070, 0.062) * mix(vec3(1.0), vec3(0.6, 0.6, 1.3), 0.7 * u_tint), 0.75 * inner);
        col *= 1.0 - vec3(0.10, 0.22, 0.22) * pit;
        col = mix(col, own_ * vec3(1.0, 0.72, 0.68), 0.75 * smoothstep(0.80, 1.04, s + 0.14 * (gn(v * vec2(20.0, 9.0) + M.id * 4.0) - 0.5)));     // no hard line where it turns to skin
        wet = mix(0.30, 1.0, inner) * smoothstep(1.0, 0.75, s); thin = 0.75;
        gloss = vec3(pit, 0.8, (0.75 + 0.9 * inner) * smoothstep(0.92, 0.55, s));
    } else {
        height = base; pit = pit2;
        // flushed round the lips, brown in the folds, uneven everywhere
        col = own_ * mix(vec3(1.0), vec3(1.04, 0.70, 0.66), 0.60 * exp(-dV / 0.16)); thin = 0.55 * exp(-dV / 0.15);
        col = mix(col, own_ * vec3(1.06, 1.02, 1.05), 0.22 * exp(-sq((dV - 0.036) / 0.024)));                       // the pale ridge
        float corner = length(vec2(abs(v.x) - M.w - 0.03, (v.y - meet(M.w, M)) * 1.3));
        col *= mix(vec3(1.0), vec3(0.72, 0.52, 0.50), exp(-corner / 0.09));
        col *= mix(vec3(0.99, 0.86, 0.84), vec3(1.03, 1.05, 1.05), smoothstep(0.30, 0.70, fbm(t * 2.2 + M.id * 60.0)));
        col *= 0.86 + 0.28 * gn(t * 21.0 + M.id * 17.0);
        vec2 fr = cells(t * 7.0 + M.id * 25.0);
        col = mix(col, own_ * vec3(0.50, 0.36, 0.28), 0.55 * smoothstep(0.17, 0.08, fr.x) * smoothstep(0.62, 0.8, rnd(ivec2(floor(t * 7.0 + M.id * 25.0)) + 77)) * hh.w * (1.0 - tone));
        gloss = vec3(pit, smoothstep(0.25, 0.75, fbm(t * 1.9 + M.id * 45.0)), 0.0);
        // a beard, on some: its shadow under the skin, then the hairs
        float beard = smoothstep(0.62, 0.70, rnd(ivec2(cell) + 190)) * (0.50 + 0.5 * rnd(ivec2(cell) + 230)), keep = smoothstep(0.05, 0.30, eL);
        if (beard > 0.0){
            float zone = max(smoothstep(0.02, 0.18, t.y) * smoothstep(1.25, 0.45, abs(t.x)) * smoothstep(1.10, 0.60, t.y), smoothstep(-0.10, -0.40, t.y) * smoothstep(1.4, 0.7, abs(t.x))) * smoothstep(0.0, 0.10, dV);
            col *= mix(vec3(1.0), vec3(0.66, 0.68, 0.76), 0.55 * beard * zone);
            lash = stubble(t, beard, M, dV, px) * keep;
            shade = stubble(t - vec2(0.010, -0.014), beard, M, dV, px * 1.5) * keep * 0.6;
        }
        col = mix(col, vec3(0.17, 0.035, 0.028), 0.88 * exp(-eL / 0.075));
    }
    // away from the mouth the skin rounds off and goes down between its neighbours
    float sh = 1.0 - pow(1.0 - clamp(eL / 0.52, 0.0, 1.0), 2.5), H = mix(-0.07, height * a, sh);
    if (!inside){
        float cr = cells(vec2(eL * 9.0, dot(v, vec2(2.3, 1.7)) * 2.0) + M.id * 6.0).y;
        H -= 0.006 * a * (1.0 - smoothstep(0.0, 0.25, cr)) * exp(-sq((eL - 0.16) / 0.13));
    }
    n.xy = n.xy * rot;
    o_form = vec4(H, what, wet, a);
    o_normal = vec4(n, thin);
    o_colour = vec4(col, lash);
    o_gloss = vec4(gloss, shade);
}
"""


class MouthsSystem:
    def __init__(self, width: int, height: int, rows: float = 5.0, seed: int = 0, supersample: int = 2,
                 variety: float = 0.45, pores: float = 1.0, scatter: float = 1.0):
        self.W, self.H = int(width), int(height)
        self.variety, self.pores, self.scatter = float(variety), float(pores), float(scatter)
        self._wall = SkinWall(_FORM, width, height, rows=rows, seed=seed, supersample=supersample)

    def render(self, time: float, jaw: float = 0.0, spread: float = 0.0, clench: float = 0.0,
               tremble: float = 0.0, tint: float = 0.0, light: float = 1.0) -> np.ndarray:
        """One frame (uint8, H x W x 3). ``time`` drives the idle breathing and the quiver."""
        return self._wall.draw(
            u_light=float(light), u_time=float(time), u_jaw=float(np.clip(jaw, 0.0, 1.0)),
            u_spread=float(np.clip(spread, -1.0, 1.0)), u_clench=float(np.clip(clench, 0.0, 1.0)),
            u_tremble=float(np.clip(tremble, 0.0, 1.0)), u_tint=float(np.clip(tint, 0.0, 1.0)),
            u_variety=float(np.clip(self.variety, 0.0, 1.0)), u_pores=float(np.clip(self.pores, 0.0, 3.0)),
            u_scatter=float(np.clip(self.scatter, 0.0, 3.0)))
