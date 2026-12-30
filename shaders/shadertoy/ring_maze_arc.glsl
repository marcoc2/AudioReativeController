// title: Ring maze (the labyrinth that opens at the cadence)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: a dive into a circular maze of gold walls round an eye, one door in each wall, whose
//        pupil holds the next maze, whose pupil holds the next (motif from Pai Lactobacillus's
//        EUCLID MOON, where the camera dives into a gold meander maze; written from scratch).
//        The camera crosses one maze per whole step of u_travel, so a knob that counts the
//        returns to the tonic (progress:) lands it in the next maze on each one. How far the
//        chord's root is from the key's tonic round the circle of fifths turns the walls apart:
//        on the tonic every door lines up and a straight way runs from the rim to the eye; a
//        fifth away it still winds in almost to the eye; further off it is blocked nearer and
//        nearer the rim. A dial round each maze marks the circle of fifths, the tonic at the
//        entrance and a bead on the chord. Before an arrival a light runs along the way of the
//        maze ahead, as far as that way is open.
//          u_travel   the dive: one maze deeper per whole step, the camera over the next maze's
//                     rim on each (progress: the returns to the tonic, so it lands on them);
//                     only the fraction shows, every maze being like the last
//          u_fifths   the chord's distance from the tonic round the circle of fifths, -6..6
//                     (chord: part: fifths): 0 lines the doors up; each step turns the walls
//                     further apart, the inner ones most
//          u_turn     the mazes' turn under the camera, in turns; it turns everything together,
//                     opening and closing nothing (0.5: the entrance on the far side)
//          u_light    0 -> 1: a light running along the way of the maze ahead (the one the
//                     camera lands in next), as far as that way is open (before: the tonic's
//                     arrival, so it gets to the eye on it)
//          u_arrive   pulse 1 -> 0: the way of the maze just landed in flares, and its eye if the
//                     way reaches it
//          u_kick     pulse 1 -> 0: the irises flash and a ring of light runs out from each eye
//          u_hue      the colour of the inlays, the irises and the bead, 0..1 round the wheel
//                     (harmony:)
//          u_tension  0..1: the meanders finer and denser (chord: part: tension)
//          u_skew     how far a wall turns past the one outside it per step of u_fifths, in
//                     turns (0.021: a fifth away is still almost open; larger closes sooner)
//          u_rings    walls in each maze, 3..10 (whole numbers)
//          u_spin     how far the camera circles round the eye while it crosses one maze, in
//                     turns

#include "fly.glsl"
uniform float u_travel = 0.0;
uniform float u_fifths = 0.0;
uniform float u_turn = 0.0;
uniform float u_light = 0.0;
uniform float u_arrive = 0.0;
uniform float u_kick = 0.0;
uniform float u_hue = 0.12;
uniform float u_tension = 0.0;
uniform float u_skew = 0.021;
uniform float u_rings = 7.0;
uniform float u_spin = 0.125;

const float TAU = 6.2831853;
// one maze in its own units: the dial from RIM out to EDGE, the walls from RIM in to EYE, the eye
// from EYE in to PUPIL, and in the pupil the next maze, Q times the size (its EDGE at PUPIL)
const float EDGE = 1.13;
const float RIM = 1.0;
const float EYE = 0.24;
const float PUPIL = 0.15;
const float Q = PUPIL / EDGE;
const float WALL = 0.5;       // a wall's share of its band; the channel inside it has the rest
const float TALL = 0.075;     // a wall's height over its radius
const float DOOR = 0.016;     // a door's half-width, in turns
const float PASS = 0.8;       // how many u_skew a door may sit off the one outside it and still be reached
const float BEAD = 0.03;      // the bead's radius
const vec3 GOLD = vec3(1.0, 0.56, 0.16);
// the camera, in the units of the maze it is crossing: over the dial, looking at the eye
const float CAM_R = 1.1;
const float CAM_Z = 1.5;
const float LENS = 1.6;       // focal length, in half the frame's short side
const int AA = 2;             // samples a pixel, each way

// set once a frame in mainImage
float n, stop, rStop, through, head, running, blocked, spinA, phase;
vec3 accent, glow;

vec3 hsv(float h, float s, float v) {
    vec3 k = fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0;
    return v * mix(vec3(1.0), clamp(abs(k - 3.0) - 1.0, 0.0, 1.0), s);
}

float wrap(float a) { return a - floor(a + 0.5); }      // turns, into -0.5..0.5

mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }

// where band x begins, from the rim (x = 0) in: each band EYE^(1/n) the size of the one outside
float band(float x) { return pow(EYE, x / n); }

// wall k's door, in turns (k = 0 the innermost): the outermost sits at u_turn and each wall
// inside it turns past its outer neighbour by u_fifths * u_skew * depth / (n - 1), so the
// inner walls turn most
float doorAt(float k) {
    float m = n - 1.0 - k;
    return u_turn + u_fifths * u_skew * m * (m + 1.0) / (2.0 * (n - 1.0));
}

// the innermost channel the light gets to from the rim: it passes wall k when that wall's door
// lies inside the chamber round the door outside it
float reach() {
    float s = n - 1.0;
    for (int i = 0; i < 10; i++) {
        float k = n - 2.0 - float(i);
        if (k < 0.0) break;
        if (abs(wrap(doorAt(k) - doorAt(k + 1.0))) > PASS * u_skew + 1e-5) break;
        s = k;
    }
    return s;
}

float segd(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0));
}

// a Greek key on a 5 x 4 lattice: a baseline and a hook rising from it and curling in
float meander(vec2 p) {
    float d = segd(p, vec2(-0.5, 0.5), vec2(5.5, 0.5));
    d = min(d, segd(p, vec2(0.5, 0.5), vec2(0.5, 3.5)));
    d = min(d, segd(p, vec2(0.5, 3.5), vec2(4.5, 3.5)));
    d = min(d, segd(p, vec2(4.5, 3.5), vec2(4.5, 1.5)));
    d = min(d, segd(p, vec2(4.5, 1.5), vec2(2.5, 1.5)));
    return min(d, segd(p, vec2(2.5, 1.5), vec2(2.5, 2.5)));
}

// a shape on the floor (d2: its signed distance there) raised to height h
float raise(float d2, float z, float h) {
    vec2 w = vec2(d2, z - h);
    return min(max(w.x, w.y), 0.0) + length(max(w, 0.0));
}

// one maze in its own units: the distance to its gold (walls, baffles, the eye's rim) or its
// bead (mat 1 gold, 2 the bead)
float maze(vec3 p, out float mat) {
    float r = max(length(p.xy), 1e-6);
    float a = atan(p.y, p.x) / TAU;
    float d = 1e9;
    mat = 1.0;
    float j = floor(n * log(r) / log(EYE));                 // the band, 0 the rim's
    float Hc = DOOR + PASS * u_skew;                        // a chamber's half-width round its door
    for (int i = -1; i <= 1; i++) {
        float b = j + float(i);
        if (b < 0.0 || b > n - 1.0) continue;
        float k = n - 1.0 - b;                              // counted from the eye
        float r1 = band(b), r0 = band(b + WALL), c0 = band(b + 1.0), h = TALL * r1;
        float door = doorAt(k);
        // its wall, with its door
        float dd = (DOOR - abs(wrap(a - door))) * TAU * r;
        d = min(d, raise(max(max(r0 - r, r - r1), dd), p.z, h));
        // the channel inside it: a baffle each side of the chamber round the door, and more
        // spread round the rest
        float M = 3.0 + k;
        float stepT = (1.0 - 2.0 * Hc) / M;
        float q = fract(a - door - Hc);                     // from the chamber's first baffle on
        float dq = q < 1.0 - 2.0 * Hc ? abs(q / stepT - floor(q / stepT + 0.5)) * stepT
                                      : min(q - (1.0 - 2.0 * Hc), 1.0 - q);
        d = min(d, raise(max(dq * TAU * r - 0.12 * (r1 - c0), max(c0 - r, r - r0)), p.z, 0.6 * h));
    }
    d = min(d, raise(abs(r - 0.97 * EYE) - 0.03 * EYE, p.z, 0.5 * TALL * EYE));   // the eye's rim
    // the bead, on the dial where the chord sits from the tonic
    float ba = TAU * (u_turn + u_fifths / 12.0);
    float bd = length(p - vec3(0.5 * (RIM + EDGE) * vec2(cos(ba), sin(ba)), BEAD)) - BEAD;
    if (bd < d) { d = bd; mat = 2.0; }
    return d;
}

// which maze a point is in (0 the one the camera is crossing, 1 the one in its pupil, -1 the
// one it came from), and the point in that maze's own units: maze L is maze 0 Q^L the size
// and turned L * u_spin
vec3 local(vec3 p, out float L) {
    float r = max(length(p.xy), 1e-9);
    L = clamp(floor(log(r / EDGE) / log(Q)), -3.0, 5.0);
    return vec3(rot(-L * spinA) * p.xy, p.z) / pow(Q, L);
}

// the whole dive: the floor and every maze near enough to see (mat 0 the floor)
float scene(vec3 p, out float mat, out float L) {
    vec3 lp = local(p, L);
    float s = pow(Q, L);
    float d = p.z;
    mat = 0.0;
    if (L > -3.0 && L < 4.0) {
        float m;
        float dm = maze(lp, m) * s;
        if (dm < d) { d = dm; mat = m; }
        // never step past the mazes either side, which maze() does not see: the next one in
        // stays inside its bead and under its rim wall, the one out begins at its eye's rim
        float rl = length(lp.xy);
        d = min(d, max(rl - Q * (0.5 * (RIM + EDGE) + BEAD), lp.z - Q * TALL) * s);
        d = min(d, (0.94 * EYE / Q - rl) * s);
    }
    return d;
}

vec3 normalAt(vec3 p, float e) {
    float m, l;
    vec2 k = vec2(1.0, -1.0);
    return normalize(k.xyy * scene(p + k.xyy * e, m, l) + k.yyx * scene(p + k.yyx * e, m, l)
                   + k.yxy * scene(p + k.yxy * e, m, l) + k.xxx * scene(p + k.xxx * e, m, l));
}

float shadow(vec3 p, vec3 l, float s) {
    float res = 1.0, t = 0.003 * s;
    for (int i = 0; i < 40; i++) {
        float m, L;
        float h = scene(p + l * t, m, L);
        res = min(res, 10.0 * h / t);
        t += clamp(h, 0.003 * s, 0.1 * s);
        if (res < 0.01 || t > 1.5 * s) break;
    }
    return clamp(res, 0.0, 1.0);
}

float occlusion(vec3 p, vec3 nrm, float s) {
    float o = 0.0, w = 1.0;
    for (int i = 1; i <= 5; i++) {
        float h = s * 0.012 * float(i);
        float m, L;
        o += w * (h - scene(p + nrm * h, m, L)) / s;
        w *= 0.7;
    }
    return clamp(1.0 - 12.0 * o, 0.0, 1.0);
}

// the way's light at radius r of maze L: faint at rest; in maze 1 (ahead) the running light,
// held at the first closed door; in maze 0 (just landed in) the arrival's flare
float wayAt(float r, float L) {
    float w = 0.02;
    if (abs(L - 1.0) < 0.5 && r >= 0.97 * head) {
        float x = n * log(r / head) / -log(EYE);           // bands out from the light's head
        w += running * (0.3 + 0.7 * exp(-3.0 * x) + 1.5 * blocked * exp(-x * x / 0.09));
    }
    if (abs(L) < 0.5) w += 0.8 * u_arrive;
    return w;
}

// the floor of maze L at (r, a) in its own units (fw: a pixel there): its colour, to be lit,
// and what glows
void floorAt(float r, float a, float L, float fw, out vec3 base, out vec3 emit) {
    base = vec3(0.004, 0.005, 0.011);                       // dark enamel
    emit = vec3(0.0);
    float way = wayAt(r, L);
    if (r > RIM) {
        // the dial: the circle of fifths inlaid in gold, the tonic's mark longer
        float u = fract(a - u_turn);
        float tick = abs(fract(u * 12.0 + 0.5) - 0.5) / 12.0 * TAU * r;
        bool tonic = abs(wrap(a - u_turn)) < 0.04;
        float dTick = max(tick - (tonic ? 0.012 : 0.005), abs(r - 0.5 * (RIM + EDGE)) - (tonic ? 0.05 : 0.025));
        float dRim = min(abs(r - RIM - 0.012), abs(r - EDGE + 0.012)) - 0.004;
        base = mix(base, GOLD * 0.6, smoothstep(fw, -fw, min(dTick, dRim)));
        emit += glow * way * step(abs(wrap(a - u_turn)), DOOR);           // the entrance
        float ba = TAU * (u_turn + u_fifths / 12.0);                     // the bead's glow
        emit += accent * 0.5 * exp(-length(r * vec2(cos(TAU * a), sin(TAU * a))
                                          - 0.5 * (RIM + EDGE) * vec2(cos(ba), sin(ba))) / 0.03);
    } else if (r > EYE) {
        float s = n * log(r) / log(EYE);
        float b = floor(s), g = fract(s);
        float k = n - 1.0 - b;
        float da = wrap(a - doorAt(k));
        float on = k >= stop - 0.5 ? 1.0 : 0.0;             // this stretch is on the way
        if (g < WALL) {
            emit += glow * way * on * step(abs(da), DOOR);  // under a wall only its door shows
        } else {
            // a channel: the meander, turning with the wall outside it, and the chamber round
            // that wall's door, lit when it is on the way
            float c0 = band(b + 1.0), r0 = band(b + WALL);
            float h = 0.8 * (r0 - c0);                       // a tile's height: 4 lattice units
            float tiles = max(3.0, floor(TAU * 0.5 * (c0 + r0) / (1.25 * h) * (1.0 + u_tension)));
            vec2 mp = vec2(fract(fract(a - doorAt(k)) * tiles) * 5.0, ((r - c0) / (r0 - c0) - 0.1) / 0.8 * 4.0);
            float lw = mix(0.24, 0.15, u_tension);
            float key = smoothstep(lw + 4.0 * fw / h, lw, meander(mp)) * step(0.0, mp.y) * step(mp.y, 4.0);
            emit += accent * 0.3 * key;
            if (abs(da) < DOOR + PASS * u_skew) emit += glow * way * on * (0.6 + 0.6 * key);
        }
    } else {
        // the eye: an iris round the pupil (the next maze), lit when the way gets to it
        float x = (r - PUPIL) / (EYE - PUPIL);
        vec3 iris = hsv(u_hue, 0.9, 0.5 + 0.5 * cos(a * TAU * 22.0)) * (0.1 + 0.9 * x * x);
        iris *= (1.0 + 1.5 * u_kick) * smoothstep(0.0, 0.1, x);         // dark at the pupil's edge
        emit += 0.12 * iris;
        float reached = abs(L - 1.0) < 0.5 ? running * smoothstep(EYE, 0.8 * EYE, head) : 0.0;
        float flare = abs(L) < 0.5 ? 1.6 * u_arrive : 0.0;
        emit += glow * through * (0.9 * reached + flare) * (0.4 + 0.6 * x);
    }
    // the kick's ring of light, running out from the eye
    float rk = mix(EYE, EDGE, 1.0 - u_kick);
    emit += accent * 0.8 * u_kick * exp(-pow((r - rk) / (0.03 * rk), 2.0));
}

// the mazes further from the one being crossed fade: the one it came from a little, the ones
// deep in the pupils into the dark
float dimOf(float L) {
    float x = L - phase;
    return smoothstep(-1.5, -0.4, x) * (1.0 - 0.9 * smoothstep(1.2, 2.8, x));
}

void floorOf(vec3 p, float fw, out vec3 base, out vec3 emit) {
    float L;
    vec3 lp = local(p, L);
    floorAt(length(lp.xy), atan(lp.y, lp.x) / TAU, L, fw / pow(Q, L), base, emit);
    emit *= dimOf(L);
}

vec3 sky(vec3 rd) {
    return vec3(0.001, 0.0015, 0.004) + GOLD * 0.006 * exp(-12.0 * max(rd.z, 0.0));
}

vec3 render(vec3 ro, vec3 rd, float sc, vec3 ldir, float pix) {
    float t = 0.0, mat = 0.0, L = 0.0;
    bool hit = false;
    for (int i = 0; i < 160; i++) {
        float d = scene(ro + rd * t, mat, L);
        if (d < 0.0004 * t) { hit = true; break; }
        t += 0.9 * d;
        if (t > 30.0 * sc) break;
    }
    if (!hit) return sky(rd);
    vec3 p = ro + rd * t;
    float sL = pow(Q, L);
    vec3 nrm = mat < 0.5 ? vec3(0.0, 0.0, 1.0) : normalAt(p, 0.0004 * t);
    float sh = shadow(p + nrm * 0.002 * sL, ldir, sL);
    float ao = occlusion(p, nrm, sL);
    float dif = clamp(dot(nrm, ldir), 0.0, 1.0);
    vec3 col;
    if (mat < 0.5) {
        vec3 base, emit;
        floorOf(p, t * pix / max(abs(rd.z), 0.12), base, emit);
        col = base * (0.15 + 0.9 * dif * sh) * ao + emit;
    } else if (mat < 1.5) {
        // gold: lit, and mirroring the dark above and the floor's lights below
        vec3 refl = reflect(rd, nrm);
        vec3 env = vec3(0.004, 0.005, 0.012) + vec3(1.0, 0.9, 0.75) * 1.4 * pow(clamp(dot(refl, ldir), 0.0, 1.0), 6.0) * sh;
        if (refl.z < -0.02) {
            vec3 base, emit;
            floorOf(p + refl * (-p.z / refl.z), 0.01 * sL, base, emit);
            env = base * 0.3 + emit;
        }
        float spec = pow(clamp(dot(refl, ldir), 0.0, 1.0), 40.0);
        float fres = pow(1.0 - clamp(dot(-rd, nrm), 0.0, 1.0), 5.0);
        col = GOLD * (0.02 + 0.22 * dif * sh) * ao + mix(GOLD, vec3(1.0), fres) * env
            + 1.5 * spec * sh * vec3(1.0, 0.85, 0.6);
        // an engraved line along the middle of a wall's top
        float Lg;
        vec3 lp = local(p, Lg);
        float r = length(lp.xy);
        float s = n * log(r) / log(EYE);
        float g = fract(s), k = n - 1.0 - floor(s);
        float off = abs(wrap(atan(lp.y, lp.x) / TAU - doorAt(k))) - DOOR;
        float line = abs(r - band(floor(s) + 0.5 * WALL)) - 0.004 * r;
        float fw = t * pix / sL;
        if (nrm.z > 0.8 && g < WALL && r > EYE && off * TAU * r > 0.01 * r)
            col *= 1.0 - 0.6 * smoothstep(fw, 0.0, line);
    } else {
        col = accent * (0.9 + 0.5 * dif) + 0.6 * pow(clamp(dot(reflect(rd, nrm), ldir), 0.0, 1.0), 30.0);
    }
    col *= mat < 0.5 ? 1.0 : dimOf(L);
    return mix(sky(rd), col, exp(-0.08 * t / sc));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    n = clamp(floor(u_rings + 0.5), 3.0, 10.0);
    stop = reach();
    through = stop < 0.5 ? 1.0 : 0.0;
    rStop = band(n - stop);                                 // the inner edge of the channel reached
    float front = exp(mix(log(0.5 * (RIM + EDGE)), log(PUPIL), clamp(u_light, 0.0, 1.0)));
    head = through > 0.5 ? max(front, PUPIL) : max(front, rStop);
    running = smoothstep(0.0, 0.05, u_light);
    blocked = (1.0 - through) * smoothstep(0.0, 0.5, n * log(rStop / front) / -log(EYE));   // pressing on a closed door
    accent = hsv(u_hue, 0.8, 1.0);
    glow = mix(vec3(1.0, 0.86, 0.55), accent, 0.25);
    spinA = TAU * u_spin;

    // the camera: Q^phase the size and phase * u_spin round, so at phase 1 it sees the next maze
    // just as it saw this one at 0
    phase = fract(u_travel);
    float sc = pow(Q, phase), az = spinA * phase;
    vec3 ro = sc * vec3(CAM_R * cos(az), CAM_R * sin(az), CAM_Z);
    vec3 at_ = vec3(0.0);
    if (flying()) { ro = sc * vec3(rot(az) * flyEye().xy, u_eye_z); at_ = sc * vec3(rot(az) * flyTo().xy, u_to_z); }      // in the maze's own size, turning with it
    vec3 ww = normalize(at_ - ro);
    vec3 uu = normalize(cross(ww, vec3(0.0, 0.0, 1.0)));
    vec3 vv = cross(uu, ww);
    vec3 ldir = normalize(vec3(rot(az) * vec2(0.6, 0.45), 0.8));   // from behind the camera, turning with it
    float unit = 0.5 * min(iResolution.x, iResolution.y);
    vec3 col = vec3(0.0);
    for (int sy = 0; sy < AA; sy++) {
        for (int sx = 0; sx < AA; sx++) {
            vec2 o = (vec2(float(sx), float(sy)) + 0.5) / float(AA) - 0.5;
            vec2 uv = (fragCoord + o - 0.5 * iResolution.xy) / unit;
            uv = flyUv(uv, LENS);
            col += render(ro, normalize(uv.x * uu + uv.y * vv + LENS * ww), sc, ldir, 1.0 / (unit * LENS));
        }
    }
    col /= float(AA * AA);
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(0.4545)), 1.0);
}
