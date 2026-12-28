// Buffer A is the memory. Row 0: the last 128 strokes on the paint, one a texel: what it was (1 a drop, 2 a comb, 3 a
// needle, 4 a swirl), when (in bars), how many strokes came before it, the note of its ink
// (negative until the bass is heard). Row 1: how many strokes so
// far, the time and the drums' clocks of the frame before. Rows 2-5: the last 256 bundles poured, 64 a row:
// the voice's note and level, how loud the chord was, which bundle it is; rows 6-9: the chord then.
// Buffer B is the paint: its colour, and in alpha how thick it lies.

uniform float u_note1 = 60.0;
uniform float u_level1 = 0.7;
uniform float u_note2 = 37.0;
uniform float u_level2 = 0.7;
uniform float u_note3 = 49.0;
uniform float u_level3 = 0.0;
uniform float u_chord = 12848.0;
uniform float u_guitar = 0.6;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_bar = 2.0;
uniform float u_steps = 16.0;
uniform float u_clear = 4.0;
uniform float u_high = 0.0;

const float TAU = 6.2831853;
const int STROKES = 128;
const int POURED = 256;

float poured(float bar) { return max(bar, 0.0) * u_steps * 0.5; }      // a bundle of lines is two steps, an eighth note
ivec2 cell(float m, int row) { int k = int(mod(m, float(POURED))); return ivec2(k % 64, row + k / 64); }
float noteOf(float packed_, int k) {
    int v = int(packed_ + 0.5);
    return float(v % 128 + (k > 0 ? (v / 128) % 32 : 0) + (k > 1 ? (v / 4096) % 32 : 0));
}

const float TINES = 0.46;         // between two teeth of the comb
const float PULL = 0.42;          // how far a comb drags the paint
const float SCRATCH = 0.15;       // how far a needle does
const float DROP = 0.25;          // a drop's radius
float dent(float o, float wide) { return exp(-(sqrt(o * o + 1.4e-4) - 0.012) / wide); }   // how the paint follows a tooth: a cusp, a little blunt
float ease(float x) { x = clamp(x, 0.0, 1.0); return x * x * (3.0 - 2.0 * x); }
mat2 swaying() { float a = 0.10 * sin(max(u_bar, 0.0) * TAU / 8.0), co = cos(a), si = sin(a); return mat2(co, si, -si, co); }

// where the paint at p lay before all the strokes; w the note of the drop it is in (0: none), z how far out in it, light the tools
vec4 undo(vec2 p, out float light) {
    float n = texelFetch(iChannel2, ivec2(0, 1), 0).x, bar = max(u_bar, 0.0);
    light = 0.0;
    vec2 at = p;
    // the paint is combed straight at the end of every u_clear bars: a wide comb comes down the frame in the last half bar
    float clearing = u_clear > 0.5 ? floor((bar + 0.5) / u_clear) * u_clear : -1.0, down = (bar + 0.5 - clearing) * 2.0;
    float edge = 2.3 - 4.6 * down, gone = u_clear > 0.5 && clearing > 0.0 ? smoothstep(edge - 0.12, edge + 0.12, p.y) : 0.0;
    if (u_clear > 0.5 && clearing > 0.0 && down < 1.0) light += exp(-abs(p.y - edge) * 40.0) * 1.2;
    for (int i = 1; i <= STROKES; i++) {
        float id = n - float(i);
        if (id < 0.0) break;
        vec4 s = texelFetch(iChannel2, ivec2(int(mod(id, float(STROKES))), 0), 0);
        float age = bar - s.y, keep = 1.0;
        if (u_clear > 0.5 && s.y < clearing - 0.56) { if (down >= 1.0) break; keep = 1.0 - gone; }
        if (u_clear > 0.5 && s.y < clearing - 0.56 - u_clear) break;
        if (keep < 0.001) continue;
        float turn = (s.y + 0.5) / 4.0 * TAU, side = mod(s.z, 2.0) * 2.0 - 1.0;      // the hand goes round once in four bars
        vec2 dir = vec2(cos(turn), sin(turn)), across = vec2(-dir.y, dir.x);
        if (s.x < 1.5) {                                                             // a drop pushes the rest out
            vec2 mid = 0.16 * vec2(cos(s.z * 2.39996), sin(s.z * 2.39996)), v = p - mid;
            float grow = 1.0 - exp(-age * 26.0) * cos(age * 40.0), r2 = DROP * DROP * max(grow, 0.0) * keep, d2 = dot(v, v);
            if (d2 < r2) return vec4(p, sqrt(d2 / r2), abs(s.w));
            p = mid + v * sqrt(1.0 - r2 / d2);
        } else if (s.x < 2.5) {                                                      // a comb: teeth abreast, all the way across
            float front = -2.4 + 4.8 * ease(age / 0.20), o = mod(dot(p, across) + (0.25 + 0.25 * side) * TINES, TINES) - 0.5 * TINES;
            float along = dot(p, dir), behind = smoothstep(front + 0.05, front - 0.55, along);
            if (age < 0.20) light += 0.25 * exp(-abs(along - front) * 90.0) + 2.5 * exp(-(o * o + (along - front) * (along - front)) * 1800.0);
            p -= dir * PULL * keep * behind * (dent(o, 0.085) + exp(-(TINES - abs(o)) / 0.085));
        } else if (s.x < 3.5) {                                                      // a needle: one line
            float where_ = 2.0 * fract(s.z * 0.618034) - 1.0, o = dot(p, across) - where_ * 1.15;
            float front = -2.4 + 4.8 * ease(age / 0.14), along = dot(p, dir), behind = smoothstep(front + 0.05, front - 0.35, along);
            if (age < 0.16) light += 1.3 * exp(-abs(o) * 130.0) * exp(-max(front - along, 0.0) * 2.2) * step(along, front) + 2.0 * exp(-(o * o + (along - front) * (along - front)) * 1800.0);
            p -= dir * SCRATCH * keep * behind * dent(o, 0.055);
        } else {                                                                     // a swirl round the middle
            float a = 1.9 * side * keep * (1.0 - exp(-age * 5.0)) * exp(-dot(p, p) / 0.55), co = cos(a), si = sin(a);
            p = mat2(co, -si, si, co) * p;
        }
    }
    return vec4(p, 0.0, 0.0);
}
