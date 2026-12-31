// title: Bloom garden: the flowers
// iChannel0: buffer_a

uniform float u_from = 64.0;
uniform float u_bars = 8.0;
uniform float u_span = 0.1;
uniform float u_form = 1.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 99.0;
uniform float u_size = 1.0;
uniform float u_zoom = 1.0;
uniform float u_rainbow = 1.0;
uniform float u_fine = 2.0;

const vec2 STEP = vec2(0.2222, 0.1676);                               // from flower to flower, in picture widths: rows half a step apart
const float LAP_UP = 0.054;                                           // the lower flower lies over the upper one, like scales
const float R1 = 0.1428, S1 = 0.3237, N1 = 6.0;                       // round each: rings of six small ones, each ring turned half a step
const float R2 = 0.358, S2 = 0.289, N2 = 8.0;                         // round each of those: rings of eight dots, in parts of its place's radius

vec2 cdiv(vec2 a, vec2 b) { return vec2(dot(a, b), a.y * b.x - a.x * b.y) / max(dot(b, b), 1e-20); }

struct Then { float hue, kick, snare, voice, play, low; };
float hueOf(float chord) {                                            // near chords on the circle of fifths, near colours
    float k = mod((mod(chord, 128.0) - u_key) * 7.0, 12.0);
    return u_span * (k > 6.0 ? k - 12.0 : k) / 6.0;
}
void moment(float at, out vec4 a, out vec4 b) {
    int x = int(mod(at, float(KEPT)));
    a = texelFetch(iChannel0, ivec2(x % WIDE, x / WIDE), 0); b = texelFetch(iChannel0, ivec2(x % WIDE, x / WIDE + ROWS), 0);
}
Then heard(float age) {                                               // what was played ``age`` bars ago
    float at = max(max(u_bar, 0.0) - age, 0.0) * SLOTS, k = floor(at), f = at - k;
    vec4 a0, b0, a1, b1; moment(k, a0, b0); moment(min(k + 1.0, floor(max(u_bar, 0.0) * SLOTS)), a1, b1);
    vec4 a = mix(a0, a1, f), b = mix(b0, b1, f);
    return Then(mix(hueOf(a0.x), hueOf(a1.x), f), a.y, a.z, b.x, b.y, b.z);
}
vec3 frameAt(float x) { int k = int(mod(x, float(KEPT))); return texelFetch(iChannel0, ivec2(k % WIDE, k / WIDE + 2 * ROWS), 0).rgb; }
vec3 film(float t) { float x = mod(t, LAP) / LAP * float(KEPT), k = floor(x); return mix(frameAt(k), frameAt(k + 1.0), x - k); }
vec3 turn(vec3 c, float a) {                                          // round the wheel, as light as before
    const vec3 g = vec3(0.57735); float s = sin(a), k = cos(a);
    return max(c * k + cross(g, c) * s + g * dot(g, c) * (1.0 - k), 0.0);
}

// how round (0) or drawn out into rays (1) the dots are, along two laps of the film
float form(float t) {
    float x = mod(t, 2.0 * LAP);
    return u_form * (0.38 * smoothstep(8.5, 11.0, x) + 0.17 * smoothstep(15.0, 19.0, x)) * (1.0 - smoothstep(29.5, 32.0, x));
}

struct Bloom { float ahead, dot_, web, spark; };
// the ring of dots round a middle; to: from the nearest dot, in the log
float dots(float row, float a, float thin, float fat, out vec2 to, out vec2 id, out float web) {
    float first = 9.0, second = 9.0, best = 0.0;
    for (int j = -1; j <= 2; j++) {
        float k = floor(row) + float(j), h = mod(k, 2.0) * 0.5;
        for (int m = 0; m < 2; m++) {
            float l = floor(a - h) + float(m) + h; vec2 v = vec2((row - k) * S2, (a - l) * TAU / N2);
            float d = length(v * vec2(1.0 / (1.0 + 2.2 * thin), 1.0 + 0.45 * thin)) / 0.26;
            best = max(best, exp(-d * d * 1.9 / (fat * fat)));
            if (d < first) { second = first; first = d; id = vec2(k, mod(l, N2)); to = v; } else second = min(second, d);
        }
    }
    web = exp(-pow((second - first) / mix(0.13, 0.075, clamp(thin * 1.6, 0.0, 1.0)), 2.0));
    return best;
}
Bloom bloom(vec2 z, float size, float thin, float fat) {              // z: the place seen from a small flower's middle, 1 = as far as the large one's
    float rho = max(length(z), 1e-5), row = log(rho / R2) / S2, th = atan(z.y, z.x), wide = rho * 0.26 * size;   // a dot's radius, in points
    Bloom o; vec2 to, id, to2, id2; float web2;
    o.ahead = clamp(-1.08 * log(rho / R2), -0.9, 2.3);
    float seen = smoothstep(0.7, 2.2, wide), rim = 1.0 - 0.5 * smoothstep(0.55, 0.80, rho);
    o.dot_ = mix(0.36, dots(row, th * N2 / TAU, thin, fat, to, id, o.web), seen * rim);
    o.web *= seen; o.spark = hash2(id + 7.0) * seen;
    float in_ = smoothstep(5.0, 13.0, wide) * (1.0 - 0.8 * min(thin, 1.0));
    if (in_ > 0.01) {                                                 // a large dot is a flower again
        vec2 w = exp(to.x) * vec2(cos(to.y), sin(to.y)) - vec2(1.0, 0.0); float s = max(length(w), 1e-4) / 0.72;
        float d = dots(log(s / R2) / S2, atan(w.y, w.x) * N2 / TAU, 0.0, fat, to2, id2, web2);
        o.ahead += in_ * 0.25 * clamp(-log(s / R2), -0.8, 1.2);
        o.dot_ = mix(o.dot_, 0.55 * o.dot_ + 0.45 * d, in_ * 0.8 * smoothstep(0.6, 1.8, s * 0.72 * 0.26 * size * rho));
    }
    return o;
}

vec3 flower(vec2 q, vec2 id, float side, float away) {                // q: seen from its middle
    float r = max(length(q), 1e-5), th = atan(q.y, q.x) - 0.25 * TAU, row = log(r / R1) / S1, a = th * N1 / TAU;
    vec2 near = vec2(9.0), at0 = vec2(1.0), at1 = at0; vec2 id0 = vec2(0.0), id1 = id0;
    for (int j = 0; j < 2; j++) for (int m = 0; m < 2; m++) {         // the two nearest small ones
        float k = min(floor(row), -1.0) + float(j), h = mod(k, 2.0) * 0.5, l = floor(a - h) + float(m) + h;   // none beyond the outer ring: it fans out
        float d = length(vec2((row - k) * S1, (a - l) * TAU / N1)); vec2 at = vec2(k, l);
        if (d < near.x) { near.y = near.x; near.x = d; at1 = at0; at0 = at; } else if (d < near.y) { near.y = d; at1 = at; }
    }
    float half_ = 0.5 - 0.5 * smoothstep(0.0, 0.10, near.y - near.x), age = u_memory * away;
    Then t = heard(age);
    float clock = (u_bar - age - u_from) * LAP / u_bars, thin = clamp(form(clock) + 0.18 * t.play * u_form, 0.0, 1.0);
    float fat = (0.66 + 0.34 * t.low + 0.22 * t.kick) * u_size;
    clock += clamp(0.58 * log(r / R1), -2.0, 0.3);                    // the large flower's middle comes last
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 2; i++) {
        float part = i == 0 ? 1.0 - half_ : half_; if (part < 0.01) continue;
        vec2 at = i == 0 ? at0 : at1; float rs = R1 * exp(at.x * S1), an = at.y * TAU / N1 + 0.25 * TAU;
        vec2 z = cdiv(q, rs * vec2(cos(an), sin(an))) - vec2(1.0, 0.0);
        Bloom b = bloom(z, rs * side, thin, fat);
        float lead = 0.78 + 0.45 * t.snare, x = clock + b.ahead * (1.0 + 0.35 * t.kick) + lead * (2.0 * b.dot_ - 0.60), bow = 0.11 * u_rainbow;
        vec3 c = vec3(film(x - bow).r, film(x).g, film(x + bow).b);
        float dark = 1.0 - smoothstep(0.05, 0.45, max(c.r, max(c.g, c.b)));
        // where it is dark, the seams between the dots still hold some light, each its own colour
        vec3 thread = mix(vec3(0.95, 0.62, 0.30), vec3(0.42, 0.80, 0.55), 0.5 + 0.5 * sin(3.6 * log(max(length(z), 1e-3)) + 1.3 * at.x));
        thread = mix(thread, vec3(0.30, 0.50, 0.95), smoothstep(0.55, 0.15, r / R1));
        c += thread * b.web * dark * (0.14 + 0.35 * t.play + 0.45 * thin);
        c *= 0.86 + 0.34 * t.voice + 0.45 * t.kick * b.dot_ + 0.40 * t.snare * b.dot_;
        c += vec3(1.0, 0.94, 0.86) * pow(b.dot_, 3.0) * step(0.80, fract(b.spark * 7.3 + 0.37 * at.x + 0.61 * at.y + 0.17 * id.x + 0.29 * id.y)) * step(0.01, b.spark) * exp(-u_hat_t / 0.09) * 0.5;
        sum += part * c;
    }
    return turn(sum, t.hue * 2.2);
}

vec3 draw(vec2 uv, float side) {
    vec2 p = 0.5 * uv / u_zoom; float scale = side * u_zoom;
    if (flying()) {
        vec3 f = normalize(flyTo() - flyEye()), r = normalize(cross(f, vec3(0, 1, 0))), u = cross(r, f);
        float c = cos(u_roll), s = sin(u_roll);
        vec3 rd = normalize(uv.x * (c * r - s * u) + uv.y * (s * r + c * u) + u_focal * f);
        if (rd.z > -0.02) return vec3(0.0);
        float far = -flyEye().z / rd.z; p = flyEye().xy + rd.xy * far; scale = 0.5 * side * u_focal / far;
    }
    float away = length(0.5 * uv), one = 9.0, two = 9.0; vec2 c0 = vec2(0.0), c1 = c0, k0 = floor(p / STEP);
    for (int j = -1; j <= 2; j++) for (int i = -1; i <= 2; i++) {     // whose scale this is, and whose is next
        vec2 k = k0 + vec2(i, j); if (mod(k.x + k.y, 2.0) > 0.5) continue;
        float d = length(p - k * STEP - vec2(0.0, LAP_UP));
        if (d < one) { two = one; c1 = c0; one = d; c0 = k; } else if (d < two) { two = d; c1 = k; }
    }
    float w = 0.5 - 0.5 * smoothstep(0.0, 0.022, two - one);
    vec3 col = flower(p - c0 * STEP, c0, scale, away);
    if (w > 0.01) col = mix(col, flower(p - c1 * STEP, c1, scale, away), w);
    if (u_crash_t < 6.0) {                                            // a crash: a front of light runs out through all the dots
        float front = u_crash_t * 1.1 - away;
        col += (col * 1.3 + 0.10) * exp(-pow(front / 0.12, 2.0)) * exp(-u_crash_t * 0.8);
    }
    return col;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y); int n = int(clamp(u_fine, 1.0, 4.0) + 0.5);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < n * n; i++) {
        vec2 at = fragCoord - 0.5 + (vec2(i % n, i / n) + 0.5) / float(n);
        sum += min(draw((2.0 * at - iResolution.xy) / side, side), vec3(3.0));
    }
    fragColor = vec4(sum / float(n * n), 1.0);
}
