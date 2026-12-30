// iChannel0: buffer_d
// The city itself, in linear light. A ray goes from column to column; in each one it meets the walls of the nested
// tubes in order (into the outer one, into the next, .. and out again), so every rim is an exact line.

uniform float u_chord = 12848.0;
uniform float u_chord1 = 12848.0;
uniform float u_chord_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_kick_t = 9.0;
uniform float u_snare_t = 9.0;
uniform float u_snare_t1 = 9.0;
uniform float u_snare_n = 3.0;
uniform float u_bar = 0.2;
uniform float u_bar_s = 1.9;
uniform float u_cut = 4.0;
uniform float u_from = 0.0;
uniform float u_melt = 1.0;
uniform float u_form = -1.0;
uniform float u_core = 0.6;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_high = 0.0;
#include "fly.glsl"
uniform float u_fine = 2.0;

const int K = 5;                                    // tubes in a column
const float FLOOR = -7.0, BALL = 4.4, ROOF = 10.5;
const int WIDE = 36;                                // columns round the tube; a multiple of 12, so the notes meet too
vec3 fold_;                                         // how far the roof is down, the ground rolled up, closed into a ball
vec2 look;                                          // the point of the city in the middle of the picture
vec3 chord_[3], chord0_[3], chord1_[3];             // the chord's colours: on their way, now, before
int notes_[3], notes1_[3];                          // of the chord now, and of the one before
float came;                                         // how far that one has given way to this
vec4 calm;                                          // relief, rings, voice: with some weight
float hatX;                                         // where across the city the last hat struck
vec3 burst_[2]; vec3 burstC[2]; float burstI[2];    // the columns that blaze: where, colour, how bright
ivec2 burstAt[2];

vec3 noteColour(int pc) { return hueOf(u_hue + mod(7.0 * (float(pc) - floor(u_key + 0.5)), 12.0) / 12.0); }

ivec2 idOf(ivec2 c) { return ivec2(wrap(c.x, WIDE), c.y); }

float relief(vec2 p) { return (0.9 * sin(p.x * 0.5235988 + 0.6) * sin(p.y * 0.42) + 0.7 * sin(p.x * 0.1745329 - p.y * 0.31 + 2.0)) * (0.45 + 1.05 * calm.x); }

struct Column { float h[K]; float top; float lit, wave, sung, hat; vec3 a, b, voice; int kind; };

Column columnAt(ivec2 c, vec2 m) {                  // the one with this name, standing here
    Column o;
    float r = hash3(c, 1.0), r2 = hash3(c, 2.0), r3 = hash3(c, 3.0);
    int pc = noteOfCell(c), which = -1, was = -1;
    for (int i = 0; i < 3; i++) { if (notes_[i] == pc) which = i; if (notes1_[i] == pc) was = i; }
    o.lit = mix(was >= 0 ? 1.0 : 0.0, which >= 0 ? 1.0 : 0.0, came); bool turned = u_chord_t > 0.22 * r3;       // each changes in its turn
    float bent = max(fold_.y, fold_.z), base = relief(m) + 1.5 * (r - 0.5) + 0.55 * o.lit;
    vec2 d = m - look; float ring = (length(d) - 3.5 * fold_.z - u_kick_t * 9.0 * (1.0 + 2.2 * fold_.z)) / (1.0 + 1.6 * fold_.z);      // in the ball what is in sight is further off
    base += min(0.10 * max(m.y - look.y - 2.0, 0.0), 1.2) * (1.0 - bent);                                             // the far ones stand taller
    o.wave = exp(-ring * ring * 0.6) * exp(-u_kick_t * 2.4); base += 1.1 * o.wave;
    // the voice's trail: in each row the column it reached as the row went by, further right the higher
    float ahead = m.y - look.y - HEAD; o.sung = 0.0; o.voice = vec3(0.0);
    if (ahead < 0.5 && ahead > -11.0) {
        vec4 v = texelFetch(iChannel0, ivec2(wrap(int(floor(m.y / 0.8660254 + 0.5)), ROWS), 0), 0);
        float off = abs(m.x - look.x - v.x);
        if (off <= 0.5) { o.sung = v.y * (0.35 + 0.65 * exp(ahead * 0.55)); o.voice = noteColour(int(v.z + 0.5)); base += 0.5 * o.sung; }
    }
    o.hat = exp(-pow((d.x - hatX * (1.0 + 0.8 * fold_.z)) * 0.9 / (1.0 + 0.8 * fold_.z), 2.0)) * exp(-u_hat_t * 11.0);
    o.kind = r2 < 0.50 ? 0 : (r2 < 0.80 ? 1 : 2);                                        // a well, a tower, a well with a spire
    o.top = -99.0;
    for (int k = 0; k < K; k++) {
        float f = float(k), h = base;
        if (o.kind == 0) h -= f * (0.16 + 0.34 * r3);
        else if (o.kind == 1) h += f * (0.10 + 0.32 * r3) - 0.5;
        else h += k < 2 ? -0.30 * f : (k == 2 ? -2.2 : -1.0 + 0.55 * (f - 2.0) + 0.8 * r3);
        h += (0.10 + 0.75 * calm.y) * (f + 1.0) / 5.0 * sin(iTime * 1.15 + f * 1.35 + r * 40.0);
        h *= 1.0 - 0.30 * bent;
        o.h[k] = h; o.top = max(o.top, h);
    }
    int i1 = int(r * 2.999), i2 = int(r3 * 2.999);
    if (!turned) which = was;
    if (which >= 0) i1 = which;
    o.a = turned ? chord0_[i1] : chord1_[i1]; o.b = turned ? chord0_[i2] : chord1_[i2];
    return o;
}

float line(float x, float w, float px) { float s = max(w, px * 0.75); x /= s; return exp(-x * x) * w / s; }

// a wall of tube k where the ray meets it: light in rgb, how much it hides in a
vec4 wall(ivec2 c, Column o, int k, vec3 q, vec2 m, vec3 n, vec3 d, float px) {
    float dz = o.h[k] - q.z;
    if (dz < 0.0) return vec4(0.0);
    float cosn = max(abs(dot(n, d)), 0.05), foot = px * sqrt(1.0 + d.z * d.z / (cosn * cosn));
    vec3 colour = (k & 1) == 0 ? o.a : o.b;
    float some = hash3(c, 70.0 + float(k)), me = mix(0.018 + 1.9 * pow(some, 9.0), 0.55 + 1.8 * some * some, o.lit), blaze = 0.0;
    me += 1.3 * o.wave + (0.25 + 1.6 * some) * exp(-u_crash_t * 1.5);
    colour = mix(colour, o.voice, min(o.sung * 1.6, 1.0)); me += 3.4 * o.sung;
    for (int i = 0; i < 2; i++) if (burstAt[i] == c) { blaze = burstI[i]; colour = mix(colour, burstC[i], min(blaze, 1.0)); }
    float outer = k == 0 ? 1.0 : 0.75;
    // the rim, and the thin rings under it, fewer and dimmer the further down
    float glow = 11.0 * line(dz - 0.009, 0.0080, foot) + 0.32 * exp(-dz * 24.0);
    float gap = 0.17 + 0.10 * hash3(c, 11.0 + float(k)), j = floor(dz / gap + 0.5);
    if (j > 0.5) glow += step(0.52, hash3(c, 20.0 + 7.0 * float(k) + j)) * (0.3 + 9.0 * pow(hash3(c, 50.0 + 3.0 * float(k) + j), 3.0)) * exp(-dz * 0.45) * line(dz - j * gap, 0.0065, foot);
    vec3 col = colour * glow * outer * (me + 2.2 * blaze);
    col += colour * ((exp(-dz * 5.0) * 0.14 + 0.006) * me + 0.40 * blaze * exp(-dz * 0.6) * (0.35 + 0.65 * abs(n.x * 0.8 + n.y * 0.4)));  // what the neon throws on its own wall
    // the wall: dark metal with small panes, some of them lighter
    vec2 g = vec2(dot(q.xy - m, vec2(-n.y, n.x)) * 11.0, q.z * 6.0), gi = floor(g), gf = abs(fract(g) - 0.5);
    float pane = hash3(ivec2(gi) + c * 37, float(k)), sharp = smoothstep(0.7, 0.2, foot * 8.0);
    float frame = mix(0.8, smoothstep(0.48, 0.42, max(gf.x, gf.y)), sharp);
    float grey = (0.004 + 0.040 * mix(0.35, pane * pane, sharp) * frame) * (0.45 + 0.55 * abs(n.x * 0.8 + n.y * 0.4));
    col += mix(colour, vec3(1.0), 0.12) * o.hat * step(0.72, pane) * frame * (0.25 + 0.75 * sharp) * 1.3 * exp(-dz * 0.4);    // a hat: panes light up
    vec3 light = vec3(0.55, 0.58, 0.70) * exp(-max(dz, 0.0) * 0.30);
    for (int i = 0; i < 2; i++) {
        vec3 w = burst_[i] - q; float r2 = dot(w, w);
        light += burstC[i] * burstI[i] * 420.0 / (0.6 + r2 * r2 * 0.30 + r2) * (0.35 + 0.65 * abs(dot(n, w)) / sqrt(r2 + 1e-3));
    }
    col += grey * light;
    float a = 0.62 + 0.24 * mix(0.6, frame, sharp);
    return vec4(col, a * smoothstep(0.0, 0.01 + foot, dz));
}

const vec2 N0 = vec2(1.0, 0.0), N1 = vec2(0.5, 0.8660254), N2 = vec2(-0.5, 0.8660254);

// Where in the city a point of the world is, and which way the ray goes there (city units a unit of the world).
// Every fold is flat ground at 0, so one runs into the next without a cut:
//   ball   the ground closes into a sphere, columns inwards, all of the far city drawn together at its pole (an inversion)
//   roll   it rolls up into a tube along the way (WIDE columns round, so it closes without a seam)
//   roof   the same city hangs upside down from above, and comes down
float roofIn, seam;
void fold(vec3 p, vec3 rd, out vec3 q, out vec3 d) {
    q = p; d = rd; roofIn = 0.0; seam = 1.0;
    if (fold_.z > 1e-3) {
        float two = 2.0 * BALL / fold_.z; vec3 u = p - vec3(0.0, 0.0, two); float r2 = max(dot(u, u), 1e-5), s = two * two / r2;
        q = vec3(0.0, 0.0, two) + u * s; q.z = -q.z;
        d = s * (rd - 2.0 * u * dot(u, rd) / r2); d.z = -d.z;
    }
    if (fold_.y > 1e-3) {
        float R = float(WIDE) / 6.2831853 / fold_.y, x = q.x, w = R - q.z, r = max(length(vec2(x, w)), 1e-4), th = atan(x, w);
        q.x = th * R; q.z = R - r;
        d = vec3((d.x * w + x * d.z) / (r * r) * R, d.y, (w * d.z - x * d.x) / r);
        seam = mix(smoothstep(0.02, 0.45, 3.14159 - abs(th)), 1.0, smoothstep(0.97, 1.0, fold_.y));
    }
    if (fold_.x > 1e-3) {
        float C = ROOF / fold_.x;
        if (q.z > 0.5 * C) { q.z = C - q.z; d.z = -d.z; roofIn = 1.0; }
    }
}

float erf_(float x) { return tanh(1.2 * x); }

vec3 trace(vec3 ro, vec3 rd, float px) {
    vec3 col = vec3(0.0), q, d;
    float keep = 1.0, t = 0.0, HI = 4.6, bent = max(fold_.y, fold_.z);
    bool flat_ = max(bent, fold_.x) < 1e-3;
    if (flat_ && ro.z > HI) { if (rd.z > -1e-3) return col; t = (HI - ro.z) / rd.z; }
    for (int i = 0; i < 260; i++) {
        if (t > 46.0 || keep < 0.015) break;
        fold(ro + rd * t, rd, q, d);
        float quick = length(d), foot = px * t * quick;
        if (q.z < FLOOR || (flat_ && q.z > HI && d.z > 0.0)) break;
        if (foot > 0.45) break;                                                                // columns finer than the picture
        q.xy += look;
        ivec2 c = cellAt(q.xy + d.xy / quick * 1e-3); vec2 m = centre(c);
        float h = 1e3, over = q.z - HI;
        vec3 v = vec3(dot(d.xy, N0), dot(d.xy, N1), dot(d.xy, N2)); v = mix(vec3(1e-5), v, step(1e-5, abs(v)));
        if (over <= 0.0) {
            vec2 o = q.xy - m; vec3 a = vec3(dot(o, N0), dot(o, N1), dot(o, N2)), e = (0.5 * sign(v) - a) / v;
            h = max(min(e.x, min(e.y, e.z)), 0.0) + 1.5e-3 / quick;
            if (bent > 1e-3) h = min(h, 0.40 / quick);
        } else h = (0.65 * over + 0.05) / quick;
        if (fold_.x > 1e-3) { float to = 0.5 * ROOF / fold_.x - q.z; if (d.z > 0.0 && d.z * h > to) h = max(to, 0.0) / d.z + 1e-3 / quick; }
        bool roof = roofIn > 0.5;
        // straight through this piece, as the ray runs in its middle
        fold(ro + rd * (t + 0.5 * h), rd, q, d); q.xy += look;
        if (fold_.y > 1e-3) { float round_ = float(WIDE) / fold_.y; q.x += round_ * floor((m.x - q.x) / round_ + 0.5); }      // over the seam
        if ((roofIn > 0.5) != roof) { t += h; continue; }
        quick = length(d);
        float fog = exp(-t * 0.085) * seam * smoothstep(0.45, 0.06, foot);
        if (over <= 0.0) {
            vec2 o = q.xy - m; float e0 = -0.5 * h, e1 = 0.5 * h;
            ivec2 id = idOf(roof ? c + ivec2(12, 12) : c);
            Column w = columnAt(id, m);
            if (min(q.z + d.z * e0, q.z + d.z * e1) < w.top) {
                vec3 a = vec3(dot(o, N0), dot(o, N1), dot(o, N2)), v = vec3(dot(d.xy, N0), dot(d.xy, N1), dot(d.xy, N2));
                v = mix(vec3(1e-5), v, step(1e-5, abs(v)));
                vec3 inv = 1.0 / v, mid = -a * inv, half_ = abs(inv), way = d / quick;
                float fine = px * t * quick;
                // into the tubes, then out of them
                for (int s = 0; s < 2 * K; s++) {
                    int k = s < K ? s : 2 * K - 1 - s; bool in_ = s < K;
                    float r = 0.462 * (1.0 - float(k) * 0.185);
                    vec3 lo = mid - r * half_, hi = mid + r * half_;
                    float tn = max(lo.x, max(lo.y, lo.z)), tf = min(hi.x, min(hi.y, hi.z));
                    if (tn >= tf) { if (in_) { s = 2 * K - 1 - s; } continue; }                // it misses this tube, and all inside it
                    float at = in_ ? tn : tf, th = (w.h[k] - q.z) / d.z;
                    // the rim's own breadth, seen from above
                    if (th > e0 && th <= e1 && th > tn && th < tf) {
                        vec2 e = o + d.xy * th; vec3 ab = abs(vec3(dot(e, N0), dot(e, N1), dot(e, N2)));
                        bool first = 2.0 * th < tn + tf;
                        if (max(ab.x, max(ab.y, ab.z)) > r - 0.017 && first == in_) {
                            vec4 l = wall(id, w, k, vec3(m + e, w.h[k] - 0.012), m, vec3(N0, 0.0), vec3(0.0, 0.0, 1.0), fine);
                            col += keep * l.rgb * 0.8 * fog; keep *= 0.35;
                        }
                    }
                    if (at > e0 && at <= e1) {
                        vec3 f = in_ ? lo : hi; int ax = in_ ? (f.x >= max(f.y, f.z) ? 0 : (f.y >= f.z ? 1 : 2)) : (f.x <= min(f.y, f.z) ? 0 : (f.y <= f.z ? 1 : 2));
                        vec4 l = wall(id, w, k, q + d * at, m, vec3(ax == 0 ? N0 : (ax == 1 ? N1 : N2), 0.0), way, fine);
                        col += keep * l.rgb * fog; keep *= 1.0 - l.a;
                    }
                }
            }
        }
        // the air round a blazing column
        for (int b = 0; b < 2; b++) if (burstI[b] > 0.01 && !roof) {
            vec3 w = burst_[b] - q, way = d / quick; float along = dot(w, way), l = 0.5 * h * quick; vec3 off = w - way * along;
            col += keep * fog * burstC[b] * burstI[b] * (0.95 * exp(-dot(off, off) * 3.0) * (erf_((l - along) * 1.73) + erf_((l + along) * 1.73))
                                                       + 0.16 * exp(-dot(off, off) * 0.7) * (erf_((l - along) * 0.84) + erf_((l + along) * 0.84)));
        }
        t += h;
    }
    if (fold_.z > 1e-3) {                                                                      // the ball's pole: all of the far city in one point, a sun
        vec3 to = normalize(vec3(0.0, 0.0, 2.0 * BALL / fold_.z) - ro); float off = acos(clamp(dot(to, rd), -1.0, 1.0));
        vec2 e = vec2(dot(rd, normalize(cross(to, vec3(1.0, 0.0, 0.0)))), dot(rd, normalize(cross(to, vec3(0.0, 1.0, 0.0))))); float a = atan(e.y, e.x);
        float rays = 0.55 + 0.45 * sin(a * 6.0 + 0.7 * iTime) * sin(a * 10.0 - 0.45 * iTime);
        vec3 sun = mix(chord_[0], chord_[1], 0.5 + 0.5 * sin(a * 3.0 + 0.3 * iTime));
        col += smoothstep(0.35, 1.0, fold_.z) * (u_core * (0.35 + 0.65 * calm.z)) * (sun * (1.6 * exp(-off * off * 160.0) + 0.75 * rays * exp(-off * 6.5) + 0.10 * exp(-off * 2.0)) + 5.0 * exp(-off * off * 900.0));
    }
    return col;
}

vec4 formOf(float n) { n = mod(n, 4.0); return vec4(float(n < 0.5), float(n > 0.5 && n < 1.5), float(n > 1.5 && n < 2.5), float(n > 2.5)); }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    came = smoothstep(0.0, 0.30, u_chord_t); calm = texelFetch(iChannel0, ivec2(ROWS, 0), 0);
    for (int k = 0; k < 2; k++) {
        int v = int((k == 0 ? u_chord1 : u_chord) + 0.5); if (v <= 0) v = int(u_chord + 0.5);
        int s1 = (v / 128) % 32, s2 = (v / 4096) % 32, n0 = v % 128;
        ivec3 n = ivec3(n0 % 12, (n0 + s1) % 12, (n0 + s1 + s2) % 12);
        for (int i = 0; i < 3; i++) if (k == 0) { notes1_[i] = n[i]; chord1_[i] = noteColour(n[i]); } else { notes_[i] = n[i]; chord0_[i] = noteColour(n[i]); chord_[i] = mix(chord1_[i], chord0_[i], came); }
    }
    hatX = 9.0 * (fract(u_bar - u_from - u_hat_t / u_bar_s + 0.02) - 0.5);
    // the world's shape: a phrase each, melting from the one before
    float n = floor((u_bar - u_from) / max(u_cut, 0.01) + 1e-4), into = u_bar - u_from - n * u_cut, m = smoothstep(0.0, 1.0, into / max(u_melt, 0.01));
    vec4 form = u_form >= 0.0 ? mix(formOf(floor(u_form)), formOf(floor(u_form) + 1.0), fract(u_form)) : mix(formOf(n - 1.0), formOf(n), n < 0.5 ? 1.0 : m);
    fold_ = form.yzw;
    look = travel(u_bar);
    for (int i = 0; i < 2; i++) {
        float n = u_snare_n - float(i), since = i == 0 ? u_snare_t : u_snare_t1; ivec2 key = ivec2(int(n), 5);
        // it stays where it blazed, ahead of where the camera was then
        vec2 near_ = travel(u_bar - since / u_bar_s) + vec2(3.0 * (hash3(key, 1.0) - 0.5), 1.0 + 2.5 * hash3(key, 2.0) + 2.5 * fold_.x + 3.0 * fold_.y) * (1.0 + 3.6 * fold_.z);
        ivec2 c = cellAt(near_); burstAt[i] = idOf(c); burstI[i] = n < 0.5 ? 0.0 : exp(-since * 4.5);
        Column w = columnAt(burstAt[i], centre(c)); burst_[i] = vec3(centre(c), w.h[0] - 0.2); burstC[i] = w.a;
    }
    float short_ = min(iResolution.x, iResolution.y); int aa = int(clamp(u_fine, 1.0, 3.0) + 0.5);
    // four cameras: over the ground; under the roof; in the tube; in the ball, looking up at its pole
    float roll = 0.30 + 0.16 * sin(u_bar * 0.52), sway = 0.06 * sin(u_bar * 0.39), turn = dot(form, vec4(roll, 0.6 * roll - 0.1, 0.10 * sin(u_bar * 0.6), roll));
    float pitch = dot(form, vec4(0.92, 0.28, 0.20, -0.85)) + sway;
    vec3 ro = form.x * vec3(5.3 * sin(roll) * cos(0.92 + sway), 1.0 - 5.3 * cos(roll) * cos(0.92 + sway), 5.3 * sin(0.92 + sway))
            + form.y * vec3(0.5, -2.0, 4.2) + form.z * vec3(0.6 * sin(u_bar * 0.7), -2.0, 4.9) + form.w * vec3(0.3, -0.6, 2.7);
    vec3 f = vec3(-sin(turn) * cos(pitch), cos(turn) * cos(pitch), -sin(pitch)), r = vec3(cos(turn), sin(turn), 0.0), u = cross(r, f);
    vec3 sum = vec3(0.0); float lens = 0.95, high = u_high;
    if (flying()) {                               // x right, y ahead, z up, from the point of the city it flies over
        ro = vec3(u_eye_x, u_eye_y, u_eye_z); f = normalize(vec3(u_to_x, u_to_y, u_to_z) - ro); lens = u_focal; high = 0.0;
        r = normalize(cross(f, vec3(0.0, 0.0, 1.0))); u = cross(r, f); vec3 r_ = r; r = cos(u_roll) * r - sin(u_roll) * u; u = sin(u_roll) * r_ + cos(u_roll) * u;
    }
    for (int i = 0; i < aa * aa; i++) {
        vec2 q = fragCoord + (vec2(float(i % aa), float(i / aa)) + 0.5) / float(aa) - 0.5;
        vec2 uv = (2.0 * q - iResolution.xy) / short_ - vec2(0.0, high);
        sum += min(trace(ro, normalize(f * lens + r * uv.x + u * uv.y), 2.0 / (short_ * lens * float(aa))), vec3(24.0));
    }
    fragColor = vec4(sum / float(aa * aa), 1.0);
}
