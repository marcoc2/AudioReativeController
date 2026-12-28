// title: Doyle spiral: the discs
// iChannel0: buffer_a

uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_high = 0.0;
uniform float u_kicks = 0.0;
uniform float u_kicks_next = 0.0;
uniform float u_snares = 0.0;
uniform float u_snares_next = 0.0;
uniform float u_hats = 0.0;
uniform float u_hats_next = 0.0;

const int AA = 2;
const float RIM = 0.83;           // how far from the middle the disc being played is

// a Doyle spiral of one arm, n discs a turn: each disc touches the ones before and after it and four of the turns
// inside and outside. For n = 5..32: how much larger the disc a turn later is (log), how far it is turned,
// and a disc's radius, as a part of its distance from the middle
const vec3 PACKED[28] = vec3[28](
    vec3(1.411247, 0.447943, 0.632986), vec3(1.114159, 0.405099, 0.534749), vec3(0.921879, 0.365201, 0.460960), vec3(0.786802, 0.330651, 0.404205),
    vec3(0.686536, 0.301228, 0.359464), vec3(0.609085, 0.276173, 0.323407), vec3(0.547422, 0.254718, 0.293787), vec3(0.497147, 0.236207, 0.269054),
    vec3(0.455363, 0.220110, 0.248108), vec3(0.420078, 0.206005, 0.230151), vec3(0.389883, 0.193557, 0.214594), vec3(0.363748, 0.182499, 0.200989),
    vec3(0.340903, 0.172615, 0.188994), vec3(0.320764, 0.163731, 0.178341), vec3(0.302875, 0.155706, 0.168818), vec3(0.286879, 0.148422, 0.160255),
    vec3(0.272491, 0.141782, 0.152514), vec3(0.259478, 0.135706, 0.145484), vec3(0.247653, 0.130125, 0.139071), vec3(0.236861, 0.124982, 0.133197),
    vec3(0.226970, 0.120227, 0.127798), vec3(0.217873, 0.115819, 0.122818), vec3(0.209478, 0.111721, 0.118210), vec3(0.201706, 0.107901, 0.113935),
    vec3(0.194491, 0.104333, 0.109958), vec3(0.187774, 0.100993, 0.106248), vec3(0.181506, 0.097858, 0.102780), vec3(0.175643, 0.094912, 0.099530)
);

vec3 hueOf(float h) {
    vec3 c = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return 0.02 + 0.98 * pow(c, vec3(1.4));
}
vec3 noteHue(float note) { return hueOf(u_hue + mod(7.0 * (floor(note + 0.5) - floor(u_key + 0.5)) + 1200.0, 12.0) / 12.0); }
float noteOf(float packed_, int k) {
    int v = int(packed_ + 0.5);
    return float(v % 128 + (k > 0 ? (v / 128) % 32 : 0) + (k > 1 ? (v / 4096) % 32 : 0));
}
bool has(int bits, int one) { return (bits & one) != 0; }

// the drums that will hit in step m, as far as they are known: this bar and the next
float bitAt(float bits, float k) { return mod(floor(bits / exp2(k) + 1e-4), 2.0); }
vec3 coming(float m, float now) {
    float n = stepsInBar(), ahead = floor(m / n) - floor(now / n), k = mod(m, n);
    if (ahead < -0.5 || ahead > 1.5) return vec3(0.0);
    return ahead < 0.5 ? vec3(bitAt(u_kicks, k), bitAt(u_snares, k), bitAt(u_hats, k)) : vec3(bitAt(u_kicks_next, k), bitAt(u_snares_next, k), bitAt(u_hats_next, k));
}

float band(float x, float a, float b, float f) { return smoothstep(a - f, a + f, x) * smoothstep(b + f, b - f, x); }

// disc m at q (its middle 0, its edge 1), seen with pixels f wide; out: the direction away from the picture's middle
vec4 disc(float m, vec2 q, float f, vec2 out_, float now) {
    float edge = smoothstep(1.0 + f, 1.0 - f, length(q));
    if (edge <= 0.0) return vec4(0.0);
    // a dome: what is higher on it stands further out
    float h = length(q);
    vec2 lean = out_ * 0.20;
    for (int i = 0; i < 4; i++) h = length(q - lean * (1.0 - h * h));
    h = min(h, 1.0);
    vec2 u = (q - lean * (1.0 - h * h)) / max(h, 1e-3);
    vec3 n = normalize(vec3(u * h * 0.95, sqrt(max(1.0 - 0.90 * h * h, 0.02))));
    vec4 notes = texelFetch(iChannel0, cell(m, 0), 0), chord = texelFetch(iChannel0, cell(m, 1), 0),
         third = texelFetch(iChannel0, cell(m, 2), 0), drum = texelFetch(iChannel0, cell(m, 3), 0);
    bool played = chord.w == m;
    int bits = drum.w == m ? int(drum.x + 0.5) : 0;
    float age = now - m, young = played ? exp(-0.55 * max(age, 0.0)) : 0.0;
    float shine = pow(max(dot(n, normalize(vec3(-0.45, 0.62, 0.72))), 0.0), 42.0), lit = 0.45 + 0.55 * max(dot(n, normalize(vec3(-0.35, 0.55, 0.75))), 0.0);
    vec3 col = vec3(0.012, 0.013, 0.020) + vec3(0.16, 0.18, 0.24) * pow(h, 7.0) * lit;                 // dark glass: not played yet
    float s = max(f, 0.012);
    // the drums that hit in it: they flash again, all of them, each time that drum does
    float kick = has(bits, 1) ? 1.0 : 0.0, snare = has(bits, 2) ? 1.0 : 0.0, hat = has(bits, 4) ? 1.0 : 0.0;
    float beat1 = exp(-6.5 * max(u_kick_t, 0.0)), beat2 = exp(-6.5 * max(u_snare_t, 0.0)), beat3 = exp(-11.0 * max(u_hat_t, 0.0));
    if (played) {
        float play = 0.22 + 0.95 * chord.y, on = chord.x > 0.5 ? 1.0 : 0.0;
        vec3 c0 = noteHue(noteOf(chord.x, 0)), c1 = noteHue(noteOf(chord.x, 1)), c2 = noteHue(noteOf(chord.x, 2));
        // the snare turns every other slice of the stripes round
        float slice = snare * smoothstep(-0.12, 0.12, sin(atan(u.x, u.y) * 8.0)), x = h;
        vec3 stripes = c0 * band(x, 0.72, 0.83, s) + c1 * band(x, 0.52, 0.62, s) + c2 * band(x, 0.33, 0.42, s);
        float gaps = band(x, 0.62, 0.72, s) + band(x, 0.42, 0.52, s) + band(x, 0.83, 0.88, s) + band(x, 0.24, 0.33, s);
        vec3 white = vec3(1.0, 0.98, 0.95);
        vec3 flat_ = stripes * play * on * (1.0 + 0.8 * young) + white * gaps * kick * (0.42 + 1.5 * beat1);
        vec3 turned = white * (1.0 - gaps) * step(0.24, x) * step(x, 0.88) * (0.50 + 1.5 * beat2) + stripes * 0.0;
        col = mix(col, vec3(0.012), 0.6) + mix(flat_, turned, slice) * lit;
        col += noteHue(notes.z) * smoothstep(0.05, 0.6, notes.w) * smoothstep(0.88 - s, 0.88 + s, x) * (0.95 + 0.9 * young);         // the bass: the rim
        // the lamp on top: the voice, or the third one when it rests
        bool other = third.y > 0.1 && notes.y < 0.15;
        float level = other ? third.y : smoothstep(0.05, 0.6, notes.y), top = smoothstep(0.24 + s, 0.24 - s, x);
        vec3 tone = noteHue(other ? third.x : notes.x);
        col = mix(col, vec3(0.02) + tone * level * 1.7 + white * level * smoothstep(0.17, 0.02, x) * 1.6, top);
        col += tone * level * (0.30 + 0.5 * young) * exp(-5.5 * x) * (1.0 - top);
        if (has(bits, 8)) col += c0 * exp(-2.0 * max(u_crash_t, 0.0)) * 1.5;
    }
    if (!played && m > now) {
        // dark glass: it mirrors the ones being played, and shows faintly what will hit in it
        vec3 c0 = noteHue(noteOf(u_chord, 0)), c1 = noteHue(noteOf(u_chord, 1)), next = coming(m, now);
        float near = exp(-0.055 * (m - now)), in_ = max(dot(u, -out_), 0.0);
        col += c0 * pow(in_, 3.0) * pow(h, 5.0) * (0.35 + 0.75 * u_play + 1.4 * beat1) * (0.35 + 0.65 * near);
        col += c1 * pow(max(dot(u, normalize(out_ + vec2(out_.y, -out_.x))), 0.0), 4.0) * pow(h, 9.0) * 0.30;
        float slice = next.y * smoothstep(-0.12, 0.12, sin(atan(u.x, u.y) * 8.0));
        float gaps = band(h, 0.62, 0.72, s) + band(h, 0.42, 0.52, s) + band(h, 0.24, 0.33, s), on = band(h, 0.24, 0.83, s);
        col += vec3(0.75, 0.82, 1.0) * mix(gaps * next.x, (1.0 - gaps) * on, slice) * lit * (0.05 + 0.13 * near);
        hat = 0.30 * next.z * (0.3 + 0.7 * near);
        beat3 = 0.0;
    }
    // hats: a ring of little lamps
    float a = atan(u.x, u.y) / TAU * 12.0, dot_ = length(vec2((fract(a) - 0.5) * TAU / 12.0 * h, h - 0.67)) - 0.042;
    col += vec3(1.0, 0.97, 0.90) * hat * smoothstep(s, -s, dot_) * (0.75 + 1.8 * beat3);
    col += vec3(1.0) * shine * (played ? 0.55 : 0.22) + vec3(0.8, 0.9, 1.0) * 0.05 * smoothstep(0.85, 0.99, h) * max(u.y, 0.0);
    return vec4(col, edge);
}

vec3 look(vec2 uv, float px) {
    float steps_ = stepsInBar(), now = stepNow(), a8 = now / steps_ * TAU / 8.0;
    vec3 k = PACKED[int(steps_) - 5];
    vec2 a = k.xy, b = vec2(k.x, k.y + TAU) / steps_;
    uv /= 1.0 + dot(uv, 0.10 * vec2(sin(a8), cos(a8)));                                               // it tilts a little, round and round
    float far = length(uv), punch = exp(-9.0 * max(u_kick_t, 0.0)) * smoothstep(0.0, 0.02, u_kick_t);
    far *= 1.0 - 0.045 * punch;
    float turn = TAU / steps_ - b.y;                                                                  // so the first beat is always on top
    vec2 w = vec2(log(max(far, 1e-4) / RIM) + now * b.x, atan(uv.x, uv.y) - now * turn);
    vec2 ij = vec2(w.x * b.y - w.y * b.x, a.x * w.y - a.y * w.x) / (a.x * b.y - a.y * b.x), base = floor(ij + 0.5);
    vec2 p = normalize(uv + 1e-6) * far;
    vec3 col = vec3(0.0), glow = vec3(0.0);
    float cover = 0.0;
    for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) {
        vec2 c = base + vec2(float(i), float(j)), at = c.x * a + c.y * b;
        float m = steps_ * c.x + c.y, dist = RIM * exp(at.x - now * b.x), th = at.y + now * turn;
        vec2 mid = dist * vec2(sin(th), cos(th));
        float age = now - m, pop = age >= 0.0 ? 1.0 + 0.22 * exp(-1.3 * age) * smoothstep(0.0, 0.4, age) : 1.0, r = k.z * dist * 0.985 * pop;
        vec2 q = (p - mid) / r;
        vec4 d = disc(m, q, px / r, normalize(mid), now);
        if (pop > 1.01) { col = mix(col, d.rgb, d.a); cover = max(cover, d.a); }                      // the one being played lies on top
        else { col = mix(col, d.rgb, d.a * (1.0 - cover)); }
        vec4 v = texelFetch(iChannel0, cell(m, 0), 0), ch = texelFetch(iChannel0, cell(m, 1), 0);
        if (ch.w == m) glow += noteHue(v.x) * v.y * (0.02 + 0.10 * exp(-0.4 * max(age, 0.0))) / (0.25 + dot(q, q));
    }
    col += glow;
    return mix(vec3(0.0), col, smoothstep(0.006, 0.05, far));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float half_ = 0.5 * min(iResolution.x, iResolution.y);
    vec3 col = vec3(0.0);
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        col += min(look((fragCoord + o - 0.5 * iResolution.xy) / half_ - vec2(0.0, u_high), 0.6 / half_), 3.0);
    }
    fragColor = vec4(col / float(AA * AA), 1.0);
}
