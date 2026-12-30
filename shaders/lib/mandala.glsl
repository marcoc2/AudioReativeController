// Rings of the lotus's petals in lace, in the chord's colours. After petals.glsl; the shader brings u_key, u_hue, u_span and u_glow.

float noteOf(float packed_, int k) {
    int v = int(packed_ + 0.5);
    return float(v % 128 + (k > 0 ? (v / 128) % 32 : 0) + (k > 1 ? (v / 4096) % 32 : 0));
}
// a note's colour: as far from the tonic's as it is on the circle of fifths, within u_span of the wheel. second and third are
// the colours that go with it
vec3 noteHue(float note, float over) {
    float fifths = mod(7.0 * (floor(note + 0.5) - floor(u_key + 0.5)) + 1206.0, 12.0) - 6.0;
    float off = over + fifths / 12.0 * u_span;
    if (u_span < 0.9) off = clamp(off, -0.52 * u_span, 0.52 * u_span);
    return hueOf(u_hue + off);
}
float second() { return mix(-0.20, 0.36, smoothstep(0.4, 1.0, u_span)); }
float third() { return mix(0.17, 0.62, smoothstep(0.4, 1.0, u_span)); }

// one ring of n petals whose tips are at R, laid over what is seen so far; f: a pixel
void ring(vec2 q, float R, float n, float round_, float kind, vec3 edge, vec3 two, float f, float play, float flash, inout vec3 col, inout float shade) {
    float x = length(q) / R, half_ = 0.5 * TAU / n;
    if (x > 1.45 || shade < 0.01) return;
    f /= R;
    float ang = atan(q.x, q.y) + round_, across = ang - floor(ang / (2.0 * half_) + 0.5) * 2.0 * half_;
    float w = wide(x, half_), dw = (wide(x + 0.01, half_) - wide(x - 0.01, half_)) / 0.02;
    float d = (w - abs(across)) * x / sqrt(1.0 + x * x * dw * dw), u = clamp(abs(across) / max(w, 1e-3), 0.0, 1.0);
    vec3 neon = mix(edge, vec3(1.0, 0.97, 1.0), clamp(0.20 + 0.6 * flash, 0.0, 0.85)) * (1.25 + 0.7 * play + 1.5 * flash);
    if (d < 0.0) {
        float reach = smoothstep(1.45, 1.10, x);
        col += shade * edge * (0.22 + 0.6 * flash) * exp(d / 0.035) * (0.3 + u_glow) * reach;
        shade *= 1.0 - 0.6 * exp(d / 0.09) * reach;
    }
    float in_ = smoothstep(-f, f, d);
    if (in_ <= 0.0) return;
    float bulge = sqrt(max(1.0 - u * u, 0.0)), lit = 0.60 + 0.50 * bulge * smoothstep(1.05, 0.5, x);
    vec3 body = mix(vec3(0.010, 0.006, 0.030), edge * 0.16 + vec3(0.012, 0.004, 0.045), smoothstep(0.16, 0.0, d)) * (0.8 + 0.6 * lit);
    vec4 art = fill(kind, vec2(across * x, x), d, u, f, edge, two);
    body = mix(body, art.rgb * lit * (0.40 + play) * mix(0.62, 0.16, smoothstep(0.0, 0.9, u) * smoothstep(0.015, 0.004, f)), art.a);
    float lace = smoothstep(0.011, 0.004, f);
    for (int i = 0; i < 4 && lace > 0.0; i++) {
        float at = 0.075 + 0.038 * float(i), thin = i == 1 ? 0.0060 : 0.0022, dots = i % 2 == 1 ? smoothstep(0.40, 0.15, abs(fract(x * (44.0 - 6.0 * float(i))) - 0.5)) : 1.0;
        body = mix(body, mix(edge, two, float(i % 2)) * (0.75 + 0.5 * play + flash), line(d - at, thin, max(f, 0.0016)) * dots * lace * 0.85);
    }
    vec2 cell = vec2(u * 7.0, x * 30.0); cell.x += 0.5 * mod(floor(cell.y), 2.0);
    body += two * smoothstep(0.30, 0.10, length(fract(cell) - 0.5)) * step(0.235, d) * lace * 0.5;
    body += edge * (exp(-d / 0.020) * 0.5 + exp(-d / 0.075) * 0.09) * (0.35 + play) * (0.5 + u_glow);
    float bead = smoothstep(0.38, 0.12, abs(fract(x * 46.0) - 0.5)) * smoothstep(0.02, 0.008, f);           // the edge is a string of pearls
    body = mix(body, neon, line(d - 0.010, 0.0065, max(f, 0.0020)) * mix(1.0, 0.45 + 0.75 * bead, smoothstep(0.02, 0.008, f)));
    body = mix(body, neon * 0.7, line(d - 0.032, 0.0016, max(f, 0.0016)) * 0.8);
    col += shade * in_ * body;
    shade *= 1.0 - in_ * 0.97;
}
