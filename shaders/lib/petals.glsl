// The petals of the lotus: their colours, their outline and what fills them. The shader brings TAU.

vec3 hueOf(float h) {
    vec3 c = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return 0.02 + 0.98 * pow(c, vec3(1.35));
}

// half a petal's width at x, as an angle: the ring is closed up to its waist, then each runs to a point
float wide(float x, float half_) {
    float s = clamp((x - 0.50) / 0.50, 0.0, 1.7);                                     // past the tip it goes on, below nothing
    return half_ * 1.10 * (1.0 - s) * (1.0 + 0.95 * s - 0.62 * s * s);
}

float line(float d, float w, float f) { return smoothstep(w + f, max(w - f, 0.0), abs(d)); }

// what fills a petal. p: across and along it (its ring's radius is 1), d: how far inside its edge, u: 0 its rib .. 1
// its edge; f: a pixel. rgb: the light it adds, a: how much of the petal's own colour it hides
vec4 fill(float kind, vec2 p, float d, float u, float f, vec3 one, vec3 two) {
    vec3 col = vec3(0.0);
    float a = 0.0, soft = max(f, 0.004);
    if (kind < 0.5) {                                                       // petals in petals
        float in_ = d - 0.085, n = in_ / 0.040, k = floor(n), t = fract(n), on = smoothstep(-soft, soft, in_);
        float ridge = smoothstep(0.0, soft / 0.040 + 0.10, t) * (1.0 - 0.75 * t);
        float calm = smoothstep(0.018, 0.045, f);
        col = two * mix(ridge, 0.45, calm) * exp(-0.13 * k) * 1.05;
        a = on;
    } else if (kind < 1.5) {                                                // a bud of scales
        vec2 q = p - vec2(0.0, 0.50);
        float r = length(q), th = atan(q.x, q.y), size = 0.215 + 0.016 * abs(cos(th * 7.0));
        float g = log(max(r, 1e-3)) * 2.2, w = th / TAU * 14.0;
        float A = fract(w + g), B = fract(w - g), calm = smoothstep(0.010, 0.030, f);
        float facet = mix(0.18 + 0.95 * A * (1.0 - B) + 0.40 * smoothstep(0.85, 1.0, max(A, 1.0 - B)), 0.46, calm);
        float dome = sqrt(max(1.0 - r * r / (size * size), 0.0));
        col = mix(one * 0.55, two, smoothstep(0.03, 0.20, r)) * facet * (0.50 + 0.75 * dome);
        a = smoothstep(soft, -soft, r - size) * smoothstep(0.0, 0.04, d);
    } else if (kind < 2.5) {                                                // a tuft of blades
        vec2 q = p - vec2(0.0, 0.34);
        float r = length(q), th = atan(q.x, q.y), step_ = 0.235, body = 0.0, rib = 0.0, tone = 0.0;
        for (int i = 0; i < 2; i++) {
            float k = clamp(floor(th / step_ + (i == 0 ? 0.5 : 0.0)) + (i == 0 ? 0.0 : 0.5), -4.0, 4.0), at = th - k * step_;
            float len = 0.56 - 0.030 * k * k * (i == 0 ? 1.0 : 1.15) - (i == 0 ? 0.0 : 0.07), s = clamp(r / len, 0.0, 1.0);
            float half_ = 0.052 * pow(s, 0.65) * (1.0 - s) * 2.6, e = half_ - abs(at) * r, in_ = smoothstep(-soft, soft, e) * step(r, len);
            if (i == 0 || body < 0.5) {
                rib = mix(rib, line(at * r, 0.0025, soft), in_);
                tone = mix(tone, (0.22 + 0.95 * s) * (0.60 + 0.40 * smoothstep(0.0, 0.03, e)) * (i == 0 ? 1.0 : 0.62), in_);
                body = max(body, in_);
            }
        }
        col = two * tone + (two * 0.5 + 0.35) * rib * body * 0.45;
        a = body * smoothstep(0.004, 0.03, d);
    } else {                                                                // a smaller petal, lit from its root
        float in_ = d - 0.070, on = smoothstep(-soft, soft, in_);
        float veins = line(fract(u * 5.0 + 0.5) - 0.5, 0.06, soft * 9.0) * smoothstep(0.030, 0.008, f);
        col = two * (0.10 + 0.55 * smoothstep(0.95, 0.40, p.y)) + mix(one, two, 0.5) * veins * 0.55 + two * line(in_, 0.006, soft) * 0.9;
        a = on * 0.95;
    }
    return vec4(col, clamp(a, 0.0, 1.0));
}
