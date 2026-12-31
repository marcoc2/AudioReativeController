// title: Bloom garden: what was played lately, a point for each moment, and the film
// iChannel0: buffer_a

const int KEYS = 27;
const vec4 FILM[KEYS] = vec4[KEYS](                                   // second, colour: out of the black into ivory, ice, cobalt; out of the
    vec4(0.0, 0.020, 0.020, 0.022), vec4(0.8, 0.14, 0.055, 0.030),    // black again through ember into cream, teal, navy; a dim one of old gold
    vec4(1.3, 0.50, 0.26, 0.110),   vec4(1.8, 0.92, 0.72, 0.450),
    vec4(2.4, 1.00, 0.95, 0.840),   vec4(3.0, 0.94, 0.98, 1.000),
    vec4(3.5, 0.45, 0.80, 0.950),   vec4(3.9, 0.10, 0.42, 0.660),
    vec4(4.3, 0.04, 0.12, 0.300),   vec4(4.8, 0.03, 0.02, 0.070),
    vec4(5.1, 0.22, 0.04, 0.040),   vec4(5.4, 0.75, 0.28, 0.120),
    vec4(5.7, 1.00, 0.72, 0.380),   vec4(6.0, 1.00, 0.93, 0.660),
    vec4(6.3, 0.55, 0.80, 0.680),   vec4(6.6, 0.10, 0.48, 0.580),
    vec4(7.0, 0.04, 0.15, 0.380),   vec4(7.5, 0.05, 0.04, 0.140),
    vec4(8.0, 0.03, 0.03, 0.035),   vec4(9.8, 0.04, 0.03, 0.030),
    vec4(10.6, 0.13, 0.05, 0.030),  vec4(11.4, 0.48, 0.29, 0.100),
    vec4(12.2, 0.82, 0.74, 0.520),  vec4(13.0, 0.50, 0.64, 0.720),
    vec4(13.7, 0.16, 0.20, 0.260),  vec4(14.4, 0.13, 0.11, 0.050),
    vec4(15.2, 0.03, 0.04, 0.045));

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= WIDE || c.y >= 3 * ROWS) return;
    int k = c.x + WIDE * (c.y % ROWS);
    if (c.y >= 2 * ROWS) {
        float t = float(k) / float(KEPT) * LAP;
        for (int i = 0; i < KEYS; i++) {
            vec4 a = FILM[i], b = i + 1 < KEYS ? FILM[i + 1] : FILM[0] + vec4(LAP, 0, 0, 0);
            if (t >= a.x && t < b.x) fragColor = vec4(mix(a.yzw, b.yzw, smoothstep(0.0, 1.0, (t - a.x) / (b.x - a.x))), 1.0);
        }
        return;
    }
    float now = floor(max(u_bar, 0.0) * SLOTS), kept = texelFetch(iChannel0, ivec2(c.x, c.y % ROWS), 0).w;
    float at = now - mod(now - float(k), float(KEPT));                // the last moment this point stands for
    if (iFrame > 0 && kept == at && at < now) { fragColor = texelFetch(iChannel0, c, 0); return; }
    bool past = at < now && iFrame < 1;                               // before it all began: the same chord and sounds, no hits
    fragColor = c.y >= ROWS ? vec4(u_level, u_play, u_low, 0.0)
        : vec4(u_chord, past ? 0.0 : exp(-max(u_kick_t, 0.0) / 0.16), past ? 0.0 : exp(-max(u_snare_t, 0.0) / 0.20), at);
}
