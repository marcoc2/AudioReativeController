// title: Star dive: what was played lately, a point for each moment
// iChannel0: buffer_a

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= WIDE || c.y > 2 * ROWS) return;
    float bar = max(u_bar, 0.0);
    vec4 last = iFrame > 0 ? texelFetch(iChannel0, ivec2(0, 2 * ROWS), 0) : vec4(bar, 0.0, 0.0, 0.0);
    float spin = last.y + clamp(bar - last.x, 0.0, 1.0) * (0.35 + 1.6 * u_play);           // the whirls go round as the guitar plays
    if (c.y == 2 * ROWS) { fragColor = vec4(bar, spin, 0.0, 0.0); return; }
    int k = c.x + WIDE * (c.y % ROWS);
    float now = floor(bar * SLOTS), kept = texelFetch(iChannel0, ivec2(c.x, c.y % ROWS), 0).w;
    float at = now - mod(now - float(k), float(KEPT));                // the last moment this point stands for
    if (iFrame > 0 && kept == at && at < now) { fragColor = texelFetch(iChannel0, c, 0); return; }
    // each snare turns every star by half a point, the inner ones first: here, how many half turns so far
    float turns = u_wave * (u_snare_n - 1.0 + smoothstep(0.0, 0.20, u_snare_t));
    fragColor = c.y >= ROWS ? vec4(u_level, u_play, u_low, exp(-max(u_kick_t, 0.0) / 0.16)) : vec4(u_chord, u_snare_n > 0.0 ? turns : 0.0, spin, at);
}
