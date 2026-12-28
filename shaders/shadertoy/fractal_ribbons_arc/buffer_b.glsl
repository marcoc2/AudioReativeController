// title: Fractal ribbons: the ribbons by age
// iChannel0: buffer_a

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= AGES || c.y >= RIBBONS) return;
    float m = floor(moment()) - float(c.x);
    vec4 notes = vec4(0.0), chord = vec4(0.0), turn = texelFetch(iChannel0, cell(m, 3), 0);
    float all_ = 0.0;                                                        // smoothed over a sixteenth, so the edges flow
    for (int i = 0; i <= 5; i++) {
        float w = exp(-float(i * i) / 7.0);
        notes += w * texelFetch(iChannel0, cell(m - float(i), 0), 0); chord += w * texelFetch(iChannel0, cell(m - float(i), 1), 0); all_ += w;
    }
    notes /= all_; chord /= all_;
    float kick = 0.0, snare = 0.0, hat = 0.0, crash = 0.0;
    for (int i = -4; i <= 4; i++) {
        if (c.x + i < 0) continue;
        vec4 d = texelFetch(iChannel0, cell(m - float(i), 2), 0);
        if (d.w != m - float(i)) continue;
        int bits = int(d.x + 0.5);
        float x = float(i * i);
        if ((bits & 1) != 0) kick = max(kick, exp(-x / 5.0));
        if ((bits & 2) != 0) snare = max(snare, exp(-x / 7.0));
        if ((bits & 4) != 0) hat = max(hat, exp(-x / 1.2));
        if ((bits & 8) != 0) crash = max(crash, exp(-x / 14.0));
    }
    float level = c.y == 0 ? smoothstep(0.03, 0.75, notes.y) : c.y == 1 ? smoothstep(0.03, 0.85, notes.w) : c.y == 2 ? chord.y : c.y == 3 ? chord.z : max(max(kick, 0.85 * snare), max(0.35 * hat, crash));
    float most = c.y == 0 ? 0.120 : c.y == 1 ? 0.140 : c.y == 2 ? 0.125 : c.y == 3 ? 0.130 : 0.115;
    float twist = c.y == 0 ? turn.x : c.y == 1 ? turn.y : c.y == 2 ? turn.z : c.y == 3 ? -turn.z * 0.75 : turn.w;
    fragColor = vec4(0.012 + most * level, twist, level, max(kick, crash));
}
