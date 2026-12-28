// title: Doyle spiral: what each disc heard
// iChannel0: buffer_a

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= 64 || c.y >= 16) return;
    fragColor = iFrame < 1 ? vec4(0.0, 0.0, 0.0, -1.0) : texelFetch(iChannel0, c, 0);
    int block = c.y / 4;
    float k = floor(stepNow()), hit = floor(stepNow() + 0.5), fresh = iTimeDelta + 1e-4;
    if (block < 3 && c == cell(k, block)) {
        bool new_ = iFrame < 1 || texelFetch(iChannel0, cell(k, 1), 0).w != k;
        if (block == 0) {
            if (new_ || u_level1 > fragColor.y) fragColor.xy = vec2(u_note1, u_level1);
            if (new_ || u_level2 > fragColor.w) fragColor.zw = vec2(u_note2, u_level2);
        }
        if (block == 1) fragColor = vec4(u_chord, new_ ? u_play : max(u_play, fragColor.y), 0.0, k);
        if (block == 2 && (new_ || u_level3 > fragColor.y)) fragColor = vec4(u_note3, u_level3, 0.0, 0.0);
    }
    if (block == 3 && c == cell(hit, 3)) {
        int bits = fragColor.w == hit ? int(fragColor.x + 0.5) : 0;
        if (u_kick_t <= fresh) bits |= 1;
        if (u_snare_t <= fresh) bits |= 2;
        if (u_hat_t <= fresh) bits |= 4;
        if (u_crash_t <= fresh) bits |= 8;
        fragColor = vec4(float(bits), 0.0, 0.0, hit);
    }
}
