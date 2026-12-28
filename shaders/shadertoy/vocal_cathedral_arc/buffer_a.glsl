// title: The cathedral of the voice: what was sung and played
// iChannel0: buffer_a

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.x >= KEPT || c.y > 2) return;
    fragColor = iFrame < 1 ? vec4(-1.0) : texelFetch(iChannel0, c, 0);
    float now = nowAt(), k = floor(now), hit = floor(now + 0.15), fresh = iTimeDelta + 1e-4;
    if (c.y == 0 && c.x == column(k)) {
        if (fragColor.w != k || u_level > fragColor.z) fragColor = vec4(u_open, u_wide, u_level, k);
    }
    if (c.y == 1) {
        if (c.x == column(k)) fragColor.xy = vec2(u_chord, u_play);
        if (c.x == column(hit)) {
            if (u_kick_t <= fresh) fragColor.z = hit;
            if (u_snare_t <= fresh) fragColor.w = hit;
        }
    }
    if (c.y == 2 && c.x == column(hit) && u_hat_t <= fresh) fragColor.x = hit;
}
