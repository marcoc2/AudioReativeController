// title: Squiggles: what each creature sang
// iChannel0: buffer_a

float noteOf(int k) {                       // note k of the packed chord; one it has not repeats the last
    int v = int(u_chord + 0.5);
    return float(v % 128 + (k > 0 ? (v / 128) % 32 : 0) + (k > 1 ? (v / 4096) % 32 : 0));
}
float noteFor(int w) { return w == 0 ? u_note1 : w == 1 ? u_note2 : w == 2 ? u_note3 : noteOf(w - 3); }
float levelFor(int w) { return w == 0 ? u_level1 : w == 1 ? u_level2 : w == 2 ? u_level3 : u_chord < 0.5 ? 0.0 : u_play; }
float lowFor(int w) { return w == 0 ? u_low1 : w == 1 ? u_low2 : w == 2 ? u_low3 : 45.0; }

// a creature's colour and height, following its note
vec4 follow(int w) {
    vec4 was = texelFetch(iChannel0, ivec2(w, FOLLOW), 0);
    float n = noteFor(w), clock = mod(7.0 * (floor(n + 0.5) - floor(u_key + 0.5)) + 1200.0, 12.0);
    float up = max(n - lowFor(w), 0.0) / 12.0, lift = (w < 3 ? 2.6 : 1.7) * up / (1.0 + 0.6 * up) * smoothstep(0.04, 0.22, levelFor(w));
    vec4 to = vec4(hueOf(u_hue + clock / 12.0), lift);
    if (iFrame < 1) return to;
    vec4 is = mix(was, to, vec4(vec3(1.0 - exp(-18.0 * iTimeDelta)), 1.0 - exp(-10.0 * iTimeDelta)));
    is.w = was.w + clamp(is.w - was.w, -4.5 * iTimeDelta, 4.5 * iTimeDelta);     // a leap is a steep slope, not a wall
    return is;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord);
    fragColor = vec4(0.0);
    if (c.y == FOLLOW && c.x < CREATURES) { fragColor = follow(c.x); return; }
    if (c.y == FOLLOW + 1 && c.x < CREATURES) {                                 // awake: at once with a note, asleep over a second
        float was = iFrame < 1 ? 0.0 : texelFetch(iChannel0, c, 0).x, on = smoothstep(0.08, 0.2, levelFor(c.x));
        fragColor.x = on > was ? mix(was, on, 1.0 - exp(-20.0 * iTimeDelta)) : max(on, was - iTimeDelta * 0.8);
        return;
    }
    if (c.x >= 64 || c.y >= 40) return;
    int block = c.y / 4;
    float k = float(c.x + 64 * (c.y % 4)), now = momentNow(), i = now - mod(now - k, float(KEPT));      // the moment kept here
    fragColor = texelFetch(iChannel0, c, 0);
    if (iFrame > 0 && texelFetch(iChannel0, cell(i, 0), 0).w == i) return;
    if (block == 0) fragColor = vec4(follow(0).w, follow(1).w, follow(2).w, i);
    if (block == 1) fragColor = vec4(follow(3).w, follow(4).w, follow(5).w, levelFor(3));
    if (block == 2) fragColor = vec4(u_level1, u_level2, u_level3, exp(-26.0 * max(u_hat_t, 0.0)));
    if (block == 3) { float t = (max(u_kick_t, 0.0) - 0.09) / 0.085; fragColor = vec4(exp(-t * t), 0.0, 0.0, 0.0); }
    if (block >= 4) fragColor = vec4(follow(block - 4).rgb, 0.0);
}
