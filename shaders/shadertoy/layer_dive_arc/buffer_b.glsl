// title: Layer dive: the ground, how far every point is from the nearest pit
// iChannel0: none

// The short side of the picture is 1. x: how far from the pit's floor, waves and all; y: how high that floor still is.
const float APART = 0.50, NEW = 0.55;                                 // pits apart when full grown; how high a new one starts

vec3 hash3(ivec3 c) {
    uvec3 v = uvec3(c + 4096) * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return vec3(v >> 8u) / 16777216.0;
}

// Twelve straight sides, some of them further out, so that a pit may be long or lopsided; waves run along each.
float ring(vec2 d, vec3 h, float wave) {
    float best = -1e9;
    for (int i = 0; i < 12; i++) {
        float a = float(i) * TAU / 12.0;
        vec2 n = vec2(cos(a), sin(a));
        float out_ = 0.055 * max(0.0, sin(float(i % 6) * 2.4 + h.x * TAU) + 0.35 * sin(float(i) * 1.9 + h.y * TAU));
        float w = cos(dot(d, vec2(-n.y, n.x)) * TAU * u_rings / 1.27);
        best = max(best, dot(d, n) - out_ + wave * w * (1.2 - 0.2 * w * w));
    }
    return best;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 p = (fragCoord - 0.5 * iResolution.xy) / min(iResolution.x, iResolution.y) * ROOM;
    float wave = (0.13 + 0.11 * u_low) * u_ripple / u_rings;
    float time = u_bar * u_speed, grown = time * GROW, whole = floor(grown);
    vec2 best = vec2(1e9, 0.0);
    for (int o = -3; o <= 3; o++) {                                   // from the pits still to come to those leaving the picture
        int level = int(whole) - o;
        float g = grown - float(level), size = APART * exp2(g);
        ivec2 id = ivec2(floor(p / size));
        for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
            ivec2 c = id + ivec2(x, y);
            vec3 h = hash3(ivec3(c, level)), k = hash3(ivec3(c, level + 977));
            float floor_ = clamp(SINK / GROW * (0.5 * k.x - g), 0.0, NEW);
            if (floor_ >= NEW) continue;
            vec2 d = p - (vec2(c) + 0.5 + (h.xy - 0.5) * 0.56) * size;
            float f = ring(d, vec3(h.z, k.yz), wave) + floor_;
            if (f < best.x) best = vec2(f, floor_);
        }
    }
    fragColor = vec4(best, 0.0, 1.0);
}
