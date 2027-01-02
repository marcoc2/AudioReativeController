// title: Filaments: the picture, in linear light
// iChannel0: buffer_a

float streaks(float x) {                                              // the fine upright threads in the light
    float i = floor(x), f = fract(x);
    return mix(hash(i, 30.0), hash(i + 1.0, 30.0), f * f * (3.0 - 2.0 * f));
}

void mainImage(out vec4 o, in vec2 at) {
    vec3 r = room(), col = vec3(0.0);
    vec2 p = (at - 0.5 * iResolution.xy) / r.x - vec2(0.0, 0.02);
    float px = 1.0 / r.x, line = max(0.00120, 0.62 * px);
    float ends = 1.0 - smoothstep(0.66, 0.86, abs(p.y));              // the cloud is lost in the dark above and below
    int count = int(r.z);
    for (int i = 0; i < count; i++) {                                 // the far ones first
        vec4 g = texelFetch(iChannel0, ivec2(i, 3), 0);
        vec2 q = p - g.xy;
        if (abs(q.x) > g.z * 3.2 || abs(q.y) > g.w + g.z * 3.6) continue;
        vec4 tint = texelFetch(iChannel0, ivec2(i, 4), 0), how = texelFetch(iChannel0, ivec2(i, 5), 0);
        float R = g.z, d = length(vec2(q.x, q.y - clamp(q.y, -g.w, g.w))) - R, in_ = smoothstep(0.7 * px, -0.7 * px, d);
        float along = q.y / (g.w + R), fade = how.z == 0.0 ? 1.0 : smoothstep(-1.0, 0.45, along * how.z);
        float up = (q.y - how.y * (g.w + 0.4 * R)) / (0.045 + 0.75 * g.w), pool = exp(-up * up), wide = exp(-0.3 * up * up);
        float wall = (1.0 - q.x / R * how.x) * 0.5;                   // 0 at the side the light comes from, 1 at the other
        bool spills = hash(float(i), 16.0) < 0.36;                    // some are dark inside and light up what is round them
        float thread = 0.91 + 0.18 * streaks((q.x + g.x) * 210.0);
        float inside = (spills ? 0.10 : 1.0) * (pool * (1.55 * exp(-wall * 3.1) + 0.50 * exp(d / (0.22 * R))) + 0.07 * wide * (1.0 - 0.6 * wall)) + 0.02;
        float out_ = exp(-max(d, 0.0) / (0.42 * R)) * (1.0 - in_) * (spills ? 0.85 * pool * exp(-wall * 1.3) : 0.16 * pool * exp(-wall * 1.6));
        float rim = exp(-d * d / (line * line)) * (0.10 + 1.35 * mix(pool, wide, 0.55) * exp(-wall * 1.0));
        float light = tint.a * fade * ends;
        col *= 1.0 - in_ * how.w * fade;
        col += light * (tint.rgb * thread * (in_ * inside + out_) * 1.25 + mix(tint.rgb, vec3(1.0, 0.94, 0.90), 0.42) * rim * 0.85);
    }
    o = vec4(col, 1.0);
}
