// title: Crystal heaven: the clouds, before and behind the crystal (alpha: how much of the sun gets through here)
// iChannel0: buffer_a

const float ROOM = 30.0;                                              // a cloud, or none, in every square of this size
float puffs(vec3 p, int octaves) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < octaves; i++) { s += a * (1.0 - abs(2.0 * noise3(p) - 1.0)); p = p * 2.13 + 7.7; a *= 0.5; }
    return s;
}
// how far the cloud of this square is (its smooth shape); 1e3: none here
float body(vec3 p, out float size) {
    vec2 id = floor(p.xz / ROOM);
    vec3 h = hash32(id + 3.7), h2 = hash32(id * 1.3 + 41.0);
    size = mix(2.6, 7.5, h2.x * h2.x);
    if (h.z > 0.66) return 1e3;
    vec3 c = vec3((id.x + 0.5 + 0.30 * (h.x - 0.5)) * ROOM, mix(5.5, 19.0, h2.y * h2.y), (id.y + 0.5 + 0.30 * (h.y - 0.5)) * ROOM);
    vec3 q = (p - c) / size;
    q.y *= q.y < 0.0 ? 2.3 : 1.0;
    float d = length(q * vec3(0.62, 1.05, 0.8)) - 0.85;
    for (int i = 0; i < 3; i++) {
        vec3 o = (hash33(vec3(id, float(i))) - 0.5) * vec3(2.9, 0.0, 1.8) + vec3(0.0, 0.30 * float(i) - 0.15, 0.0);
        float e = length(q - o) - 0.62, k = clamp(0.5 + 0.5 * (e - d) / 0.35, 0.0, 1.0);
        d = mix(e, d, k) - 0.35 * k * (1.0 - k);
    }
    return d * size;
}
float thick(vec3 p, float d, float size, int octaves) { return clamp((-d + (puffs(p * 1.9 / size, octaves) - 0.55) * size * 1.15) * 1.1, 0.0, 1.0); }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec4 solid = texelFetch(iChannel0, ivec2(fragCoord), 0);
    vec3 ro, rd; mat3 axes; float lens;
    camera(fragCoord, iResolution.xy, ro, rd, axes, lens);
    float t0 = 0.0, t1 = min(solid.a, 560.0);
    if (abs(rd.y) > 1e-4) {
        float a = (3.0 - ro.y) / rd.y, b = (31.0 - ro.y) / rd.y;
        t0 = max(t0, min(a, b)); t1 = min(t1, max(a, b));
    }
    vec3 sum = vec3(0.0), L = normalize(vec3(-0.55, 0.75, 0.10));
    vec3 root = mix(vec3(1.0), hueOf(hueOfNote(noteAt(0))) + 0.35, 0.22 * u_tint);
    float T = 1.0, t = t0 + 0.35 * hash2(fragCoord + 0.37 * float(iFrame % 64)), toSun = max(dot(rd, SUN), 0.0);
    for (int i = 0; i < 220 && t < t1 && T > 0.02; i++) {
        vec3 p = ro + rd * t;
        float size, d = body(p, size);
        vec2 f = p.xz - floor(p.xz / ROOM) * ROOM, room = mix(f, ROOM - f, step(0.0, rd.xz)) / max(abs(rd.xz), 1e-4);
        float border = min(room.x, room.y) + 0.02, margin = 0.42 * size;
        if (d > margin) { t += min(max(d - margin, 0.25), border); continue; }
        float step_ = min(max(0.055 * size, t * 0.004), border), a = thick(p, d, size, 5);
        if (a > 0.01) {
            float size2, d2 = body(p + L * size * 0.16, size2), d3 = body(p + L * size * 0.42, size2);
            float open_ = clamp(a - 0.5 * thick(p + L * size * 0.16, d2, size, 4) - 0.5 * thick(p + L * size * 0.42, d3, size, 3), 0.0, 1.0);
            vec3 c = mix(vec3(0.40, 0.38, 0.47), vec3(1.22, 1.08, 1.02) * root, clamp(0.20 + 1.35 * open_ + 0.12 * (p.y - 9.0) / size, 0.0, 1.0));
            c = mix(c, vec3(0.98, 0.78, 0.71) * root, 0.30 * (1.0 - a));                    // rose where it is thin
            c += vec3(1.0, 0.9, 0.8) * pow(toSun, 30.0) * (1.0 - a) * (0.35 + 0.45 * u_level); // and a bright rim before the sun
            c = mix(c, mix(vec3(0.62, 0.57, 0.62), sky(rd), 0.5), 1.0 - exp(-t / 330.0));
            float take = 1.0 - exp(-a * step_ * 5.0 / size);
            sum += T * take * c;
            T *= 1.0 - take;
        }
        t += step_;
    }
    T = max((T - 0.02) / 0.98, 0.0);
    fragColor = vec4(solid.rgb * T + sum, T * step(400.0, solid.a));
}
