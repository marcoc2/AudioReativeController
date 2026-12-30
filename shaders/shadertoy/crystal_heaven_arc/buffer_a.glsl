// title: Crystal heaven: what is solid, and the sky (alpha: how far)

float map(vec3 p, out float what) {
    float g = (p.y - dune(p.xz)) * 0.85, w, c = nave(p, w);
    what = c < g ? 1.0 + w : 0.0;
    return min(c, g);
}
float map(vec3 p) { float w; return map(p, w); }

float shadow(vec3 p) {
    float t = 0.25, s = 1.0;
    for (int i = 0; i < 34 && s > 0.02 && t < 34.0; i++) {
        float w, d = nave(p + SUN * t, w);
        s = min(s, 9.0 * d / t + 0.12);
        t += clamp(d, 0.10, 2.0);
    }
    return clamp(s, 0.0, 1.0);
}

// flakes that lie every way on the ground and flash as one passes: q metres, px how big a pixel is there, slant how flat they are seen
vec3 flakes(vec2 q, float px, float slant, vec3 rd, vec2 ahead, float path, float wave) {
    vec3 sum = vec3(0.0);
    float level = log2(max(px * 9.0, 0.028)), f = fract(level);
    for (int k = 0; k < 3; k++) {
        float s = exp2(floor(level) + float(k)), here = k == 0 ? 1.0 - f : k == 2 ? f : 1.0;
        vec2 c = floor(q / s);
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            vec2 id = c + vec2(i, j);
            vec3 h = hash32(id + 37.0 * floor(level) + 91.0 * float(k)), h2 = hash32(id * 1.7 + 11.3 + float(k));
            vec2 d = q - (id + 0.2 + 0.6 * h.xy) * s;
            float along = dot(d, ahead), across = dot(d, vec2(ahead.y, -ahead.x));
            float size = s * (0.09 + 0.20 * h.z * h.z * h.z), a = TAU * h2.y;
            vec2 g = mat2(cos(a), sin(a), -sin(a), cos(a)) * vec2(across, along * max(slant, 0.40)) / size;
            g.x += 0.45 * g.y * (h.x - 0.5);
            float in_ = 1.0 - smoothstep(0.62, 1.0, max(abs(g.x) * (1.0 + 0.9 * h2.z), abs(g.y)));
            if (in_ <= 0.0) continue;
            // a facet flashes when it passes through the one place where it throws the sun at the eye
            float turn = h2.x * 40.0 + dot(rd, vec3(23.0, 31.0, 17.0) * (h2.yzx - 0.5)) + iTime * (0.35 + 0.5 * h2.y);
            float lit = pow(0.5 + 0.5 * cos(TAU * turn), 9.0);
            float strong = (0.35 + 2.6 * path) * lit * (1.0 + 1.6 * exp(-u_hat_t / 0.07) * step(0.6, h2.z)) + 1.7 * wave * step(0.35, h2.y);
            float prism = clamp(h.x + 0.35 * g.x, 0.0, 1.0);
            vec3 col = h2.z < 0.45 ? mix(vec3(1.0, 0.96, 0.92), vec3(1.0, 0.80, 0.55), h.x * h.x) : h2.z < 0.74 ? mix(vec3(1.0), spectrum(prism), 0.90) * 1.5
                     : mix(vec3(1.0), hueOf(hueOfNote(noteAt(int(h.x * 3.0)))), 0.75) * 1.4;
            sum += here * in_ * (col * strong * 2.3 - 0.07 * step(0.7, h.x));
        }
    }
    return sum;
}

vec3 mirrored(vec3 d) {                                               // what the crystal sees round it
    if (d.y < 0.0) return vec3(0.66, 0.55, 0.52) * (0.75 + 0.25 * d.z);
    float c = smoothstep(0.34, 0.56, noise3(d * 3.2 + vec3(0, 0, way() * 0.02)) * (1.0 - 0.4 * d.y));
    return mix(sky(d) * 1.25, vec3(1.12, 1.0, 0.96), c * 0.9);
}

vec3 look(vec3 ro, vec3 rd, float cone, out float dist) {
    float t = 0.05, w = 0.0, d = 1.0;
    dist = FAR;
    bool hit = false;
    for (int i = 0; i < 190; i++) {
        vec3 p = ro + rd * t;
        d = map(p, w);
        if (d < cone * t * 0.6) { hit = true; break; }
        t += d * 0.72;
        if (t > 420.0 || (p.y > TALL + 1.0 && rd.y > 0.0)) break;
    }
    vec3 back = sky(rd);
    if (!hit && rd.y < -0.004) { t = min(t, 420.0); hit = true; w = 0.0; }
    if (!hit) return back;
    vec3 p = ro + rd * t, col;
    dist = t;
    vec3 root = mix(vec3(1.0), hueOf(hueOfNote(noteAt(0))) + 0.35, 0.36 * u_tint);
    if (w < 0.5) {
        vec2 e = vec2(0.05 + 0.01 * t, 0.0);
        vec3 n = normalize(vec3(dune(p.xz - e.xy) - dune(p.xz + e.xy), 2.0 * e.x, dune(p.xz - e.yx) - dune(p.xz + e.yx)));
        float rough = noise2(p.xz * 1.7) + 0.5 * noise2(p.xz * 4.3) + 0.25 * noise2(p.xz * 11.0);
        float sh = t < 90.0 ? shadow(p + n * 0.05) : 1.0;
        float lit = clamp(0.35 + 0.9 * dot(n, SUN) + 0.25 * (rough - 0.85), 0.0, 1.3);
        col = mix(vec3(0.31, 0.29, 0.38), vec3(0.92, 0.80, 0.75), lit * mix(0.48, 1.0, sh)) * mix(vec3(1.0), root, 0.35);
        float mist = smoothstep(0.52, 0.85, noise2(p.xz * 0.16 + vec2(0.0, u_bar * 0.12)) * 0.7 + 0.35 * noise2(p.xz * 0.6));
        col = mix(col, vec3(0.93, 0.82, 0.79) * mix(0.62, 1.0, sh), 0.6 * mist);
        vec2 to = normalize(rd.xz + 1e-5), s = normalize(SUN.xz);
        float path = exp(-pow(acos(clamp(dot(to, s), -1.0, 1.0)) / 0.50, 2.0)) * mix(0.55, 1.0, sh);
        float ring = t - 34.0 * u_kick_t, wave = exp(-ring * ring / (2.0 + 0.8 * t)) * exp(-u_kick_t / 0.45);
        col += flakes(p.xz, cone * t, abs(rd.y), rd, to, path, wave) * u_sparkle * (1.0 - 0.55 * mist) * exp(-t / 160.0);
        col += wave * vec3(0.16, 0.12, 0.12);
    } else {
        vec2 e = vec2(max(0.006, cone * t * 0.7), 0.0);
        vec3 n = normalize(vec3(map(p + e.xyy) - map(p - e.xyy), map(p + e.yxy) - map(p - e.yxy), map(p + e.yyx) - map(p - e.yyx)) + 1e-6);
        vec3 facet = hash33(floor(mat3(0.36, 0.48, -0.80, -0.80, 0.60, 0.0, 0.48, 0.64, 0.60) * p * (w > 2.5 ? 1.3 : 2.6))) - 0.5;
        float close = exp(-t / 45.0);
        n = normalize(n + facet * (w > 2.5 ? 0.9 : 0.55) * close);
        if (dot(n, rd) > 0.0) n = normalize(n - 1.6 * dot(n, rd) * rd);
        vec3 r = reflect(rd, n);
        float fres = 0.34 + 0.66 * pow(1.0 - max(dot(n, -rd), 0.0), 4.0), sun = max(dot(n, SUN), 0.0);
        float through = 0.5 + 0.5 * max(dot(rd, SUN), 0.0);                              // the sun behind it shines in it
        vec3 pearl = vec3(0.92, 0.80, 0.76) * root;
        col = pearl * (vec3(0.34, 0.34, 0.42) + vec3(0.80, 0.70, 0.64) * sun + vec3(0.55, 0.47, 0.43) * through + 0.12 * n.y);
        col = mix(col, mirrored(r) * mix(vec3(1.0), root, 0.5), fres);
        float edge = 1.0 - max(dot(n, -rd), 0.0);
        col += spectrum(fract(edge * 1.7 + facet.x)) * 0.10 * (0.2 + edge) * (0.6 + 0.8 * close);
        col += vec3(1.0, 0.94, 0.88) * 3.0 * pow(max(dot(r, SUN), 0.0), 26.0);
        // the guitar: light that runs up the ribs; and flakes set in them
        vec2 at; float skin; column(p, at, skin);
        float run = pow(0.5 + 0.5 * cos(TAU * (at.y * 1.6 - u_bar * 2.0 + 0.25 * floor(p.z / BAY + 0.5))), 6.0);
        col += mix(vec3(1.0, 0.9, 0.85), hueOf(hueOfNote(noteAt(1))), 0.30) * u_play * run * (w > 1.5 && w < 2.5 ? 1.1 : 0.35);
        vec3 cell = floor(p * 11.0), h = hash33(cell);
        float far_ = length(fract(p * 11.0) - 0.3 - 0.4 * h), turn = h.x * 30.0 + dot(rd, (h.yzx - 0.5) * 50.0) + iTime * 0.5;
        col += (1.0 - smoothstep(0.10, 0.24, far_)) * pow(0.5 + 0.5 * cos(TAU * turn), 10.0) * mix(vec3(1.0), spectrum(fract(turn)) * 1.6, 0.6)
             * 3.0 * u_sparkle * exp(-t / 22.0) * step(0.30, h.z);
    }
    float haze = 1.0 - exp(-t / 210.0);
    return mix(col, mix(vec3(0.62, 0.57, 0.62), back, w < 0.5 ? 0.25 : 0.6), haze * 0.85);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec3 ro, rd, col = vec3(0.0); mat3 axes; float lens, near = 0.0;
    int n = int(clamp(u_fine, 1.0, 4.0) + 0.5);
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
        camera(fragCoord + (vec2(i, j) + 0.5) / float(n) - 0.5, iResolution.xy, ro, rd, axes, lens);
        float t;
        vec3 c = look(ro, rd, 2.0 / (min(iResolution.x, iResolution.y) * lens) / sqrt(float(n)), t);
        col += min(c, vec3(5.0));
        near += 1.0 / t;
    }
    fragColor = vec4(col / float(n * n), float(n * n) / near);
}
