// title: Squiggles: the creatures on their floor
// iChannel0: buffer_a

uniform float u_high = 0.0;

const int AA = 2;
const float SPEED = 1.25;         // how far they crawl in a beat
const float TILE = 0.625;         // two squares a beat

const float LANE[6] = float[6](0.0, -1.60, 1.42, -2.95, 2.55, 3.45);
const float HEAD[6] = float[6](0.0, 1.15, 0.95, 3.5, 3.1, 5.0);
const float FAT[6] = float[6](0.33, 0.45, 0.27, 0.23, 0.21, 0.19);
const float LONG[6] = float[6](7.0, 7.2, 6.4, 4.6, 4.4, 4.2);
const float SWAY[6] = float[6](0.30, 0.20, 0.30, 0.24, 0.22, 0.24);

float now;                        // in moments

vec4 kept(int block, float z, int w) {                                 // what was when the head was at z
    float i = clamp(now - max(z - HEAD[w], 0.0) / SPEED * A_BEAT, now - 250.0, now), top = floor(now), k = floor(i);
    return mix(texelFetch(iChannel0, cell(k, block), 0), texelFetch(iChannel0, cell(min(k + 1.0, top), block), 0), i - k);
}
vec4 smoothly(int block, float z, int w) {                             // the same without corners, for the body's shape
    float i = clamp(now - max(z - HEAD[w], 0.0) / SPEED * A_BEAT, now - 246.0, now) / 3.0, k = floor(i + 0.5), f = i - k, top = floor(now);
    vec4 a = texelFetch(iChannel0, cell(min(k * 3.0 - 3.0, top), block), 0), b = texelFetch(iChannel0, cell(min(k * 3.0, top), block), 0),
         c = texelFetch(iChannel0, cell(min(k * 3.0 + 3.0, top), block), 0);
    return a * 0.5 * (0.5 - f) * (0.5 - f) + b * (0.75 - f * f) + c * 0.5 * (0.5 + f) * (0.5 + f);
}
vec3 tint(int w, float z) {                                            // its colour there: from one to the next without greying
    vec3 c = kept(4 + w, z, w).rgb;
    c -= 0.88 * min(c.r, min(c.g, c.b));
    return c / max(max(c.r, max(c.g, c.b)), 0.05);
}
float levelAt(int w, float z) { return w < 3 ? kept(2, z, w)[w] : kept(1, z, w).w; }

float girth(int w, float z) {
    float s = z - HEAD[w], t = s / LONG[w];
    float r = FAT[w] * (1.0 - 0.62 * smoothstep(0.45, 1.0, t)) * (1.0 + 0.16 * exp(-5.0 * s * s));
    return r * (1.0 + 0.36 * smoothly(3, z, w).x * smoothstep(0.0, 0.5, s + 0.25));
}

vec3 spine(int w, float z) {                                          // the middle of the body at z
    float lift = w < 3 ? smoothly(0, z, w)[w] : smoothly(1, z, w)[w - 3], f = z - beatNow() * SPEED;
    float x = LANE[w] + SWAY[w] * sin(f * 1.9 + float(w) * 2.1);
    lift -= 0.12 * u_flinch * exp(-3.0 * (z - HEAD[w])) * min(lift * 4.0, 1.0);
    return vec3(x, girth(w, z) + max(lift, 0.0), z);
}

float creature(vec3 p, int w) {
    float a = HEAD[w], b = a + LONG[w], near = abs(p.x - LANE[w]) - SWAY[w] - FAT[w] * 1.6;
    near = max(near, max(a - FAT[w] * 1.6 - p.z, p.z - b - 0.3));
    if (near > 0.35) return near;
    float z = clamp(p.z, a, b);
    vec3 c = spine(w, z), g = (spine(w, min(z + 0.1, b)) - spine(w, max(z - 0.1, a)));
    g /= max(g.z, 0.05);
    z = clamp(z + clamp(dot(p - c, g) / dot(g, g), -0.45, 0.45), a, b);
    return length(p - spine(w, z)) - girth(w, z);
}

float map(vec3 p, out int who) {
    float d = 1e5;
    who = 0;
    for (int w = 0; w < CREATURES; w++) {
        float e = creature(p, w);
        if (e < d) { d = e; who = w; }
    }
    return d;
}

vec3 normalOf(vec3 p, int w) {
    vec2 e = vec2(0.004, -0.004);
    return normalize(e.xyy * creature(p + e.xyy, w) + e.yyx * creature(p + e.yyx, w) + e.yxy * creature(p + e.yxy, w) + e.xxx * creature(p + e.xxx, w));
}

vec3 room(vec3 d) {                                                    // the lamps they shine with: two long ones, a round one
    float a = smoothstep(0.10, 0.04, abs(d.x + 0.42 - 0.2 * d.z)) * smoothstep(0.25, 0.6, d.y);
    float b = smoothstep(0.07, 0.02, abs(d.x - 0.55 - 0.1 * d.z)) * smoothstep(0.2, 0.5, d.y);
    float c = smoothstep(0.965, 0.985, dot(d, normalize(vec3(-0.1, 0.75, -0.65))));
    return vec3(1.0, 0.98, 0.95) * (0.55 * a + 0.4 * b + 1.6 * c) + 0.03;
}

float eyesOpen(int w) {
    float blink = 1.0 - smoothstep(0.02, 0.05, u_snare_t) + smoothstep(0.10, 0.17, u_snare_t);
    return texelFetch(iChannel0, ivec2(w, FOLLOW + 1), 0).x * clamp(blink, 0.0, 1.0) * (1.0 - 0.45 * u_flinch);
}
float mouthOpen(int w) { return w == 0 ? u_mouth1 * smoothstep(0.03, 0.15, u_level1) : w == 1 ? u_level2 * 0.55 : w == 2 ? u_level3 * 0.7 : u_play * 0.5; }

mat3 faceOf(int w) {                                                   // it looks where it goes, and up at us
    vec3 g = spine(w, HEAD[w] + 0.35) - spine(w, HEAD[w]);
    vec3 f = normalize(vec3(-g.x * 0.8 + 0.09, 0.17, -0.35)), r = normalize(cross(f, vec3(0.0, 1.0, 0.0)));
    return mat3(r, cross(r, f), f);
}

vec3 skin(vec3 p, vec3 n, vec3 rd, int w) {
    float lev = smoothstep(0.05, 0.4, levelAt(w, p.z)), s = p.z - HEAD[w];
    vec3 hue = tint(w, p.z);
    float ndv = max(dot(n, -rd), 0.0), rim = pow(1.0 - ndv, 3.0), hat = kept(2, p.z, w).w * smoothstep(0.1, 0.4, s);
    float up = 0.5 + 0.5 * n.y;
    // glass with a light inside: the light is the sound that was there, out where there was none
    vec3 col = hue * mix(0.05, 1.25, lev) * (0.18 + 0.82 * pow(ndv, 0.8)) * (0.55 + 0.45 * up);
    col += vec3(1.0) * hat * (0.10 + 0.65 * lev) * ndv;
    col += room(reflect(rd, n)) * (0.30 + 0.70 * rim) * mix(vec3(1.0), hue, 0.25) + hue * rim * mix(0.10, 0.25, lev);
    vec3 q = (p - spine(w, HEAD[w])) / girth(w, HEAD[w]);
    mat3 f = faceOf(w);
    q = normalize(vec3(dot(q, f[0]), dot(q, f[1]), dot(q, f[2])) + 1e-4);
    if (q.z > 0.0) {
        float open = eyesOpen(w), blur = 0.03;
        vec2 e = vec2(abs(q.x) - 0.40, q.y - 0.20);
        float eye = smoothstep(blur, -blur, length(e / vec2(0.17, 0.22)) - 1.0) * smoothstep(-blur, blur, 0.24 * open - abs(e.y)) * smoothstep(0.02, 0.15, open);
        float lid = smoothstep(0.045, 0.02, abs(e.y + 0.05 - 2.2 * e.x * e.x)) * smoothstep(0.20, 0.17, abs(e.x)) * smoothstep(0.35, 0.1, open);
        col = mix(col, mix(vec3(0.32) + 0.35 * hue, vec3(0.0), lev), 0.95 * lid);
        float m = mouthOpen(w);
        vec2 o = vec2(q.x, q.y + 0.27 - 0.5 * q.x * q.x) / vec2(0.17 + 0.07 * m, 0.022 + 0.27 * m);
        float lips = length(o) - 1.0, k = 0.04 / (0.05 + 0.27 * m);
        col = mix(col, vec3(0.03, 0.0, 0.01) + hue * 0.30 * smoothstep(-0.2, -1.0, o.y) * m, smoothstep(k, -k, lips));
        col = mix(col, vec3(3.2), eye);
    }
    return col;
}

float march(vec3 ro, vec3 rd, float far, int steps, out int who) {
    float t = 0.02;
    for (int i = 0; i < steps; i++) {
        float d = map(ro + rd * t, who);
        if (d < 0.0015 * (1.0 + t)) return t;
        t += d * 0.66;
        if (t > far) break;
    }
    return -1.0;
}

vec3 glowOn(vec3 p) {                                                  // the light the bodies throw on the floor
    vec3 c = vec3(0.0);
    for (int w = 0; w < CREATURES; w++) {
        float z = clamp(p.z, HEAD[w], HEAD[w] + LONG[w]);
        vec3 q = spine(w, z) - p;
        c += tint(w, z) * smoothstep(0.05, 0.5, levelAt(w, z)) * FAT[w] * 0.42 / (0.10 + dot(q, q) * 1.6);
    }
    return c;
}

vec3 look(vec3 ro, vec3 rd, out float depth) {
    int who;
    float ground = rd.y < -1e-3 ? -ro.y / rd.y : 60.0, t = march(ro, rd, min(ground, 26.0), 90, who);
    depth = t > 0.0 ? t : min(ground, 40.0);
    if (t > 0.0) {
        vec3 p = ro + rd * t;
        return skin(p, normalOf(p, who), rd, who) * exp(-0.035 * max(t - 6.0, 0.0));
    }
    if (ground > 40.0) return vec3(0.004, 0.004, 0.008);
    vec3 p = ro + rd * ground;
    vec2 g = vec2(p.x + 0.31, p.z - beatNow() * SPEED) / TILE, c = floor(g);
    float white = mod(c.x + c.y, 2.0), px = ground * 0.0016 / TILE;
    vec2 m = min(fract(g), 1.0 - fract(g));
    float line = smoothstep(0.010, 0.022 + px, min(m.x, m.y));
    vec3 tile = mix(vec3(0.012), vec3(0.62, 0.60, 0.62), white) * mix(0.35, 1.0, line);
    // the kick: a ring of light runs out over the squares from the heads; the crash: every square its colour
    float kt = max(u_kick_t, 0.0), ring = (length(p.xz - vec2(-0.1, 0.4)) - 0.4 - kt * 11.0) / 0.7;
    vec3 light = vec3(0.17) + glowOn(p) + mix(tint(1, HEAD[1]), vec3(1.0), 0.35) * 2.2 * exp(-ring * ring - 2.6 * kt);
    vec3 col = tile * light;
    col += u_crash * hueOf(u_hue + mod(c.x * 5.0 + c.y * 7.0, 12.0) / 12.0) * (0.25 + 0.75 * white) * line * 0.9;
    // and the mirror
    vec3 r = vec3(rd.x, -rd.y, rd.z), back = room(r) * 0.12;
    float t2 = march(p + vec3(0.0, 0.004, 0.0), r, 9.0, 60, who);
    if (t2 > 0.0) { vec3 q = p + r * t2; back = skin(q, normalOf(q, who), r, who); }
    col += back * mix(0.42, 0.20, white) * (0.55 + 0.45 * pow(1.0 + rd.y, 2.0)) * mix(0.5, 1.0, line);
    return col * exp(-0.11 * max(ground - 7.0, 0.0));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    now = beatNow() * A_BEAT;
    vec3 ro, rd, sum = vec3(0.0);
    mat3 cam;
    float depth = 0.0;
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        float d;
        eyeAt(fragCoord + o, u_high, ro, rd, cam);
        sum += min(look(ro, rd, d), 3.5);
        depth += d;
    }
    sum /= float(AA * AA);
    // the eyes' glow in the air
    for (int w = 0; w < CREATURES; w++) {
        mat3 f = faceOf(w);
        vec3 h = spine(w, HEAD[w]);
        float r = girth(w, HEAD[w]), open = eyesOpen(w);
        for (int e = -1; e < 2; e += 2) {
            vec3 q = h + f * (normalize(vec3(0.40 * float(e), 0.20, 0.9)) * r) - ro;
            float d = length(cross(q, rd)) / r;
            sum += (mix(tint(w, HEAD[w]), vec3(1.0), 0.5) * 0.030 * open) / (0.06 + d * d) * smoothstep(1.6, 0.2, d);
        }
    }
    fragColor = vec4(sum, depth / float(AA * AA));
}
