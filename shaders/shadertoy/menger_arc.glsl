// title: Menger sponge
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: Menger's sponge, raymarched: a cube with a cross of square tunnels bored through
//        it, then the same in each of the 27 smaller cubes, and so on. Each level is carved
//        as a repeated cross subtracted from the cube, so a fractional level shows its
//        tunnels half bored, opening as the level grows. A twist turns each level's
//        pattern a little more than the one above, warping the sponge into a spiral
//        (written from scratch).
//          u_level  how many levels are carved, 0..5 (fractional: the deepest one is half bored)
//          u_hole   the width of the tunnels, 0.5..1.4 (1 the classic third; wider turns the walls to lace)
//          u_twist  turns between one level's pattern and the next, -0.125..0.125 (0 the classic)
//          u_kick   pulse 1 -> 0: the tunnels widen and their rims flash
//          u_hue    the colour, 0..1 round the colour wheel (harmony:); each level carved takes the next tint
//          u_orbit  the camera round it, in turns (0..1 once round; it keeps counting)
//          u_dist   the camera's distance from the centre, 1.5..8 (4.6 shows it whole; 2.2 close on a corner)
//          u_steps  quality, 0.25..3: 1 normal, 0.5 fast (the Live preview), 2 fine

#include "fly.glsl"
uniform float u_level = 3.0;
uniform float u_hole = 1.0;
uniform float u_twist = 0.0;
uniform float u_kick = 0.0;
uniform float u_hue = 0.55;
uniform float u_orbit = 0.0;
uniform float u_dist = 4.6;
uniform float u_steps = 1.0;

vec3 hsv(float h, float s, float v) {
    vec3 k = fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0;
    return v * mix(vec3(1.0), clamp(abs(k - 3.0) - 1.0, 0.0, 1.0), s);
}

mat2 turn(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }

float gLevel;

float de(vec3 p) {
    vec3 q = abs(p) - 1.0;                                // the cube, side 2
    float d = length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
    float level = clamp(u_level, 0.0, 5.0);
    float width = min((u_hole + 0.25 * u_kick) / 3.0, 0.47);   // at 0.5 the bars would meet and eat the cube
    float cell = 1.0;                                     // 3^k: level k's cells are 2 / 3^k wide
    gLevel = 0.0;
    for (int k = 0; k < 5; k++) {
        float grow = clamp(level - float(k), 0.0, 1.0);
        if (grow <= 0.0) break;
        vec3 r = p;
        r.xz = turn(6.2831853 * u_twist * float(k)) * r.xz;
        vec3 a = abs(mod(r * cell + 1.0, 2.0) - 1.0);    // where in its cell, -1..1 folded to 0..1
        float w = width * grow;
        // three square bars through the cell's middle, along x, y and z, of half-width w
        float bars = min(max(a.y, a.z), min(max(a.x, a.z), max(a.x, a.y))) - w;
        float carved = -bars / cell;
        if (carved > d) { d = carved; gLevel = float(k) + 1.0; }
        cell *= 3.0;
    }
    return d;
}

vec3 normalAt(vec3 p, float e) {
    vec2 k = vec2(1.0, -1.0);
    return normalize(k.xyy * de(p + k.xyy * e) + k.yyx * de(p + k.yyx * e) +
                     k.yxy * de(p + k.yxy * e) + k.xxx * de(p + k.xxx * e));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / min(iResolution.x, iResolution.y);
    float ca = 6.2831853 * u_orbit + 0.03 * iTime + 0.6;
    vec3 ro = u_dist * vec3(0.82 * sin(ca), 0.57, 0.82 * cos(ca));
    vec3 fw = normalize(-ro), rt = normalize(cross(vec3(0.0, 1.0, 0.0), fw)), up = cross(fw, rt);
    if (flying()) { ro = flyEye(); fw = normalize(flyTo() - ro); rt = normalize(cross(vec3(0.0, 1.0, 0.0), fw)); up = cross(fw, rt); }
    const float focal = 1.6;
    if (flying()) uv = flyUv((fragCoord - 0.5 * iResolution.xy) / (0.5 * min(iResolution.x, iResolution.y)), focal);
    vec3 rd = normalize(fw * focal + uv.x * rt + uv.y * up);
    if (flying()) uv = (fragCoord - 0.5 * iResolution.xy) / min(iResolution.x, iResolution.y);          // the backdrop stays with the picture
    float quality = clamp(u_steps, 0.25, 3.0);
    float pixel = 1.0 / (focal * min(iResolution.x, iResolution.y));   // the angle one pixel spans
    int maxSteps = int(160.0 * quality);
    float t = 0.0, closest = 1e9;
    int steps = 0;
    bool hit = false;
    for (int i = 0; i < 480; i++) {
        if (i >= maxSteps) break;
        float d = de(ro + rd * t);
        closest = min(closest, d / max(t, 1e-3));
        if (d < pixel * t / quality) { hit = true; break; }
        t += 0.9 * d;
        steps = i;
        if (t > u_dist + 3.0) break;
    }
    vec3 bg = hsv(u_hue + 0.5, 0.45, 0.06) * (1.0 - 0.5 * length(uv));
    bg += hsv(u_hue, 0.6, 0.5) * exp(-50.0 * closest) * (0.3 + 1.2 * u_kick);    // halo round the cube
    vec3 col = bg;
    if (hit) {
        vec3 p = ro + rd * t;
        vec3 n = normalAt(p, max(pixel * t, 1e-4));
        de(p);
        float level = gLevel;
        float ao = 1.0;
        for (int k = 1; k <= 4; k++) {                    // occlusion: deep in the tunnels
            float s = 0.03 * float(k);
            ao -= (s - de(p + n * s)) * (8.0 / float(k));
        }
        ao = clamp(ao, 0.0, 1.0) * (1.0 - 0.5 * float(steps) / float(maxSteps));
        vec3 base = hsv(u_hue + 0.07 * level, 0.5 + 0.08 * level, 1.0);   // the outer skin pale, deeper tunnels richer
        vec3 l = normalize(vec3(0.6, 0.8, -0.3));
        float dif = clamp(dot(n, l), 0.0, 1.0);
        float spec = pow(clamp(dot(reflect(rd, n), l), 0.0, 1.0), 24.0);
        float rim = pow(1.0 - abs(dot(n, rd)), 3.0);
        col = base * (0.15 + 0.85 * dif) * (0.2 + 0.8 * ao) + 0.4 * spec * ao;
        col += rim * hsv(u_hue + 0.5, 0.5, 0.4 + 0.8 * u_kick);
    }
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(0.4545)), 1.0);
}
