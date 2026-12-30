// title: Mandelbox
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: Tom Lowe's Mandelbox, raymarched: each step folds space at the walls of a box
//        (what passed a wall is mirrored back in), inverts it in a spherical shell, then
//        scales it and adds the point back. A positive scale gives a city of cubes, a
//        negative one pods and arches. Distance estimated from the running
//        derivative; coloured by how often the orbit hit the box walls (striations) and how
//        close it came to the centre (written from scratch). The camera keeps its distance in
//        box sizes, so a scale that grows the box does not swallow it.
//          u_scale  the box's scale, -3..3 (2..3 a city of cubes, the higher the finer; -1.5..-2.5
//                   pods and arches; between -1 and 1 it melts away, so slide within one side)
//          u_fold   where the box walls stand (1 the classic; 0.6..1.4)
//          u_minr   the inner radius of the spherical shell, 0..1 (0.5 classic; small: hard spikes, big: swollen pods)
//          u_kick   pulse 1 -> 0: the walls open (the whole box shudders) and its edges flash
//          u_hue    the colour, 0..1 round the colour wheel (harmony:)
//          u_orbit  the camera round it, in turns (0..1 once round; it keeps counting)
//          u_dist   the camera's distance from the centre in box sizes, 0.8..6 (2.4 a corner close up;
//                   5 the whole box; below 1.2 among its halls)
//          u_steps  quality, 0.25..3: 1 normal, 0.5 fast (the Live preview), 2 fine

#include "fly.glsl"
uniform float u_scale = 2.5;
uniform float u_fold = 1.0;
uniform float u_minr = 0.5;
uniform float u_kick = 0.0;
uniform float u_hue = 0.08;
uniform float u_orbit = 0.0;
uniform float u_dist = 2.4;
uniform float u_steps = 1.0;

vec3 hsv(float h, float s, float v) {
    vec3 k = fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0;
    return v * mix(vec3(1.0), clamp(abs(k - 3.0) - 1.0, 0.0, 1.0), s);
}

float gTrap, gFolds;

float de(vec3 p) {
    float fold = u_fold + 0.2 * u_kick;
    float mr2 = max(0.02, u_minr * u_minr);
    vec3 z = p;
    float dr = 1.0, trap = 1e9, folds = 0.0;
    for (int i = 0; i < 12; i++) {
        folds += dot(step(vec3(fold), abs(z)), vec3(1.0));
        z = clamp(z, -fold, fold) * 2.0 - z;              // box fold: what passed a wall comes back in
        float r2 = dot(z, z);
        float k = r2 < mr2 ? 1.0 / mr2 : (r2 < 1.0 ? 1.0 / r2 : 1.0);   // sphere fold: invert in the shell
        z *= k;
        dr *= k;
        z = u_scale * z + p;
        dr = dr * abs(u_scale) + 1.0;
        trap = min(trap, r2);
        if (dot(z, z) > 1e4) break;
    }
    gTrap = trap;
    gFolds = folds;
    return length(z) / abs(dr);
}

vec3 normalAt(vec3 p, float e) {
    vec2 k = vec2(1.0, -1.0);
    return normalize(k.xyy * de(p + k.xyy * e) + k.yyx * de(p + k.yyx * e) +
                     k.yxy * de(p + k.yxy * e) + k.xxx * de(p + k.xxx * e));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / min(iResolution.x, iResolution.y);
    // the box's half-size: 2 (s + 1) / (s - 1) for a positive scale, about 2 for a negative one;
    // the camera keeps its distance in box sizes, so a new scale does not swallow it
    float size = (u_scale > 1.05 ? min(2.0 * (u_scale + 1.0) / (u_scale - 1.0), 14.0) : 2.2) * u_fold;
    float ca = 6.2831853 * u_orbit + 0.03 * iTime + 0.785;   // from a corner, not facing a wall
    vec3 ro = u_dist * size * vec3(0.8 * sin(ca), 0.6, 0.8 * cos(ca));
    vec3 fw = normalize(-ro), rt = normalize(cross(vec3(0.0, 1.0, 0.0), fw)), up = cross(fw, rt);
    if (flying()) { ro = flyEye() * size; fw = normalize(flyTo() * size - ro); rt = normalize(cross(vec3(0.0, 1.0, 0.0), fw)); up = cross(fw, rt); }
    const float focal = 1.6;
    if (flying()) uv = flyUv((fragCoord - 0.5 * iResolution.xy) / (0.5 * min(iResolution.x, iResolution.y)), focal);
    vec3 rd = normalize(fw * focal + uv.x * rt + uv.y * up);
    if (flying()) uv = (fragCoord - 0.5 * iResolution.xy) / min(iResolution.x, iResolution.y);          // the backdrop stays with the picture
    float quality = clamp(u_steps, 0.25, 3.0);
    float pixel = 1.0 / (focal * min(iResolution.x, iResolution.y));   // the angle one pixel spans
    int maxSteps = int(220.0 * quality);
    float t = 0.0, closest = 1e9;
    int steps = 0;
    bool hit = false;
    for (int i = 0; i < 660; i++) {
        if (i >= maxSteps) break;
        float d = de(ro + rd * t);
        closest = min(closest, d / max(t, 1e-3));
        if (d < 1.5 * pixel * t / quality) { hit = true; break; }
        t += 0.9 * d;
        steps = i;
        if (t > (u_dist + 2.0) * size) break;
    }
    vec3 bg = hsv(u_hue + 0.5, 0.45, 0.06) * (1.0 - 0.5 * length(uv));
    bg += hsv(u_hue, 0.6, 0.5) * exp(-60.0 * closest) * (0.35 + 1.2 * u_kick);   // halo round the edges
    vec3 col = bg;
    if (hit) {
        vec3 p = ro + rd * t;
        vec3 n = normalAt(p, max(pixel * t, 1e-4));
        de(p);
        float trap = gTrap, folds = gFolds;
        float ao = 1.0;
        for (int k = 1; k <= 4; k++) {                    // occlusion: how much the folds crowd the surface
            float h = 0.015 * size * float(k);
            ao -= (h - de(p + n * h)) * (6.0 / (size * float(k)));
        }
        ao = clamp(ao, 0.0, 1.0) * (1.0 - 0.5 * float(steps) / float(maxSteps));
        vec3 base = mix(hsv(u_hue, 0.7, 1.0), hsv(u_hue + 0.45, 0.35, 0.95), smoothstep(0.0, 1.0, sqrt(trap)));
        base *= 0.75 + 0.25 * cos(0.9 * folds);           // striations: how many walls the orbit crossed
        vec3 l = normalize(vec3(0.6, 0.8, -0.3));
        float dif = clamp(dot(n, l), 0.0, 1.0);
        float spec = pow(clamp(dot(reflect(rd, n), l), 0.0, 1.0), 24.0);
        float rim = pow(1.0 - abs(dot(n, rd)), 3.0);
        col = base * (0.12 + 0.88 * dif) * (0.25 + 0.75 * ao) + 0.5 * spec * ao;
        col += rim * hsv(u_hue + 0.5, 0.5, 0.5 + 0.8 * u_kick);
        float depth = max(0.0, t / (u_dist * size) - 0.6);   // 1 at the centre, whatever the distance
        col = mix(bg, col, exp(-1.2 * depth * depth));          // fog in the far halls
    }
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(0.4545)), 1.0);
}
