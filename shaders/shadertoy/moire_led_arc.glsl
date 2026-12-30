// title: Moire LED tunnel (two dot lattices that beat like two notes)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: a flight down a tunnel lined with two LED dot lattices, one per voice, beating.
//        (After the LED dot rings of @uon.visuals.) Where the dots of the two lattices fall on each other
//        they light up together, and that coincidence is the moire. The second lattice is the
//        first scaled by the just ratio of the interval between the two lowest voices (3/2 for
//        a fifth, 16/15 for a minor second): a consonance gives a short, regular moire that
//        rides still with the camera; a dissonance gives long fringes that slide, the way two
//        mistuned notes beat. The rougher the interval and the tenser the chord, the faster
//        the fringes slide:
//          u_p0, u_p1     MIDI pitch of the two lowest voices: the interval picks the lattices' ratio,
//                         each pitch class its lattice's colour
//          u_l0, u_l1     0..1: level of each voice (lights its lattice)
//          u_since        seconds since the latest note (since:): the fringes slide from each onset
//          u_tension      0..1: the chord's tension, detunes the second lattice (the beating speeds up)
//          u_kick         pulse 1 -> 0 (hits:): a ring of light that runs out from the far end
//          u_root         the chord's root, 0..11 (glide it): turns the tunnel
//          u_fly          distance flown, added to the steady cruise (rate: to push it on the kick)
//          u_video        0..1: with channel0: frame, the LEDs show the clip (an LED wall)

uniform float u_p0 = 60.0, u_p1 = 67.0;
uniform float u_l0 = 0.0, u_l1 = 0.0;
uniform float u_since = 0.0;
uniform float u_tension = 0.0;
uniform float u_kick = 0.0;
uniform float u_root = 0.0;
#include "fly.glsl"
uniform float u_fly = 0.0;
uniform float u_video = 0.0;

const float TAU = 6.28318530718;
const float M = 64.0;       // dots round a ring of the first lattice (and rings per e-fold of depth:
                            // the tunnel is log-polar, so every cell is square and every LED round)
const float DOT = 0.28;     // a dot's radius, in cells
const float CRUISE = 0.18;  // depth flown per second when nothing pushes (e-folds)

// jewel colours round the circle of fifths (C, G, D, A, E, B, F#, C#, G#, D#, A#, F), as in marbles_arc
const vec3 FIFTHS[12] = vec3[12](
    vec3(1.00, 0.10, 0.16), vec3(1.00, 0.36, 0.04), vec3(1.00, 0.66, 0.06), vec3(0.62, 1.00, 0.10),
    vec3(0.08, 1.00, 0.42), vec3(0.02, 0.92, 0.92), vec3(0.06, 0.56, 1.00), vec3(0.16, 0.26, 1.00),
    vec3(0.46, 0.14, 1.00), vec3(0.78, 0.10, 1.00), vec3(1.00, 0.08, 0.78), vec3(1.00, 0.10, 0.44));

vec3 note(float p) { int pc = int(mod(floor(p + 0.5), 12.0)); return FIFTHS[(pc * 7) % 12]; }

// the just ratio of each interval within the octave, and how rough it sounds (0 smooth .. 1 harsh)
const float JUST[12] = float[12](1.0, 16.0/15.0, 9.0/8.0, 6.0/5.0, 5.0/4.0, 4.0/3.0,
                                 45.0/32.0, 3.0/2.0, 8.0/5.0, 5.0/3.0, 16.0/9.0, 15.0/8.0);
const float ROUGH[12] = float[12](0.0, 1.0, 0.55, 0.3, 0.2, 0.12, 0.75, 0.05, 0.25, 0.2, 0.45, 0.85);

// how much of a lattice's dot covers this point: (angle, depth) in cells, the cell's size in pixels
float lattice(vec2 cell, float px) {
    vec2 q = fract(cell) - 0.5;
    float d = length(q);
    float w = max(0.5 / max(px, 1e-3), 0.02);          // a pixel, in cells: the dot's soft edge
    float dot_ = smoothstep(DOT + w, DOT - w, d);
    float halo = 0.25 * exp(-d * d * 18.0);            // an LED's bloom
    float mean = 3.14159 * DOT * DOT + 0.05;           // what the lattice averages to when the cells are
    return mix(mean, dot_ + halo, smoothstep(1.5, 4.0, px));   // smaller than a few pixels (no shimmer)
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (2.0 * fragCoord - iResolution.xy) / iResolution.y;
    float r = max(length(uv), 1e-3);
    float turn = u_root / 12.0 * TAU * 0.25 + 0.05 * iTime;     // the chord turns the tunnel a little
    vec2 at_ = uv;
    if (flying()) {                                      // off the axis of a tube of radius 1, looking down it
        vec3 e = flyEye(), f = normalize(flyTo() - e), r_ = normalize(cross(vec3(0.0, 1.0, 0.0), f));
        vec2 o = flyUv((2.0 * fragCoord - iResolution.xy) / min(iResolution.x, iResolution.y), 1.0);
        vec3 d = normalize(f + r_ * o.x + cross(f, r_) * o.y);
        float A = max(dot(d.xy, d.xy), 1e-6), B = dot(e.xy, d.xy), t = (-B + sqrt(max(B * B - A * (dot(e.xy, e.xy) - 1.0), 0.0))) / A;
        at_ = e.xy + d.xy * t; r = clamp(1.0 / max(d.z * t, 0.12), 1e-3, 8.0);
    }
    float ang = atan(at_.y, at_.x) + turn;
    float depth = -log(r);                                     // log-polar: deeper towards the centre
    float flown = CRUISE * iTime + u_fly;
    float z = (depth + flown) * M / TAU;                       // in rings of the first lattice

    // the interval between the two voices picks the second lattice's scale
    float semis = abs(floor(u_p1 + 0.5) - floor(u_p0 + 0.5));
    int ic = int(mod(semis, 12.0));
    float ratio = JUST[ic] * (1.0 + 0.02 * clamp(u_tension, 0.0, 1.0));
    float speed = 0.9 * (ROUGH[ic] + 1.5 * clamp(u_tension, 0.0, 1.0));
    float slide = speed * min(u_since, 60.0);                  // from the latest onset, so a new note restarts it

    // cell sizes in pixels (square cells, shrinking towards the centre)
    float pxA = iResolution.y * 0.5 * TAU * r / M;
    float MB = floor(M * ratio + 0.5);
    float pxB = pxA / ratio;

    vec2 cellA = vec2(ang / TAU * M, z);
    vec2 cellB = vec2(ang / TAU * MB + 0.25 * slide, z * ratio + slide);
    float a = lattice(cellA, pxA);
    float b = lattice(cellB, pxB);

    float la = 0.07 + 0.93 * clamp(u_l0, 0.0, 1.0);
    float lb = 0.07 + 0.93 * clamp(u_l1, 0.0, 1.0);
    vec3 ca = note(u_p0), cb = note(u_p1);
    if (u_video > 0.0) {                                       // the LEDs show the clip
        vec3 v = 1.3 * texture(iChannel0, fragCoord / iResolution.xy).rgb;
        ca = mix(ca, v, clamp(u_video, 0.0, 1.0));
        cb = mix(cb, v, clamp(u_video, 0.0, 1.0));
    }

    // each lattice glows faintly on its own; where their dots meet they light up white-hot
    vec3 col = 0.30 * (a * la * ca + b * lb * cb);
    float meet = a * b * la * lb;
    col += meet * (2.2 * mix(ca + cb, vec3(1.2), 0.45));

    // the kick: a ring of light running out from the far end towards the camera
    float k = clamp(u_kick, 0.0, 1.0);
    float front = mix(3.2, -1.0, 1.0 - k);
    float ring = sqrt(k) * exp(-pow((depth - front) / 0.22, 2.0));
    col += ring * (0.6 + 2.0 * (a + b)) * mix(ca + cb, vec3(1.0), 0.5);

    // the far end fades into the dark; a little glow at the vanishing point
    col *= exp(-0.35 * max(depth, 0.0));
    col += 0.04 * (la + lb) * exp(-r * 9.0) * (ca + cb);

    col = col / (1.0 + max(max(col.r, col.g), col.b) * 0.35);  // soft knee keeping the hue
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(0.4545)), 1.0);
}
