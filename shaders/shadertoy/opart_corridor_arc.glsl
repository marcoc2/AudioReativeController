// title: Op-art corridor (the bar you fly through)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: an endless flight down an op-art corridor that is the song's grid seen in perspective
//        (motif from Pai Lactobacillus's Visual Therapy 17: rainbow frames nested round black
//        and white panels, beams at the corners; written from scratch, patterns in
//        shaders/lib/opart.glsl). A gate every beat, a bigger striped one on beat 1, a room
//        between gates. The floor is a drum machine: three lanes (kick, snare, hat) of one tile
//        a step, the bar's pattern written on it ahead of the camera, each lit tile reaching
//        the "now" line, a little ahead of the camera, as it sounds. The cross-section has the
//        bar's symmetry: 4/4 four sides, 5/4 five, 3/4 and 6/4 six. Every few bars the corridor
//        turns a corner into rooms with other patterns. Black and white is the rhythm, the
//        rainbow is the chord.
//          u_travel    the song's place in bars ({bar: {steady: true}}): the flight
//          u_steps     steps in the bar, a sixteenth each ({groove: .., part: steps}): the beats,
//                      so the gates, and the number of sides
//          u_kicks     the kick lane: the bar's pattern of hits ({groove: ..})
//          u_kicks_next    ... and the next bar's ({groove: .., ago: -1})
//          u_snares    the snare lane, this bar
//          u_snares_next   the snare lane, the next bar
//          u_hats      the hat lane, this bar
//          u_hats_next     the hat lane, the next bar
//          u_kick      pulse 1 -> 0: the corridor punches outward, the kick's tile and the rings
//                      on the walls jump
//          u_snare     pulse 1 -> 0: a wave of black for white runs down the corridor
//          u_hat       pulse 1 -> 0: the hat's tile flares and the dots on the walls swell
//          u_hue       the rainbow's middle, 0..1 round the wheel (harmony:)
//          u_spread    how much of the wheel the rainbow covers each way from u_hue (0.5: all)
//          u_tension   0..1: the rainbow's bands finer, up to moire (chord: part: tension)
//          u_size      how many rainbow frames are nested round each panel (chord: part: size)
//          u_sides     sides of the corridor, 3..8; 0 takes them from the bar
//          u_corner    bars between corners (at least 4; 0: always straight)
//          u_corner_at     the bar a corner falls on (the others count from it)
//          u_gloss     0..1: how much the floor and the walls mirror

#include "opart.glsl"
#include "fly.glsl"

uniform float u_travel = 0.0;
uniform float u_steps = 16.0;
uniform float u_kicks = 257.0;
uniform float u_kicks_next = 257.0;
uniform float u_snares = 4112.0;
uniform float u_snares_next = 4112.0;
uniform float u_hats = 21845.0;
uniform float u_hats_next = 21845.0;
uniform float u_kick = 0.0;
uniform float u_snare = 0.0;
uniform float u_hat = 0.0;
uniform float u_hue = 0.6;
uniform float u_spread = 0.26;
uniform float u_tension = 0.0;
uniform float u_size = 3.0;
uniform float u_sides = 0.0;
uniform float u_corner = 8.0;
uniform float u_corner_at = 0.0;
uniform float u_gloss = 0.35;

// lengths in half-widths of the corridor; s runs along it, 0 at the "now" line
const float BEAT = 1.8;       // from gate to gate
const float NOW = 1.7;        // the now line's distance ahead of the camera
const float BEND = 1.9;       // a corner's radius, along the middle
const float ARC = BEND * 1.5707963;
const float FAR = 30.0;
const float LENS = 1.0;       // focal length, in half the frame's short side
const float LANES = 0.86;     // the three lanes' share of the floor
const int AA = 2;             // samples a pixel, each way

// set once a frame in mainImage
float steps, beats, barLen, sides, faceHalf, barAt, barPhase, every, bendS, bendDir;

float hash1(float n) { return fract(sin(n * 12.9898) * 43758.5453); }

float bitAt(float bits, float k) { return mod(floor(bits / exp2(k) + 1e-4), 2.0); }

// the corridor's own coordinates of a point: x across, y up, s along; squeeze is how much of s
// is left in real length there (less than 1 inside a bend)
vec3 along(vec3 p, out float squeeze) {
    squeeze = 1.0;
    if (every <= 0.0) return vec3(p.x, p.y, p.z - NOW);
    p.x *= bendDir;
    float s, x;
    if (p.z <= 0.0) { s = bendS + p.z; x = p.x; }
    else if (p.x > BEND) { s = bendS + ARC + p.x - BEND; x = BEND - p.z; }
    else {
        vec2 c = vec2(BEND - p.x, p.z);
        float r = length(c);
        s = bendS + BEND * atan(c.y, max(c.x, 1e-5));
        x = BEND - r;
        squeeze = clamp(r / BEND, 0.05, 1.0);
    }
    return vec3(x * bendDir, p.y, s);
}

// the middle of the corridor at s, and the way it runs there (an angle from +z towards +x)
vec3 middle(float s, out float heading) {
    heading = 0.0;
    if (every <= 0.0) return vec3(0.0, 0.0, s + NOW);
    float a = clamp((s - bendS) / ARC, 0.0, 1.0) * 1.5707963;
    vec3 p = vec3(BEND * (1.0 - cos(a)), 0.0, BEND * sin(a));
    if (s < bendS) p = vec3(0.0, 0.0, s - bendS);
    if (s > bendS + ARC) p.x += s - bendS - ARC;
    p.x *= bendDir;
    heading = a * bendDir;
    return p;
}

// the cross-section: which side a point is nearest (0 the floor), how far across it (v, -1..1)
// and how far inside the wall (in)
void section(vec2 p, out float side, out float v, out float in_) {
    float a = atan(p.x, -p.y), sector = OA_TAU / sides;
    side = floor(a / sector + 0.5);
    float b = side * sector, c = cos(b), s = sin(b);
    in_ = 1.0 - dot(p, vec2(s, -c));
    v = dot(p, vec2(c, s)) / faceHalf;
    side = mod(side, sides);
}

// the gate nearest s: its beat in the song, and its size
float gateOf(float s, out float beatIn, out float bar) {
    float q = barPhase * beats + s / BEAT, k = floor(q + 0.5);
    bar = floor(k / beats);
    beatIn = k - bar * beats;
    return (k - q) * BEAT;                  // from the point to it, along s
}

float map(vec3 p, out float gate) {
    float squeeze, side, v, in_, beatIn, bar;
    vec3 q = along(p, squeeze);
    section(q.xy, side, v, in_);
    float ds = abs(gateOf(q.z, beatIn, bar)) * squeeze;
    bool one = beatIn < 0.5;
    // the gates stand on the floor and leave it clear: over it, the walls' own
    float wall = in_;
    if (side < 0.5) {
        float sector = OA_TAU / sides;
        wall = 1.0 - (1.0 - in_) * cos(sector) - abs(v) * faceHalf * sin(sector);
    }
    vec2 g = vec2(wall - (one ? 0.17 : 0.075), ds - (one ? 0.13 : 0.055));
    float d = min(max(g.x, g.y), 0.0) + length(max(g, 0.0));
    float corner = (1.0 - abs(v)) * faceHalf - 0.045;               // a beam along each edge
    float beam = min(max(corner, in_ - 0.045), 0.0) + length(max(vec2(corner, in_ - 0.045), 0.0));
    gate = d < min(in_, beam) ? 1.0 : beam < in_ ? 2.0 : 0.0;
    return min(min(d, beam), in_);
}

vec3 normalAt(vec3 p) {
    vec2 e = vec2(0.0015, -0.0015);
    float g;
    return normalize(e.xyy * map(p + e.xyy, g) + e.yyx * map(p + e.yyx, g)
                     + e.yxy * map(p + e.yxy, g) + e.xxx * map(p + e.xxx, g));
}

// the snare's wave: how far black and white are swapped at s
float swapAt(float s) {
    if (u_snare <= 0.0) return 0.0;
    float head = (1.0 - u_snare) * 20.0 - 1.5;
    return smoothstep(head - 7.0, head - 6.0, s) * (1.0 - smoothstep(head, head + 0.6, s));
}

vec3 rainbow(float x) { return foil(x * (1.0 + 2.5 * u_tension), u_hue, u_spread); }

// the drum machine: one lane's tile at x (0..1 across the lane) and q (steps from the bar's 1)
vec3 lane(int which, float x, float q, float s, vec2 w, out float lit) {
    float k = floor(q), bar = floor(k / steps), stepIn = k - bar * steps, y = q - k;
    float now = barPhase * steps;
    float bits = which == 0 ? (bar < 0.5 ? u_kicks : u_kicks_next)
               : which == 1 ? (bar < 0.5 ? u_snares : u_snares_next)
                            : (bar < 0.5 ? u_hats : u_hats_next);
    float pulse = which == 0 ? u_kick : which == 1 ? u_snare : u_hat;
    float on = (bar < -0.5 || bar > 1.5) ? 0.0 : bitAt(bits, stepIn);
    float away = q - now;
    float known = 1.0 - smoothstep(0.80, 1.0, away / steps);          // the pattern fades in a bar ahead
    float gone = 1.0 - smoothstep(0.0, 1.0, now - k - 0.35);          // and goes out once it has sounded
    on *= known * gone;
    vec2 edge = min(vec2(x, y), 1.0 - vec2(x, y)) - vec2(0.07, 0.10);
    float tile = clamp(0.5 + min(edge.x / max(w.x, 1e-4), edge.y / max(w.y, 1e-4)), 0.0, 1.0);
    // a step's own pattern: the kick's rings, the snare's checker, the hat's dots
    vec2 uv = vec2(x, y);
    float ink = which == 0 ? opart(4, uv, u_kick, w) : which == 1 ? opart(0, uv * 2.0, 0.0, w * 2.0)
                           : opart(2, uv * 2.0, u_hat, w * 2.0);
    float downbeat = step(mod(stepIn, 4.0), 0.5);
    vec3 off = vec3(0.07 + 0.13 * downbeat);
    vec3 face = mix(rainbow(0.25 * float(which) + 0.1), vec3(1.0), ink);
    float hot = on * exp(-1.1 * max(away - 1.0, 0.0)) * smoothstep(-1.2, 0.0, away);     // reaching now
    face = mix(face, vec3(1.0), 0.65 * pulse * hot);
    lit = tile * on * (0.3 + 1.6 * pulse * hot);
    // behind the line the steps are played: the lanes are only their patterns, dim
    off = mix(off, mix(rainbow(0.25 * float(which) + 0.1), vec3(1.0), ink) * 0.30, smoothstep(0.0, 0.25, -away));
    return mix(vec3(0.0), mix(off, face, on), tile);
}

// the picture on the corridor at a point: its colour, and how much light it gives off
vec3 paint(vec3 q, float kind, vec3 n, vec3 rd, float t, float px, float squeeze, out float glow, out float gloss) {
    float side, v, in_;
    section(q.xy, side, v, in_);
    glow = 0.0;
    gloss = u_gloss;
    float s = q.z, beatIn, bar, c = t * px;
    float swap = swapAt(s);
    if (kind > 0.5 && kind < 1.5) {                                   // a gate
        float ds = gateOf(s, beatIn, bar);
        bool one = beatIn < 0.5;
        float w = c * 6.0;
        float across = (v * faceHalf) * (one ? 2.5 : 4.0);
        vec3 col = one ? vec3(0.5 + 0.5 * oaWave(across + 0.25 + (in_ + ds) * 2.5, w * 0.7))
                       : rainbow(across * 0.5 + side / sides);
        if (one) col = mix(col, 1.0 - col, swap);
        float here = exp(-2.2 * abs(s)) * (s > -0.8 ? 1.0 : 0.0);     // it flares crossing now
        glow = here * (one ? 1.0 : 0.45);
        return mix(col, vec3(1.0), 0.5 * here);
    }
    // a pixel's size on the wall: along the corridor and across the side
    float facing = max(abs(dot(rd, n)), 0.03), stretch = sqrt(max(0.0, 1.0 - facing * facing)) / facing;
    vec2 w = c * vec2(1.0 + stretch, 1.0 + 0.35 * stretch) / vec2(squeeze, 1.0);
    if (kind > 1.5) {                                                 // the beams: dashes, a step each
        float steps4 = (barPhase * beats + s / BEAT) * 2.0;
        float b = 0.5 + 0.5 * oaWave(steps4, w.x * 2.0 / BEAT);
        gloss = 0.0;
        return mix(vec3(0.02), rainbow(side / sides + 0.35) * 1.05, b);
    }
    float q4 = barPhase * steps + s / (BEAT * beats / steps);
    if (side < 0.5 && abs(v) < LANES) {                               // the drum machine
        float x = (v / LANES * 0.5 + 0.5) * 3.0, l = floor(x);
        float laneW = LANES * faceHalf * 2.0 / 3.0, stepL = BEAT * beats / steps, lit;
        vec3 col = lane(int(l), x - l, q4, s, vec2(w.y / laneW, w.x / stepL), lit);
        glow = lit;
        float line = exp(-pow(s / 0.035, 2.0));                       // the now line
        float ds = abs(gateOf(s, beatIn, bar)), one = 1.0 - step(0.5, beatIn);
        float mark = clamp(0.5 + (0.016 + 0.022 * one - ds) / max(w.x, 1e-4), 0.0, 1.0);    // the beats, ruled
        col = mix(col, mix(rainbow(v), vec3(1.0), one), mark);
        gloss *= 0.8;
        return mix(col, vec3(1.0), 0.9 * line);
    }
    // a room between two gates: a panel of op-art, rainbow frames nested round it
    float qb = barPhase * beats + s / BEAT, room = floor(qb), u = qb - room;
    bar = floor(room / beats);
    float inBar = room - bar * beats, barNo = barAt + bar;
    float part = every > 0.0 ? floor((barNo + (inBar + 0.5) / beats - u_corner_at) / every) : 0.0;
    if (side < 0.5) {                                                 // the floor beside the lanes
        vec2 uv = vec2(qb * 4.0, v * faceHalf * 5.0);
        float b = opart(0, uv, 0.0, w * vec2(4.0 / BEAT, 5.0));
        return vec3(mix(b, 1.0 - b, swap));
    }
    vec2 pos = vec2((u - 0.5) * BEAT, v * faceHalf);                  // from the panel's middle, in real length
    vec2 half_ = vec2(0.5 * BEAT, faceHalf);
    float fromEdge = min(half_.x - abs(pos.x), half_.y - abs(pos.y)); // nested frames: how far in
    float frames = clamp(floor(u_size + 0.5), 1.0, 7.0), band = 0.40 * min(half_.x, half_.y) / 3.0;
    float rim = frames * band;
    rim = min(rim, 0.72 * min(half_.x, half_.y));
    if (fromEdge < rim) {
        float f = fromEdge / rim * frames, wf = max(w.x, w.y) * frames / rim;
        vec3 r = rainbow((f - 0.5) * 0.5 + 0.5 * mod(room + side, 2.0));
        float line = clamp(0.5 + (0.5 - abs(fract(f) - 0.5) - 0.09) / max(wf, 1e-3), 0.0, 1.0);
        return r * mix(1.0, line, 1.0 - smoothstep(0.4, 1.2, wf));
    }
    // which pattern: a kit of three to a stretch between corners, dealt over the sides and beats
    float deal = mod(inBar + side * 2.0, 3.0), base = floor(hash1(part * 7.3 + 1.7) * 9.0);
    int id = int(mod(base + deal * (1.0 + floor(hash1(part * 3.1 + 0.4) * 3.0)), 9.0));
    float cells = (id == 4 || id == 5 || id == 8) ? 1.0 : id == 7 ? 1.0 : id == 6 ? 2.0 : 3.0;
    vec2 in2 = half_ - rim;
    float unit = 2.0 * min(in2.x, in2.y) / cells;
    float phase = id == 4 || id == 5 || id == 8 ? 0.6 * u_kick + u_travel * beats * 0.25 : id == 2 ? u_hat : 0.0;
    if (id == 1 || id == 3 || id == 6) phase = u_travel * beats * 0.25;
    vec2 uv = pos / unit + 0.5 * mod(cells, 2.0);
    float b = opart(id, uv, phase, w / unit);
    return vec3(mix(b, 1.0 - b, swap));
}

vec3 look(vec3 ro, vec3 rd, float px) {
    vec3 col = vec3(0.0);
    float through = 1.0, far = 0.0;
    for (int bounce = 0; bounce < 2; bounce++) {
        float t = 0.0, kind = 0.0, d = 0.0;
        for (int i = 0; i < 110; i++) {
            d = map(ro + rd * t, kind);
            if (d < 0.0006 * (1.0 + t) || far + t > FAR) break;
            t += d * 0.92;
        }
        vec3 p = ro + rd * t;
        float squeeze, glow, gloss;
        vec3 q = along(p, squeeze), n = normalAt(p);
        vec3 here = paint(q, kind, n, rd, far + t, px, squeeze, glow, gloss);
        float light = 0.88 + 0.12 * abs(n.y);
        here = here * light + here * glow;
        far += t;
        float fog = exp(-pow(far / 17.0, 2.5));
        float fresnel = gloss * (0.25 + 0.75 * pow(1.0 - max(dot(-rd, n), 0.0), 3.0));
        if (bounce > 0) fresnel = 0.0;
        col += through * fog * here * (1.0 - 0.6 * fresnel);
        through *= fog * fresnel;
        if (through < 0.02) break;
        ro = p + n * 0.004;
        rd = reflect(rd, n);
    }
    return col;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    steps = clamp(floor(u_steps + 0.5), 4.0, 24.0);
    beats = max(1.0, floor(steps / 4.0 + 0.5));
    barLen = beats * BEAT;
    sides = floor(u_sides + 0.5);
    if (sides < 3.0) sides = beats == 3.0 ? 6.0 : clamp(beats, 4.0, 8.0);
    sides = min(sides, 8.0);
    faceHalf = tan(0.5 * OA_TAU / sides);
    barAt = floor(u_travel);
    barPhase = u_travel - barAt;
    // the corner ahead: the first one whose bend the camera has not left; far enough apart for
    // the fog to hide the one after
    every = u_corner > 0.5 ? max(floor(u_corner + 0.5), ceil(FAR / barLen)) : 0.0;
    float m = 0.0;
    if (every > 0.0) {
        m = ceil((u_travel - (NOW + 0.3 + 0.5 * ARC) / barLen - u_corner_at) / every);
        bendS = (m * every + u_corner_at - u_travel) * barLen - 0.5 * ARC;
        bendDir = hash1(m * 1.37 + 0.2) < 0.5 ? -1.0 : 1.0;
    }
    float h0, h1;
    vec3 ro = middle(-NOW, h0);
    middle(-NOW + 1.1, h1);
    float sway = sin(u_travel * 1.5707963);
    ro += vec3(cos(h0), 0.0, -sin(h0)) * 0.10 * sway + vec3(0.0, 0.06, 0.0);
    float yaw = 0.5 * (h0 + h1) - 0.03 * sway, pitch = -0.10, roll = 0.35 * (h1 - h0) + 0.03 * sway;
    vec3 f = vec3(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch));
    vec3 r = vec3(cos(yaw), 0.0, -sin(yaw)), up = cross(f, r);
    float cr = cos(roll), sr = sin(roll);
    vec3 r2 = r * cr + up * sr;
    up = up * cr - r * sr;
    if (flying()) {                                     // off the corridor's middle (its half width is 1), and where it looks down it
        ro += r2 * u_eye_x + up * u_eye_y; f = normalize(f * max(u_to_z, 0.1) + r2 * (u_to_x - u_eye_x) + up * (u_to_y - u_eye_y));
        r2 = normalize(cross(vec3(0.0, 1.0, 0.0), f)); up = cross(f, r2);
    }
    float half_ = 0.5 * min(iResolution.x, iResolution.y), lens = LENS * (1.0 - 0.13 * u_kick * u_kick);
    float px = 1.0 / (half_ * lens * float(AA));
    vec3 col = vec3(0.0);
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        vec2 uv = (fragCoord + o - 0.5 * iResolution.xy) / half_;
        uv = flyUv(uv, LENS);
        col += clamp(look(ro, normalize(f * lens + r2 * uv.x + up * uv.y), px), 0.0, 1.0);
    }
    fragColor = vec4(col / float(AA * AA), 1.0);
}
