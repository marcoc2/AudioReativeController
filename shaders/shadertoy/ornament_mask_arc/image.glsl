// title: Ornament mask (two neon colours, grown by the music)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_a
// notes: a mirrored mask of volutes and flames in two neon colours on black (motif from the visuals of Pai Lactobacillus for the
//        ATLANTIS festival; drawn from scratch). Each instrument grows its own part of it while it sounds, and the part draws
//        back when it rests; a high note rolls its volutes up tight, a low one opens them:
//        the voice the whiskers and the mouth, the chord the crown (a pair of horns for each of its notes, as loud as the
//        guitar), the bass the beard, the organ the wings behind, a riff the crest on top.
//        The two colours are the chord's root and the one across the wheel from it.
//          u_voice      the voice's level, 0..1: the whiskers grow
//          u_note       the note it sings (MIDI pitch): how tight they roll
//          u_low        its lowest note, where they are open
//          u_mouth      how far the mouth is open, 0..1
//          u_bass       the bass's level, 0..1: the beard
//          u_bass_note  the note it plays
//          u_bass_low   its lowest note
//          u_play       the guitar's level, 0..1: the crown
//          u_chord      the chord now, packed ({struck: .., part: notes}): each note's height rolls a pair of horns
//          u_haze       the organ's level, 0..1: the wings
//          u_riff       the riff's level, 0..1: the crest
//          u_riff_note  the note it plays
//          u_riff_low   its lowest note
//          u_kick_t     seconds since the last kick: the mask jumps, a ring runs out through the lines round it
//          u_open       0..1 before a kick ({before: ..}): the eyes open for it
//          u_snare_t    seconds since the last snare: every outline white
//          u_hat_t      seconds since the last hat: the beads
//          u_crash_t    seconds since the last crash: the two colours change places, the ground lights
//          u_bar        the song's place in bars ({bar: {steady: true}})
//          u_cut        bars a mask lasts before another (0: always the first)
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_pair       how far round the wheel the second colour is from the first
//          u_high       how far up the frame the mask sits, in half its short side

uniform float u_mouth = 0.5;
uniform float u_chord = 12848.0;
uniform float u_voice = 0.8;
uniform float u_kick_t = 0.2;
uniform float u_open = 0.0;
uniform float u_snare_t = 9.0;
uniform float u_hat_t = 9.0;
uniform float u_crash_t = 9.0;
uniform float u_bar = 0.2;
uniform float u_cut = 4.0;
uniform float u_key = 0.0;
uniform float u_hue = 0.95;
uniform float u_pair = 0.5;
uniform float u_high = 0.0;

vec3 cA, cB;
float kick, snare, hat, crash, px;

vec3 hueOf(float h) { return clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0) * 0.95 + 0.05; }
float ink(float d) { return clamp(0.5 - d / px, 0.0, 1.0); }

// the nearest volute of a part: d outside it, along it, across it (-1..1), and whether it is hollow
vec4 part(int which, vec2 p) {
    vec4 best = vec4(9.0, 0.0, 0.0, 0.0);
    for (int i = 0; i < ROWS; i++) {
        vec4 me = texelFetch(iChannel0, ivec2(PTS + 1, i), 0);
        if (int(me.x + 0.5) != which) continue;
        vec4 box = texelFetch(iChannel0, ivec2(PTS, i), 0);
        vec2 far = max(max(box.xy - p, p - box.zw), 0.0);
        if (length(far) > best.x) continue;
        vec4 a = texelFetch(iChannel0, ivec2(0, i), 0);
        for (int j = 1; j < PTS; j++) {
            vec4 b = texelFetch(iChannel0, ivec2(j, i), 0);
            vec2 l = b.xy - a.xy, q = p - a.xy;
            float h = clamp(dot(q, l) / max(dot(l, l), 1e-9), 0.0, 1.0), w = mix(a.z, b.z, h), r = length(q - l * h), d = r - w;
            if (d < best.x) best = vec4(d, mix(a.w, b.w, h), sign(l.x * q.y - l.y * q.x) * r / max(w, 1e-4), me.y);
            a = b;
        }
    }
    return best;
}

// a part over what is there: a black gap round it, its outline, its body
void paint(inout vec3 col, vec4 v, vec3 one, vec3 two, float beads) {
    float edge = 0.0055;
    col *= 1.0 - ink(v.x - 0.016);
    vec3 line = mix(one, vec3(1.35), snare);
    col += line * 0.30 * exp(-max(v.x, 0.0) * 34.0) * (1.0 + 1.2 * snare);                 // its light
    if (v.x > px) return;
    float along_ = 0.62 + 0.38 * smoothstep(1.0, 0.2, v.y), up = 0.80 + 0.28 * v.z * 0.6;  // a little round
    vec3 solid = one * along_ * up, hollow = vec3(0.0);
    hollow = mix(hollow, two * along_, ink(v.x + 0.021));
    vec3 body = mix(solid, hollow, v.w);
    // beads down its middle, that light on a hat
    float at = v.y * 9.0, dot_ = smoothstep(0.42, 0.34, length(vec2((fract(at) - 0.5) * 1.5, v.z * 0.95))) * step(0.6, at) * step(at, 7.0);
    body = mix(body, mix(v.w > 0.5 ? vec3(0.0) : two * 0.55, vec3(1.3), beads * hat), dot_ * beads);
    body = mix(body, line * 1.12, ink(abs(v.x + edge) - edge));
    col = mix(col, body, ink(v.x));
}

float rhombus(vec2 p, vec2 b) { p = abs(p); return (p.x * b.y + p.y * b.x - b.x * b.y) / length(b); }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float short_ = min(iResolution.x, iResolution.y);
    px = 2.4 / short_;
    kick = exp(-max(u_kick_t, 0.0) * 7.0); snare = exp(-max(u_snare_t, 0.0) * 7.0); hat = exp(-max(u_hat_t, 0.0) * 11.0); crash = exp(-max(u_crash_t, 0.0) * 2.2);
    int v = int(u_chord + 0.5);
    float root = v > 0 ? float(v % 128) : u_key, hue = u_hue + mod(7.0 * (root - floor(u_key + 0.5)), 12.0) / 12.0;
    cA = hueOf(hue); cB = hueOf(hue + u_pair);
    if (u_crash_t < 0.47) { vec3 t = cA; cA = cB; cB = t; }
    float m = u_cut > 0.0 ? floor(u_bar / u_cut + 1e-4) : 0.0, in_ = u_cut > 0.0 ? fract(u_bar / u_cut + 1e-4) : 0.5;

    vec2 uv = (2.0 * fragCoord - iResolution.xy) / short_ - vec2(0.0, u_high);
    uv *= 1.15 - 0.07 * in_ - 0.035 * kick;                              // it comes nearer; a kick throws it at us
    uv.y -= 0.02;
    float yaw = 0.16 * sin(u_bar * 1.5708 * 0.5);                        // it turns its head, two bars each way
    uv /= 1.0 + yaw * uv.x * 0.55;
    vec2 back = uv + vec2(yaw * 0.22, 0.0), mid = uv, front = uv - vec2(yaw * 0.20, 0.0);
    back.x = abs(back.x); front.x = abs(front.x); vec2 crown = abs(uv + vec2(yaw * 0.10, 0.0)) * vec2(1.0, sign(uv.y)); mid.x = abs(mid.x);

    vec4 wings = part(WINGS, back), horns = part(CROWN, crown), beard = part(BEARD, mid), hairs = part(WHISKERS, front), blades = part(BLADES, front), crest = part(CREST, mid);
    float open_ = 0.30 + 0.70 * max(u_open, exp(-max(u_kick_t, 0.0) * 3.2)), tilt = 0.30 + 0.28 * sin(m * 1.9);

    // the head
    vec2 h = front;
    float jaw = h.x * (1.0 + 0.55 * max(-h.y, 0.0) + 0.10 * h.y), head = (length(vec2(jaw * 1.18, h.y * 0.80 - 0.02)) - 0.45) * 0.85;
    float all_ = min(min(min(wings.x, horns.x), min(beard.x, hairs.x)), min(crest.x, head));

    // round it all: its own outline again and again, running out with the beats
    float away = max(all_, 0.0), lines = oaWave(away * 9.0 - u_bar * 4.0, px * 9.0), ring = exp(-pow((away - u_kick_t * 1.5) * 9.0, 2.0)) * exp(-u_kick_t * 2.0);
    vec3 col = (mod(floor(away * 9.0 - u_bar * 4.0 + 0.25), 2.0) < 0.5 ? cA : cB) * (0.030 + (0.13 + 0.95 * ring) * smoothstep(0.55, 0.95, lines)) * exp(-away * 1.7);
    float beam = oaWave(atan(uv.x, uv.y) / OA_TAU * 24.0, px * 24.0 / OA_TAU / max(length(uv), 0.05));
    col += crash * cB * (0.10 + 0.42 * smoothstep(-0.1, 0.1, beam) * smoothstep(0.1, 0.9, length(uv)));

    paint(col, wings, cB * 0.80, cA * 0.55, 0.0);
    paint(col, horns, cA, cB, 1.0);
    paint(col, crest, mix(cB, vec3(1.0), 0.15), cA, 1.0);
    paint(col, beard, cB, cA, 1.0);

    // the head's plate: black, an outline, and fine lines that follow it
    col *= 1.0 - ink(head - 0.016);
    vec3 line = mix(cA, vec3(1.35), snare);
    float inner = oaWave(head * 26.0 + u_bar, px * 26.0) * smoothstep(-0.30, -0.02, head);
    vec3 skin = mix(cA * 0.05, cB * 0.34, smoothstep(0.4, 0.8, inner) * 0.8);
    skin = mix(skin, line, ink(abs(head + 0.007) - 0.006));
    col = mix(col, skin, ink(head));

    // the forehead's jewel, the nose, the chin
    float jewel = rhombus(h - vec2(0.0, 0.345), vec2(0.060, 0.115)), nose = min(rhombus(h - vec2(0.0, 0.05), vec2(0.030, 0.20)), rhombus(h - vec2(0.030, -0.135), vec2(0.050, 0.035)));
    col = mix(col, mix(vec3(0.0), mix(cB, vec3(1.3), kick), ink(jewel + 0.022)), ink(jewel)); col = mix(col, line, ink(abs(jewel) - 0.005));
    col = mix(col, cA * 0.95, ink(nose)); col = mix(col, vec3(0.0), ink(abs(nose - 0.010) - 0.005));

    // the mouth: lips that open with the voice, teeth
    vec2 q = h - vec2(0.0, -0.315);
    float gape = 0.018 + 0.105 * u_mouth, half_ = 0.175, arch = 1.0 - pow(min(q.x / half_, 1.0), 2.0), dip = 0.020 * exp(-pow(q.x * 28.0, 2.0));
    float hole = max(abs(q.y + 0.030 * (1.0 - arch) * -1.0) - gape * arch, q.x - half_), lips = max(abs(q.y - 0.030 * (1.0 - arch)) - gape * arch - 0.034 * sqrt(max(arch, 0.0)) + dip * step(0.0, q.y), q.x - half_ - 0.02);
    col = mix(col, vec3(0.0), ink(lips - 0.014));
    col = mix(col, cB, ink(lips));
    col = mix(col, vec3(0.0), ink(hole));
    float tooth = max(hole + 0.006, abs(fract(q.x / 0.034) - 0.5) * 0.034 * 1.6 + abs(q.y - 0.030 * (1.0 - arch)) * -0.9 + gape * arch * 0.42 - 0.008);
    col = mix(col, vec3(0.95), ink(tooth) * smoothstep(0.03, 0.06, gape));

    // the eyes
    vec2 e = h - vec2(0.198, 0.055), er = vec2(e.x * cos(tilt) + e.y * sin(tilt), e.y * cos(tilt) - e.x * sin(tilt));
    float lid = 0.075 * open_, al = 1.0 - pow(min(abs(er.x) / 0.132, 1.0), 1.7), eye = max(abs(er.y) - lid * al, abs(er.x) - 0.132) * 0.85;
    float side = sign(uv.x - yaw * 0.20), look = 0.030 * sin(u_bar * 3.14159) * side;
    float r = length(er - vec2(look, 0.0)), slit = length((er - vec2(look, 0.0)) * vec2(2.6 - 1.2 * kick, 1.0)) - 0.042;
    col = mix(col, vec3(0.0), ink(eye - 0.026));
    col += cA * 0.55 * exp(-max(eye, 0.0) * 26.0) * open_ * (0.4 + kick);
    col = mix(col, line, ink(abs(eye - 0.013) - 0.0055));
    vec3 ball = mix(vec3(1.0), cA, 0.12);
    vec3 iris = mix(cB, cA, smoothstep(0.034, 0.044, r)) * (0.75 + 0.35 * oaWave(atan(er.y, er.x - look) * 14.0 / OA_TAU, 0.1));
    ball = mix(ball, iris, ink(r - 0.060)); ball = mix(ball, vec3(0.0), ink(abs(r - 0.060) - 0.004)); ball = mix(ball, vec3(0.0), ink(slit));
    ball = mix(ball, vec3(1.0), ink(length(er - vec2(look - 0.018, 0.020)) - 0.010));
    col = mix(col, ball, ink(eye));

    paint(col, blades, cA, cB, 0.0);
    paint(col, hairs, mix(cA, vec3(1.0), 0.10 + 0.25 * u_voice), cB, 1.0);

    float lum = max(col.r, max(col.g, col.b));
    col = col / (1.0 + 0.10 * lum) * 1.10;
    vec2 vg = fragCoord / iResolution.xy - 0.5;
    col *= 1.0 - 0.5 * dot(vg, vg);
    fragColor = vec4(clamp(col, 0.0, 1.0) + (oaHash(fragCoord) - 0.5) / 255.0, 1.0);
}
