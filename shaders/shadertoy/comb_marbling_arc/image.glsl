// title: Comb marbling
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b
// iChannel1: none
// iChannel2: buffer_a
// notes: marbled paper made by the band. The paint runs out of the middle of the tray in lines, one bundle an
//        eighth note, up and down, and each hit draws a tool through it. What a stroke did stays, and the lines go on running
//        through it: the figure is every hit since the tray was last combed straight. In a bundle, the wide line is what
//        the voice sang then (its note's colour, as wide as it was loud) and the thin one a note of the
//        chord; a beat lies on black, the next on white. Each stroke is undone exactly, pixel by pixel, so the lines stay sharp.
//          u_note1      the MIDI note of the voice ({tune: voice.mp3} or {voice: {track: ..}})
//          u_level1     0..1: how loud it is: how wide its line is
//          u_note2      the note of the bass: the colour of the drop a kick lets fall
//          u_level2     0..1: how loud it is: how brightly the drops shine
//          u_note3      the note that takes the voice's line while it rests (a riff)
//          u_level3     0..1: how loud it is
//          u_chord      the chord now, packed ({struck: .., part: notes}): its three notes take turns in the thin line
//          u_guitar     0..1: how hard the chord is played: how wide that line is
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_kick_t     seconds since the last kick: a drop falls in the middle and pushes the paint out in a ring
//          u_snare_t    seconds since the last snare: a comb is drawn across the whole tray
//          u_hat_t      seconds since the last hat: one needle is
//          u_crash_t    seconds since the last crash: the middle is stirred round
//          u_bar        the song's place in bars ({bar: {steady: true}}): the paint runs, and the hand that holds the
//                       tools goes round once in four bars, so where a hit falls gives its direction
//          u_steps      steps in the bar ({groove: .., part: steps}): twice the bundles in a bar
//          u_clear      bars between two combings back to straight lines, the last half bar of them (0: never)
//          u_video      0..1: with channel1: frame, the clip is marbled instead of the lines
//          u_high       how far up the frame the middle is, in half its short side
//          u_relief     0..1: how thick the paint lies: ridges that catch the light

uniform float u_relief = 0.6;
uniform float u_video = 0.0;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord), top_ = ivec2(iResolution.xy) - 1;
    vec4 here = texelFetch(iChannel0, c, 0);
    if (u_video > 0.0) {                                                              // the clip lies on the tray instead of the lines
        float half_ = 0.5 * min(iResolution.x, iResolution.y), light;
        vec2 mid = 0.5 * iResolution.xy + vec2(0.0, u_high * half_);
        mat2 sway = swaying();
        vec4 sum = vec4(0.0);
        for (int i = 0; i < 4; i++) {
            vec4 q = undo(sway * ((fragCoord + (vec2(i & 1, i >> 1) - 0.5) * 0.5 - mid) / half_), light);
            vec2 at = (transpose(sway) * q.xy * half_ + mid) / iResolution.xy;
            at = 1.0 - abs(1.0 - mod(at, 2.0));
            sum += 0.25 * (q.w > 0.5 ? here : vec4(pow(texture(iChannel1, at).rgb, vec3(1.6)) + 1.4 * light, 0.5));
        }
        here = mix(here, sum, clamp(u_video, 0.0, 1.0));
    }
    float e = max(1.0, min(iResolution.x, iResolution.y) / 540.0);
    vec2 uv = 1.0 / iResolution.xy;
    vec2 g = vec2(texture(iChannel0, (fragCoord + vec2(e, 0.0)) * uv).a - texture(iChannel0, (fragCoord - vec2(e, 0.0)) * uv).a,
                  texture(iChannel0, (fragCoord + vec2(0.0, e)) * uv).a - texture(iChannel0, (fragCoord - vec2(0.0, e)) * uv).a);
    vec3 n = normalize(vec3(-g * 1.1 * u_relief, 1.0)), lamp = normalize(vec3(-0.45, 0.7, 0.75));
    float lit = dot(n, lamp) / lamp.z, shine = pow(max(dot(n, normalize(lamp + vec3(0.0, 0.0, 1.0))), 0.0), 60.0) - pow(normalize(lamp + vec3(0.0, 0.0, 1.0)).z, 60.0);
    vec3 col = here.rgb * mix(1.0, clamp(lit, 0.25, 1.6), u_relief) + 0.45 * u_relief * max(shine, 0.0);
    float top = max(col.r, max(col.g, col.b));
    col *= (1.0 - exp(-1.9 * top)) / max(top, 1e-4);
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    fragColor = vec4(pow(max(col, 0.0), vec3(0.80)) + (grain - 0.5) / 255.0, 1.0);
}
