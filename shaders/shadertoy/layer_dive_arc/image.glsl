// title: Layer dive (into pits of thin wavy layers, red, blue and green)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_c mipmap
// iChannel1: none
// notes: thin wavy rings with straight sides, red, blue and green in turn and all as wide, round a few pits. Every ring is a real step,
//        with a side and a shadow. We fall for ever: new layers rise out of every pit, the pits go outwards past the picture's
//        sides, and new ones open between them. Each layer keeps the chord of the moment it came out of its pit.
//          u_bar        the song's place in bars ({bar: {steady: true}}): the fall, four turns of the colours in a bar
//          u_speed      how fast we fall, 1 as drawn (hold it: it is not for a signal)
//          u_chord      the chord now, packed ({struck: .., part: notes}): the colours of the layers coming out
//          u_key        the key's tonic, 0..11 (C = 0): its chord leaves the layers red, blue and green
//          u_span       how far round the wheel the chords turn the colours, 0..1
//          u_low        how loud the bass is, 0..1: how deep the waves of the rings are
//          u_level      how loud the voice is, 0..1: the light
//          u_play       how loud the guitar is, 0..1: how bright the lips of the layers are
//          u_kick_t     seconds since the last kick: the light beats
//          u_kick       how hard that is, 0..2
//          u_snare_t    seconds since the last snare: the layers of one colour light up, another colour each beat
//          u_hat_t      seconds since the last hat: bits of the lips glint
//          u_crash_t    seconds since the last crash: all goes grey, and the colour comes back out of the pits
//          u_rings      how many times the three colours fit in the short side of the picture: more is finer (hold it)
//          u_ripple     how deep the waves are, 1 as drawn, 0 none
//          u_steep      how high the steps are, 1 as drawn: less is flatter
//          u_sway       how much the camera leans, 0..2
//          u_glow       how much light the lens spreads, 0..2
//          u_fine       1 draft, 2 fine, 3 finer: how many times a side each point is drawn

uniform float u_glow = 1.0;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y), unit = max(log2(side / 540.0), 0.0);
    vec2 uv = fragCoord / iResolution.xy;
    vec3 col = textureLod(iChannel0, uv, 0.0).rgb, glow = vec3(0.0);
    for (int k = 0; k < 4; k++) for (int i = 0; i < 4; i++) {
        float l = unit + 1.0 + float(i);
        glow += 0.0625 * textureLod(iChannel0, uv + vec2(k % 2 * 2 - 1, k / 2 * 2 - 1) * 0.5 * exp2(l) / iResolution.xy, l).rgb;
    }
    col += glow * 0.16 * u_glow;
    col = min(col, 0.8 + 0.2 * (1.0 - exp(-max(col - 0.8, 0.0) / 0.2)));
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    fragColor = vec4(col + (grain - 0.5) / 255.0, 1.0);
}
