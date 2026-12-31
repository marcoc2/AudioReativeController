// title: Bloom garden (flowers made of flowers under one film of light: points on black, petals, ivory, cobalt, and black again)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b mipmap
// iChannel1: none
// notes: large flowers lie over each other like scales; rings of small flowers close in on the middle of each, and rings of dots on
//        the middle of each of those. The drawing stands still. All of it plays one film of colours, some places sooner: the dots
//        before the ground, a small flower's middle before its rim, the picture's middle before its corners, and the large flowers'
//        middles last. So points light up on black, open into petals, run together into ivory, and the next colour eats them from
//        within. Hits, chords and levels travel outwards the same way. With camera: in the layer, the plane is z = 0.
//          u_bar        the song's place in bars ({bar: {steady: true}}): the clock of the film
//          u_from       the bar at which the film begins, on black
//          u_bars       how many bars the film takes: two bright waves, then a dim one
//          u_memory     how many bars later the picture's sides (half a width from the middle: twice this) play what the middle plays, 0..2
//          u_chord      the chord now, packed ({struck: .., part: notes}): turns the film's colours a little
//          u_key        the key's tonic, 0..11 (C = 0): its chord leaves the colours as they are
//          u_span       how far round the wheel the chords turn the colours, 0..1
//          u_level      how loud the voice is, 0..1: how light it all is
//          u_play       how loud the guitar is, 0..1: the threads between the dots light up, and the dots grow longer
//          u_low        how loud the bass is, 0..1: how large the dots are
//          u_kick_t     seconds since the last kick: the dots swell
//          u_snare_t    seconds since the last snare: the dots run ahead of the film
//          u_hat_t      seconds since the last hat: some dots twinkle
//          u_crash_t    seconds since the last crash: a front of light runs outwards
//          u_form       how far the dots are drawn out into rays along the film's second half and its next lap, 0..1
//          u_size       the dots' size, 1 as drawn
//          u_zoom       how near it is, 1 as drawn
//          u_rainbow    how far apart the three colours play the film, 0..2
//          u_sharp      how hard the outlines are, 0..2
//          u_lens       how much light the lens spreads
//          u_fringe     how far the lens parts the colours, 0..2
//          u_fine       1 draft, 2 fine, 3 finer: how many times a side each point is drawn

uniform float u_sharp = 1.0;
uniform float u_lens = 0.5;
uniform float u_fringe = 1.0;

vec3 split(vec2 uv, vec2 part, float l) {
    return vec3(textureLod(iChannel0, uv + part, l).r, textureLod(iChannel0, uv, l).g, textureLod(iChannel0, uv - part, l).b);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y), unit = max(log2(side / 540.0), 0.0);
    vec2 uv = fragCoord / iResolution.xy, off = (fragCoord - 0.5 * iResolution.xy) / side;
    vec2 part = vec2(0.0011, 0.0004) * u_fringe * side / iResolution.xy;
    vec3 col = split(uv, part, 0.0), soft = vec3(0.0), glow = vec3(0.0);
    for (int k = 0; k < 4; k++) {
        vec2 o = vec2(k % 2 * 2 - 1, k / 2 * 2 - 1);
        soft += 0.25 * split(uv + o * 1.5 * exp2(unit) / iResolution.xy, part, unit + 1.0);
        for (int i = 0; i < 4; i++) {
            float l = unit + 2.0 + float(i);
            glow += 0.0625 * max(textureLod(iChannel0, uv + o * 0.5 * exp2(l) / iResolution.xy, l).rgb - 0.25, 0.0);
        }
    }
    col = max(col + (col - soft) * 0.85 * u_sharp, 0.0) + glow * 0.35 * u_lens;
    col = min(col, 0.8 + 0.2 * (1.0 - exp(-max(col - 0.8, 0.0) / 0.2)));
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    fragColor = vec4(col + (grain - 0.5) / 255.0, 1.0);
}
