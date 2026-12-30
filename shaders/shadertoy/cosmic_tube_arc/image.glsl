// title: Cosmic tube (a flight down a winding tube of stars, trails and mandalas)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b mipmap
// iChannel1: none
// notes: a flight down a tube that winds through space. On its wall are mandalas of the lotus's petals (lotus_arc), galaxies and
//        planets, seen aslant as one passes; crowns of petals go all round it; rivers of light wind along it, spread and are
//        drawn into knots; comets run ahead with their tails; behind the wall are mist and stars. Each stretch keeps the chord
//        that sounded as it came in sight. The camera (camera: in the layer) is given from the tube's middle, whose radius is 1:
//        x and y across, z ahead.
//          u_bar        the song's place in bars ({bar: {steady: true}}): it flies with it
//          u_pace       how far it flies in a bar, in radii of the tube (4: a crown of petals a bar)
//          u_bend       how much the tube winds, 0 (straight)..1.5
//          u_rush_n     crashes so far ({count: .., per: song}): each hurls one a crown further
//          u_rush_t     seconds since the last one ({since: ..})
//          u_chord      the chord now, packed ({struck: .., part: notes}): the colours of the stretch coming in sight
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel
//          u_span       how far round the wheel the chords take the colour, 0..1: 0.42 stays from cyan to pink; 1, all round it
//          u_level      how loud the voice is, 0..1: the mandalas' hearts, and the light at the end of the tube
//          u_play       how loud the guitar is, 0..1: the rivers of light
//          u_low        how loud the bass is, 0..1: how wide the rivers and the tube are, and the mist
//          u_kick_t     seconds since the last kick: a ring of light runs down the tube
//          u_snare_t    seconds since the last snare: the petals flash
//          u_hat_t      seconds since the last hat: pearls and stars flash
//          u_crash_t    seconds since the last crash: comets by the hundred
//          u_glow       how far the neon's light reaches, 0..1
//          u_lens       how much light the lens spreads
//          u_fine       1 draft, 2 fine, 3 finer: how many times a side each point is drawn

uniform float u_lens = 0.6;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y), unit = log2(side / 270.0);
    vec2 uv = fragCoord / iResolution.xy, off = (fragCoord - 0.5 * iResolution.xy) / side;
    vec3 col = texelFetch(iChannel0, ivec2(fragCoord), 0).rgb, glow = vec3(0.0);
    for (int i = 0; i < 5; i++) {
        float l = max(unit + float(i), 0.0); vec2 h = 0.5 * exp2(l) / iResolution.xy;
        for (int k = 0; k < 4; k++) glow += max(textureLod(iChannel0, uv + h * vec2(k % 2 * 2 - 1, k / 2 * 2 - 1), l).rgb - 0.06, 0.0) * 0.25;
    }
    col += glow * 0.30 * u_lens;
    col = 1.0 - exp(-1.30 * col);
    col = mix(vec3(dot(col, vec3(0.3, 0.55, 0.15))), col, 1.10);
    col *= 1.0 - 0.25 * dot(off, off);
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    fragColor = vec4(max(col, 0.0) + (grain - 0.5) / 255.0, 1.0);
}
