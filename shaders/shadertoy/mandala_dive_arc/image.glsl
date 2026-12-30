// title: Mandala dive (an endless fall through worlds framed by lotus petals)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b mipmap
// iChannel1: none
// notes: a fall that never ends: a world is a disc with a round door in it, framed by the petals of the lotus (lotus_arc), and
//        behind the door is the next world, turned a little, with its own flowers, rivers of light, bubbles and colours. Each
//        world keeps the chord that sounded as it came in sight, small and deep, and brings its colours to the front.
//          u_bar        the song's place in bars ({bar: {steady: true}}): it falls with it
//          u_dives      doors passed in a bar
//          u_rush_n     crashes so far ({count: .., per: song}): each is a door more, at once
//          u_rush_t     seconds since the last one ({since: ..})
//          u_chord      the chord now, packed ({struck: .., part: notes}): the colours of the world coming in sight
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_span       how far round the wheel the chords take the colour, 0..1: 0.42 stays from cyan to pink; 1, all round it
//          u_level      how loud the voice is, 0..1: the light at the end of the fall, and the flowers' hearts
//          u_play       how loud the guitar is, 0..1: the rivers of light and the petals
//          u_low        how loud the bass is, 0..1: how many threads the rivers have, and the mist
//          u_kick_t     seconds since the last kick: a ring of light runs out of every door
//          u_snare_t    seconds since the last snare: the petals' edges flash
//          u_hat_t      seconds since the last hat: the pearls on the rivers flash
//          u_crash_t    seconds since the last crash: sparks fly past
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
