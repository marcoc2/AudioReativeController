// title: Lotus (a flower of neon petals that never stops opening)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: buffer_b
// iChannel1: none
// notes: a lotus seen from above, that never stops opening: a ring of petals is born in the middle, turned half a petal from
//        the one before, and all the others are pushed outwards, for ever. Each ring keeps what was played as it was born:
//        its edge is one of the chord's notes in neon, and what fills it is the drum it came with (a kick, petals in petals;
//        a snare, a tuft of blades; none, a bud of scales or a veined leaf). The petals stand up in a cup, so a camera
//        (camera: in the layer) can go round it and into it; keep it higher above the flower than it is far to its side.
//          u_bar        the song's place in bars ({bar: {steady: true}}): it opens with it
//          u_rings      rings born in a bar (4: one a beat, in 4/4)
//          u_push       how much each ring comes with a push that dies away, 0 (evenly)..0.95
//          u_rush_n     crashes so far ({count: .., per: song}): each lets u_rush rings out at once
//          u_rush_t     seconds since the last one ({since: ..})
//          u_rush       rings a crash lets out
//          u_begin      1: it starts from a spark, with no petal from before the video; 0: already open
//          u_chord      the chord now, packed ({struck: .., part: notes}): the edges are its notes, one a ring
//          u_play       how loud the guitar is, 0..1: how brightly the ring being born will burn
//          u_level      how loud the voice is, 0..1: the light in the middle, and in the ring being born
//          u_open       how flat the cups lie open, 0..1 (the bass)
//          u_kick_t     seconds since the last kick
//          u_snare_t    seconds since the last snare: also a wave of light that runs outwards over the edges
//          u_hat_t      seconds since the last hat: a glint on the petals' tips
//          u_crash_t    seconds since the last crash: the rings born with it flash
//          u_fill       what fills the petals by hand: 0 petals, 1 scales, 2 blades, 3 a leaf (-1: by the drums)
//          u_petals     petals in a ring, 3 to 16
//          u_twist      how much the petals are swept round, in radians
//          u_key        the key's tonic, 0..11 (C = 0)
//          u_hue        the tonic's colour, 0..1 round the wheel; a fifth up is a twelfth further
//          u_glow       how far the neon's light reaches over the petals, 0..1
//          u_lens       how much light the lens spreads

uniform float u_lens = 0.6;

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float side = min(iResolution.x, iResolution.y);
    vec2 uv = fragCoord / iResolution.xy, off = (fragCoord - 0.5 * iResolution.xy) / side;
    vec3 col = texture(iChannel0, uv).rgb, glow = vec3(0.0);
    float grain = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
    for (int i = 0; i < 28; i++) {
        float a = (float(i) + grain) * 2.3999632, r = sqrt((float(i) + 0.5) / 28.0);
        glow += max(texture(iChannel0, uv + r * vec2(cos(a), sin(a)) * 0.022 * side / iResolution.xy).rgb - 0.42, 0.0) * (1.3 - r);
    }
    col += glow / 28.0 * 1.5 * u_lens;
    col = 1.0 - exp(-1.25 * col);
    col *= 1.0 - 0.22 * dot(off, off);
    fragColor = vec4(col + (grain - 0.5) / 255.0, 1.0);
}
