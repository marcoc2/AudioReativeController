// iChannel0: buffer_d
// What the city remembers. Texel 0..ROWS-1: a row of columns each, where the voice was as it drew that row
// (how far to the side, how loud, its note). Texel ROWS: the levels, with some weight.

uniform float u_bar = 0.2;
uniform float u_relief = 0.6;
uniform float u_rings = 0.5;
uniform float u_voice = 0.0;
uniform float u_note = 58.0;
uniform float u_low = 48.0;
uniform float u_top = 72.0;

float ease(float was, float to, float up, float down) { return iFrame == 0 ? to : mix(was, to, 1.0 - exp(-iTimeDelta / (to > was ? up : down))); }

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 c = ivec2(fragCoord); fragColor = vec4(0.0);
    if (c.y > 0 || c.x > ROWS) return;
    vec4 was = iFrame == 0 ? vec4(0.0) : texelFetch(iChannel0, c, 0);
    if (c.x == ROWS) { fragColor = vec4(ease(was.x, u_relief, 0.10, 0.45), ease(was.y, u_rings, 0.08, 0.35), ease(was.z, u_voice, 0.04, 0.25), 1.0); return; }
    int row = int(floor((travel(u_bar).y + HEAD) / 0.8660254 + 0.5));
    if (wrap(row, ROWS) == c.x) {
        bool new_ = was.w != float(row);
        if (new_) was = vec4(0.0, 0.0, 0.0, float(row));
        if (u_voice >= was.y) { was.x = 3.4 * (2.0 * clamp((u_note - u_low) / max(u_top - u_low, 1.0), 0.0, 1.0) - 1.0); was.y = min(u_voice, 1.0); was.z = float(wrap(int(u_note + 0.5), 12)); }
    } else if (wrap(row + 1, ROWS) == c.x) was = vec4(0.0);
    fragColor = was;
}
