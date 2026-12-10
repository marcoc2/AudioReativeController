// title: Pop wall (one picture in four colourways, tiled like a silkscreen print)
// url: (written for ARC, not from Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: a wall of tiles, each the same picture in one of four colourways (channel0..3: the same image
//        coloured four ways, lined up), like a silkscreen print series. The picture is never
//        bent: everything that moves moves whole. On each step (a bar) every tile turns to
//        another colourway, the new colours sweeping across it; the wall scrolls, breathes and
//        punches in on the kick; the snare flashes the tiles to one colourway:
//          u_grid           tiles across (1 = the picture alone, 2, 3, 4 ..)
//          u_step           which colours each tile has: a new set at each whole step (cut: count)
//          u_wipe           0 -> 1 across a step: the sweep from the old colours to the new
//          u_scroll_x, u_scroll_y   how far the wall has slid, in tiles (rate: to make it run)
//          u_zoom           the camera: 1 = the wall as set, 2 = twice as close
//          u_punch          pulse 1 -> 0 (hits:): the camera jumps in and settles
//          u_angle          the wall's tilt, radians
//          u_breathe        0..1: each tile pushes in and out on its own, out of step with the others
//          u_breathe_phase  where that breathing is (rate: so it runs)
//          u_mirror         0..1: every other column flipped, so the pictures face each other
//          u_flash          pulse 1 -> 0 (hits:): the tiles turn to the colourway u_flash_to
//          u_flash_to       0..3: the colourway the flash shows
//          u_gap            0..0.1: a dark line between the tiles
//          u_single         1: one picture only, its background carried out to the frame's edges
//                           (instead of the wall going on round it)
//        The tiles fit the frame's shorter side, so a tall (9:16) frame shows more of them up and down.

uniform float u_grid = 1.0;
uniform float u_step = 0.0;
uniform float u_wipe = 1.0;
uniform float u_scroll_x = 0.0, u_scroll_y = 0.0;
uniform float u_zoom = 1.0;
uniform float u_punch = 0.0;
uniform float u_angle = 0.0;
uniform float u_breathe = 0.0;
uniform float u_breathe_phase = 0.0;
uniform float u_mirror = 0.0;
uniform float u_flash = 0.0;
uniform float u_flash_to = 2.0;
uniform float u_gap = 0.0;
uniform float u_single = 0.0;

const float TAU = 6.28318530718;

// a hash without sin (sin of large numbers loses its precision on the GPU)
float hash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 colourway(int k, vec2 q) {
    q = clamp(vec2(q.x, 1.0 - q.y), 0.001, 0.999);                 // (textures run up)
    if (k == 0) return texture(iChannel0, q).rgb;
    if (k == 1) return texture(iChannel1, q).rgb;
    if (k == 2) return texture(iChannel2, q).rgb;
    return texture(iChannel3, q).rgb;
}

// the colourway a tile has at a step: each tile walks round the four, a step of 1 or 3 at a
// time from a start of its own, so it never keeps its colours and its neighbours are elsewhere
int pick(vec2 cell, float step) {
    float start = floor(hash(cell) * 4.0);
    float stride = hash(cell + 9.1) < 0.5 ? 1.0 : 3.0;
    return int(mod(start + step * stride, 4.0));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / min(iResolution.x, iResolution.y);   // centred, shorter side 1
    uv.y = -uv.y;                                                     // the picture's y runs down
    float c = cos(u_angle), s = sin(u_angle);
    uv = mat2(c, -s, s, c) * uv;
    uv /= max(u_zoom, 1e-3) * (1.0 + 0.12 * clamp(u_punch, 0.0, 1.0));

    float g = max(u_grid, 1.0);
    vec2 w = uv * g + vec2(u_scroll_x, u_scroll_y) + 0.5 * g;        // wall coordinates, in tiles
    vec2 cell = floor(w);
    vec2 q = fract(w);                                                // where in its tile, 0..1
    if (u_single > 0.5) { cell = vec2(0.0); q = w; }                  // (the picture's edges run on)

    if (u_mirror > 0.5 && mod(cell.x, 2.0) > 0.5) q.x = 1.0 - q.x;

    // each tile pushes in and out on its own
    float ph = hash(cell + 3.7) * TAU;
    float z = 1.0 + 0.18 * clamp(u_breathe, 0.0, 1.0) * (0.5 + 0.5 * sin(u_breathe_phase * TAU + ph));
    vec2 p = 0.5 + (q - 0.5) / z;

    // the colours of this step sweep in across the tile, from a corner of its own
    float step = floor(u_step + 1e-4);
    int now = pick(cell, step), before = pick(cell, step - 1.0);
    vec2 dir = normalize(vec2(cos(ph), sin(ph)));
    float along = dot(q - 0.5, dir) / 0.71 * 0.5 + 0.5;               // 0..1 across the tile
    float reveal = smoothstep(along - 0.08, along + 0.08, clamp(u_wipe, 0.0, 1.0) * 1.2 - 0.1);
    vec3 col = mix(colourway(before, p), colourway(now, p), reveal);

    float f = clamp(u_flash, 0.0, 1.0);
    if (f > 0.0) col = mix(col, colourway(int(u_flash_to + 0.5), p), f);

    if (u_gap > 0.0) {
        vec2 e = min(q, 1.0 - q);
        col *= smoothstep(0.0, 0.004 * g, min(e.x, e.y) - u_gap * 0.5);
    }
    fragColor = vec4(col, 1.0);
}
