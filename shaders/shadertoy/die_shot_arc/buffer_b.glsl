// title: The chip that plays: the tunnel
// iChannel0: buffer_a

uniform float u_hue = 0.95;
uniform float u_steps = 16.0;
uniform float u_kicks = 257.0;
uniform float u_snares = 4112.0;
uniform float u_hats = 21845.0;
uniform float u_hat_n = 0.0;
uniform float u_crash = 0.0;
uniform float u_glow = 0.4;
uniform float u_busy = 0.3;
uniform float u_high = 0.0;

const int AA = 2;
const float LENS = 1.30;
const float FLIGHT = 1.1;         // how far the tunnel comes in a beat
const float RUN = 1.15;           // how far the current runs from us in a beat
const float NOW = 1.95;           // where it starts: the edge of the register

float px;
vec2 bend;

vec3 hueOf(float h) {
    vec3 c = clamp(abs(fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return 0.02 + 0.98 * pow(c, vec3(1.4));
}
vec3 hourHue(float hour) { return hueOf(u_hue + hour / 12.0); }
float hash2(vec2 p) { p = fract(p * vec2(0.1031, 0.1030) + 0.17); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x * 7.13 + p.y); }
float bitAt(float bits, float k) { return mod(floor(bits / exp2(k) + 1e-4), 2.0); }

vec4 kept(int block, float z) {                         // what was when the current now at z set out
    float now = beatNow() * A_BEAT, top = floor(now), i = clamp(now - max(z - NOW, 0.0) / RUN * A_BEAT, now - 250.0, now), k = floor(i);
    return mix(texelFetch(iChannel0, cell(k, block), 0), texelFetch(iChannel0, cell(min(k + 1.0, top), block), 0), i - k);
}

// a line as thick as 2w, d away, seen through a pixel f wide; and its glow
float line(float d, float w, float f) { return w / (w + 0.5 * f) * smoothstep(w + 0.75 * f, max(w - 0.35 * f, 0.0), abs(d)); }
float halo(float d, float w) { return w * w / (w * w + d * d); }

// a piece of the die: split at random into blocks, each filled with a kind of circuit.
// x: lines, y: how solid, z: the block's number, w: lamps
vec4 die(vec2 p, vec2 unit, vec2 f, float seed, float gaps) {
    vec2 lo = floor(p), hi = lo + 1.0;
    float h = 0.0;
    for (int i = 0; i < 4; i++) {
        vec2 s = (hi - lo) * unit;
        h = hash2(lo * 17.0 + hi * 5.0 + seed + float(i) * 3.7);
        if (i > 1 && h < 0.3) break;
        float cut = 0.3 + 0.1 * floor(fract(h * 37.0) * 5.0);
        if (s.x > s.y) { float x = mix(lo.x, hi.x, cut); if (p.x < x) hi.x = x; else lo.x = x; }
        else { float y = mix(lo.y, hi.y, cut); if (p.y < y) hi.y = y; else lo.y = y; }
    }
    float id = hash2(lo * 31.0 + hi * 11.0 + seed), kind = fract(id * 13.7);
    if (id < gaps) return vec4(0.0);
    vec2 s = (hi - lo) * unit, q = (p - lo) * unit, e = min(q, s - q) - 0.022;
    if (min(e.x, e.y) < -0.01) return vec4(0.0);
    float edge = max(line(e.x, 0.0045, f.x) * step(-0.01, e.y), line(e.y, 0.0045, f.y) * step(-0.01, e.x)), in_ = step(0.0, min(e.x, e.y)), l = 0.0, lamp = 0.0;
    vec2 g = q - 0.022, w = s - 0.044;
    if (kind < 0.30) {                                                                    // a snake
        if (w.x < w.y) { g = g.yx; w = w.yx; f = f.yx; }
        float n = max(floor(w.x / 0.055), 2.0), pitch = w.x / n, k = floor(g.x / pitch), m = 0.022;
        float v = abs(g.x - (floor(g.x / pitch) + 0.5) * pitch), y = mod(k, 2.0) < 0.5 ? g.y - m : w.y - m - g.y;
        float side = step(m, g.y) * step(g.y, w.y - m);
        float turn = mod(floor(g.x / pitch - 0.5), 2.0) < 0.5 ? w.y - m - g.y : g.y - m;
        l = max(line(v, 0.006, f.x) * side, line(turn, 0.006, f.y) * step(0.5 * pitch, g.x) * step(g.x, w.x - 0.5 * pitch));
    } else if (kind < 0.62) {                                                             // a memory: rows of cells
        vec2 n = max(floor(w / vec2(0.050, 0.062)), 1.0), u = g / w * n, c = floor(u), o = abs(fract(u) - 0.5) * w / n;
        vec2 b = w / n * 0.30, r = o - b;
        float r1 = max(r.x, r.y), ff = max(f.x, f.y);
        l = 0.55 * line(r1, 0.003, ff);
        lamp = clamp(0.5 - r1 / max(ff, 1e-4), 0.0, 1.0) * b.x / (b.x + 0.5 * ff) * smoothstep(0.88 - 0.60 * u_busy, 0.97, hash2(c + id * 91.0 + floor(u_hat_n) * 7.0));
    } else if (kind < 0.85) {                                                             // lines within lines
        float k = min(e.x, e.y), ff = e.x < e.y ? f.x : f.y, n = 0.030;
        l = k < 0.10 ? line(abs(fract(k / n + 0.5) - 0.5) * n, 0.0035, ff) : 0.0;
    } else {                                                                              // wires side by side
        bool along = w.y > w.x;
        float x = along ? g.x : g.y, n = 0.026;
        l = line(abs(fract(x / n) - 0.5) * n, 0.0035, along ? f.x : f.y);
    }
    return vec4(max(edge, l * in_ * 0.8), 0.55 + 0.35 * in_, id, lamp * in_);
}

vec2 middle(float z) { return bend * z * z; }

float reach(vec3 ro, vec3 rd, float r, float t) {       // on to the wall of radius r; a kick swells it as it runs
    for (int i = 0; i < 44; i++) {
        vec3 p = ro + rd * t;
        float d = r * (1.0 + 0.055 * kept(DRUMS, p.z).x * smoothstep(NOW - 0.6, NOW, p.z)) - length(p.xy - middle(p.z));
        if (d < 0.0012 * t || p.z > 30.0) break;
        t += d;
    }
    return t;
}

vec3 look(vec3 ro, vec3 rd) {
    vec3 sum = vec3(0.0);
    float seen = 1.0, t = 0.3, beat = beatNow();
    float hours[3] = float[3](clockOf(noteOf(0)), clockOf(noteOf(1)), clockOf(noteOf(2)));
    const float R[5] = float[5](0.97, 1.0, 1.16, 1.42, 1.80);
    for (int k = 0; k < 5; k++) {
        t = reach(ro, rd, R[k], t);
        vec3 p = ro + rd * t;
        if (p.z > 30.0) break;
        vec2 o = p.xy - middle(p.z);
        float th = atan(o.x, o.y), Z = p.z + beat * FLIGHT, slant = max(abs(dot(rd.xy, normalize(o))), 0.03);
        vec2 f = t * px * vec2(1.0, 1.0 / slant);
        float dim = exp(-0.10 * p.z), sweep = p.z - NOW - fract(beat / max(u_beats, 1.0)) * u_beats * 5.0;
        vec4 drum = kept(DRUMS, p.z);
        drum.xyz *= smoothstep(NOW - 0.05, NOW + 0.05, p.z);
        float clock_ = exp(-sweep * sweep * 3.0);                    // the bar's clock runs through the whole chip
        if (k == 0) {
            // the register: the bar's steps round the wall, a row each for kick, snare and hat; it flies with us
            float n = max(u_steps, 1.0), turn = fract(th / TAU + 0.5 / n) * n, c = floor(turn), z = p.z - 1.40;
            if (z > -0.03 && z < 0.50) {
                float step_ = floor(fract(beat / max(u_beats, 1.0)) * n), row = z < 0.22 ? 0.0 : z < 0.37 ? 1.0 : 2.0;
                vec2 mid = vec2(0.0, row == 0.0 ? 0.11 : row == 1.0 ? 0.295 : 0.43), half_ = vec2(0.40 * TAU / n * R[0], row == 0.0 ? 0.09 : row == 1.0 ? 0.055 : 0.038);
                if (row == 2.0) half_.x *= 0.55;
                vec2 q = abs(vec2((fract(turn) - 0.5) * TAU / n * R[0], z - mid.y)) - half_;
                float d = max(q.x, q.y), ff = q.x > q.y ? f.x : f.y, on = bitAt(row == 0.0 ? u_kicks : row == 1.0 ? u_snares : u_hats, c);
                float ago = row == 0.0 ? u_kick_t : row == 1.0 ? u_snare_t : u_hat_t, here = c == step_ ? 1.0 : 0.0, body = clamp(0.5 - d / ff, 0.0, 1.0);
                float hot = on * ((c < step_ ? 0.34 : 0.10) + here * (0.35 + 1.6 * exp(-7.0 * max(ago, 0.0))));
                vec3 tone = hourHue(hours[int(row)]);
                sum += seen * (tone * line(d, 0.005, ff) * (0.55 + 0.9 * here) + body * mix(tone, vec3(1.0), 0.6 * here) * hot + tone * hot * 0.35 * halo(max(d, 0.0), 0.02));
                seen *= 1.0 - 0.75 * body;
            }
        } else if (k == 1) {
            // the twelve tracks, an hour of the clock each, and what ran down them
            float hour = floor(fract(th / TAU + 1.0 / 24.0) * 12.0), x = (fract(th / TAU * 12.0 + 0.5) - 0.5) * TAU / 12.0;
            float s = Z / 1.6 + hash2(vec2(hour, 3.0)) * 7.0, a = hash2(vec2(hour, floor(s))), b = hash2(vec2(hour, floor(s) + 1.0));
            x -= mix(floor(a * 3.0) - 1.0, floor(b * 3.0) - 1.0, clamp((fract(s) - 0.5) * 1.6 / 0.10 + 0.5, 0.0, 1.0)) * 0.055;
            vec4 cur = kept(int(hour), p.z) * smoothstep(NOW - 0.02, NOW + 0.02, p.z);
            vec3 tone = hourHue(hour);
            float ax = abs(x);
            vec4 d = vec4(ax, abs(ax - 0.078), abs(ax - 0.043), min(abs(ax - 0.107), abs(ax - 0.125))), w = vec4(0.024, 0.017, 0.006, 0.0045);
            float bits = 0.72 + 0.28 * step(0.35, fract((p.z - beat * RUN) * 9.0));
            float body = 0.0;
            for (int j = 0; j < 4; j++) {
                float lit = smoothstep(0.05, 0.7, cur[j]) * (j == 0 ? 2.5 : j == 1 ? 1.9 : 2.2), in_ = line(d[j], w[j], f.x);
                body = max(body, in_);
                float edge = j < 2 ? line(d[j] - w[j], 0.0022, f.x) : in_ * 0.5;
                sum += seen * dim * (tone * edge * (0.22 + 0.5 * clock_ + 0.9 * u_crash) + (tone * lit * bits + vec3(1.0) * max(lit - 0.7, 0.0) * 0.55) * in_ + tone * lit * 0.26 * halo(max(d[j] - w[j], 0.0), 0.016));
            }
            // a pad here and there
            float pz = (fract(s) - 0.12) * 1.6, pad = max(max(ax, abs(pz)), (ax + abs(pz)) * 0.75) - 0.055;
            if (a > 0.45) {
                float ff = mix(f.x, f.y, step(ax, abs(pz))), any = max(max(cur.x, cur.y), max(cur.z, cur.w));
                sum += seen * dim * tone * (line(pad, 0.005, ff) * (0.5 + 2.0 * any) + clamp(0.5 - pad / ff, 0.0, 1.0) * any * 0.6);
                body = max(body, clamp(0.5 - pad / ff, 0.0, 1.0));
            }
            seen *= 1.0 - 0.88 * body;
        } else {
            // the metal under them: three sheets of circuit, each the colour of a note of the chord
            float cells = k == 2 ? 7.0 : k == 3 ? 10.0 : 14.0, long_ = k == 2 ? 1.1 : k == 3 ? 0.95 : 0.80;
            vec2 unit = vec2(TAU * R[k] / cells, long_);
            float around = fract(th / TAU + 0.5) * cells;
            vec4 m = die(vec2(around, Z / long_), unit, f, float(k) * 19.0, k == 2 ? 0.66 : k == 3 ? 0.42 : 0.06);
            vec3 tone = hourHue(hours[k - 2]);
            float ring = 1.3 * drum.x + 1.5 * drum.y + 0.8 * clock_ + 1.2 * u_crash;
            float bright = (0.34 + 0.9 * u_glow * step(0.5, fract(m.z * 57.0)) + ring) * (k == 4 ? 0.75 : 1.0);
            vec3 c = mix(tone, vec3(1.0), 0.75 * drum.y) * m.x * bright;
            float hat = exp(-9.0 * max(u_hat_t, 0.0));
            c += mix(tone, vec3(1.0), 0.45) * m.w * (0.25 + 0.55 * u_busy + 1.9 * hat);
            c += tone * m.y * (0.020 + 0.05 * ring);
            // a collar at each barline
            float bars = (fract((Z - NOW) / (FLIGHT * max(u_beats, 1.0)) + 0.5) - 0.5) * FLIGHT * max(u_beats, 1.0);
            if (k == 2) {
                float cd = abs(bars) - 0.07, in_ = clamp(0.5 - cd / f.y, 0.0, 1.0);
                c = mix(c, tone * (0.05 + 0.5 * line(bars, 0.012, f.y)), in_) + tone * line(cd, 0.007, f.y) * 1.3;
                m.y = max(m.y, in_);
            }
            sum += seen * dim * c;
            seen *= 1.0 - (k == 4 ? 1.0 : m.y);
        }
        if (seen < 0.02) break;
    }
    return sum;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float half_ = 0.5 * min(iResolution.x, iResolution.y), a = u_bar * TAU / 8.0;
    px = 1.0 / (half_ * LENS * float(AA) * 0.75);
    bend = 0.013 * vec2(sin(a), 0.75 * cos(a * 0.5 + 0.6));
    vec3 ro = vec3(-0.10 * sin(a), 0.07 * sin(a * 0.5), 0.0), col = vec3(0.0);
    float roll = 0.10 * sin(a * 0.5 + 1.0);
    for (int i = 0; i < AA * AA; i++) {
        vec2 o = (vec2(float(i % AA), float(i / AA)) + 0.5) / float(AA) - 0.5;
        vec2 uv = (fragCoord + o - 0.5 * iResolution.xy) / half_ - vec2(0.0, flying() ? 0.0 : u_high);
        if (flying()) {                                 // across the tunnel (its half width is 1), and where it looks down it
            vec3 f = normalize(flyTo() - flyEye()), r = normalize(cross(vec3(0.0, 1.0, 0.0), f)); uv = flyUv(uv, LENS);
            col += min(look(flyEye(), normalize(f * LENS + r * uv.x + cross(f, r) * uv.y)), 3.0); continue;
        }
        uv = mat2(cos(roll), sin(roll), -sin(roll), cos(roll)) * uv;
        col += min(look(ro, normalize(vec3(uv + bend * LENS * 3.0, LENS))), 3.0);
    }
    fragColor = vec4(col / float(AA * AA), 1.0);
}
