"""Ossicone — a biomechanical vertebral column and ribcage erupting through a Voronoi wall of flesh.
GPU fragment shader (moderngl), built on ``core/flesh``.

Along a raw vertical cleft down the middle of the ``core/flesh`` skin wall runs an
articulated segmented spine (16 vertebrae in a bar loop) with transverse processes,
dorsal ossicone horns, translucent intervertebral discs and curved biomechanical ribs
that pierce out of the surrounding flesh cells:

    groove      16-bit integer (0..65535): bit k sets the morphology of vertebra k
                (1 = wide thoracic vertebra with articulated ribs and dorsal horn;
                0 = compact lumbar/cervical segment with exposed glowing marrow)
    breath      0..1 ribcage expansion and lateral serpentine sway (bass / envelope)
    arch        0..1 dorsal arch tension bowing the spine toward the camera (before snare)
    strike      0..1 ribs lash inward/forward and dorsal horns flare (snare hit)
    pulse       0..1 peristaltic bioluminescent wave travelling up the spinal cord (kick hit)
    shiver      0..1 high-frequency biomechanical tremor on the bones (hi-hat / snare)
    marrow      0..1 hue of the bioluminescent spinal cord & intervertebral discs (chord)
    light       overall brightness
"""
from __future__ import annotations

import numpy as np

from core.flesh import FLESH_GLSL, FLESH_HEADER, FleshWall

_FS = FLESH_HEADER + """
uniform float u_time, u_groove, u_breath, u_arch, u_strike, u_pulse, u_shiver, u_marrow;
""" + FLESH_GLSL + """
// check whether step k (0..15) of the bar groove bitmask is active
float grooveBit(int k){
    int mask = int(clamp(floor(u_groove + 0.5), 0.0, 65535.0));
    return float((mask >> (k & 15)) & 1);
}

// lateral spine centerline x(y) and dorsal arch z(y)
vec2 spineCurve(float y){
    float sway = (0.06 + 0.16 * u_breath) * sin(y * 2.5 - u_time * 2.1)
               + 0.03 * cos(y * 5.0 + u_time * 1.3);
    float trem = u_shiver * 0.016 * sin(y * 42.0 + u_time * 68.0);
    float archZ = (0.12 + 0.32 * u_arch + 0.22 * u_strike) * (1.0 - 0.42 * y * y);
    return vec2(sway + trem, archZ);
}

// sculpted 3D heightfield of the vertebral column, dorsal ossicone horns, discs and curved ribcage at world point p.
// Returns: x = bone height (> 0 where bone/cartilage exists), y = marrow luminescence, z = socket/cleft shadow on flesh
vec3 skeletonAt(vec2 p){
    vec2 sc = spineCurve(p.y);
    float lx = p.x - sc.x;
    float ax = abs(lx);

    // continuous scroll along the vertebral column (6.5 vertebrae visible vertically, 16 in a bar cycle)
    float scroll = p.y * 3.2 + u_time * 0.55;
    int vIdx = int(floor(mod(scroll, 16.0)));
    float vy = (fract(scroll) - 0.5) * 2.0;                         // -1..1 within the segment
    // taper groove traits to 0 at segment boundaries (abs(vy) -> 1) so adjacent vertebrae never leave a horizontal step
    float segEnv = smoothstep(1.0, 0.55, abs(vy));
    float hasRib = grooveBit(vIdx) * segEnv;

    // peristaltic wave travelling up the spinal cord on kicks
    float pulseWave = exp(-12.0 * pow(fract(p.y * 0.4 - u_time * 1.7) - 0.5, 2.0)) * u_pulse;
    float inflate = 1.0 + 0.18 * u_pulse + 0.14 * pulseWave;

    // 1. Vertebral centrum (hourglass spool with flared superior/inferior epiphyseal rims)
    float flare = 0.78 + 0.28 * pow(vy, 2.0);
    float procWing = 0.065 * (0.5 + 0.5 * hasRib) * exp(-pow((vy - 0.12) / 0.30, 2.0));
    float bodyW = (0.175 * flare + procWing + 0.025 * u_arch) * inflate;
    float uBody = ax / max(bodyW, 1e-3);
    float vLen = smoothstep(0.92, 0.72, abs(vy));
    float bodyH = 0.0;
    if (uBody < 1.0 && vLen > 0.0){
        bodyH = sqrt(max(0.0, 1.0 - uBody * uBody)) * vLen * (0.62 + 0.14 * cos(vy * PI * 1.5));
        // anatomical flutes and pedicle hollows on either side of the midline
        bodyH -= 0.10 * exp(-pow((uBody - 0.52) / 0.18, 2.0)) * vLen;
        // raised epiphyseal lip at top and bottom of each centrum
        bodyH += 0.08 * exp(-pow((abs(vy) - 0.68) / 0.10, 2.0)) * (1.0 - uBody * uBody);
    }

    // 2. Dorsal spinous crest / ossicone horn along the midline (sculpted teardrop ridge)
    float hornW = (0.048 + 0.028 * hasRib + 0.016 * u_strike) * (1.0 - 0.35 * vy);
    float uHorn = ax / max(hornW, 1e-3);
    float hornLen = smoothstep(0.86, 0.35, abs(vy + 0.08));
    float hornH = 0.0;
    if (uHorn < 1.0 && hornLen > 0.0){
        hornH = (0.72 + 0.28 * hasRib + 0.22 * u_strike) * pow(max(0.0, 1.0 - uHorn * uHorn), 0.75) * hornLen;
        // sharp median keel
        hornH += 0.12 * exp(-uHorn * 3.5) * hornLen;
    }

    // 3. Intervertebral fibrocartilage disc & glowing neural cord in the joints (abs(vy) > 0.68)
    float discW = 0.145 * inflate;
    float uDisc = ax / max(discW, 1e-3);
    float discEnv = smoothstep(0.58, 0.82, abs(vy));
    float discH = 0.0;
    if (uDisc < 1.0 && discEnv > 0.0){
        discH = 0.36 * sqrt(max(0.0, 1.0 - uDisc * uDisc)) * discEnv;
    }

    // 4. Sweeping biomechanical ribs (costal arches curving outward and downward from the transverse processes)
    float ribReach = (0.44 + 0.50 * grooveBit(vIdx)) * (0.80 + 0.32 * u_breath + 0.16 * u_arch - 0.18 * u_strike);
    float sRib = clamp((ax - 0.13) / max(ribReach - 0.13, 0.1), 0.0, 1.25);
    // natural thoracic downward sweep + strike lash
    float sweepY = -0.10 + (0.42 - 0.58 * u_strike + 0.20 * u_breath) * pow(sRib, 1.45)
                 - 0.07 * sin(sRib * PI) * u_arch;
    float ribDistY = vy - sweepY;
    float ribHalfW = (0.14 + 0.08 * grooveBit(vIdx)) * (1.0 - 0.52 * clamp(sRib, 0.0, 1.0))
                   * (1.0 + 0.35 * exp(-pow(sRib / 0.16, 2.0)));                // costovertebral joint tubercle
    float uRib = abs(ribDistY) / max(ribHalfW, 1e-3);
    float ribSpan = smoothstep(0.11, 0.20, ax) * smoothstep(ribReach + 0.04, ribReach - 0.10, ax);
    float ribH = 0.0;
    if (uRib < 1.0 && ribSpan > 0.0){
        // 3D arch rising out of the spine and plunging back into the flesh socket at sRib -> 1
        float archProfile = sin(clamp(sRib, 0.0, 1.0) * PI * 0.88 + 0.12);
        ribH = (0.58 + 0.24 * grooveBit(vIdx)) * sqrt(max(0.0, 1.0 - uRib * uRib)) * archProfile * ribSpan;
        // sculpted costal groove along the rib shaft
        ribH -= 0.09 * exp(-pow((ribDistY + 0.22 * ribHalfW) / (0.28 * ribHalfW), 2.0)) * ribSpan * smoothstep(0.15, 0.4, sRib);
    }

    // smooth union of vertebra, dorsal ossicone horn, rib arch and intervertebral disc
    float rawMax = max(max(bodyH, hornH), max(ribH, discH));
    float h = 0.0;
    if (rawMax > 1e-4){
        h = max(0.0, smax(smax(bodyH, hornH, 0.06), smax(ribH, discH, 0.05), 0.05) - 0.028);
        h += (sc.y * 0.22 + 0.014 * (fbm(p * 9.0) - 0.5)) * clamp(rawMax * 3.5, 0.0, 1.0);
    }

    // bioluminescent marrow intensity (strongest in intervertebral discs, neural canal slit, and costal grooves)
    float canalSlit = exp(-pow(ax / (0.028 + 0.014 * u_pulse), 2.0)) * (1.0 - 0.65 * smoothstep(0.2, 0.6, hornH));
    float discGlow = discEnv * smoothstep(1.0, 0.2, uDisc) * (0.9 + 0.8 * u_pulse + 0.5 * pulseWave);
    float ribVein = smoothstep(1.0, 0.0, uRib) * ribSpan * exp(-pow(ribDistY / max(0.32 * ribHalfW, 1e-3), 2.0))
                  * (0.25 + 0.55 * grooveBit(vIdx) * (0.4 + 0.6 * u_strike));
    float marrow = canalSlit * (0.85 + 0.95 * u_pulse + 0.65 * u_strike) + discGlow + ribVein;

    // socket depression where the rib plunges into the flesh wall + cleft margin
    float socket = exp(-pow((ax - ribReach) / 0.085, 2.0)) * exp(-pow(ribDistY / 0.26, 2.0));
    return vec3(max(0.0, h), marrow, socket);
}

// bone surface shading: calcified ivory-ochre with trabecular pores, periosteum grooves,
// subsurface marrow bleed, and wet specular sheen
vec3 shadeBone(vec3 n, vec2 p, float h, float marrowGlow, vec3 marrowCol){
    float pore = vnoise(p * 28.0) * 0.65 + vnoise(p * 62.0) * 0.35;
    float streak = fbm(vec2(p.x * 11.0, p.y * 4.5));
    vec3 ivory = mix(vec3(0.78, 0.70, 0.57), vec3(0.45, 0.35, 0.26), streak);
    ivory *= 0.88 + 0.22 * pore;
    // dark biomechanical chitin in deep joints and thin rims
    ivory = mix(vec3(0.16, 0.11, 0.10), ivory, smoothstep(0.04, 0.38, h));

    float ao = smoothstep(0.0, 0.28, h) * (0.45 + 0.55 * clamp(h, 0.0, 1.0));
    float ndl = dot(n, L), diff = max(ndl, 0.0);
    float wrap = max((ndl + 0.42) / 1.42, 0.0);
    vec3 col = ivory * (diff + (wrap - diff) * vec3(0.48, 0.16, 0.10)) + ivory * 0.06;
    col *= ao;

    // subsurface bioluminescent marrow bleeding through translucent cartilage and neural slits
    col += marrowCol * marrowGlow * (0.42 + 0.58 * (1.0 - smoothstep(0.12, 0.68, h)));

    // wet specular highlight on the calcified ridge
    vec3 hv = normalize(L + vec3(0.0, 0.0, 1.0));
    float nh = max(dot(n, hv), 0.0);
    col += ao * (0.32 * pow(nh, 48.0) * (0.5 + 0.5 * pore) + 0.12 * pow(nh, 12.0));
    return col;
}

void main(){
    Cell C = fleshCell();
    float id = hash1(C.cell * 3.7 + u_seed);
    vec2 p = vec2((v_uv.x - 0.5) * 2.0 * u_aspect, (v_uv.y - 0.5) * 2.0);

    vec2 sc = spineCurve(p.y);
    float lx = p.x - sc.x;
    float ax = abs(lx);

    // evaluate 3D skeleton heightfield and finite-difference normals
    const float eps = 0.008;
    vec3 sk0 = skeletonAt(p);
    float h0 = sk0.x, marrowGlow = sk0.y, ribSocket = sk0.z;

    vec3 marrowCol = hsv(fract(u_marrow), 0.88, 1.0);

    // Voronoi flesh wall parted along a continuous surgical cleft down the spine
    float a = 0.36 * C.dn;
    vec2 v = (C.q - C.best) / a;
    float eL = C.e / a;
    float cleftW = 0.165 * (1.0 + 0.15 * u_pulse + 0.10 * u_arch);
    float cleftDist = max(0.0, ax - cleftW);

    float skinH0 = seamShape(0.68 * (1.0 - 0.32 * dot(v, v)) + 0.14 * (fbm(v * 0.9 + id * 9.0) - 0.5), eL);
    float skinHx = seamShape(0.68 * (1.0 - 0.32 * dot(v + vec2(0.03, 0.0), v + vec2(0.03, 0.0)))
                           + 0.14 * (fbm((v + vec2(0.03, 0.0)) * 0.9 + id * 9.0) - 0.5), eL + C.ge.x * 0.03);
    float skinHy = seamShape(0.68 * (1.0 - 0.32 * dot(v + vec2(0.0, 0.03), v + vec2(0.0, 0.03)))
                           + 0.14 * (fbm((v + vec2(0.0, 0.03)) * 0.9 + id * 9.0) - 0.5), eL + C.ge.y * 0.03);
    vec3 skinN = normalize(vec3(
        -(skinHx - skinH0) / 0.03 + sign(lx) * 0.55 * exp(-cleftDist / 0.08),
        -(skinHy - skinH0) / 0.03,
        1.0
    ));

    vec3 alb = skinBase(v, id);
    float veinAmt = veins(v * 2.2 + id * 5.0, 4.5);
    alb = mix(alb, vec3(0.28, 0.06, 0.08), 0.45 * veinAmt);
    alb = mix(alb, vec3(0.30, 0.04, 0.04), 0.72 * exp(-cleftDist / 0.10) + 0.68 * ribSocket);
    alb = seamFlesh(mottle(alb, v, id), eL);
    float sAO = seamAO(eL) * smoothstep(0.0, 0.11, cleftDist) * (1.0 - 0.55 * ribSocket) * (1.0 - 0.65 * clamp(h0 * 2.2, 0.0, 1.0));
    vec3 fleshCol = skinLight(skinN, alb, sAO, v, id, 0.45 * exp(-cleftDist / 0.14) + 0.55 * ribSocket);
    fleshCol += marrowCol * (0.18 + 0.30 * u_pulse) * exp(-cleftDist / 0.15);

    vec3 col = fleshCol;
    if (h0 > 0.015){
        float hx = skeletonAt(p + vec2(eps, 0.0)).x;
        float hy = skeletonAt(p + vec2(0.0, eps)).x;
        float micro = (vnoise(p * 34.0 + id) - 0.5) * 0.12;
        vec3 boneN = normalize(vec3(-(hx - h0) / eps + micro, -(hy - h0) / eps + micro, 1.0));
        vec3 boneCol = shadeBone(boneN, p + vec2(0.0, u_time * 0.18), h0, marrowGlow, marrowCol);

        // wet blood/tendon collar where bone erupts from the flesh
        float blend = smoothstep(0.015, 0.14, h0);
        float collar = blend * (1.0 - blend) * 4.0;
        boneCol = mix(boneCol, vec3(0.28, 0.035, 0.035), 0.48 * collar);
        col = mix(fleshCol, boneCol, blend);
    }

    f_color = vec4(finish(col), 1.0);
}
"""


class OssiconeSystem:
    def __init__(self, width: int, height: int, rows: float = 5.0, seed: int = 0, supersample: int = 2):
        self.W, self.H = int(width), int(height)
        self._wall = FleshWall(_FS, width, height, rows=rows, seed=seed, supersample=supersample)

    def render(self, time: float, groove: float = 43690.0, breath: float = 0.3, arch: float = 0.0,
               strike: float = 0.0, pulse: float = 0.0, shiver: float = 0.0, marrow: float = 0.0,
               light: float = 1.0) -> np.ndarray:
        """One frame (uint8, H x W x 3). ``groove`` is a 16-bit step mask (0..65535)."""
        return self._wall.draw(
            light=light, u_time=float(time),
            u_groove=float(np.clip(groove, 0.0, 65535.0)),
            u_breath=float(np.clip(breath, 0.0, 1.0)),
            u_arch=float(np.clip(arch, 0.0, 1.0)),
            u_strike=float(np.clip(strike, 0.0, 1.0)),
            u_pulse=float(np.clip(pulse, 0.0, 1.0)),
            u_shiver=float(np.clip(shiver, 0.0, 1.0)),
            u_marrow=float(marrow) % 1.0)
