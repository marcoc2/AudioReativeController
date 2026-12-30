// title: Planetário mecânico (relojoaria harmônica)
// url: (escrito para o ARC, não vem do Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: um mecanismo de relojoaria astronômica (orrery / astrolábio) em latão escovado, cobre,
//        aço azulado, rubis sintéticos e lentes de cristal. A engrenagem solar central muda o
//        número de dentes conforme a métrica do compasso, o escapamento de âncora destrava em
//        cliques secos a cada chimbal, a mola espiral central pulsa no bumbo e os braços do
//        astrolábio alinham lentes e feixes de luz nos ângulos das notas do acorde:
//          u_steps                  8..32: dentes da engrenagem solar pela métrica do compasso (groove: part: steps)
//          u_turn                   rotação acumulada do trem de engrenagens (rate: sobre o chimbal)
//          u_tick                   contagem de batidas no compasso (count: per: bar): alterna o lado da âncora
//          u_escape                 pulso 1 -> 0 no chimbal (hits:): destrava a âncora com recuo mecânico
//          u_kick                   pulso 1 -> 0 no bumbo (hits:): pulsa a mola espiral central (balance wheel)
//          u_t0, u_t1, u_t2, u_t3   0..11: notas do acorde (chord: part: tone) que alinham os braços e lentes
//          u_size                   2..4: quantas notas/braços do astrolábio estão ativos (chord: part: size)
//          u_mode                   0 menor .. 1 maior: acabamento metálico e abertura dos feixes ópticos
//          u_video                  0..1: com channel0: frame, projeta o clipe no mostrador e refrata nas lentes

uniform float u_steps = 16.0;
uniform float u_turn = 0.0;
uniform float u_tick = 0.0;
uniform float u_escape = 0.0;
uniform float u_kick = 0.0;
uniform float u_t0 = 4.0, u_t1 = 7.0, u_t2 = 11.0, u_t3 = 2.0;
uniform float u_size = 3.0;
uniform float u_mode = 0.0;
uniform float u_video = 0.0;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

// jewel colours round the circle of fifths (C, G, D, A, E, B, F#, C#, G#, D#, A#, F) in linear light
const vec3 FIFTHS[12] = vec3[12](
    vec3(1.00, 0.06, 0.12), vec3(1.00, 0.24, 0.02), vec3(1.00, 0.56, 0.02), vec3(0.45, 1.00, 0.04),
    vec3(0.03, 1.00, 0.28), vec3(0.02, 0.85, 0.92), vec3(0.04, 0.38, 1.00), vec3(0.14, 0.16, 1.00),
    vec3(0.38, 0.07, 1.00), vec3(0.75, 0.05, 1.00), vec3(1.00, 0.04, 0.65), vec3(1.00, 0.06, 0.30)
);

vec3 noteCol(float pc) {
    int i0 = int(mod(floor(pc), 12.0));
    int i1 = (i0 + 1) % 12;
    return mix(FIFTHS[(i0 * 7) % 12], FIFTHS[(i1 * 7) % 12], fract(pc));
}

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

mat2 rot2(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }

// clock angle for a pitch class (C = 0 at 12 o'clock, clockwise every 30 degrees)
float pitchAngle(float pc) { return 0.5 * PI - TAU * pc / 12.0; }

// exact phase of gear 2 (teeth z2) meshing with gear 1 (teeth z1, angle phi1) along contact direction alpha
float meshAngle(float z1, float z2, float phi1, float alpha) {
    return -(z1 / z2) * phi1 + ((z1 + z2) / z2) * alpha + ((z2 - 1.0) / z2) * PI;
}

// 2D signed distance to an open skeletonized horological gear:
// pitch radius R, tooth count Z, full tooth depth hT (spanning R - 0.54*hT .. R + 0.46*hT),
// rim thickness rimW, hub radius hubR, and nSpokes curved watchmaker's spokes
float sdGear(vec2 p, float R, float Z, float hT, float rimW, float hubR, int nSpokes, float phi) {
    float r = length(p);
    float a = atan(p.y, p.x) - phi;

    // involute-style trapezoidal gear tooth profile straddling the pitch circle r = R
    float toothWave = clamp(cos(Z * a) * 2.5, -1.0, 1.0);
    float outerR = R + hT * (-0.04 + 0.50 * toothWave);
    float rootR  = R - 0.54 * hT;
    float innerR = max(hubR + 0.012, rootR - rimW);

    // CSG union of toothed outer rim + central hub + curved radial spokes
    float dRim = max(r - outerR, innerR - r);
    float dHub = r - hubR;
    float dPart = min(dRim, dHub);

    if (nSpokes > 0 && innerR > hubR + 0.005) {
        float nS = float(nSpokes);
        // subtle S-curve in the spokes like an antique astronomical clock wheel
        float twist = 0.22 * sin(((r - hubR) / max(innerR - hubR, 0.02)) * PI);
        float sa = mod(a + twist + 0.5 * TAU / nS, TAU / nS) - 0.5 * TAU / nS;
        float spokeHalfW = mix(0.015, 0.009, clamp((r - hubR) / max(innerR - hubR, 0.02), 0.0, 1.0)) * clamp(R / 0.20, 0.65, 1.45);
        float dSpoke = max(abs(r * sin(sa)) - spokeHalfW, max(hubR * 0.7 - r, r - (innerR + 0.012)));
        dPart = min(dPart, dSpoke);
    }
    return dPart;
}

// distance from point p to line segment a..b
float sdSegment(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

// physically-scaled linear-light brushed metal shading (lathe marks + chamfer bevel + sunburst anisotropy)
vec3 shadeMetal(vec2 localP, float sd, vec3 baseMetal, float brushFreq, float kickLift) {
    float r = length(localP) + 1e-4;
    float ang = atan(localP.y, localP.x);
    // circular lathe-turned brushing rings + fine radial grain
    float brush = 0.5 + 0.5 * sin(r * brushFreq + 2.0 * sin(ang * 5.0));
    float grain = hash21(vec2(floor(r * brushFreq * 0.7), floor(ang * 60.0)));
    vec3 alb = baseMetal * (0.82 + 0.24 * brush + 0.10 * (grain - 0.5));

    // 2.5D bevel normal near the machined SDF edge (sd < 0 inside the part)
    float bevel = smoothstep(0.0, -0.009, sd);
    vec2 dir = localP / r;
    vec3 n = normalize(vec3(dir * (1.0 - bevel) * 0.90, 0.32 + 0.68 * bevel));

    vec3 l1 = normalize(vec3(-0.52, 0.64, 0.56));   // warm studio key light (top-left)
    vec3 l2 = normalize(vec3(0.62, -0.48, 0.62));   // cool fill light (bottom-right)
    vec3 v = vec3(0.0, 0.0, 1.0);

    // watchmaker's sunburst tangent highlight across the flat face
    vec2 tang = vec2(-dir.y, dir.x);
    float aniso1 = abs(dot(tang, normalize(l1.xy)));
    float aniso2 = abs(dot(tang, normalize(l2.xy)));
    float sunBurst = pow(1.0 - aniso1 * aniso1, 10.0) * 0.85 + pow(1.0 - aniso2 * aniso2, 14.0) * 0.40;

    float diff = 0.16 + 0.85 * max(dot(n, l1), 0.0) + 0.25 * max(dot(n, l2), 0.0);
    float spec = pow(max(dot(reflect(-l1, n), v), 0.0), 42.0) * (0.55 + 0.75 * (1.0 - bevel));
    vec3 col = alb * (diff + sunBurst * (0.75 + 0.45 * kickLift))
             + mix(baseMetal, vec3(1.0), 0.35) * spec * 0.95;
    // crisp dark chamfer rim at the edge
    col *= 0.42 + 0.58 * smoothstep(0.0, -0.003, sd);
    return col;
}

// synthetic horological ruby cabochon (pigeon-blood red with internal fire and specular pinpoint)
vec3 shadeRuby(vec2 d, float radius, float glowBoost) {
    vec2 u = d / radius;
    float r2 = dot(u, u);
    vec3 n = normalize(vec3(u * 0.85, sqrt(max(0.05, 1.0 - 0.72 * r2))));
    vec3 l = normalize(vec3(-0.48, 0.58, 0.66));
    float internal = (0.45 + 1.15 * glowBoost) * exp(-1.5 * r2) + 0.50 * pow(max(0.0, 1.0 - r2), 2.0);
    vec3 ruby = vec3(0.55, 0.015, 0.06) * (0.25 + 0.75 * max(dot(n, l), 0.0)) + vec3(0.95, 0.06, 0.16) * internal;
    float spec = pow(max(dot(n, normalize(l + vec3(0.0, 0.0, 1.0))), 0.0), 90.0);
    return ruby + vec3(1.0, 0.90, 0.92) * spec * 1.25;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    vec2 p = uv * 1.76;                             // world space: frame spans y in [-0.88, +0.88]
    float r0 = length(p);
    float a0 = atan(p.y, p.x);

    // physical linear-space metal albedos (burnished antique brass, rose copper, thermal blued steel, German silver)
    float maj = clamp(u_mode, 0.0, 1.0);
    vec3 brass  = mix(vec3(0.42, 0.28, 0.10), vec3(0.62, 0.39, 0.09), maj);
    vec3 copper = mix(vec3(0.46, 0.14, 0.07), vec3(0.64, 0.19, 0.07), maj);
    vec3 steel  = mix(vec3(0.06, 0.15, 0.38), vec3(0.11, 0.24, 0.50), maj);
    vec3 silver = vec3(0.44, 0.47, 0.52);

    // -------------------------------------------------------------------------
    // 1. Guilloche obsidian dial plate & outer engraved chapter bezel
    // -------------------------------------------------------------------------
    float zSun = clamp(floor(u_steps + 0.5), 8.0, 32.0);
    float guilloche = 0.5 + 0.5 * sin(r0 * 110.0 + 3.5 * sin(a0 * 12.0)) * sin(r0 * 42.0 - 2.0 * cos(a0 * 24.0));
    vec3 col = vec3(0.012, 0.015, 0.022) * (0.72 + 0.55 * guilloche) * (1.12 - 0.38 * r0 * r0);

    // subtle celestial coordinate rings inlaid on the dark dial plate
    float inlay = max(smoothstep(0.003, 0.0008, abs(r0 - 0.36)), smoothstep(0.003, 0.0008, abs(r0 - 0.65)));
    col = mix(col, brass * 0.28, inlay * 0.65);

    // optional astral clip projection inside the skeletonized dial window (r < 0.74)
    if (u_video > 0.0 && r0 < 0.75) {
        vec2 vuv = (fragCoord / iResolution.xy - 0.5) * 0.94 + 0.5;
        vec3 vid = pow(texture(iChannel0, clamp(vuv, 0.0, 1.0)).rgb, vec3(2.2));
        float maskWindow = smoothstep(0.75, 0.69, r0);
        col = mix(col, vid * 0.48, clamp(u_video, 0.0, 1.0) * maskWindow);
    }

    // engraved brass chapter bezel (r in 0.74 .. 0.83) with 12 chromatic hour ticks + u_steps beat ticks
    float dBezel = abs(r0 - 0.785) - 0.044;
    if (dBezel < 0.004) {
        vec3 bCol = shadeMetal(p, dBezel, brass * 0.92, 160.0, u_kick);
        float tick12 = smoothstep(0.014, 0.003, abs(sin(a0 * 6.0))) * step(0.745, r0) * step(r0, 0.776);
        float tickMeter = smoothstep(0.020, 0.004, abs(sin(a0 * 0.5 * zSun))) * step(0.794, r0) * step(r0, 0.822);
        bCol = mix(bCol, vec3(0.018, 0.014, 0.010), 0.82 * max(tick12, tickMeter));
        col = mix(col, bCol, smoothstep(0.003, -0.002, dBezel));
    }

    // 12 pitch-class jewel studs around the bezel (lit when matching one of the active chord tones)
    int nArms = int(clamp(floor(u_size + 0.5), 2.0, 4.0));
    float tones[4] = float[4](u_t0, u_t1, u_t2, u_t3);
    for (int pc = 0; pc < 12; pc++) {
        float ang = pitchAngle(float(pc));
        vec2 jPos = 0.785 * vec2(cos(ang), sin(ang));
        float dj = length(p - jPos) - 0.016;
        if (dj < 0.004) {
            float active = 0.0;
            for (int k = 0; k < 4; k++) {
                if (k >= nArms) break;
                float diffPc = abs(mod(tones[k] - float(pc) + 6.0, 12.0) - 6.0);
                active = max(active, smoothstep(0.6, 0.05, diffPc));
            }
            vec3 stud = mix(silver * 0.35, noteCol(float(pc)) * 1.45, active);
            col = mix(col, stud, smoothstep(0.003, -0.002, dj));
        }
    }

    // -------------------------------------------------------------------------
    // 2. Interlocking Skeletonized Gear Train (driven by u_turn + escapement recoil)
    // -------------------------------------------------------------------------
    float idle = (abs(u_turn) < 1e-5 && abs(u_tick) < 1e-5 && u_escape < 1e-5)
               ? (floor(iTime * 2.0) + smoothstep(0.0, 0.14, fract(iTime * 2.0))) * (TAU / zSun)
               : 0.0;
    float recoil = -0.028 * u_escape * sin(u_escape * PI * 2.0);
    float phiSun = u_turn * (TAU / zSun) + idle + recoil;

    // Sun pitch radius = 0.25; circular pitch module modPitch scales with meter zSun, and companion
    // tooth counts adapt so every wheel stays comfortably inside the r = 0.74 bezel in every meter!
    const float rSun = 0.25;
    float modPitch = rSun / zSun;
    float hTooth = clamp(2.15 * modPitch, 0.018, 0.052);

    // Gear A: Blued-steel Escape Wheel at top (target radius ~ 0.165, always inside bezel with anchor above it)
    float zEsc = max(8.0, floor(0.165 / modPitch + 0.5));
    float rEsc = modPitch * zEsc;
    float aEsc = 0.5 * PI;
    vec2 cEsc = (rSun + rEsc) * vec2(cos(aEsc), sin(aEsc));
    float phiEsc = meshAngle(zSun, zEsc, phiSun, aEsc);

    // Gear B: Rose-Copper Wheel at bottom-left (alpha = -0.66 * PI, target radius ~ 0.19)
    float zB = max(8.0, floor(0.19 / modPitch + 0.5));
    float rB = modPitch * zB;
    float aB = -0.66 * PI;
    vec2 cB = (rSun + rB) * vec2(cos(aB), sin(aB));
    float phiB = meshAngle(zSun, zB, phiSun, aB);

    // Gear C: German-Silver Pinion at bottom-right (alpha = -0.18 * PI) + Copper Wheel D meshing inward-down
    float zC = max(7.0, floor(0.14 / modPitch + 0.5));
    float zD = max(9.0, floor(0.17 / modPitch + 0.5));
    float rC = modPitch * zC, rD = modPitch * zD;
    float aC = -0.16 * PI, aCD = -0.68 * PI;
    vec2 cC = (rSun + rC) * vec2(cos(aC), sin(aC));
    float phiC = meshAngle(zSun, zC, phiSun, aC);
    vec2 cD = cC + (rC + rD) * vec2(cos(aCD), sin(aCD));
    float phiD = meshAngle(zC, zD, phiC, aCD);

    // evaluate skeletonized gear SDFs
    float dG_D   = sdGear(p - cD,   rD,   zD,   hTooth, rD * 0.18, rD * 0.22, 5, phiD);
    float dG_B   = sdGear(p - cB,   rB,   zB,   hTooth, rB * 0.18, rB * 0.22, 5, phiB);
    float dG_C   = sdGear(p - cC,   rC,   zC,   hTooth, rC * 0.20, rC * 0.25, 4, phiC);
    float dG_Esc = sdGear(p - cEsc, rEsc, zEsc, hTooth, rEsc * 0.17, rEsc * 0.22, 4, phiEsc);
    int sunSpokes = int(clamp(floor(zSun / 3.0 + 0.5), 4.0, 8.0));
    float dG_Sun = sdGear(p, rSun, zSun, hTooth, 0.036, 0.132, sunSpokes, phiSun);

    // drop shadow from the gear train onto the dial plate
    vec2 shOff = vec2(0.012, -0.015);
    float dShadow = min(min(sdGear(p - shOff, rSun, zSun, hTooth, 0.036, 0.132, sunSpokes, phiSun),
                            sdGear(p - cEsc - shOff, rEsc, zEsc, hTooth, rEsc * 0.17, rEsc * 0.22, 4, phiEsc)),
                        min(sdGear(p - cB - shOff, rB, zB, hTooth, rB * 0.18, rB * 0.22, 5, phiB),
                            min(sdGear(p - cC - shOff, rC, zC, hTooth, rC * 0.20, rC * 0.25, 4, phiC),
                                sdGear(p - cD - shOff, rD, zD, hTooth, rD * 0.18, rD * 0.22, 5, phiD))));
    col *= 1.0 - 0.68 * smoothstep(0.016, -0.004, dShadow);

    // composite lower wheels, Escape Wheel, and Master Sun Wheel
    if (dG_D < 0.003)   col = mix(col, shadeMetal(p - cD,   dG_D,   copper * 0.90, 190.0, u_kick),   smoothstep(0.0025, -0.002, dG_D));
    if (dG_B < 0.003)   col = mix(col, shadeMetal(p - cB,   dG_B,   copper,        190.0, u_kick),   smoothstep(0.0025, -0.002, dG_B));
    if (dG_C < 0.003)   col = mix(col, shadeMetal(p - cC,   dG_C,   silver,        200.0, u_kick),   smoothstep(0.0025, -0.002, dG_C));
    if (dG_Esc < 0.003) col = mix(col, shadeMetal(p - cEsc, dG_Esc, steel,         210.0, u_escape), smoothstep(0.0025, -0.002, dG_Esc));
    if (dG_Sun < 0.003) col = mix(col, shadeMetal(p,        dG_Sun, brass,         175.0, u_kick),   smoothstep(0.0025, -0.002, dG_Sun));

    // -------------------------------------------------------------------------
    // 3. Anchor Escapement Rocker (sitting inside the top bezel, engaging Escape Wheel)
    // -------------------------------------------------------------------------
    vec2 pivot = cEsc + vec2(0.0, rEsc + 0.115);
    float side = mod(floor(u_tick + (idle > 0.0 ? floor(iTime * 2.0) : 0.0) + 0.5), 2.0) * 2.0 - 1.0;
    float rockAng = side * 0.16 * (1.0 - 0.50 * u_escape);
    vec2 pFork = rot2(-rockAng) * (p - pivot);
    vec2 shoulderL = vec2(-rEsc * 0.72, -0.048), shoulderR = vec2(rEsc * 0.72, -0.048);
    vec2 jawL = vec2(-rEsc * 0.80, -0.105),      jawR = vec2(rEsc * 0.80, -0.105);
    float dFork = min(sdSegment(pFork, vec2(0.0), shoulderL), sdSegment(pFork, vec2(0.0), shoulderR)) - 0.013;
    dFork = min(dFork, min(sdSegment(pFork, shoulderL, jawL), sdSegment(pFork, shoulderR, jawR)) - 0.010);
    dFork = min(dFork, length(pFork) - 0.028);
    if (dFork < 0.003) {
        col = mix(col, shadeMetal(pFork, dFork, silver * 1.05, 220.0, u_escape), smoothstep(0.0025, -0.002, dFork));
    }
    for (int s = -1; s <= 1; s += 2) {
        vec2 rTip = (s < 0) ? jawL : jawR;
        float dP = length(pFork - rTip) - 0.015;
        if (dP < 0.003) col = mix(col, shadeRuby(pFork - rTip, 0.015, u_escape), smoothstep(0.0025, -0.002, dP));
    }

    // -------------------------------------------------------------------------
    // 4. Central Balance Wheel & Coiled Copper Hairspring (pulsing on u_kick)
    // -------------------------------------------------------------------------
    if (r0 < 0.132) {
        float well = smoothstep(0.130, 0.116, r0);
        col = mix(col, vec3(0.010, 0.010, 0.014), well * 0.92);

        float osc = 0.65 * sin(iTime * 5.0) + 1.25 * u_kick;
        float turns = 4.2 + 0.60 * u_kick;
        float spiralPhase = fract((r0 / 0.110) * turns - (a0 - osc) / TAU);
        float dSpring = abs(spiralPhase - 0.5) * (0.110 / turns) - 0.0038;
        if (r0 > 0.025 && r0 < 0.110 && dSpring < 0.003) {
            vec3 spCol = copper * (1.25 + 1.6 * u_kick) + vec3(1.0, 0.48, 0.10) * u_kick * 0.85;
            col = mix(col, spCol, smoothstep(0.0025, -0.0015, dSpring));
        }
        vec2 pb = rot2(-osc) * p;
        float dBal = min(abs(r0 - 0.112) - 0.007, sdSegment(pb, vec2(-0.110, 0.0), vec2(0.110, 0.0)) - 0.0055);
        if (dBal < 0.003) {
            col = mix(col, shadeMetal(pb, dBal, brass * 1.2, 230.0, u_kick), smoothstep(0.0025, -0.002, dBal));
        }
    }

    // gold chatons & synthetic ruby bearings on every gear arbor
    vec2 hubs[6] = vec2[6](vec2(0.0), cEsc, cB, cC, cD, pivot);
    float hubR[6] = float[6](0.026, 0.019, 0.020, 0.016, 0.018, 0.016);
    for (int i = 0; i < 6; i++) {
        vec2 dp = p - hubs[i];
        float dc = length(dp);
        float rJ = hubR[i];
        if (dc < rJ + 0.009) {
            col = mix(col, shadeMetal(dp, dc - (rJ + 0.007), brass * 1.2, 250.0, u_kick), smoothstep(rJ + 0.008, rJ + 0.004, dc));
        }
        if (dc < rJ) {
            float gBoost = (i == 0) ? u_kick * 1.5 : ((i == 1 || i == 5) ? u_escape * 1.2 : 0.25);
            col = mix(col, shadeRuby(dp, rJ, gBoost), smoothstep(rJ, rJ - 0.003, dc));
        }
    }

    // -------------------------------------------------------------------------
    // 5. Harmonic Astrolabe Arms, Crystal Cabochon Lenses & Chord Light Beams
    // -------------------------------------------------------------------------
    float dArmRing = min(abs(r0 - 0.56) - 0.010, abs(r0 - 0.44) - 0.0055);
    if (dArmRing < 0.006) {
        col *= 1.0 - 0.45 * smoothstep(0.006, 0.0, dArmRing);
        if (dArmRing < 0.003) {
            col = mix(col, shadeMetal(p, dArmRing, brass * 1.05, 160.0, u_kick), smoothstep(0.0025, -0.0015, dArmRing));
        }
    }

    vec2 lensPos[4];
    vec3 lensCol[4];
    for (int k = 0; k < 4; k++) {
        float ang = pitchAngle(tones[k]);
        float rad = 0.56 - 0.024 * float(k % 2);
        lensPos[k] = rad * vec2(cos(ang), sin(ang));
        lensCol[k] = noteCol(tones[k]);
    }

    // collimated optical beams connecting the chord lenses into a harmonic constellation + radial focus to the center
    vec3 beamLight = vec3(0.0);
    float beamGain = 0.65 + 0.45 * maj + 0.65 * u_kick;
    for (int k = 0; k < 4; k++) {
        if (k >= nArms) break;
        float dCenter = sdSegment(p, lensPos[k], vec2(0.0));
        beamLight += lensCol[k] * (0.0026 * beamGain / (dCenter + 0.0035));

        int nxt = (k + 1) % nArms;
        float dChord = sdSegment(p, lensPos[k], lensPos[nxt]);
        vec3 pairCol = 0.5 * (lensCol[k] + lensCol[nxt]);
        beamLight += pairCol * (0.0036 * beamGain / (dChord + 0.0032));
    }
    // beams glint off the brushed metal gears and glow in the air
    col += col * beamLight * 1.8 + beamLight * 0.36;

    // filigree brass astrolabe arms and convex crystal cabochon lenses
    for (int k = 0; k < 4; k++) {
        if (k >= nArms) break;
        vec2 lp = lensPos[k];
        vec2 dir = normalize(lp);
        float dArm = sdSegment(p, dir * 0.28, lp - dir * 0.052) - 0.0075;
        if (dArm < 0.003) {
            col = mix(col, shadeMetal(p - lp * 0.5, dArm, brass * 1.15, 210.0, u_kick), smoothstep(0.0025, -0.002, dArm));
        }

        vec2 dl = p - lp;
        float rl = length(dl);
        const float LR = 0.052;
        if (rl < LR + 0.013) {
            float dBezelL = abs(rl - (LR + 0.005)) - 0.0055;
            if (dBezelL < 0.003) {
                col = mix(col, shadeMetal(dl, dBezelL, brass * 1.2, 240.0, u_kick), smoothstep(0.0025, -0.002, dBezelL));
            }
        }
        if (rl < LR) {
            vec2 u = dl / LR;
            float u2 = dot(u, u);
            vec3 nL = normalize(vec3(u * 0.9, sqrt(max(0.04, 1.0 - 0.81 * u2))));
            vec3 under = col;
            if (u_video > 0.0) {
                vec2 ruv = (fragCoord / iResolution.xy) - u * 0.045;
                under = mix(under, pow(texture(iChannel0, clamp(ruv, 0.0, 1.0)).rgb, vec3(2.2)), clamp(u_video, 0.0, 1.0));
            }
            float fresnel = pow(1.0 - nL.z, 3.0);
            vec3 glass = under * mix(vec3(1.0), lensCol[k] * 1.6, 0.65) * (0.75 + 0.70 * (1.0 - u2));
            glass += lensCol[k] * (0.38 + 0.55 * u_kick) * exp(-2.2 * u2);
            glass += lensCol[k] * fresnel * 0.85;
            float specL = pow(max(dot(nL, normalize(vec3(-0.45, 0.60, 0.85))), 0.0), 80.0);
            glass += vec3(1.0) * specL * 1.25;
            col = mix(col, glass, smoothstep(LR, LR - 0.003, rl));
        }
    }

    // ACES filmic tone mapping & sRGB gamma
    col *= 1.15;
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
