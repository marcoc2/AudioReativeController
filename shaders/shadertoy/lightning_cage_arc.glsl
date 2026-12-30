// title: Bobina de Tesla & Gaiola de Faraday
// url: (escrito para o ARC, não vem do Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// iChannel1: none
// notes: doze eletrodos periféricos de latão e tungstênio (um por classe de nota, 0..11) disparam
//        arcos voltaicos de alta tensão contra uma gaiola de Faraday esférica central (ou contra o
//        contorno das figuras SAM2 com channel1: mask_distance). O interior da gaiola fica
//        blindado (E = 0) enquanto a corrente escorre pela malha externa por efeito pelicular:
//          u_p0, u_p1, u_p2, u_p3   altura MIDI das 4 vozes (voice: part: pitch): a classe escolhe o eletrodo, a oitava a espessura e frequência do arco
//          u_l0, u_l1, u_l2, u_l3   0..1: nível/ADSR de cada voz (dispara o arco entre o eletrodo e a gaiola)
//          u_snare                  pulso 1 -> 0 (hits:): descarga disruptiva ramificada que cruza a gaiola de lado a lado
//          u_kick                   pulso 1 -> 0 (hits:): pulso eletromagnético na gaiola central e surto de corona
//          u_flux                   0..1: nervosismo do ar ionizado e eflúvios de St. Elmo nos eletrodos
//          u_mode                   0 menor .. 1 maior: plasma violeta/azul (nitrogênio) no menor, ciano/âmbar no maior
//          u_tension                0..1: ramificações secundárias (Lichtenberg) e halo ultravioleta
//          u_fx, u_fy, u_fsize      centro (0..1) e raio da gaiola de Faraday (ligável a figure: largest)
//          u_mask                   0..1: com channel1: mask_distance, usa o contorno das figuras SAM2 como gaiola condutora
//          u_video                  0..1: com channel0: frame, revela o clipe protegido no interior da gaiola e iluminado pelos arcos

uniform float u_p0 = 48.0, u_p1 = 60.0, u_p2 = 64.0, u_p3 = 67.0;
uniform float u_l0 = 0.0, u_l1 = 0.0, u_l2 = 0.0, u_l3 = 0.0;
uniform float u_snare = 0.0;
uniform float u_kick = 0.0;
uniform float u_flux = 0.15;
uniform float u_mode = 0.0;
uniform float u_tension = 0.0;
uniform float u_fx = 0.5, u_fy = 0.5, u_fsize = 0.19;
uniform float u_mask = 0.0;
uniform float u_video = 0.0;

const float PI  = 3.14159265359;
const float TAU = 6.28318530718;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), u.x),
               mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), u.x), u.y);
}

// Kinked dielectric-breakdown FBM: blends smooth convective drift with sharp stepped-leader elbows
float leaderFbm(float x, float t, float seed, float hiBoost) {
    float sum = 0.0;
    float amp = 0.52;
    float freq = 1.0;
    for (int i = 0; i < 5; i++) {
        float n = vnoise(vec2(x * freq + seed * 7.13, t * (1.0 + 0.55 * float(i)) + float(i) * 19.7));
        float smoothWave = n * 2.0 - 1.0;
        // Continuous ridged V-kink wave (no sign() step discontinuities!)
        float kinkWave   = 1.0 - 2.0 * abs(smoothWave);
        float weight = (i >= 2) ? mix(0.55, 1.35, hiBoost) : 1.0;
        sum += amp * weight * mix(smoothWave, kinkWave, (i == 0) ? 0.22 : 0.65);
        freq *= 2.13;
        amp  *= 0.49;
    }
    return sum;
}

vec2 toWorld(vec2 fragCoord, vec2 res) {
    return (fragCoord - 0.5 * res) / res.y;
}

vec2 worldToUV(vec2 w, vec2 res) {
    return (w * res.y + 0.5 * res) / res;
}

vec2 electrodePos(float pc, float aspect) {
    float a = mod(pc, 12.0) * (TAU / 12.0);
    vec2 radii = vec2(mix(0.43, 0.43 * aspect, 0.72), 0.43);
    return radii * vec2(sin(a), cos(a));
}

// Finds where a bolt from 'src' strikes either the SAM2 silhouette contour (when u_mask > 0)
// or the central 3D spherical Faraday cage.
vec2 findStrikePoint(vec2 src, vec2 cageCenter, float cageRad, vec2 res, float useMask) {
    vec2 dirToSrc = normalize(src - cageCenter + vec2(1e-5));
    vec2 analyticHit = cageCenter + dirToSrc * cageRad;
    if (useMask < 0.01) return analyticHit;

    float prevM = 0.0;
    vec2 prevP = src;
    for (int i = 1; i <= 14; i++) {
        float s = float(i) / 14.0;
        vec2 p = mix(src, cageCenter, s);
        vec2 uv = clamp(worldToUV(p, res), vec2(0.002), vec2(0.998));
        float m = texture(iChannel1, uv).r;
        if (m >= 0.495) {
            float frac = clamp((0.502 - prevM) / max(m - prevM, 1e-4), 0.0, 1.0);
            vec2 maskHit = mix(prevP, p, frac);
            return mix(analyticHit, maskHit, useMask);
        }
        prevM = m;
        prevP = p;
    }
    return analyticHit;
}

float arcDisplacement(float uC, float len, float dirX, float amp, float spatialFreq, float tScaled, float seed, float reg) {
    float pin = sin(PI * uC);
    return 0.020 * pin * dirX + amp * pin * leaderFbm(uC * spatialFreq, tScaled, seed, reg);
}

// Evaluates a single high-voltage plasma bolt + secondary Lichtenberg branches from A to B.
// Uses slope-corrected Euclidean distance |v - f(u)| / sqrt(1 + (df/dx)^2) for streak-free crispness,
// and C1-smooth windowing so there are zero bounding-box seams.
vec2 evalArc(vec2 w, vec2 A, vec2 B, float reg, float level, float time, float seed, float branchAmt) {
    vec2 AB = B - A;
    float len = length(AB);
    if (len < 1e-4 || level <= 0.005) return vec2(0.0);

    vec2 dir = AB / len;
    vec2 nrm = vec2(-dir.y, dir.x);
    vec2 rel = w - A;
    float u = dot(rel, dir) / len;
    float v = dot(rel, nrm);

    float uC = clamp(u, 0.0, 1.0);
    float dSeg = length(rel - dir * (uC * len));
    float farGlow = level * 0.014 / (1.0 + 110.0 * dSeg * dSeg);

    // Smooth C1 window that vanishes identically at the bounding box
    float winV = smoothstep(0.24, 0.09, abs(v));
    float winU = smoothstep(-0.06, 0.0, u) * smoothstep(1.06, 1.0, u);
    float win  = winV * winU;
    if (win <= 0.0001) {
        return vec2(0.0, farGlow);
    }

    // Pitch controls spatial frequency, flicker speed, amplitude & plasma channel thickness:
    // Bass (reg=0): low spatial freq, wide convective arch, thick hot thermal plasma column
    // Treble (reg=1): high spatial freq, nervous crackling jitter, razor-thin multi-strand filaments
    float spatialFreq = mix(2.8, 15.5, reg);
    float flickerRate = mix(6.5, 25.0, reg);
    float amp         = mix(0.062, 0.030, reg) * min(len * 2.4, 1.15);
    float coreWidth   = mix(0.0062, 0.0013, reg) * (0.75 + 0.45 * level);
    float tScaled     = time * flickerRate;

    // Slope-corrected Euclidean distance to primary plasma leader (clamped slope, smooth corona)
    float epsU = 0.010;
    float disp1  = arcDisplacement(uC, len, dir.x, amp, spatialFreq, tScaled, seed, reg);
    float disp1P = arcDisplacement(min(uC + epsU, 1.0), len, dir.x, amp, spatialFreq, tScaled, seed, reg);
    float slope1 = clamp((disp1P - disp1) / max(epsU * len, 1e-4), -2.5, 2.5);
    float perp1  = abs(v - disp1) / sqrt(1.0 + slope1 * slope1);
    float d1     = length(vec2((u - uC) * len, perp1));
    float d1Glow = length(vec2((u - uC) * len, v - disp1));

    // Intertwined sister streamer (prominent on high treble notes & tense chords)
    float disp2  = arcDisplacement(uC, len, dir.x, amp * 0.80, spatialFreq * 1.28, tScaled * 1.16, seed + 5.7, reg);
    float disp2P = arcDisplacement(min(uC + epsU, 1.0), len, dir.x, amp * 0.80, spatialFreq * 1.28, tScaled * 1.16, seed + 5.7, reg);
    float slope2 = clamp((disp2P - disp2) / max(epsU * len, 1e-4), -2.5, 2.5);
    float perp2  = abs(v - disp2) / sqrt(1.0 + slope2 * slope2);
    float d2     = length(vec2((u - uC) * len, perp2));

    float core = level * (coreWidth * coreWidth) / (d1 * d1 + coreWidth * coreWidth * 0.30);
    float sisterMix = (0.15 + 0.65 * reg + 0.35 * branchAmt) * level;
    float sw = coreWidth * 0.55;
    core += sisterMix * (sw * sw) / (d2 * d2 + sw * sw * 0.25);

    float corona = win * level * 0.038 / (1.0 + 440.0 * d1Glow * d1Glow) + farGlow;

    // Secondary dendritic Lichtenberg forks sprouting off the primary leader channel
    int nForks = (branchAmt > 0.35) ? 3 : 2;
    for (int k = 0; k < 3; k++) {
        if (k >= nForks) break;
        float fk = float(k);
        float uFork = 0.22 + 0.26 * fk + 0.08 * sin(seed * 3.0 + fk * 4.0 + floor(time * 6.0));
        float side  = (mod(fk + floor(seed * 10.0), 2.0) < 0.5) ? 1.0 : -1.0;
        float vRoot = arcDisplacement(uFork, len, dir.x, amp, spatialFreq, tScaled, seed, reg);
        vec2 forkStart = A + dir * (uFork * len) + nrm * vRoot;
        float forkAng  = atan(dir.y, dir.x) + side * (0.46 + 0.24 * hash12(vec2(seed + fk, floor(time * 8.0))));
        float forkLen  = len * (0.24 + 0.22 * branchAmt);
        vec2 fDir = vec2(cos(forkAng), sin(forkAng));
        vec2 fNrm = vec2(-fDir.y, fDir.x);
        vec2 fRel = w - forkStart;
        float fu = dot(fRel, fDir) / forkLen;
        float fv = dot(fRel, fNrm);
        float fWin = smoothstep(0.10, 0.03, abs(fv)) * smoothstep(-0.02, 0.01, fu) * smoothstep(1.02, 0.96, fu);
        if (fWin > 0.0001) {
            float fuC = clamp(fu, 0.0, 1.0);
            float fDisp  = 0.022 * fuC * leaderFbm(fuC * (spatialFreq * 1.35), tScaled * 1.2, seed + 13.0 + fk * 7.0, 1.0);
            float fDispP = 0.022 * min(fuC + 0.02, 1.0) * leaderFbm(min(fuC + 0.02, 1.0) * (spatialFreq * 1.35), tScaled * 1.2, seed + 13.0 + fk * 7.0, 1.0);
            float fSlope = clamp((fDispP - fDisp) / max(0.02 * forkLen, 1e-4), -2.5, 2.5);
            float fPerp  = abs(fv - fDisp) / sqrt(1.0 + fSlope * fSlope);
            float fd     = length(vec2((fu - fuC) * forkLen, fPerp));
            float fdGlow = length(vec2((fu - fuC) * forkLen, fv - fDisp));
            float taper = (1.0 - fuC) * (1.0 - fuC) * level * (0.45 + 0.55 * branchAmt) * fWin;
            float fw = coreWidth * 0.50;
            core   += taper * (fw * fw) / (fd * fd + fw * fw * 0.38);
            corona += taper * 0.016 / (1.0 + 950.0 * fdGlow * fdGlow);
        }
    }

    return vec2(core * win, corona);
}

// 3D tilted wire-mesh Faraday cage shading (front or back hemisphere of sphere at cageCenter)
vec4 shadeCageHemisphere(vec2 localXY, float R, float zSign, vec3 lightAcc, float rot) {
    float r2 = dot(localXY, localXY);
    if (r2 >= R * R) return vec4(0.0);
    float z = zSign * sqrt(max(R * R - r2, 0.0));
    vec3 n = vec3(localXY, z) / R;

    // 22-degree perspective tilt around X-axis + slow Y-axis rotation so rings curve in 3D!
    float ct = cos(0.38), st = sin(0.38);
    vec3 pTilt = vec3(n.x, ct * n.y - st * n.z, st * n.y + ct * n.z);
    float c = cos(rot), s = sin(rot);
    vec3 pRot = vec3(c * pTilt.x + s * pTilt.z, pTilt.y, -s * pTilt.x + c * pTilt.z);

    float lon = atan(pRot.z, pRot.x);
    float lat = asin(clamp(pRot.y, -1.0, 1.0));

    // 12 copper meridian ribs + 6 latitude rings + heavy equatorial bonding ring
    float dMeridian = abs(sin(lon * 6.0)) * max(cos(lat), 0.10);
    float dParallel = abs(sin(lat * 6.0));
    float dEquat    = abs(pRot.y);

    float wRib  = smoothstep(0.105, 0.042, min(dMeridian, dParallel));
    float wRing = smoothstep(0.050, 0.018, dEquat);
    float wire  = max(wRib, wRing);
    if (wire <= 0.001) return vec4(0.0);

    vec3 viewDir = vec3(0.0, 0.0, 1.0);
    vec3 keyDir  = normalize(vec3(-0.45, 0.65, 0.62));
    vec3 wireN   = normalize(n * zSign);
    float diff   = max(dot(wireN, keyDir), 0.0);
    float spec   = pow(max(dot(wireN, normalize(keyDir + viewDir)), 0.0), 34.0);
    float rim    = pow(1.0 - abs(n.z), 2.0);

    vec3 metalAlbedo = mix(vec3(0.34, 0.17, 0.08), vec3(0.20, 0.24, 0.30), wRing);
    vec3 col = metalAlbedo * (0.12 + 0.42 * diff + 1.45 * lightAcc)
             + (vec3(0.55, 0.42, 0.32) + lightAcc * 1.6) * spec * 0.65
             + lightAcc * rim * 0.50;

    float alpha = wire * ((zSign > 0.0) ? 0.94 : 0.36);
    return vec4(col, alpha);
}

vec3 acesTone(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    float aspect = res.x / res.y;
    vec2 uv = fragCoord / res;
    vec2 w = toWorld(fragCoord, res);

    float mode    = clamp(u_mode, 0.0, 1.0);
    float tension = clamp(u_tension, 0.0, 1.0);
    float snare   = clamp(u_snare, 0.0, 1.0);
    float kick    = clamp(u_kick, 0.0, 1.0);
    float flux    = clamp(u_flux, 0.0, 1.0);
    float useMask = clamp(u_mask, 0.0, 1.0);

    // Rich gas ionization emission spectra:
    // Minor (0): high-voltage Nitrogen/Argon royal violet-indigo & actinic blue
    // Major (1): Townsend electric cyan-cobalt & warm golden-amber hot-cathode glow
    vec3 plasmaMinor = vec3(0.28, 0.12, 1.00);
    vec3 outerMinor  = vec3(0.10, 0.50, 1.00);
    vec3 plasmaMajor = vec3(0.08, 0.68, 1.00);
    vec3 outerMajor  = vec3(1.00, 0.44, 0.10);

    vec3 cCorona = mix(plasmaMinor, plasmaMajor, mode);
    vec3 cOuter  = mix(outerMinor,  outerMajor,  mode);
    cCorona = mix(cCorona, vec3(0.88, 0.12, 0.92), 0.42 * tension);

    // Faraday cage center & radius
    vec2 cageCenter = toWorld(vec2(clamp(u_fx, 0.1, 0.9), clamp(u_fy, 0.1, 0.9)) * res, res);
    float cageRad   = clamp(u_fsize, 0.08, 0.34) * (1.0 + 0.09 * kick);

    // Conductor signed distance: > 0 outside, 0 on Faraday boundary, < 0 inside shielded interior
    float dSphere = length(w - cageCenter) - cageRad;
    float mSample = (useMask > 0.001) ? texture(iChannel1, uv).r : 0.0;
    float dMask   = (0.502 - mSample) * (255.0 / 720.0);
    float dCond   = mix(dSphere, dMask, useMask);
    float shield  = smoothstep(-0.008, 0.008, dCond); // 0 inside cage (E = 0!), 1 outside

    // Deep obsidian laboratory backdrop with subtle grounded hexagonal Faraday mesh
    vec2 hexP = w * 28.0;
    float hexGrid = abs(sin(hexP.x) * cos(hexP.y * 0.866) + 0.5 * cos(hexP.x * 2.0));
    float bgMesh  = smoothstep(0.045, 0.0, abs(hexGrid - 0.85));
    vec3 col = vec3(0.003, 0.004, 0.008) + vec3(0.005, 0.007, 0.012) * bgMesh;
    col *= clamp(1.12 - 0.65 * dot(w, w), 0.25, 1.12);

    // Optional video clip: cleanly visible inside the shielded Faraday interior, moody outside
    float vidMix = clamp(u_video, 0.0, 1.0);
    if (vidMix > 0.001) {
        vec3 clip = pow(texture(iChannel0, uv).rgb, vec3(2.2));
        float insideBoost = mix(1.0, 0.30, shield);
        col = mix(col, clip * insideBoost, vidMix);
    }

    float totalCore   = 0.0;
    float totalCorona = 0.0;
    float skinGlow    = 0.0;
    float electrodeActive[12];
    for (int k = 0; k < 12; k++) electrodeActive[k] = 0.0;

    float pitches[4] = float[4](u_p0, u_p1, u_p2, u_p3);
    float levels[4]  = float[4](u_l0, u_l1, u_l2, u_l3);

    for (int v = 0; v < 4; v++) {
        float lev = clamp(levels[v], 0.0, 1.2);
        if (lev <= 0.01) continue;
        float pitch = pitches[v];
        float pc = mod(floor(pitch + 0.5), 12.0);
        int eIdx = int(pc) % 12;
        electrodeActive[eIdx] = max(electrodeActive[eIdx], lev);

        float reg = clamp((pitch - 38.0) / 44.0, 0.0, 1.0);
        vec2 src = electrodePos(pc, aspect);
        vec2 hit = findStrikePoint(src, cageCenter, cageRad, res, useMask);

        vec2 arc = evalArc(w, src, hit, reg, lev, iTime, float(v) * 11.3 + pc * 2.7, tension + 0.35 * flux);
        totalCore   += arc.x;
        totalCorona += arc.y;

        float dHit = length(w - hit);
        skinGlow += lev * exp(-dHit * 8.5);
    }

    // Snare / high-flux disruptive cross-cage flashover: forked bolts bridging opposite electrodes!
    float disrupt = clamp(snare + max(0.0, flux - 0.58) * 0.85, 0.0, 1.35);
    if (disrupt > 0.015) {
        float burstSeed = floor(iTime * 9.0);
        for (int b = 0; b < 2; b++) {
            float idxA = mod(floor(hash12(vec2(burstSeed, float(b))) * 12.0), 12.0);
            float idxB = mod(idxA + 5.0 + float(b) * 2.0, 12.0);
            electrodeActive[int(idxA)] = max(electrodeActive[int(idxA)], disrupt);
            electrodeActive[int(idxB)] = max(electrodeActive[int(idxB)], disrupt);

            vec2 pA = electrodePos(idxA, aspect);
            vec2 pB = electrodePos(idxB, aspect);
            vec2 hitA = findStrikePoint(pA, cageCenter, cageRad, res, useMask);
            vec2 hitB = findStrikePoint(pB, cageCenter, cageRad, res, useMask);

            vec2 arc1 = evalArc(w, pA, hitA, 0.28, disrupt * 1.15, iTime * 1.25, 31.0 + float(b) * 17.0, 0.95);
            vec2 arc2 = evalArc(w, hitB, pB, 0.45, disrupt * 1.10, iTime * 1.25, 47.0 + float(b) * 19.0, 0.95);
            totalCore   += arc1.x + arc2.x;
            totalCorona += (arc1.y + arc2.y) * 1.20;
            skinGlow    += disrupt * (exp(-length(w - hitA) * 5.0) + exp(-length(w - hitB) * 5.0) + 0.38);
        }
    }

    skinGlow += kick * 0.75;
    float roomFlash = clamp(0.16 * totalCorona + 0.28 * snare + 0.20 * kick + 0.10 * flux, 0.0, 1.4);
    vec3 roomLight  = cCorona * roomFlash;

    // 1. Back hemisphere + interior tilted Tesla toroid of the 3D Faraday cage
    if (useMask < 0.99) {
        float cageFade = 1.0 - useMask;
        vec2 local = w - cageCenter;
        vec4 back = shadeCageHemisphere(local, cageRad, -1.0, roomLight, 0.24 * iTime);
        col = mix(col, back.rgb, back.a * cageFade);

        // Shielded interior spun-copper Tesla toroid & grounding post (tilted in 3D to match cage!)
        float rLocal = length(local);
        if (rLocal < cageRad * 0.96) {
            float dPost = abs(local.x) - 0.008;
            if (local.y < -0.01 && dPost < 0.0) {
                col = mix(col, vec3(0.14, 0.11, 0.09) + roomLight * 0.18, 0.85 * cageFade);
            }
            float dToroid = abs(length(local * vec2(1.0, 2.15)) - cageRad * 0.38) - cageRad * 0.105;
            if (dToroid < 0.0) {
                float tz = sqrt(max(1.0 - pow((dToroid + cageRad * 0.105) / (cageRad * 0.105), 2.0), 0.0));
                vec3 tCol = vec3(0.32, 0.18, 0.10) * (0.20 + 0.80 * tz) + cOuter * (0.14 + 0.85 * kick) * tz * tz;
                col = mix(col, tCol, smoothstep(0.0, -0.004, dToroid) * 0.92 * cageFade);
            }
        }
    }

    // 2. St. Elmo's brush corona simmering on all 12 electrodes
    float stElmo = 0.12 + 0.55 * flux + 0.40 * tension;
    for (int k = 0; k < 12; k++) {
        vec2 ep = electrodePos(float(k), aspect);
        vec2 toCenter = normalize(-ep);
        vec2 tip = ep + toCenter * 0.018;
        float dTip = length(w - tip);
        float ang = atan(w.y - tip.y, w.x - tip.x);
        float tuft = vnoise(vec2(ang * 5.0 + float(k) * 3.1, iTime * 14.0));
        float active = electrodeActive[k];
        float coronaTuft = (stElmo * 0.14 + active * 0.55) * (0.5 + 0.5 * tuft) * exp(-dTip * 36.0);
        totalCorona += coronaTuft;
    }

    // 3. Faraday shielding + skin-effect surface streamers hugging the cage / SAM2 figure contour
    float skinBand = exp(-pow(abs(dCond) / 0.0075, 2.0));
    float skinNoise = 0.50 + 0.50 * vnoise(vec2(atan(w.y - cageCenter.y, w.x - cageCenter.x) * 10.0, iTime * 18.0));
    float skinStream = skinBand * skinGlow * skinNoise;

    vec3 arcEmission = cOuter * (totalCorona * 0.65)
                     + cCorona * (totalCorona * 1.45 + totalCore * 0.60)
                     + vec3(0.92, 0.96, 1.00) * (totalCore * 0.90);
    col += arcEmission * shield;
    col += (cCorona * 1.05 + vec3(0.75, 0.88, 1.0) * 0.45 * skinStream) * skinStream;

    // 4. Front hemisphere of the 3D wire-mesh Faraday cage
    if (useMask < 0.99) {
        vec2 local = w - cageCenter;
        vec4 front = shadeCageHemisphere(local, cageRad, 1.0, roomLight + cCorona * skinGlow * 0.30, 0.24 * iTime);
        col = mix(col, front.rgb, front.a * (1.0 - useMask));
    }

    // 5. Render the 12 peripheral ceramic insulators & tungsten/brass spherical terminals
    for (int k = 0; k < 12; k++) {
        vec2 ep = electrodePos(float(k), aspect);
        vec2 inward = normalize(-ep);
        vec2 stemStart = ep - inward * 0.065;

        vec2 pa = w - stemStart, ba = ep - stemStart;
        float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
        float dStem = length(pa - ba * h);
        float ribWidth = 0.012 + 0.003 * sin(h * 28.0);
        if (dStem < ribWidth) {
            float nz = sqrt(max(1.0 - (dStem / ribWidth) * (dStem / ribWidth), 0.0));
            vec3 insCol = vec3(0.08, 0.09, 0.11) * (0.35 + 0.65 * nz) + roomLight * 0.30 * nz;
            col = mix(col, insCol, smoothstep(ribWidth, ribWidth - 0.002, dStem));
        }

        float rBall = 0.0185;
        vec2 dB = w - ep;
        float distB = length(dB);
        if (distB < rBall) {
            vec2 nxy = dB / rBall;
            float nz = sqrt(max(1.0 - dot(nxy, nxy), 0.0));
            vec3 n3 = vec3(nxy, nz);
            float diff = max(dot(n3, normalize(vec3(-0.4, 0.6, 0.7))), 0.0);
            float spec = pow(max(dot(n3, normalize(vec3(-0.2, 0.3, 0.93))), 0.0), 34.0);
            float act  = electrodeActive[k];
            vec3 brass = mix(vec3(0.36, 0.24, 0.11), vec3(0.26, 0.28, 0.33), 0.42);
            vec3 ballCol = brass * (0.16 + 0.52 * diff + 1.4 * roomLight)
                         + (vec3(0.80, 0.74, 0.64) + roomLight * 1.8) * spec * 0.7
                         + mix(cOuter, vec3(1.0, 0.96, 0.90), 0.65) * act * exp(-length(dB - inward * 0.009) * 90.0) * 1.4;
            col = mix(col, ballCol, smoothstep(rBall, rBall - 0.002, distB));
        }
    }

    // Localized radial ozone flash around the cage on snare breakdown (keeps outer corners obsidian!)
    col += cCorona * (0.045 * snare * exp(-4.5 * dot(w - cageCenter, w - cageCenter))) * shield;

    col = acesTone(col);
    col = pow(col, vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);
}
