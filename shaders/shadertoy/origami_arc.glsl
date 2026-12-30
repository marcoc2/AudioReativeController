// title: Dobradura Cinética (Origami Miura-ori & Ron Resch)
// url: (escrito para o ARC, não vem do Shadertoy)
// author: ARC
// license: MIT
// iChannel0: none
// notes: sobrevoo cinematográfico sobre uma folha infinita de papel artesanal washi (ou o clipe via
//        u_video) vincada em origami 3D sob luz rasante, aproximando/afastando e inclinando o horizonte:
//          u_breath     0..1: respiração do ângulo diedro das dobras (contrai a folha no plano e ergue o relevo 3D)
//          u_bar        avanço por compasso (bar:): desliza a caminhada em fase com o compasso e alterna planos de câmera
//          u_cam        0..2: câmera em movimento (0 = tripé fixo, 1 = caminhada com zoom, rasante no horizonte e roll)
//          u_mode       0 menor .. 1 maior: família da tesselação (0 = estrelas triangulares/hexagonais Ron Resch, 1 = espinha de peixe quadrilátera Miura-ori)
//          u_size       3..4 (chord: size): ordem das pregas (3 = cristas puras em tríades, 4 = dobra reversa dupla no topo em tétrades)
//          u_tension    0..1 (chord: tension): assimetria oblíqua/quiral das facetas nos acordes tensos
//          u_root       0..11 (chord: root): pigmento do papel, translucidez traseira e folha de ouro nos vincos pela roda das quintas
//          u_kick       pulso 1 -> 0 (hits: kick): onda mecânica de inversão bistável (pop-through) entre dobras montanha e vale
//          u_flip       contador de kicks (count: kick): trava a paridade bistável (+1 / -1) após cada inversão do bumbo
//          u_scale      0.5..2.5: densidade da malha de dobraduras sobre a folha
//          u_video      0..1: com channel0: frame, imprime o clipe nas fibras do papel dobrado sob sombras rasantes

uniform float u_breath = 0.58;
uniform float u_bar = 0.0;
uniform float u_cam = 1.0;
uniform float u_mode = 1.0;
uniform float u_size = 3.0;
uniform float u_tension = 0.0;
uniform float u_root = 0.0;
uniform float u_kick = 0.0;
uniform float u_flip = 0.0;
uniform float u_scale = 1.0;
uniform float u_video = 0.0;

const float PI        = 3.14159265359;
const float TAU       = 6.28318530718;
const float INV_SQRT3 = 0.57735026919;
const float MAX_DIST  = 15.5;

vec3 hsv2rgb(float h, float s, float v) {
    vec3 k = fract(h + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0;
    return v * mix(vec3(1.0), clamp(abs(k - 3.0) - 1.0, 0.0, 1.0), s);
}

vec3 fifthsColor(float pc, float sat, float val) {
    return hsv2rgb(mod(pc * 7.0, 12.0) / 12.0, sat, val);
}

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

float sabs(float x, float eps) {
    return sqrt(x * x + eps * eps) - eps;
}

float smax(float a, float b, float eps) {
    return 0.5 * (a + b + sabs(a - b, eps));
}

float smin(float a, float b, float eps) {
    return 0.5 * (a + b - sabs(a - b, eps));
}

// Periodic piecewise-planar triangle wave in [0, 1] with smooth paper-fold radius eps
float triWave(float x, float asym, float eps) {
    float phi = TAU * x;
    float warped = phi + asym * sin(phi);
    float k = clamp(1.0 - eps, 0.10, 0.999);
    return 0.5 - asin(k * cos(warped)) / PI;
}

// Family 1 (Major, u_mode -> 1): Exact Miura-ori quadrilateral herringbone tessellation
float tessMiura(vec2 q, float tension, float eps) {
    float t = clamp(tension, 0.0, 1.0);
    float asymU = 0.64 * t;
    float asymV = -0.42 * t;
    float zig = triWave(q.y * 0.90, asymV, eps) - 0.5;
    float chevronShear = mix(0.56, 0.78, t);
    float uZig = q.x * 1.12 + chevronShear * zig;
    float primary = triWave(uZig, asymU, eps) - 0.5;
    return clamp(primary * 0.92 + zig * 0.14, -0.5, 0.5);
}

// Family 2 (Minor, u_mode -> 0): Ron Resch / waterbomb triangular & hexagonal star-dome tessellation
float tessRonResch(vec2 q, float tension, float eps) {
    float t = clamp(tension, 0.0, 1.0);
    vec2 qs = q * 1.52;
    float b1 = qs.y * (2.0 * INV_SQRT3);
    float b0 = qs.x - 0.5 * b1;
    vec2 cell = floor(vec2(b0, b1));
    vec2 f = vec2(b0, b1) - cell;

    float sumF = f.x + f.y;
    float s = max(0.0, sumF - 1.0);
    float lA_exact = abs(1.0 - sumF);
    float lB = f.x - s;
    float lC = f.y - s;
    float lA = sabs(1.0 - sumF, eps * 0.30);

    int cA = int(mod(mod(cell.x - cell.y, 3.0) + 3.0, 3.0) + 0.5) % 3;
    vec3 w;
    if (cA == 0) {
        w = vec3(lA, lB, lC);
    } else if (cA == 1) {
        w = vec3(lC, lA, lB);
    } else {
        w = vec3(lB, lC, lA);
    }

    float cap = 0.44;
    float hexTable = w.x - 1.52 * smax(0.0, w.x - cap, eps);

    float skew = 0.55 * t;
    float starDiff = (1.0 + skew) * w.y - (1.0 - skew) * w.z;
    float edgeZeroBubble = min(lA_exact, min(lB, lC));
    float orient = (sumF <= 1.0) ? 1.0 : -1.0;
    float chiralTwist = orient * edgeZeroBubble * (1.25 * t);

    float outerMask = 1.0 - smin(w.x / 0.56, 1.0, eps);
    float starGusset = outerMask * (0.29 - 0.85 * sabs(starDiff + chiralTwist, eps));

    float h = (hexTable * 1.40 + starGusset * 0.94) - 0.20;
    return clamp(h * 1.16, -0.5, 0.5);
}

struct SheetKinematics {
    vec2 center;
    mat2 rot;
    vec2 invLambda;
    vec2 walkOffset;
    float ampZ;
    float epsBase;
    float modeMix;
    float sinkAmt;
    float tension;
};

SheetKinematics buildKinematics() {
    SheetKinematics K;
    K.center = vec2(0.0, 0.0);

    float breath = clamp(u_breath + 0.05 * sin(iTime * 1.15), 0.0, 1.0);
    float theta = mix(0.24, 1.18, breath);
    float contract = 1.0 - cos(theta);

    float density = clamp(u_scale, 0.35, 3.0) * 1.50;
    float lx = (1.0 / density) * mix(1.16, 0.71, contract);
    float ly = (1.0 / density) * mix(1.14, 0.74, contract);
    K.invLambda = vec2(1.0 / lx, 1.0 / ly);
    K.ampZ = (0.31 / sqrt(clamp(u_scale, 0.5, 2.5))) * sin(theta);

    float ang = 0.18 + 0.10 * sin(TAU * u_root / 12.0);
    float ca = cos(ang), sa = sin(ang);
    K.rot = mat2(ca, -sa, sa, ca);

    // Continuous forward camera walk across the sheet + bar-locked phrase advance
    float camAmt = clamp(u_cam, 0.0, 2.5);
    float walk = iTime * 0.56 * camAmt + u_bar * 0.85;
    K.walkOffset = vec2(0.30 * sin(walk * 0.34), walk);

    K.epsBase = 0.0055;
    K.modeMix = clamp(u_mode, 0.0, 1.0);
    K.sinkAmt = clamp(u_size - 3.0, 0.0, 1.2) * 0.24;
    K.tension = clamp(u_tension, 0.0, 1.0);
    return K;
}

// 5 curated cinema crane poses: vec4(distance, elevation_rad, yaw_rad, horizon_roll_rad)
// Holds each shot on a calm dwell plateau, then smoothly cranes/tilts/zooms ("de vez em quando")
vec4 cranePose(int idx) {
    int k = ((idx % 5) + 5) % 5;
    if (k == 0) return vec4(2.42, 0.68,  0.04,  0.00); // 0: Balanced oblique gallery view (~39 deg)
    if (k == 1) return vec4(1.18, 0.20, -0.34,  0.14); // 1: Low macro close-up skimming horizon (~11.5 deg + bank)
    if (k == 2) return vec4(3.25, 1.04,  0.28, -0.08); // 2: High wide architectural bird's-eye pull-back (~60 deg)
    if (k == 3) return vec4(1.42, 0.23,  0.46, -0.17); // 3: Low canyon flight into raking horizon (~13 deg - bank)
    return             vec4(2.60, 0.44, -0.24,  0.10); // 4: Sweeping diagonal horizon vista (~25 deg)
}

void buildCamera(float hBound, out vec3 ro, out vec3 fw, out vec3 rt, out vec3 up) {
    float camAmt = clamp(u_cam, 0.0, 2.5);
    float activeMix = clamp(camAmt, 0.0, 1.0);

    // Advances ~1 pose every ~3.4s (or faster with u_bar), with calm dwell plateaus at both ends
    float camStage = (0.32 * u_bar + 0.16 * iTime) * camAmt;
    int idx = int(floor(camStage));
    float f = fract(camStage);
    float u = smoothstep(0.18, 0.82, f);
    u = u * u * (3.0 - 2.0 * u);

    vec4 pose = mix(cranePose(0), mix(cranePose(idx), cranePose(idx + 1), u), activeMix);

    // Subtle organic crane float when camera motion is enabled
    float camDist = pose.x + 0.14 * sin(iTime * 0.47) * activeMix;
    float camElev = pose.y + 0.025 * cos(iTime * 0.39) * activeMix;
    float camYaw  = pose.z + 0.06 * sin(iTime * 0.31) * activeMix;
    float camRoll = pose.w + 0.025 * sin(iTime * 0.53) * activeMix;

    vec3 ta = vec3(0.0, 0.0, -0.02);
    vec3 backDir = vec3(-sin(camYaw) * cos(camElev), -cos(camYaw) * cos(camElev), sin(camElev));
    ro = ta + camDist * backDir;
    // Guarantee lens clears the tallest mountain peaks during low macro skims
    ro.z = max(ro.z, hBound + 0.17);

    // When skimming low, lift gaze toward the distant origami horizon so sky & mountain silhouettes appear
    float lowFactor = smoothstep(0.46, 0.18, camElev) * activeMix;
    vec3 lookAt = ta + vec3(sin(camYaw) * mix(0.35, 1.65, lowFactor),
                            cos(camYaw) * mix(0.35, 1.65, lowFactor),
                            mix(0.0, 0.24, lowFactor));

    fw = normalize(lookAt - ro);
    vec3 rt0 = normalize(cross(fw, vec3(0.0, 0.0, 1.0)));
    vec3 up0 = cross(rt0, fw);
    float cr = cos(camRoll), sr = sin(camRoll);
    rt = cr * rt0 + sr * up0;
    up = -sr * rt0 + cr * up0;
}

vec2 paperCoords(vec2 worldXY, SheetKinematics K) {
    vec2 rel = K.rot * (worldXY - K.center);
    return rel * K.invLambda + K.walkOffset;
}

// Bistable pop-through sign (+1 mountain .. -1 valley) and crisp mechanical snap-front rim
void bistableState(vec2 worldXY, vec2 center, out float popSign, out float snapRim) {
    float rWorld = length(worldXY - center);
    float kick = clamp(u_kick, 0.0, 1.0);
    float flipParity = cos(PI * floor(u_flip + 0.5));
    snapRim = 0.0;

    if (abs(u_flip) > 0.25) {
        if (kick > 0.002) {
            // Accelerating shockfront sweeps all the way past MAX_DIST before kick reaches 0 (zero horizon pop!)
            float rFront = (1.0 - kick * kick) * (MAX_DIST + 1.8);
            float wTrans = 0.11 + 0.045 * rWorld;
            float trans = smoothstep(rFront - wTrans, rFront + wTrans, rWorld);
            popSign = mix(flipParity, -flipParity, trans);
            float rimWidth = 0.14 + 0.04 * rWorld;
            float dNorm = (rWorld - rFront) / rimWidth;
            snapRim = exp(-1.5 * dNorm * dNorm) * sin(PI * kick) / (1.0 + 0.12 * rWorld);
        } else {
            popSign = flipParity;
        }
    } else {
        float rFront = (1.0 - kick * 0.30) * (MAX_DIST + 1.0);
        float wave = smoothstep(0.06, 0.58, kick) * smoothstep(rFront + 0.6, rFront - 0.3, rWorld);
        popSign = 1.0 - 2.0 * wave;
        float rRing = (1.0 - kick * kick) * 8.5;
        float dNorm = (rWorld - rRing) / (0.16 + 0.04 * rWorld);
        snapRim = exp(-1.5 * dNorm * dNorm) * kick / (1.0 + 0.12 * rWorld);
    }
}

float lodScale(float t) {
    return 1.0 + 0.18 * t + 0.078 * t * t;
}

float sheetHeight(vec2 worldXY, SheetKinematics K, float epsScale, out float snapRimOut) {
    vec2 q = paperCoords(worldXY, K);
    float eps = clamp(K.epsBase * epsScale, 0.004, 0.28);

    float zResch = (K.modeMix < 0.999) ? tessRonResch(q, K.tension, eps) : 0.0;
    float zMiura = (K.modeMix > 0.001) ? tessMiura(q, K.tension, eps) : 0.0;
    float z0 = mix(zResch, zMiura, smoothstep(0.0, 1.0, K.modeMix));

    if (K.sinkAmt > 0.001) {
        float w = z0 + 0.5;
        float topFold = smax(0.0, w - (1.0 - K.sinkAmt), eps * 0.75);
        float botFold = smax(0.0, K.sinkAmt - w, eps * 0.75);
        w = w - 2.08 * topFold + 1.55 * botFold;
        z0 = (w - 0.5) * (1.0 + 0.26 * clamp(u_size - 3.0, 0.0, 1.0));
    }

    float popSign, snapRim;
    bistableState(worldXY, K.center, popSign, snapRim);
    snapRimOut = snapRim;

    // Gentle far-field relief taper so ultra-distant horizon pleats never sub-pixel sparkle
    float rDist = length(worldXY - K.center);
    float farTaper = 1.0 / (1.0 + 0.012 * max(0.0, rDist - 5.5) * max(0.0, rDist - 5.5));
    float buckle = 0.020 * snapRim;
    return K.ampZ * farTaper * (z0 * popSign) + buckle;
}

// Perspective-aware ray-slab intersection supporting both steep overhead and low horizon silhouettes
bool intersectSheet(vec3 ro, vec3 rd, float hBound, SheetKinematics K, out float tHit, out float snapRimHit) {
    snapRimHit = 0.0;
    tHit = MAX_DIST;
    if (rd.z >= -0.0025) {
        return false;
    }

    float tTop = (hBound - ro.z) / rd.z;
    float tBot = (-hBound - ro.z) / rd.z;
    float tMin = max(0.05, min(tTop, tBot));
    if (tMin >= MAX_DIST) {
        return false;
    }
    float tEnd = min(max(tTop, tBot), MAX_DIST);

    const int STEPS = 88;
    float tPrev = tMin;
    float rimDummy = 0.0;

    for (int i = 1; i <= STEPS; i++) {
        float s = float(i) / float(STEPS);
        float tCurr = mix(tMin, tEnd, 0.52 * s + 0.48 * s * s);
        vec3 p = ro + tCurr * rd;
        float fCurr = p.z - sheetHeight(p.xy, K, lodScale(tCurr), rimDummy);
        if (fCurr <= 0.0) {
            float a = tPrev, b = tCurr;
            for (int j = 0; j < 6; j++) {
                float mid = 0.5 * (a + b);
                vec3 pm = ro + mid * rd;
                float fm = pm.z - sheetHeight(pm.xy, K, lodScale(mid), rimDummy);
                if (fm > 0.0) a = mid; else b = mid;
            }
            tHit = 0.5 * (a + b);
            vec3 pFinal = ro + tHit * rd;
            sheetHeight(pFinal.xy, K, lodScale(tHit), snapRimHit);
            return true;
        }
        tPrev = tCurr;
    }
    return false;
}

// Smooth area-light raking shadow across origami valleys (bandlimited to match step spacing)
float rakingShadow(vec3 pHit, vec3 L, float tDist, SheetKinematics K) {
    float hBound = K.ampZ * 0.74 + 0.04;
    if (L.z <= 0.01) return 0.0;
    float tExit = clamp((hBound - pHit.z) / L.z, 0.02, 0.54);

    const int S_STEPS = 20;
    float dt = tExit / float(S_STEPS);
    float occ = 1.0;
    float rimDummy = 0.0;
    float epsSh = max(5.5, lodScale(tDist) * 1.6);
    for (int i = 1; i <= S_STEPS; i++) {
        float t = dt * (float(i) - 0.35);
        vec3 sp = pHit + L * t;
        float hs = sheetHeight(sp.xy, K, epsSh, rimDummy);
        float clearance = sp.z - hs;
        occ = min(occ, smoothstep(-0.006, 0.018 + 0.038 * t, clearance));
    }
    return occ;
}

float paperFiber(vec2 q, float footprint) {
    float fade = 1.0 / (1.0 + 3.5 * footprint * footprint);
    vec2 f1 = vec2(q.x * 22.0 + q.y * 3.5, q.y * 3.2 - q.x * 1.4);
    vec2 f2 = vec2(q.y * 20.0 - q.x * 4.2, q.x * 3.6 + q.y * 2.1);
    float longFibers = 0.55 * (vnoise(f1) - 0.5) + 0.45 * (vnoise(f2) - 0.5);
    return longFibers * fade;
}

// Studio cyclorama / twilight horizon sky lit by the raking key light
vec3 studioHorizonSky(vec3 rd, vec3 L_key, vec3 keyLightCol, vec3 fillLightCol, vec3 rootVivid, float modeMix) {
    float upAmt = clamp(rd.z, -0.15, 1.0);
    float horizBand = exp(-8.5 * max(0.0, upAmt + 0.02));
    vec2 rDir = normalize(rd.xy + vec2(1e-5));
    vec2 lDir = normalize(L_key.xy + vec2(1e-5));
    float azAlign = 0.5 + 0.5 * dot(rDir, lDir);

    vec3 zenithCol = mix(vec3(0.018, 0.028, 0.058), vec3(0.032, 0.036, 0.055), modeMix)
                   + 0.025 * fillLightCol;
    vec3 horizCool = mix(vec3(0.08, 0.14, 0.25), vec3(0.14, 0.16, 0.22), modeMix)
                   * (0.75 + 0.45 * fifthsColor(u_root + 7.0, 0.55, 1.0));
    vec3 horizWarm = keyLightCol * mix(vec3(0.26, 0.20, 0.16), vec3(0.34, 0.25, 0.15), modeMix)
                   + rootVivid * 0.08;

    vec3 sky = mix(zenithCol, mix(horizCool, horizWarm, pow(azAlign, 2.2)), horizBand);
    // Warm theatrical raking spotlight bloom near the key-light horizon
    float sunSpot = pow(azAlign, 9.0) * exp(-12.0 * abs(upAmt - 0.06));
    sky += keyLightCol * (0.28 * sunSpot);
    return sky;
}

vec3 acesTonemap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec2 mirrorUV(vec2 uv) {
    vec2 m = mod(uv, 2.0);
    return 1.0 - abs(1.0 - m);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 res = iResolution.xy;
    vec2 uv = (fragCoord - 0.5 * res) / res.y;

    SheetKinematics K = buildKinematics();
    float hBound = K.ampZ * 0.74 + 0.05;

    vec3 ro, fw, rt, up;
    buildCamera(hBound, ro, fw, rt, up);
    vec3 rd = normalize(1.32 * fw + uv.x * rt + uv.y * up);
    vec3 V  = -rd;

    // Grazing theatrical sidelight + cool studio counter-fill
    float lightAz = 0.98 + 0.30 * sin(u_bar * 0.75) + 0.18 * sin((u_root / 12.0) * TAU);
    float keyElev = 0.23;
    vec3 L_key  = normalize(vec3(cos(lightAz) * cos(keyElev), sin(lightAz) * cos(keyElev), sin(keyElev)));
    vec3 L_fill = normalize(vec3(cos(lightAz + 2.65) * 0.84, sin(lightAz + 2.65) * 0.84, 0.54));

    vec3 rootVivid = fifthsColor(u_root, 0.82, 1.0);
    vec3 fifthTint = fifthsColor(u_root + 7.0, 0.68, 1.0);
    vec3 keyLightCol  = mix(vec3(1.65, 1.42, 1.15), vec3(1.85, 1.50, 1.05), K.modeMix)
                        * mix(vec3(1.0), 0.72 + 0.52 * rootVivid, 0.26);
    vec3 fillLightCol = mix(vec3(0.07, 0.12, 0.24), vec3(0.10, 0.14, 0.22), K.modeMix)
                        * mix(vec3(1.0), 0.65 + 0.60 * fifthTint, 0.30);

    vec3 skyCol = studioHorizonSky(rd, L_key, keyLightCol, fillLightCol, rootVivid, K.modeMix);

    float snapRim = 0.0;
    float tHit = MAX_DIST;
    bool hit = intersectSheet(ro, rd, hBound, K, tHit, snapRim);

    vec3 col = skyCol;
    if (hit) {
        vec3 p = ro + tHit * rd;

        float pxWorld = max(0.0018, tHit / max(res.y * 0.90, 96.0));
        float delta = clamp(pxWorld * 1.35, 0.0022, 0.032);
        float epsN  = lodScale(tHit);
        float r0;
        float hC  = sheetHeight(p.xy, K, epsN, r0);
        float hPx = sheetHeight(p.xy + vec2(delta, 0.0), K, epsN, r0);
        float hMx = sheetHeight(p.xy - vec2(delta, 0.0), K, epsN, r0);
        float hPy = sheetHeight(p.xy + vec2(0.0, delta), K, epsN, r0);
        float hMy = sheetHeight(p.xy - vec2(0.0, delta), K, epsN, r0);

        vec2 grad = vec2(hPx - hMx, hPy - hMy) / (2.0 * delta);
        float lap = ((hPx + hMx + hPy + hMy) - 4.0 * hC) / max(delta * K.ampZ + 1e-4, 1e-3);
        float creaseFade = 1.0 / (1.0 + 0.04 * tHit * tHit);
        float mountainCrease = clamp(-lap * 0.28, 0.0, 1.0) * creaseFade;
        float valleyCrease   = clamp( lap * 0.28, 0.0, 1.0) * creaseFade;

        vec2 qPaper = paperCoords(p.xy, K);
        float footprint = pxWorld * length(K.invLambda);
        float fiber = paperFiber(qPaper, footprint);
        float fiberDx = paperFiber(qPaper + vec2(0.018, 0.0), footprint) - fiber;
        float fiberDy = paperFiber(qPaper + vec2(0.0, 0.018), footprint) - fiber;

        vec3 N = normalize(vec3(-grad.x - fiberDx * 0.28, -grad.y - fiberDy * 0.28, 1.0));

        float shadow = rakingShadow(vec3(p.xy, hC + 0.0025), L_key, tHit, K);

        vec3 warmIvory = vec3(0.84, 0.77, 0.67);
        vec3 coolPorcelain = vec3(0.64, 0.72, 0.82);
        vec3 basePaper = mix(coolPorcelain, warmIvory, K.modeMix);
        basePaper = mix(basePaper, basePaper * (0.48 + 0.72 * rootVivid), 0.34);
        basePaper *= (1.0 + 0.06 * fiber);

        if (u_video > 0.001) {
            float denomZ = min(rd.z, -0.08);
            float tFlat = -ro.z / denomZ;
            vec2 pFlat = ro.xy + tFlat * rd.xy;
            vec2 qFlat = (K.rot * (pFlat - K.center)) * K.invLambda + K.walkOffset;
            vec2 foldShift = (qPaper - qFlat) * 0.085 + (p.xy - pFlat) * 0.12;
            vec2 screenUV = fragCoord / res;
            vec2 vidUV = mirrorUV(screenUV + vec2(foldShift.x * (res.y / max(res.x, 1.0)), foldShift.y));
            vec3 vidCol = texture(iChannel0, vidUV).rgb;
            vec3 printedInk = pow(max(vidCol, vec3(0.0)), vec3(1.18)) * (0.94 + 0.10 * fiber);
            basePaper = mix(basePaper, printedInk, clamp(u_video, 0.0, 1.0));
        }

        float ndlKey  = max(0.0, dot(N, L_key));
        float ndlFill = max(0.0, dot(N, L_fill));
        float valleyAO = 1.0 - 0.66 * valleyCrease;

        vec3 directKey  = basePaper * keyLightCol * pow(ndlKey, 1.08) * (0.03 + 0.97 * shadow);
        vec3 directFill = basePaper * fillLightCol * (0.18 + 0.82 * ndlFill) * valleyAO;
        vec3 skyAmb     = basePaper * vec3(0.025, 0.035, 0.065) * (0.35 + 0.65 * N.z) * valleyAO;

        vec3 valleyBounce = (basePaper * basePaper) * mix(rootVivid, keyLightCol * 0.6, 0.35)
                            * (0.48 * valleyCrease * (0.20 + 0.80 * shadow));

        float ridgeHeight = smoothstep(-0.15, 0.48, hC / max(K.ampZ, 0.02));
        float backGraze = clamp(dot(-L_key.xy, N.xy), 0.0, 1.0) * (1.0 - 0.70 * ndlKey);
        vec3 transTint = mix(rootVivid, vec3(1.0, 0.58, 0.22), 0.38);
        vec3 translucency = transTint * basePaper * (0.62 * backGraze * ridgeHeight * (0.30 + 0.70 * shadow));

        vec3 H_key = normalize(L_key + V);
        float specFacet  = pow(max(0.0, dot(N, H_key)), 28.0) * shadow;
        float specCrease = pow(max(0.0, dot(N, normalize(L_fill + V))), 12.0) * mountainCrease;
        vec3 goldFoil = mix(vec3(1.0, 0.82, 0.48), 0.55 + 0.65 * rootVivid, 0.35);

        vec3 sheen = keyLightCol * (0.22 * specFacet)
                   + goldFoil * mountainCrease * (0.12 + 0.42 * ndlKey * shadow + 0.22 * specCrease);

        vec3 snapGlow = mix(goldFoil, vec3(1.0, 0.96, 0.88), 0.30)
                      * snapRim * (0.09 + 0.85 * (mountainCrease + valleyCrease));

        vec3 surfCol = directKey + directFill + skyAmb + valleyBounce + translucency + sheen + snapGlow;

        // Atmospheric aerial perspective seamlessly melts far horizon pleats into studioHorizonSky
        float haze = 1.0 - exp(-0.015 * max(0.0, tHit - 2.6) * max(0.0, tHit - 2.6));
        haze = max(haze, smoothstep(MAX_DIST - 3.5, MAX_DIST - 0.15, tHit));
        col = mix(surfCol, skyCol, clamp(haze, 0.0, 1.0));
    }

    float vig = 1.0 - 0.24 * dot(uv, uv * vec2(0.85, 1.15));
    col *= clamp(vig, 0.60, 1.0);

    col = acesTonemap(col * 1.15);
    col = pow(col, vec3(1.0 / 2.2));

    fragColor = vec4(col, 1.0);
}
