// A picture printed on photo paper burns to the music, one step at a time, as core/burn asks.
//
// The paper, the fire, the smoke and the camera are the modules of "Burn After Viewing"
// (https://github.com/nk412/burn), served from its clone with the few lines of PATCHES (__init__.py)
// changed on the way. This file takes the place of its main.js: the song lights and tears the paper,
// not a pointer. Parts of it (the pose, the focus, the order things are drawn in) are adapted from it:
//
//   MIT License. Copyright (c) 2026 Nagarjuna Kumarappan. The full text is in LICENSE, beside this file.
//
// It asks for its next order with POST /turn, whose body is what the last one made. An order is a
// length (uint32), that much JSON, and the pixels (RGBA, top row first) of the pictures it lists:
//   { reset: { seed, width, height, wall: [bright, deep] }, steps: [...], draw, behind, pictures: [{ name, width, height }] }
import * as THREE from 'three';
import { createPrint, lightStudio } from './print.js';
import { createCamera } from './camera.js';
import { angleFor, tanHalf } from './lens.js';
import { createFire } from './fire.js';
import { createBlaze } from './blaze.js';
import { BACK, PAINTS, createWall } from './wall.js';
import { WALL_HALF } from './light.js';

const SPOT = 0.12;            // strength of the beam that picks out the print in the dark
const SIDES = [2400, 4096];   // pixels of the print's longer side: a small picture is printed as a lab would, enlarged
const APERTURE = 0.6, MATCH = 0.34, FLARE = 2.2, CATCH = 0.55;

const canvas = document.getElementById('view');
const clamp = THREE.MathUtils.clamp;
let width = 1080, height = 1920;
function sizeView() {
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
}
sizeView();

const scene = new THREE.Scene();
const camera = createCamera(canvas, scene, angleFor(width / height));
const gl = camera.renderer.getContext();
const dim = lightStudio(scene, camera.renderer);
const print = await createPrint(camera.renderer);
const fire = createFire(camera.renderer);
const wall = createWall(camera.renderer, scene, fire.wallLight, WALL_HALF, print.uniforms.uSurface.value);
const wallLook = scene.children.find((o) => o.material?.uniforms?.uBright).material.uniforms;
scene.add(print.mesh);

// ---------- The state of one burn ----------

let fov, fit, blaze = null, field = null, pixels;
let spread, flare, sparks, release, sharp, clock;
const take = print.simulation.take.bind(print.simulation);
print.simulation.take = () => {
  const result = take();
  if (release && result?.found) for (const piece of result.found.get(0)) piece.clean = 0; // nothing holds it up
  return result;
};

function printOn({ data, width: w, height: h }) {
  const plain = new OffscreenCanvas(w, h);
  plain.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(data), w, h), 0, 0);
  const scale = clamp(Math.max(w, h), Math.min(SIDES[0], camera.maxTextureSize), Math.min(SIDES[1], camera.maxTextureSize)) / Math.max(w, h);
  const sheet = document.createElement('canvas');
  sheet.width = Math.round(w * scale);
  sheet.height = Math.round(h * scale);
  const pen = sheet.getContext('2d');
  pen.imageSmoothingQuality = 'high';
  pen.drawImage(plain, 0, 0, sheet.width, sheet.height);
  print.setImage(sheet);
}

function reset(order, image) {
  blaze?.dispose();
  if (order.width !== width || order.height !== height) {
    ({ width, height } = order);
    sizeView();
  }
  fov = angleFor(width / height);
  camera.resize(fov);
  pixels = new Uint8Array(width * height * 4);
  seedChance(order.seed);
  globalThis.songClock = 0;
  PAINTS.song = order.wall;
  wall.paint = 'song';
  printOn(image);
  print.prepareBurn();
  fire.setSheet(print.half);
  print.uniforms.uLight.value = fire.light;
  print.mesh.quaternion.identity();
  const { x, y } = print.half, tan = tanHalf(fov);
  fit = Math.max(y / (tan * 0.76), x / (tan * width / height * 0.86)) + x * 0.25;
  blaze = createBlaze(print, fire, scene);
  field = null;
  spread = 1;
  flare = sparks = sharp = clock = 0;
  release = false;
}

/** Take hold of the simulation once it runs, to steer how fast it burns. */
function takeHold() {
  field = print.simulation.here.field;
  const step = field.step.bind(field);
  field.step = (dt, ux, uy) => step(dt * spread * (1 + FLARE * flare), ux, uy);
}

function paperLeft() {
  if (!field) return 1;
  const { F, C } = field;
  let left = 0;
  for (let k = 0; k < F.length; k++) if (C[k] > 0) left += F[k];
  return left / (field.nx * field.ny);
}

// ---------- What the music does to the paper ----------

/** Light a place of sound paper: well away from the fire, low and near the rim first. */
function light() {
  const { sheet, half } = print, burnt = [];
  for (let k = 0; k < sheet.n; k += 3) if (sheet.char[k] > 0.2 || sheet.heat[k] > 0.2 || sheet.solid[k] < 0.5) burnt.push(k);
  let best = null, most = -Infinity;
  for (let tries = 0; tries < 260; tries++) {
    const k = Math.floor(Math.random() * sheet.n), x = sheet.u[k], y = sheet.v[k];
    if (sheet.solid[k] < 0.9 || sheet.char[k] > 0.05 || sheet.heat[k] > 0.1 || !sheet.member[k]) continue;
    const rim = Math.min(half.x - Math.abs(x), half.y - Math.abs(y));
    let away = 6;
    for (const b of burnt) away = Math.min(away, Math.hypot(sheet.u[b] - x, sheet.v[b] - y));
    const value = Math.min(away, 5) - 0.35 * Math.abs(rim - 1.2) - 0.18 * (y + half.y);
    if (value > most) { most = value; best = { x, y }; }
  }
  if (best) field.heat(best.x, best.y, MATCH, 1);
}

/** Tear the paper along a ragged line that catches fire as it opens. The angle is in radians, the
 *  offset from the middle a share of half the paper's height. */
function tear(angle, offset) {
  const { x: hx, y: hy } = print.half, reach = Math.hypot(hx, hy), c = Math.cos(angle), s = Math.sin(angle);
  const edge = (x, y) => ({ x: clamp(x, -hx, hx), y: clamp(y, -hy, hy) });
  let from = null, wander = 0;
  for (let a = -reach; a <= reach; a += 0.35) {
    wander += (Math.random() - 0.5) * 0.55 - wander * 0.06;
    const off = offset * hy + wander, x = c * a - s * off, y = s * a + c * off, to = edge(x, y);
    const inside = to.x === x && to.y === y;
    // The first and last cuts run on to the rim, or a thread of paper would hold the piece there.
    if (from && (inside || from.inside)) {
      field.cut(from.x, from.y, to.x, to.y);
      if (inside && Math.random() < CATCH) field.heat(x, y, 0.2, 0.75);
    }
    from = { ...to, inside };
  }
  // The sheet itself only lets go of burnt paper, so part the sound paper on either side here.
  const { here } = print.simulation, sheet = here.sheets.get(0);
  for (let l = 0; l < sheet.links; l++) if (sheet.whole[l] && sheet.weakestAlong(field, l) < 0.1) sheet.whole[l] = 0;
  here.steps = 5; // it looks for loose pieces every sixth step: make that the next one
}

/** Embers leave from places that glow. The next step throws them. */
function throwSparks() {
  if (!sparks) return;
  const { T, C, w, nx, ny, embers } = field, hot = [];
  for (let j = 1; j <= ny; j += 2) for (let i = 1; i <= nx; i += 2) if (T[j * w + i] > 0.4 && C[j * w + i] > 0.05) hot.push(j * w + i);
  if (hot.length) for (let n = 0; n < sparks / 0.32; n++) embers.push(hot[Math.floor(Math.random() * hot.length)]); // about a third fly
  sparks = 0;
}

// ---------- A step ----------

const euler = new THREE.Euler(), matrix = new THREE.Matrix4(), v = new THREE.Vector3();
const held = new THREE.Quaternion(), carry = new THREE.Quaternion(), before = new THREE.Quaternion(), still = new THREE.Quaternion();

/** Focus on the burning edge nearest the middle of the view, or on the paper there before it burns. */
function focusAt(cx, cy, camZ, dt) {
  const { sheet } = print;
  let sum = 0, weight = 0;
  for (let k = 0; k < sheet.n; k++) {
    if (sheet.solid[k] < 0.1) continue;
    v.fromArray(sheet.pos, k * 4).applyMatrix4(matrix);
    const w = 1 / (4 + (v.x - cx) ** 2 + (v.y - cy) ** 2) ** 2 * (0.15 + sheet.char[k]);
    sum += (camZ - v.z) * w;
    weight += w;
  }
  const want = weight > 0 ? sum / weight : sharp || camZ;
  sharp = sharp ? sharp + (want - sharp) * (1 - Math.exp(-4 * dt)) : want;
  return sharp;
}

/** step: { t, dt, camera: [yaw, pitch, roll, near, x, y], room, left, flames, wind, light, fan, sparks, tears, release, shine } */
function advance(step) {
  const { t, dt, room } = step, [yaw, pitch, roll, near, x, y] = step.camera;
  globalThis.songClock = t * 1000;
  globalThis.arcFlames = step.flames;
  globalThis.arcWind = step.wind;
  if (field) {
    for (let n = 0; n < step.light; n++) light();
    for (const [angle, offset] of step.tears) tear(angle, offset);
    flare = Math.max(flare, step.fan);
    sparks += step.sparks;
    release ||= step.release;
  }

  euler.set(pitch, yaw, roll);
  before.copy(print.mesh.quaternion);
  print.mesh.quaternion.setFromEuler(euler);
  print.mesh.updateMatrixWorld();
  matrix.copy(print.mesh.matrixWorld);
  carry.copy(print.mesh.quaternion).multiply(before.invert());
  held.copy(print.mesh.quaternion);

  if (field) {
    spread += (clamp(0.8 + 7 * (paperLeft() - step.left), 0.2, 4) - spread) * (1 - Math.exp(-5 * dt));
    flare *= Math.exp(-dt / 0.13);
  }
  blaze.update(dt, null, false, carry);
  if (field) throwSparks();
  else takeHold();
  clock += dt;

  const distance = fit * near, night = clamp((1 - room) / 0.95, 0, 1);
  camera.place(x, y, distance, focusAt(x, y, distance, dt));
  blaze.setPixelScale(camera.pixelScale);
  print.fitTo(camera.pixelScale / distance);
  blaze.light = room;
  blaze.show(1, still, held);
  print.uniforms.uTime.value = clock;
  print.uniforms.uRoom.value.identity();
  const studio = room * blaze.studio, glow = blaze.glow;
  dim(studio, night);
  wall.spot = print.uniforms.uSpot.value = SPOT * night * (1 - 0.7 * glow);
  camera.burning = glow * night;
  camera.dark = camera.lightsOff = night;
  print.uniforms.uDark.value = night;
  camera.open = glow * (0.45 + 0.55 * night) * APERTURE;
  camera.night = night * (1 - 0.8 * glow);
  wallLook.uShine.value = step.shine;
  drawWall = () => {
    wall.update(studio, night, true);
    wall.blur = camera.blurAt(BACK);
  };
}
let drawWall = null;

// ---------- Orders ----------

/** The picture on the wall behind, or null for the paint. It covers the whole view. */
function hang(picture) {
  const u = wallLook;
  u.uShown.value = picture || u.uBehind.value ? 1 : 0;
  u.uFrame.value.set(width, height);
  if (!picture) return;
  const old = u.uBehind.value;
  if (old?.image.width === picture.width && old.image.height === picture.height) old.image.data.set(picture.data);
  else {
    old?.dispose();
    const made = new THREE.DataTexture(picture.data.slice(), picture.width, picture.height, THREE.RGBAFormat, THREE.UnsignedByteType);
    Object.assign(made, { colorSpace: THREE.SRGBColorSpace, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter });
    u.uBehind.value = made;
  }
  u.uBehind.value.needsUpdate = true;
}

function obey(order, pictures) {
  if (order.reset) reset(order.reset, pictures.image);
  if (order.behind) hang(pictures.behind);
  else { wallLook.uBehind.value?.dispose(); wallLook.uBehind.value = null; wallLook.uShown.value = 0; }
  for (const step of order.steps) advance(step);
  if (!order.draw) return new Uint8Array(0);
  drawWall();
  camera.renderFire(fire, blaze);
  camera.renderer.setRenderTarget(null);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
  return pixels;
}

let made = null; // null: nothing to hand in
for (;;) {
  const query = made ? `?made=1&left=${paperLeft().toFixed(4)}&pieces=${blaze.pieces}` : '';
  const answer = await fetch(`/turn${query}`, { method: 'POST', body: made ?? '' });
  made = null;
  if (answer.status === 204) continue; // nothing to do yet
  if (!answer.ok) break;
  const bytes = await answer.arrayBuffer(), size = new DataView(bytes).getUint32(0, true);
  const order = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, size)));
  const pictures = {};
  let at = 4 + size;
  for (const p of order.pictures) {
    pictures[p.name] = { ...p, data: new Uint8Array(bytes, at, p.width * p.height * 4) };
    at += p.width * p.height * 4;
  }
  made = obey(order, pictures);
}
