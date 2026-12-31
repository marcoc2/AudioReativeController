// Runs before the burn modules load: the song is the only clock, chance comes from a seed, and
// the simulation stays on this thread, so the same song always burns the same way.
globalThis.otherChance = Math.random; // three.js names what it makes with it, which must not disturb the paper's
globalThis.seedChance = (seed) => { // mulberry32
  let a = Math.imul(seed + 1, 0x9e3779b9) >>> 0;
  Math.random = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};
seedChance(0);
globalThis.songClock = 0; // ms
performance.now = () => globalThis.songClock;
globalThis.Worker = undefined;
globalThis.arcFlames = 1; // how much gas the paper gives off
globalThis.arcWind = 0;   // -1 to the left .. 1 to the right, on top of the room's own faint draught

const failed = (text) => fetch('/error', { method: 'POST', body: String(text) });
addEventListener('error', (e) => failed(`${e.message} (${e.filename}:${e.lineno})`));
addEventListener('unhandledrejection', (e) => failed(e.reason?.stack ?? e.reason));
