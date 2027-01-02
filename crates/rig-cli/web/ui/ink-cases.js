// Makes crates/rig-ink/cases.txt: what genomes look like, so that ink.js and the desktop's fox in
// Rust draw the same. `node ink-cases.js` prints it, `--check` compares.
import { readFileSync } from "node:fs";
import { BOX, GENES, INK, Pix, drawInk, read } from "./ink.js";

// Her line and the rest of her, whatever tone she has on the page or the desktop.
const [LINE, REST] = ["#aaaaaa", "#bbbbbb"];
const still = { tones: [[LINE, REST]], t: 0, look: [0, 0], eyes: "open", wag: 0, lift: 0, twitch: 0, blush: 0, energy: 0, mood: "idle", s: { cpu: 0, mem: 0, hot: 0, low: 0 } };
export const POSES = [
  still,
  { ...still, eyes: "shut", mood: "sleep" },
  { ...still, t: 1.3, eyes: "wide", look: [0.9, -0.9], wag: 2.1, energy: 1 },
  { ...still, t: 2.7, eyes: "half", look: [-0.9, 0.9], lift: -1, twitch: 1, s: { ...still.s, low: 1 } },
  { ...still, t: 4.1, eyes: "happy", lift: -0.45, blush: 1, wag: 5.5, energy: 0.9 },
  { ...still, t: 0.6, eyes: "shut", wag: 3.3, energy: 0.4, s: { ...still.s, cpu: 0.9, hot: 1 } },
  { ...still, t: 3.9, eyes: "wide", look: [-0.5, 0.2], lift: -0.6, wag: 1.1 },
  { ...still, t: 5.2, eyes: "shut", mood: "sleep", wag: 4.2, s: { ...still.s, cpu: 0.8 } },
];

// What a pixel is: nothing, black, her line, also where she is tired or busy, the rest of her, or other.
const KINDS = [null, "#000", [LINE, "#8a8f9c", "#ffd9b8"], REST];
const kind = colour => { const at = KINDS.findIndex(it => it === colour || (Array.isArray(it) && it.includes(colour))); return at < 0 ? 4 : at; };

// FNV-1a over what each pixel is.
function hash(genes, pose) {
  const g = Object.fromEntries(GENES.map((name, i) => [name, +genes.slice(i * 2, i * 2 + 2) / 99]));
  const pix = new Pix(...BOX);
  const build = read(g);
  build.tone = Array.isArray(build.tone) ? [LINE, REST] : 0;
  drawInk(pix, pose, build);
  let h = 0x811c9dc5;
  for (const colour of pix.a) h = Math.imul(h ^ kind(colour), 0x01000193) >>> 0;
  return h.toString(16).padStart(8, "0");
}

// A small seeded stream (mulberry32), so that the file is the same each time.
let seed = 33;
function random() {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

const two = v => String(Math.round(v * 99)).padStart(2, "0");
const genomes = [GENES.map(name => two(INK[name])).join("")];
while (genomes.length < 300) genomes.push(GENES.map(() => two(random())).join(""));
const lines = genomes.map(genes => [genes, ...POSES.map(pose => hash(genes, pose))].join(" ")).join("\n") + "\n";
if (process.argv.includes("--check")) {
  const same = readFileSync(new URL("../../../rig-ink/cases.txt", import.meta.url), "utf8") === lines;
  console.log(same ? "ink.js draws every case as before" : "ink.js draws some cases differently");
  process.exitCode = same ? 0 : 1;
} else process.stdout.write(lines);
