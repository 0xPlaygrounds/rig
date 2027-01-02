// Ink, the fox of Rig: a white outline with a genome. It comes from her bake-off, where
// the person bred her. What is random is given in, so that a kit of a session is always
// the same one, and her colors are those of the page.

/** A picture of pixels. */
class Pix {
  constructor(w, h) { this.w = w; this.h = h; this.a = new Array(w * h).fill(null) }
  p(x, y, c) { x = Math.round(x); y = Math.round(y); if (x >= 0 && y >= 0 && x < this.w && y < this.h) this.a[y * this.w + x] = c }
  get(x, y) { return x >= 0 && y >= 0 && x < this.w && y < this.h ? this.a[y * this.w + x] : null }
  ell(cx, cy, rx, ry, c) { for (let y = Math.floor(cy - ry); y <= cy + ry; y++) for (let x = Math.floor(cx - rx); x <= cx + rx; x++) if (((x - cx) / (rx + .3)) ** 2 + ((y - cy) / (ry + .3)) ** 2 <= 1) this.p(x, y, c) }
  row(x, y, n, c) { for (let i = 0; i < n; i++) this.p(x + i, y, c) }
  tail(x, y, { n, a, curl, amp, wag, r, c, tip, at }) {
    for (let i = 0; i <= n; i++) {
      const k = i / n; a += curl + Math.sin(wag - i * .35) * amp
      x += Math.cos(a); y += Math.sin(a)
      const q = Math.max(.4, r * Math.sin(Math.PI * Math.min(1, k * .86 + .1)) ** .8)
      this.ell(x, y, q, q, k > at ? tip : c)
    }
  }
}

// Ink's genome. Every gene is 0..1; `read` says what it means. Kits mix their parents' genes and change a few.
const pickOf = (list, v) => list[Math.min(list.length - 1, Math.floor(v * list.length))], lerp = (a, b, v) => a + (b - a) * v;
const GENES = ["headW", "headH", "chin", "ruff", "earH", "earW", "earGap", "earLean", "cheek", "eye", "eyeGap", "eyeY", "mouth", "pose", "bodyW", "bodyH", "tailLen", "tailR", "tailCurl", "tails", "tip", "tone", "mark", "open", "bounce", "wag", "sleep"];
const INK = { headW: .52, headH: .5, chin: .4, ruff: .45, earH: .6, earW: .5, earGap: .6, earLean: .5, cheek: .1, eye: .05, eyeGap: .5, eyeY: .5, mouth: .1, pose: .1, bodyW: .4, bodyH: .5, tailLen: .5, tailR: .5, tailCurl: .5, tails: .1, tip: .1, tone: .1, mark: .05, open: .1, bounce: .5, wag: .5, sleep: .5 };
const EYES = ["block", "tall", "anime", "dot", "sleepy", "ring", "spark"], POSES = ["sit", "loaf", "stretch", "float"], MARKS = ["none", "none", "diamond", "scarf", "whiskers", "bell"], TIPS = ["hollow", "solid", "dots"], MOUTHS = ["dash", "w", "smile", "none"];
const read = g => ({ hw: lerp(7.4, 12, g.headW), hh: lerp(5.6, 8.4, g.headH), chin: lerp(.12, .42, g.chin), ruff: lerp(-.05, .5, g.ruff), eh: Math.round(lerp(7, 14, g.earH)), ew: lerp(2.9, 4.9, g.earW), eg: lerp(.5, .74, g.earGap), el: lerp(-1, 3.6, g.earLean), cheek: Math.floor(g.cheek * 2.99), eye: pickOf(EYES, g.eye), gap: lerp(.3, .58, g.eyeGap), ey: lerp(-1.6, 2, g.eyeY), mouth: pickOf(MOUTHS, g.mouth), pose: pickOf(POSES, g.pose), bw: lerp(4, 8, g.bodyW), bh: lerp(4.4, 7.4, g.bodyH), tl: Math.round(lerp(14, 26, g.tailLen)), tr: lerp(2.8, 5.4, g.tailR), tc: lerp(-.04, -.21, g.tailCurl), tn: 1 + Math.floor(g.tails ** 2 * 3.2), tip: pickOf(TIPS, g.tip), tone: Math.min(4, Math.floor(g.tone * 5)), mark: pickOf(MARKS, g.mark), open: g.open > .62, temper: { bounce: lerp(.5, 1.7, g.bounce), wag: lerp(.4, 1.8, g.wag), sleep: lerp(8, 45, g.sleep) } });
const BOX = [58, 44], clamp11 = v => Math.max(-1, Math.min(1, v));

// How wide her face is, as a part of its widest, from -1 at the top to 1 at the chin.
function faceAt(G, v) { v = clamp11(v); return v < G.ruff ? Math.sqrt(1 - ((v - G.ruff) / (1 + G.ruff + .06)) ** 2 * .92) : G.chin + (1 - G.chin) * (1 - (v - G.ruff) / (1 - G.ruff)) ** .8; }

function drawInk(out, b, G) {
  const [W, H] = BOX, cx = 26, [line, sub] = b.tones[G.tone % b.tones.length], asleep = b.mood === "sleep", breath = Math.sin(b.t * (asleep ? 1.4 : 2)) * .5, hx = b.look[0], loaf = G.pose === "loaf", floaty = G.pose === "float", drop = b.lift < 0 ? -b.lift : 0;
  const lift = floaty && !asleep ? 4 + Math.sin(b.t * 1.7) * 1.5 : 0, foot = 40 - lift, put = (x, y, c) => out.p(x, y, c);
  const stroke = (paint, c, gapY = 1e9) => {
    const m = new Pix(W, H); paint(m);
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) if (m.get(i, j)) {
      const v = m.get(i, j), rim = !m.get(i - 1, j) || !m.get(i + 1, j) || !m.get(i, j - 1) || !m.get(i, j + 1);
      put(i, j, v === 2 ? c : v === 3 ? ((i + j) % 2 ? c : "#000") : rim && !(j >= gapY) ? c : "#000");
    }
  };
  const round = (m, x, y, rx, ry, p = 2) => { for (let j = Math.floor(y - ry); j <= y + ry; j++) for (let i = Math.floor(x - rx); i <= x + rx; i++) if (Math.abs((i - x) / (rx + .3)) ** p + Math.abs((j - y) / (ry + .3)) ** p <= 1) m.p(i, j, 1); };
  const ear = (m, x, y, s, h, d) => { for (let j = 0; j < h; j++) { const k = j / Math.max(1, h - 1), w = Math.max(.4, G.ew * k ** .85), mid = x + s * (G.el * (1 - k) + d * 3.4 * (1 - k)); for (let i = Math.round(mid - w); i <= Math.round(mid + w); i++) m.p(i, y - h + j + Math.round(d * 3 * (1 - k)) + 2, 1); } };
  const head = (m, x, y, hw, hh, eh) => {
    ear(m, x - hw * G.eg, y - hh * .72 + (b.twitch > .5 ? 1 : 0), -1, eh, drop); ear(m, x + hw * G.eg, y - hh * .72, 1, eh, drop);
    // A fox's face: round on top, widest at the cheeks, then in to a narrow chin.
    for (let j = Math.round(y - hh); j <= y + hh; j++) {
      const w = hw * faceAt(G, (j - y) / hh);
      for (let i = Math.round(x - w); i <= Math.round(x + w); i++) m.p(i, j, 1);
    }
    for (let i = 0; i < G.cheek; i++) for (const s of [-1, 1]) for (let q = 0; q < 3 - i; q++) m.p(x + s * (hw + q), y + hh * G.ruff + i * 2, 1);
  };
  const tail = (x, y, a, i) => stroke(m => {
    m.tail(x, y, { n: G.tl, a, curl: G.tc, amp: .012 + b.energy * .07, wag: b.wag + i * .8, r: G.tr, c: 1, tip: G.tip === "solid" ? 2 : G.tip === "dots" ? 3 : 1, at: .7 });
  }, sub);
  const face = (x, y, k) => {
    const e = b.eyes, gy = Math.round(y + (k ? b.look[1] * .9 : 0) + G.ey), on = line;
    for (const s of [-1, 1]) {
      const ex = Math.round(x + (k ? hx * 1.6 : 0) + s * G.hw * G.gap - .5), ln = (dx, dy, n) => out.row(ex + dx, gy + dy, n, on);
      if (e === "shut") ln(-1, 1, 3); else if (e === "happy") { put(ex - 1, gy + 1, on); ln(0, 0, 2); put(ex + 2, gy + 1, on); } else if (e === "half") ln(-1, 1, 3);
      else {
        const wide = e === "wide" ? 1 : 0;
        if (G.eye === "block") { for (let j = -wide; j < 2; j++) ln(0, j, 2); }
        else if (G.eye === "tall") { for (let j = -1 - wide; j < 2; j++) ln(0, j, 1 + wide); }
        else if (G.eye === "anime") { for (let j = -2 - wide; j < 2; j++) ln(-1, j, 3); put(ex - 1 + (hx > .3 ? 1 : 0), gy - 1 - wide, "#000"); put(ex + 1, gy + 1, sub); }
        else if (G.eye === "dot") { put(ex, gy, on); if (wide) { put(ex, gy - 1, on); } }
        else if (G.eye === "sleepy") { ln(-1, 0, 3); put(ex, gy + 1, on); if (wide) ln(-1, -1, 3); }
        else if (G.eye === "ring") { ln(0, -2, 2); ln(0, 1, 2); for (let j = -1; j < 1; j++) { put(ex - 1, gy + j, on); put(ex + 2, gy + j, on); } put(ex + (hx > 0 ? 1 : 0), gy - (b.look[1] > 0 ? 0 : 1), sub); }
        else { put(ex, gy - 1, on); for (const j of [0, 1]) { ln(-1, j, 3); if (!wide) put(ex, gy + j, sub); } put(ex, gy + 2, on); }
      }
      if (b.blush > .2) out.row(ex + s * 3 - (s < 0 ? 1 : 0), gy + 3, 2, b.tones[0][1]);
    }
    const nx = Math.round(x + (k ? hx * 1.6 : 0)), ny = gy + 3;
    if (b.s.hot > .5 && k) out.row(nx - 1, ny + 2 + Math.round(Math.sin(b.t * 14) * .5), 2, b.tones[0][1]);
    if (G.mouth === "dash") out.row(nx - 1, ny, 2, on); else if (G.mouth === "w") { put(nx - 2, ny, on); put(nx - 1, ny + 1, on); put(nx, ny, on); put(nx + 1, ny + 1, on); put(nx + 2, ny, on); } else if (G.mouth === "smile") { put(nx - 2, ny, on); out.row(nx - 1, ny + 1, 3, on); put(nx + 2, ny, on); }
    if (G.mark === "diamond") for (let i = -2; i < 3; i++) for (const j of [Math.abs(i) - 2, 2 - Math.abs(i)]) put(nx + i, y - G.hh + 3 + j, sub);
    if (G.mark === "whiskers") for (const s of [-1, 1]) for (const j of [0, 2]) out.row(nx + s * Math.round(G.hw * .78) - (s < 0 ? 2 : 0), ny + j - 1, 3, sub);
  };
  if (asleep) {
    const rx = G.bw + 5, ry = Math.min(6.6, G.bh * .9) + breath * .5, y = 40 - ry;
    for (let i = 0; i < G.tn; i++) tail(cx + rx - 3, 38, -.35 - i * .35, i);
    stroke(m => round(m, cx + 1, y, rx, ry), line);
    const sx = cx - rx * .62, sy = 40 - G.hh * .72;
    stroke(m => head(m, sx, sy, G.hw * .8, G.hh * .72, Math.round(G.eh * .62)), line);
    for (const s of [-1, 1]) out.row(sx + s * G.hw * .42 - 1, sy + 1, 3, line);
    return;
  }
  const by = loaf ? foot - G.bh * .62 : foot - G.bh, bx = loaf ? G.bw + 4.5 : G.pose === "stretch" ? G.bw * .72 : G.bw, bh = loaf ? G.bh * .62 : G.pose === "stretch" ? G.bh * 1.25 : G.bh, bcy = foot - bh, y = bcy - bh * (loaf ? .35 : .62) - G.hh * (loaf ? .75 : .8) + breath * .8;
  for (let i = 0; i < G.tn; i++) tail(cx + bx * .8, foot - 3, .05 - i * .42, i);
  stroke(m => { round(m, cx, bcy, bx, bh); if (floaty) for (let j = 0; j < 4; j++) m.row(cx - 2 + Math.round(j * .6), foot + j - 1, 4 - j, 1); else if (!loaf) round(m, cx, foot - 2, bx * 1.12, 2); }, line, G.open ? foot - 1 : 1e9);
  if (!floaty && !loaf) { put(cx, foot, line); put(cx, foot - 1, line); }
  stroke(m => head(m, cx + hx, y, G.hw, G.hh, G.eh), line);
  if (G.mark === "scarf") { out.row(cx - 4 + hx, y + G.hh + 1, 9, sub); out.row(cx + 2, y + G.hh + 2, 3, sub); out.row(cx + 3 + Math.round(Math.sin(b.wag) * .6), y + G.hh + 3, 2, sub); }
  if (G.mark === "bell") { out.row(cx - 2 + hx, y + G.hh + 1, 5, sub); put(cx + hx, y + G.hh + 2, sub); put(cx + hx + 1, y + G.hh + 2, sub); put(cx + hx, y + G.hh + 3, sub); }
  face(cx + hx, y, true);
}

// --- Evolution ----------------------------------------------------------------
const still = { t: 0, look: [0, 0], eyes: "open", wag: 0, lift: 0, twitch: 0, blush: 0, energy: 0, mood: "idle", tones: [["#ffffff", "#7d818c"]], s: { cpu: 0, mem: 0, hot: 0, low: 0 } };
function portrait(g) { const p = new Pix(...BOX); drawInk(p, still, read(g)); return p.a.map(c => c && c !== "#000" ? 1 : 0); }
// A kit must fit her box, have eyes apart and inside her head, and stay mostly dark.
function viable(g) {
  const G = read(g), pic = portrait(g), [W, H] = BOX, lit = pic.reduce((a, v) => a + v, 0);
  if (lit > W * H * .17 || lit < 70) return false;
  for (let i = 0; i < W; i++) if (pic[i]) return false;
  for (let j = 0; j < H; j++) if (pic[j * W] || pic[j * W + W - 1]) return false;
  const eye = G.hw * G.gap; if (eye + 3.4 > G.hw * Math.min(faceAt(G, (G.ey + 1) / G.hh), faceAt(G, (G.ey - 1) / G.hh))) return false; return eye > (["anime", "ring"].includes(G.eye) ? 3.4 : 2.3) && eye + 2.4 < G.hw && G.hw * G.eg + G.ew < G.hw + 2.5;
}
const apart = (a, b) => { let n = 0; for (let i = 0; i < a.length; i++) n += a[i] !== b[i]; return n; };
const clamp01 = v => Math.max(0, Math.min(1, v)), gauss = random => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(6.2832 * random());
function mutate(g, wild, random) { const k = { ...g }; for (const n of GENES) if (random() < .16 + wild * .34) k[n] = random() < .12 + wild * .25 ? random() : clamp01(k[n] + gauss(random) * (.07 + wild * .2)); return k; }
function cross(a, b, random) { const k = {}; for (const n of GENES) k[n] = random() < .5 ? a[n] : random() < .3 ? (a[n] + b[n]) / 2 : b[n]; return k; }
const SYL = ["ka", "ko", "mi", "yu", "sa", "ne", "ri", "ho", "shi", "na", "mo", "ki", "su", "to", "ha", "ru"], taken = new Set(["Ink"]);
function nameOf(random) { let n; do n = pickOf(SYL, random()) + pickOf(SYL, random()) + (random() < .3 ? "n" : ""), n = n[0].toUpperCase() + n.slice(1); while (taken.has(n) && taken.size < 400); return n; }
// Breeds more kits than are shown, then keeps those that look least like each other and their parents.
function breed(parents, n, wild, random) {
  const pool = [];
  for (let tries = 0; pool.length < n * 9 && tries < 1500; tries++) {
    const a = parents[Math.floor(random() * parents.length)], b = parents[Math.floor(random() * parents.length)], g = mutate(a === b ? a.g : cross(a.g, b.g, random), wild, random);
    if (viable(g)) pool.push({ g, from: a === b ? [a.name] : [a.name, b.name], pic: portrait(g) });
  }
  const shown = parents.map(p => portrait(p.g)), out = [];
  while (out.length < n && pool.length) { let best = 0, far = -1; pool.forEach((k, i) => { const d = Math.min(...shown.map(s => apart(s, k.pic))); if (d > far) { far = d; best = i; } }); const [k] = pool.splice(out.length % 3 === 2 ? Math.floor(random() * pool.length) : best, 1); shown.push(k.pic); delete k.pic; k.name = nameOf(random); taken.add(k.name); out.push(k); }
  return out;
}
function traits(g) {
  const G = read(g), t = [];
  t.push(G.eh > 12 ? "tall ears" : G.eh < 9 ? "small ears" : ""); t.push({ block: "", tall: "tall eyes", anime: "anime eyes", dot: "dot eyes", sleepy: "sleepy eyes", ring: "round eyes", spark: "sparkly eyes" }[G.eye]); t.push({ sit: "", loaf: "loaf", stretch: "slim", float: "floats" }[G.pose]);
  t.push(G.tn > 1 ? G.tn + " tails" : G.tr > 4.6 ? "fluffy tail" : ""); t.push({ diamond: "diamond", scarf: "scarf", whiskers: "whiskers", bell: "bell" }[G.mark] || ""); t.push(G.temper.sleep < 16 ? "naps a lot" : G.temper.bounce > 1.35 ? "bouncy" : G.temper.wag > 1.45 ? "waggy" : "");
  return t.filter(Boolean).slice(0, 4).join(", ") || "classic Ink";
}

/** Her genes as a code: two digits for each, in the order of GENES. */
export const codeOf = g => GENES.map(n => Math.round(g[n] * 99).toString().padStart(2, '0')).join('')
/** The genes of a code. What it does not have is Ink's own. */
export const genesOf = code => Object.fromEntries(GENES.map((n, i) => { const two = code.slice(i * 2, i * 2 + 2); return [n, /^\d\d$/.test(two) ? Number(two) / 99 : INK[n]] }))

const ease = (v, to, k, dt) => v + (to - v) * (1 - Math.exp(-k * dt))
const HEART = ['#.#', '###', '.#.']

/** A fox on `canvas`, one pixel for each of hers. Nothing runs while nothing happens to her: she wakes, moves for a moment, and is still again. `tones` are the colors of her line and of the rest. */
export function fox(canvas, g, tones, { touch = false } = {}) {
  const G = read(g), [W, H] = BOX
  const TOP = 10 // room for a hop
  canvas.width = W; canvas.height = H + TOP
  const pen = canvas.getContext('2d')
  const b = { ...still, s: { ...still.s }, look: [0, 0], tones, t: 0 }
  let [until, last, running, y, vy, love, blink, hearts, works, asleep] = [0, 0, false, 0, 0, 0, 9, [], false, false]
  const draw = () => {
    const pix = new Pix(W, H)
    drawInk(pix, b, G)
    pen.clearRect(0, 0, W, H + TOP)
    pix.a.forEach((c, i) => { if (c) { pen.fillStyle = c; pen.fillRect(i % W, TOP + Math.floor(i / W) - Math.round(y), 1, 1) } })
    pen.fillStyle = tones[0][1]
    for (const { x, at } of hearts) HEART.forEach((row, j) => [...row].forEach((dot, i) => { if (dot === '#') pen.fillRect(Math.round(x) + i, Math.round(at) + j, 1, 1) }))
  }
  const feel = () => { b.mood = asleep ? 'sleep' : love > 0 ? 'happy' : 'idle'; b.eyes = asleep ? 'shut' : love > 0 ? 'happy' : blink < 0 ? 'shut' : 'open' }
  const step = now => {
    const dt = Math.min(.1, (now - last) / 1000)
    if (now - last >= 50) { // twenty pictures a second are enough for pixels
      last = now
      b.t += dt; love = Math.max(0, love - dt); blink -= dt; if (blink < -.14) blink = 2.5
      b.energy = ease(b.energy, love > 0 ? .9 : works ? .35 : 0, 3, dt); b.wag += dt * (1.4 + b.energy * 11) * G.temper.wag
      b.lift = ease(b.lift, love > 0 ? -.45 : asleep ? -.6 : 0, 9, dt); b.blush = ease(b.blush, love > 0 ? 1 : 0, 5, dt); b.twitch = Math.max(0, b.twitch - dt * 7)
      if (y > 0 || vy > 0) { y = Math.max(0, y + vy * dt); vy = y ? vy - 190 * dt : 0 }
      for (const heart of hearts) { heart.at -= 7 * dt; heart.life -= dt }
      hearts = hearts.filter(({ life }) => life > 0)
      feel(); draw()
    }
    if (now < until || y > 0 || love > 0) requestAnimationFrame(step)
    else { running = false; b.look = [0, 0]; blink = 9; hearts = []; feel(); draw() }
  }
  const calm = matchMedia('(prefers-reduced-motion: reduce)')
  /** Lets her move for `ms`. */
  const wake = ms => {
    if (calm.matches) { feel(); return draw() }
    until = Math.max(until, performance.now() + ms)
    if (!running) { running = true; last = performance.now(); requestAnimationFrame(step) }
  }
  const its = {
    g, draw,
    love() { asleep = false; love = 1.6; vy = 42 * G.temper.bounce; b.twitch = 1; hearts = [0, 1, 2].map(i => ({ x: 12 + i * 14, at: 16 + (i % 2) * 5, life: 1.3 })); wake(1900) },
    /** She looks towards a place on the page. */
    sees(px, py) { const at = canvas.getBoundingClientRect(), dx = px - at.x - at.width / 2, dy = py - at.y - at.height / 2, far = Math.hypot(dx, dy) || 1, near = Math.min(1, far / 90); b.look = [dx / far * near, dy / far * near]; if (!asleep) wake(700) },
    /** What her agent does. */
    state(now, sleeps) { if (works === now && asleep === sleeps) return; works = now; asleep = sleeps; b.twitch = 1; feel(); draw(); wake(900) },
    /** One more wag, while her agent works. */
    wags() { if (works) { blink = Math.min(blink, .3); wake(700) } },
  }
  if (touch) canvas.addEventListener('pointerdown', its.love)
  feel(); draw()
  return its
}

/** Her head on `canvas`, as small as a letter: her ears, her face and her eyes are from her genes, and they are shut while she sleeps. */
export function head(canvas, g, ink, ground, awake) {
  const [W, H] = [17, 14]
  const G = read(g)
  const is = new Uint8Array(W * H)
  const fill = (y, from, to) => { for (let x = Math.max(0, from); x <= Math.min(W - 1, to); x++) is[y * W + x] = 1 }
  const ear = G.eh > 12 ? 5 : G.eh < 9 ? 3 : 4
  const wide = G.hw > 9.8 ? 7 : 6
  const top = 5
  for (const side of [-1, 1]) for (let j = 0; j < ear; j++) { const at = 8 + side * (wide - 2), half = Math.floor((j * (G.ew > 4 ? 2.6 : 2)) / ear); fill(top - ear + j + 1, at - half, at + half) }
  const faces = [wide - 1, wide, wide, wide, wide - 1, G.chin > .28 ? wide - 2 : wide - 3, G.chin > .28 ? 3 : 2]
  faces.forEach((half, j) => fill(top + j + 1, 8 - half, 8 + half))
  canvas.width = W; canvas.height = H
  const pen = canvas.getContext('2d')
  const at = (x, y) => x >= 0 && y >= 0 && x < W && y < H && is[y * W + x]
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (at(x, y)) { pen.fillStyle = at(x - 1, y) && at(x + 1, y) && at(x, y - 1) && at(x, y + 1) ? ground : ink; pen.fillRect(x, y, 1, 1) }
  pen.fillStyle = ink
  for (const side of [-1, 1]) {
    const x = 8 + side * 3
    if (!awake) pen.fillRect(x - 1, top + 4, 3, 1)
    else if (G.eye === 'dot') pen.fillRect(x, top + 3, 1, 1)
    else if (['anime', 'ring', 'spark'].includes(G.eye)) pen.fillRect(x - (side < 0 ? 1 : 0), top + 2, 2, 2)
    else if (G.eye === 'sleepy') pen.fillRect(x - 1, top + 3, 3, 1)
    else pen.fillRect(x, top + 2, 1, 2)
  }
  pen.fillRect(8, top + 5, 1, 1)
}

/** The kit of `parent` that the session with this seed has, always the same one: of some that could be hers the one that looks least like her, so that one knows them apart. */
export function kitOf(parent, random) {
  const [look, found] = [portrait(parent), []]
  for (let tries = 0; found.length < 7 && tries < 90; tries++) { const kit = mutate(parent, .95, random); if (viable(kit)) found.push({ kit, far: apart(look, portrait(kit)) }) }
  return found.sort((a, b) => b.far - a.far)[0]?.kit ?? parent
}

export { GENES, INK, breed, read, traits, viable }
