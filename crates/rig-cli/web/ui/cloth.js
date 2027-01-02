// The needlework: a border of its own for each session, the name. The
// borders and the strokes of the letters come from szczja (MIT), whose files
// these were. Everything is counted in stitches, and drawn once.

// Each component has its own stream, so redrawing one cannot change its neighbours.
function stream(seed) {
  let n = seed >>> 0;
  return () => {
    n = (n + 0x9e3779b9) >>> 0;
    let x = Math.imul(n ^ (n >>> 16), 0x21f0aaad);
    x = Math.imul(x ^ (x >>> 15), 0x735a2d97);
    return ((x ^ (x >>> 15)) >>> 0) / 4294967296;
  };
}

// --- borders. Each pattern works one straight edge; v counts inwards from the selvedge.

/** The threads: the cloth's own, or those of Ink, who is a white line on black. */
const THREADS = {
  cloth: ['#e8e2d2', '#dcba67', '#c5824f', '#69503a', '#050404'],
  ink: ['#ffffff', '#c9ccd4', '#7d818c', '#3a3d45', '#000000'],
}
const LOOK = document.documentElement.dataset.look === 'ink' ? 'ink' : 'cloth'
const [BONE, GOLD, COPPER, SHADE, BLACK] = THREADS[LOOK];
const [DIM, MID] = LOOK === 'ink' ? ['#2c2e35', '#6a6e79'] : ['#443627', '#79684e'];
const SIGNS = [-1, 1];

// Work a symmetric motif from one quadrant. Return no ink to expose the ground.
function stamp(put, x, y, radius, ink) {
  for (let i = -radius; i <= radius; i++) for (let j = -radius; j <= radius; j++) {
    const a = Math.abs(i), b = Math.abs(j);
    const color = ink(a, b, Math.max(a, b), Math.min(a, b));
    if (color) put(x + i, y + j, color);
  }
}

function rails(put, length, depth, stride) {
  for (let u = 0; u < length; u++) if (u % stride) {
    put(u, 0, SHADE); put(u, depth - 1, SHADE);
  }
}

// Fit whole repeats between the cornerpieces. Mirror the selection of fillings, not the thread path.
function repeat(length, pitch, odd, work) {
  const target = length / pitch;
  const count = odd ? 2 * Math.floor(target / 2) + 1 : Math.max(1, Math.round(target));
  for (let i = 0; i < count; i++) {
    const start = Math.round(i * length / count), end = Math.round((i + 1) * length / count);
    work(start, end - start, Math.min(i, count - i - 1), i);
  }
}

// The three inlaid hems use a coarser stitch. Each cell starts on a crest.
function hem(put, length, style, work) {
  repeat(length, style.pitch, false, (start, width, index) => {
    const half = width >> 1, kind = style.fill(index);
    for (let i = 0; i < width; i++) {
      const d = Math.min(i, width - i);
      work((v, ink) => put(start + i, v, ink), d, i === half, kind, start + i);
    }
  });
}

function plait(put, length, s) {
  rails(put, length, 15, s.stride);
  const turns = Math.max(1, Math.round(length / s.pitch));
  const cords = [{ k: 0 }, { k: 1 }, { k: 2 }];
  for (let u = 0; u < length; u++) {
    const progress = (u + .5) * turns / length;
    for (const cord of cords) {
      const angle = (progress + cord.k / 3) * Math.PI * 2;
      // Round or flatten the bends without moving the crossings or the outermost stitches.
      const lift = Math.sin(angle);
      cord.v = Math.round(7 + 4 * lift * (1 + s.tension * (1 - lift * lift)));
      cord.z = s.direction * Math.sin(2 * angle);
    }
    cords.sort((a, b) => a.z - b.z);
    for (const { k, v } of cords) {
      put(u, v - 2, BLACK); put(u, v + 2, BLACK);
      put(u, v - 1, s.threads[k]); put(u, v, s.threads[k]); put(u, v + 1, SHADE);
      const pick = (u + k) % s.stride;
      if (s.finish === 0 && !pick) put(u, v, BLACK);
      if (s.finish === 1 && !pick) put(u, v - 1, BONE);
      if (s.finish === 2) put(u, v, pick ? SHADE : s.threads[k]);
      if (s.finish === 3 && pick < 2) put(u, v - pick, SHADE);
    }
  }
}

function fret(put, length, s) {
  hem(put, length, s, (dot, d, middle, kind) => {
    dot(1, DIM);
    if (d === 0) dot(3, BONE);
    if (d === 1) dot(2, s.a);
    if (middle) { dot(3, s.b); dot(4, SHADE); }
    if (s.finish === 1 && d === 2) dot(2, SHADE);
    if (s.finish === 2 && d === 1) dot(4, kind % 2 ? s.a : SHADE);
    if (s.finish === 3 && middle) dot(5, s.a);
    if (kind === 0) {
      if (d === 0) dot(4, s.b);
      if (d === 1) dot(3, SHADE);
    }
  });
}

function braid(put, length, s) {
  repeat(length, s.pitch, false, (start, width, index) => {
    for (let i = 0; i < width; i++) {
      const u = start + i, v = Math.round(12 * Math.min(i, width - i) / width);
      put(u, 0, SHADE);
      if (u % s.stride) put(u, 10, SHADE);
      const over = (i < width / 2) === (s.direction === 1);
      const a = over ? COPPER : BONE, b = over ? BONE : COPPER;
      const y = over ? 2 + v : 8 - v;
      if (s.finish === 1) { put(u, 1 + v, SHADE); put(u, 9 - v, SHADE); }
      if (s.finish !== 2 || Math.abs(v - 3) > 1) put(u, 10 - y, b);
      put(u, y, a);
      if (s.finish === 3 && Math.abs(v - 3) === 1) put(u, 5, SHADE);
      if (v === 0 || v === 6) {
        put(u, 5, GOLD);
        if (!s.fill(index)) { put(u, 4, COPPER); put(u, 6, COPPER); }
      }
    }
  });
}

function chain(put, length, s) {
  for (let u = 0; u < length; u++) { put(u, 0, SHADE); put(u, 4, SHADE); }
  repeat(length, s.pitch, false, (start, width, index) => {
    const x = start + (width >> 1), r = s.finish === 1 && index % 2 ? 2 : 3;
    stamp(put, x, 4, r, (a, b) => {
      if (a + b === r) return BONE;
      if (a + b === 0) return s.fill(index) % 2 ? GOLD : COPPER;
      if (s.finish === 2 && a + b === r - 1) return SHADE;
      if (s.finish === 3 && a === 1 && b === 1) return COPPER;
    });
    put(start, 4, s.a);
    if (s.fill(index) === 0) { put(start, 3, s.b); put(start, 5, s.b); }
  });
}

function vine(put, length, s) {
  rails(put, length, 15, s.stride);
  repeat(length, s.pitch, true, (start, width, index, i) => {
    const out = (i % 2 ? -1 : 1) * s.direction;
    for (let j = 0; j < width; j++) {
      const v = Math.round(7 + out * 3.4 * Math.sin((j + .5) / width * Math.PI));
      put(start + j, v, BONE); put(start + j, v + 1, SHADE);
    }
    const x = start + (width >> 1), kind = s.fill(index);
    function pair(a, b, ink) {
      put(x + a, 7 - out * b, ink);
      if (a) put(x - a, 7 - out * b, ink);
    }
    for (let j = -2; j <= 2; j++) pair(0, j, SHADE);
    if (kind === 0) {
      stamp(put, x, 7 - out * 3, 2, (a, b) => a + b === 0 ? COPPER : a + b < 4 ? (a === 2 || b === 2 ? GOLD : BONE) : null);
    } else if (kind === 1) {
      for (const [a, b] of [[0,5],[0,4],[1,4],[2,2],[2,3],[3,2]]) pair(a, b, COPPER);
      pair(0, 2, GOLD); pair(1, 1, SHADE);
    } else if (kind === 2) {
      for (let k = 0; k < 5; k++) {
        pair(k, 5 - k, k % 2 ? GOLD : BONE);
        if (k < 3) pair(k, 3 - k, COPPER);
      }
    } else {
      for (let k = 0; k < 4; k++) { pair(k, 1 + k, GOLD); pair(k, 2 + k, COPPER); }
      pair(0, 4, BONE);
    }
    pair(4, -5, COPPER); pair(5, -4, COPPER);
    if (s.finish !== 2) pair(5, -5, COPPER);
    if (s.finish === 1 || s.finish === 3) pair(6, -4, GOLD);
    if (s.finish >= 2) { pair(6, 1, SHADE); pair(7, 2, GOLD); }
  });
}

function wave(put, length, s) {
  hem(put, length, s, (dot, d, middle, kind) => {
    const step = Math.min(s.finish === 1 ? 3 : 2, d);
    dot(2 + step, MID);
    if (!d) dot(4, GOLD);
    if (middle) dot(2, COPPER);
    if (kind === 0 && d === 1) dot(2, BONE);
    if (s.finish === 2 && middle) dot(5, s.b);
    if (s.finish === 3 && middle) dot(6, SHADE);
  });
}

function lattice(put, length, s) {
  repeat(length, s.pitch, false, (start, width, index) => {
    const ink = [GOLD, COPPER, BONE, s.a][s.fill(index)];
    for (let j = 0; j < width; j++) {
      const n = Math.round(Math.abs(j / width - .5) * 16), x = start + j;
      put(x, 0, BONE);
      if (x % 2 === 0) put(x, 12, SHADE);
      for (const dir of SIGNS) {
        put(x, 6 + dir * (4 - n), s.finish % 2 && n > 4 ? COPPER : BONE);
        if (n === 0 || n === 8) put(x, 6 + dir, ink);
        if (n <= 2 || (s.finish === 2 && n >= 6)) put(x, 6 + dir * (2 - Math.min(n, 8 - n)), ink);
        if (s.finish === 3 && n === 4) put(x, 6 + dir * 3, GOLD);
      }
    }
  });
}

function meander(put, length, s) {
  repeat(length, s.pitch, false, (start, width, index) => {
    const half = width >> 1, tall = s.finish === 1 && index % 2;
    const top = tall ? 1 : 2, bottom = tall ? 7 : 6;
    for (let i = 0; i < width; i++) {
      const x = start + i;
      put(x, 0, SHADE); if (x % 2 === 0) put(x, 8, SHADE);
      if (i === 0 || i === half) {
        for (let v = top; v <= bottom; v++) put(x, v, COPPER);
      } else put(x, i < half ? top : bottom, COPPER);
    }
    for (const dir of SIGNS) {
      const x = start + (half >> 1) + (dir < 0 ? half : 0), ink = dir < 0 ? GOLD : BONE;
      put(x, 4 + 2 * dir, ink);
      if (s.finish === 2 || s.fill(index) === 0) put(x, 4 + dir, ink);
      if (s.finish === 3) { put(x + dir, 4 + dir, SHADE); put(x - dir, 4 + dir, SHADE); }
    }
  });
}

function lozenges(put, length, s) {
  for (let u = 0; u < length; u++) for (const v of [0, 14]) put(u, v, u % 2 ? SHADE : BONE);
  repeat(length, s.pitch, true, (start, width, index) => {
    const kind = s.fill(index);
    for (const gap of [start, start + width]) for (let v = 0; v < 4; v++) {
      for (let d = v - 3; d <= 3 - v; d++) {
        if (s.finish === 1 && Math.abs(d) + v < 3) continue;
        put(gap + d, v + 2, COPPER); put(gap + d, 12 - v, COPPER);
      }
    }
    put(start, 7, GOLD);
    stamp(put, start + (width >> 1), 7, 8, (a, b) => {
      const r = a + b;
      if (r === 6) return BONE;
      if (r === 8 && b < 5) return s.finish === 2 ? COPPER : SHADE;
      if (r >= 6) return;
      if (s.finish === 3 && r === 5) return SHADE;
      if (kind === 0) return r < 4 ? GOLD : null;
      if (kind === 1) return r === 4 ? COPPER : r < 3 ? GOLD : null;
      if (kind === 2) return r === 4 ? GOLD : r ? null : BONE;
      if (kind === 3 && r === 3) return a && b ? BONE : COPPER;
    });
  });
}

function teeth(put, length, s) {
  hem(put, length, s, (dot, d, middle, kind, x) => {
    if (x % 2 === 0) dot(1, DIM);
    if (!d) { dot(2, s.a); dot(3, BONE); }
    if (d === 1) dot(2, MID);
    if (middle) dot(3, s.b);
    if (s.finish === 1 && middle) dot(2, SHADE);
    if (s.finish === 2 && d === 1) dot(4, s.b);
    if (s.finish === 3 && d === 2) dot(1, SHADE);
    if (kind === 0 && !d) dot(4, s.a);
  });
}

// A corner has two independent cuts: the central device and the setting around it.
function corner(put, radius, device, s) {
  stamp(put, radius, radius, radius, (x, y, far, near) => {
    const d = x + y;
    if (!d) return s.jewel === 1 ? BONE : GOLD;
    if (far === radius) {
      if (s.setting === 0) return GOLD;
      if (s.setting === 1 && near >= radius - 2) return near === radius ? BONE : COPPER;
      if (s.setting === 2 && near % 2 === 0) return SHADE;
      if (s.setting === 3 && !near) return GOLD;
    }
    if (device === 'star') {
      if (near && near < 4 && far > near && far - near < 4) return s.jewel === 2 && far < 4 ? COPPER : BONE;
      if (s.jewel === 3 && far === near && far < 4) return COPPER;
    } else if (device === 'rose') {
      const r = Math.hypot(x, y), petals = s.jewel === 3 ? 6 : 8;
      if (r < 1.5) return GOLD;
      if (r > 2.4 && r < 6.6 && Math.abs(Math.cos(petals / 2 * Math.atan2(y, x))) > .5) return r < 3.8 ? COPPER : BONE;
    } else if (d === radius) return s.jewel === 1 ? BONE : GOLD
    else if (radius > 3 && d === radius - 2) return s.jewel === 2 ? s.a : COPPER
  });
}

// Pattern, stitches across, corner device, repeat pitches. Coarse hems are three or four CSS pixels per stitch.
const patterns = [
  [plait,    15, 'star',    [29, 32, 34, 37, 40]],
  [fret,      7, 'diamond', [8, 10, 12, 14]],
  [braid,    11, 'diamond', [12, 14, 16, 18]],
  [chain,     9, 'diamond', [10, 12, 14, 16]],
  [vine,     15, 'rose',    [20, 22, 24, 26, 28]],
  [wave,      7, 'diamond', [8, 10, 12, 14]],
  [lattice,  13, 'diamond', [16, 18, 20, 22]],
  [meander,   9, 'diamond', [8, 10, 12, 14]],
  [lozenges, 15, 'star',    [19, 21, 23, 25]],
  [teeth,     7, 'diamond', [6, 8, 10, 12]],
];

/** Draws the trim (1 to 10) at the size that the canvas has on the page. */
function border(canvas, seed, family) {
  const [work, depth, device, pitches] = patterns[family - 1] ?? patterns[0];
  // Use a finer border on phones so the outer stitches don't crowd the controls.
  const compact = LOOK === 'ink' || Math.min(canvas.clientWidth, canvas.clientHeight) < 600;
  const scale = (depth === 7 ? 2 : 1) * (compact ? 1 : 2);
  // In pixels of the screen, so that it need not be stretched, which would lose stitches.
  const stitch = Math.max(1, Math.round(scale * devicePixelRatio));
  canvas.width = Math.round(canvas.clientWidth * devicePixelRatio);
  canvas.height = Math.round(canvas.clientHeight * devicePixelRatio);
  const w = Math.floor(canvas.width / stitch), h = Math.floor(canvas.height / stitch);
  if (Math.min(w, h) < 2 * depth) return;
  const pen = canvas.getContext('2d');
  pen.setTransform(stitch, 0, 0, stitch, (canvas.width - w * stitch) >> 1, (canvas.height - h * stitch) >> 1);
  const random = stream(seed ^ 0xa73d);
  const pick = list => list[Math.floor(random() * list.length)];
  const [a, b] = random() < .5 ? [GOLD, COPPER] : [COPPER, GOLD];
  const cadence = pick([[0,1,2,3],[0,1,0,2,3],[0,1,2,1,3,2],[0,0,1,2,2,3],[0,1,2,3,2,1,0]]);
  const offset = Math.floor(random() * cadence.length);
  const style = {
    a, b, pitch: pick(pitches), stride: pick([3, 4, 5]), direction: random() < .5 ? 1 : -1,
    threads: pick([[BONE, a, b], [a, BONE, b], [a, b, BONE], [BONE, BONE, a]]),
    finish: Math.floor(random() * 4), jewel: Math.floor(random() * 4),
    setting: pick(depth === 7 ? [1, 2, 3] : [0, 1, 2, 3]),
    tension: pick([-.25, 0, .18, .35]), fill: i => cadence[(offset + i) % cadence.length],
  };
  const put = (x, y, ink) => { pen.fillStyle = ink; pen.fillRect(x, y, 1, 1); };
  // Work opposite sides together. The seed never advances with the size of the page.
  for (const vertical of [false, true]) {
    const length = (vertical ? h : w) - 2 * depth;
    if (!length) continue;
    work((u, v, ink) => {
      if (u < 0 || u >= length || v < 0 || v >= depth) return;
      if (vertical) { put(v, depth + u, ink); put(w - 1 - v, depth + u, ink); }
      else { put(depth + u, v, ink); put(depth + u, h - 1 - v, ink); }
    }, length, style);
  }
  corner((x, y, ink) => {
    put(x, y, ink); put(w - 1 - x, y, ink); put(x, h - 1 - y, ink); put(w - 1 - x, h - 1 - y, ink);
  }, depth >> 1, device, style);
}

// --- the name, cut stitch by stitch with the strokes of szczja's

/** Cuts RIG into `canvas`. */
export function cutName(canvas) {
  [canvas.width, canvas.height] = [40, 19]
  const pen = canvas.getContext('2d')
  let ink = GOLD
  const box = (x, y, w, h) => { pen.fillStyle = ink; pen.fillRect(x, y, w, h) }
  const stroke = (x, y, X, Y, w = 2, h = 2) => {
    const length = Math.max(Math.abs(X - x), Math.abs(Y - y), 1)
    for (let i = 0; i <= length; i++) box(Math.round(x + (X - x) * i / length), Math.round(y + (Y - y) * i / length), w, h)
  }
  const stem = (x, y, end) => { box(x, y, 3, end - y + 1); stroke(x - 1, y + 1, x + 2, y - 2, 2, 1); stroke(x - 1, end + 1, x + 2, end - 2, 2, 1) }
  const r = x => {
    stem(x + 1, 4, 16); stroke(x + 4, 3, x + 8, 1); stroke(x + 8, 1, x + 11, 4); box(x + 11, 4, 3, 3)
    stroke(x + 11, 7, x + 5, 9); stroke(x + 6, 9, x + 11, 15, 3, 2); stroke(x + 11, 16, x + 14, 13)
  }
  const i = x => stem(x + 1, 4, 16)
  const g = x => {
    box(x, 5, 3, 10); stroke(x, 5, x + 6, 1); stroke(x + 6, 1, x + 10, 4); box(x + 9, 4, 3, 2)
    stroke(x, 13, x + 5, 17); stroke(x + 5, 17, x + 10, 14); stem(x + 9, 11, 14); box(x + 4, 6, 1, 8)
  }
  r(1); ink = BONE; i(19); g(26)
  if (LOOK !== 'ink') return
  // Hers is an outline too.
  const { data } = pen.getImageData(0, 0, 40, 19)
  const is = (x, y) => x >= 0 && y >= 0 && x < 40 && y < 19 && data[(y * 40 + x) * 4 + 3] > 0
  for (let y = 0; y < 19; y++) for (let x = 0; x < 40; x++) if (is(x, y) && is(x - 1, y) && is(x + 1, y) && is(x, y - 1) && is(x, y + 1)) pen.clearRect(x, y, 1, 1)
  pen.globalCompositeOperation = 'source-in'; pen.fillStyle = BONE; pen.fillRect(0, 0, 40, 19)
}

// --- the border of a session

/** The number that a session's border and its kit are made from. */
export const seedOf = id => [...id].reduce((sum, letter) => Math.imul(sum ^ letter.codePointAt(0), 16777619) >>> 0, 2166136261)

/** Embroiders `canvas` for whatever `id` names, always the same. It is drawn once, and again when its size changes. Gives what changes the id. */
export function embroider(canvas) {
  let [id, drawn] = [null, '']
  const sew = () => {
    const now = `${id} ${canvas.clientWidth} ${canvas.clientHeight} ${devicePixelRatio}`
    if (id === null || now === drawn || !canvas.clientWidth) return
    drawn = now
    const seed = seedOf(id)
    border(canvas, seed, seed % 10 + 1)
  }
  new ResizeObserver(sew).observe(canvas)
  return next => { id = next; sew() }
}

export { LOOK, stream }
