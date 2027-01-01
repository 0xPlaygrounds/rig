// What the bench shows and does. Fixed before anything was measured, as were
// the targets: a change here makes old numbers useless. All of it is made up.

/** Twenty agents, as many as a person runs at once. `steps` is the length of each chat. */
export const AGENTS = Array.from({ length: 20 }, (_, i) => ({
  target: `k${i + 1}`, node: ['burrow', 'den', 'sett'][i % 3], name: `agent${String(i + 1).padStart(2, '0')}`,
  steps: i < 3 ? 500 : i < 9 ? 100 : i === 9 ? 1 : 15,
  busy: [0, 2, 4, 7, 11, 15].includes(i),
}))
/** The agents one types to and scrolls in, by the length of their chat. */
export const LONG = { 1: 'k10', 100: 'k4', 500: 'k1' }

export const KEYS = 40
export const KEY_MS = 60
export const NOTCHES = 40
export const NOTCH = 240
/** A reply grows this often, by some 14 letters: about 75 words a second. */
export const STREAM_MS = 33
/** And the list of agents changes this often. */
export const WORLD_MS = 150
/** Each agent is visited once, and then this many more times at random. */
export const RETURNS = 30
export const SESSIONS = 5

/**
 * Milliseconds, for each browser, with the longest chat and a reply streaming.
 * For a runner without a GPU: one frame is 17.
 */
export const TARGETS = {
  'key, 500 steps': { p50: 20, p95: 34, worst: 100 },
  'wheel, 500 steps': { p95: 50, worst: 150 },
  'frame gap while scrolling, 500 steps': { p95: 34, worst: 150 },
  'switch, first visit': { p95: 250, worst: 500 },
  'switch, return': { p50: 50, p95: 100, worst: 250 },
  'good edit to a verdict': { p50: 1500 },
}

export function random(seed) { // mulberry32
  const next = () => {
    seed = seed + 0x6D2B79F5 | 0
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed)
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t
    return ((t ^ t >>> 14) >>> 0) / 4294967296
  }
  const below = n => Math.floor(next() * n)
  return { below, pick: list => list[below(list.length)], shuffle: list => list.map(item => [next(), item]).sort(([a], [b]) => a - b).map(([, item]) => item) }
}

const WORDS = 'the session keeps its cursor when a link drops so that a reader can go on from the last event it applied without asking for all of them again and the owner answers only what was granted to that peer'.split(' ')
const words = (r, n) => Array.from({ length: n }, () => r.pick(WORDS)).join(' ')
const code = (r, n) => Array.from({ length: n }, (_, i) => `${' '.repeat(4 * (i % 3))}let ${r.pick(WORDS)}_${i} = ${r.pick(WORDS)}(&${r.pick(WORDS)}, ${r.below(900)})?;`).join('\n')

/** A word that is in one answer and nowhere else. */
export const mark = (target, step) => `${target}s${step}e`

/** One step of work: a tool call with its output, and an answer in Markdown. Every fifth starts with a prompt. */
function step(r, target, i) {
  const answer = [
    `${mark(target, i)} ${words(r, 20 + r.below(60))}. **${words(r, 3)}** and \`${r.pick(WORDS)}_id\`.`,
    ...r.below(3) ? [] : [`## ${words(r, 4)}`],
    Array.from({ length: 2 + r.below(5) }, () => `- ${words(r, 6 + r.below(14))}`).join('\n'),
    ...r.below(2) ? [`\`\`\`rust\n${code(r, 6 + r.below(24))}\n\`\`\``] : [],
    words(r, 20 + r.below(80)),
  ].join('\n\n')
  return [
    ...i % 5 ? [] : [{ k: 'user', text: words(r, 8 + r.below(40)) }],
    { k: 'tool', name: 'read', args: `{"path":"src/${r.pick(WORDS)}.rs"}`, output: code(r, 5 + r.below(50)), failed: false },
    { k: 'text', text: answer },
  ]
}

export const chatOf = ({ target, steps }) => {
  const r = random(steps * 1000 + Number(target.slice(1)))
  return Array.from({ length: steps }, (_, i) => step(r, target, i)).flat()
}

/** A reply as it arrives: pieces that end anywhere. */
export function reply(seed) {
  const r = random(seed)
  const all = Array.from({ length: 12 }, (_, i) => `${words(r, 40)}\n\n- ${words(r, 9)}\n- ${words(r, 9)}\n\n\`\`\`rust\n${code(r, 8)}\n\`\`\``).join('\n\n')
  return all.match(/[^]{1,14}/g)
}
