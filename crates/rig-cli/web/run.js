// node run.js
// Plays every trace to the client without a browser. It was written apart from
// ui/, so a trace that it passes asks for nothing that only a browser has.
import { colors } from './colors.js'
import { open } from './drivers/plain.js'
import { wrong } from './markdown.js'
import { rehearse } from './seam/play.js'
import { traces } from './traces/traces.js'
import { trial } from './traces/trial.js'

const why = await rehearse(open, traces, 1) ?? await rehearse(open, trial, 1)
console.log(`${why === null ? 'ok   ' : 'WRONG'} the client without a browser: ${why ?? 'passes'}`)
const text = wrong()
console.log(`${text === null ? 'ok   ' : 'WRONG'} the text of an agent: ${text ?? 'is drawn, and keeps nothing busy'}`)
const code = await colors()
console.log(`${code === null ? 'ok   ' : 'WRONG'} the colors of code: ${code ?? 'are right in the hard places'}`)
process.exit(why === null && text === null && code === null ? 0 : 1)
