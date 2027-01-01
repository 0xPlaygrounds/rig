// node run.js
// Plays every trace to the client without a browser. It was written apart from
// ui/, so a trace that it passes asks for nothing that only a browser has.
import { open } from './drivers/plain.js'
import { rehearse } from './seam/rehearse.js'
import { shortcuts, traces } from './traces/traces.js'

const { why } = await rehearse(open, null, { ...shortcuts, ...traces }, 1)
console.log(`${why === null ? 'ok   ' : 'WRONG'} the client without a browser: ${why ?? 'passes'}`)
process.exit(why === null ? 0 : 1)
