// What a browser takes of the machine, as the system counts it. Linux only.
import { execFileSync } from 'node:child_process'
import { readFileSync, readdirSync } from 'node:fs'

const text = path => { try { return readFileSync(path, 'utf8') } catch { return null } }

/** This process's children and theirs, but for the helpers of the bench. */
function family() {
  const children = new Map()
  for (const pid of readdirSync('/proc').filter(name => /^\d+$/.test(name))) {
    const stat = text(`/proc/${pid}/stat`)
    const parent = stat?.slice(stat.lastIndexOf(')') + 2).split(' ')[1]
    if (parent) children.set(parent, [...children.get(parent) ?? [], pid])
  }
  const all = pid => (children.get(pid) ?? []).flatMap(child => [child, ...all(child)])
  return all(String(process.pid)).filter(pid => !/^(python3|sudo|cat)/.test(text(`/proc/${pid}/comm`) ?? 'cat'))
}

/** The proportional set size of all of it in MiB, and how many processes that is. */
export function memory() {
  let [kib, count, unread] = [0, 0, 0]
  for (const pid of family()) {
    const path = `/proc/${pid}/smaps_rollup`
    let rollup = text(path)
    if (rollup === null) try { rollup = execFileSync('sudo', ['-n', 'cat', path], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }) } catch { unread++; continue }
    kib += Number(/^Pss:\s+(\d+)/m.exec(rollup)?.[1] ?? 0)
    count++
  }
  return { mib: kib / 1024, processes: count, unread }
}
