// Opens an address that is a secret, without it in a command line, which every
// user of a machine can read. The browser gets the name of a file that only this
// user can read, and the file sends it on.
import { randomBytes } from 'node:crypto'
import { mkdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir, userInfo } from 'node:os'
import { join } from 'node:path'

/** Resolves to the path of the file, and the way to take it back once it was used. */
export async function opener(address) {
  const dir = process.env.XDG_RUNTIME_DIR ? join(process.env.XDG_RUNTIME_DIR, 'rig') : join(tmpdir(), `rig-${userInfo().uid}-${randomBytes(8).toString('hex')}`)
  await mkdir(dir, { recursive: true, mode: 0o700 })
  const path = join(dir, `open-${randomBytes(16).toString('hex')}.html`)
  await writeFile(path, `<!doctype html><meta charset="utf-8"><title>Rig</title><meta name="referrer" content="no-referrer"><meta http-equiv="refresh" content="0;url=${address}">`, { flag: 'wx', mode: 0o600 })
  return { path, done: () => rm(path, { force: true }) }
}
