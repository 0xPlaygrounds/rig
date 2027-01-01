/** What opens pages in an engine: plain | chrome | chromium | firefox | webkit. */
export async function engineOf(name, args) {
  if (name === 'plain') return (await import('./plain.js')).open
  return (await import('./browser.js')).openIn(name, args)
}
