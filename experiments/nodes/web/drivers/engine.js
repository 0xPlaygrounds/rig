/** What opens pages in an engine: plain | servo | chrome | chromium | firefox | webkit. */
export async function engineOf(name, args) {
  if (name === 'plain') return (await import('./plain.js')).open
  if (name === 'servo') return (await import('./servo.js')).open
  return (await import('./browser.js')).openIn(name, args)
}
