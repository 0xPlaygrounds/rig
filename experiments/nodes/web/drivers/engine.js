/** What opens pages in an engine: plain | servo | chrome | chromium | firefox | webkit, or `tab` in Firefox. */
export async function engineOf(name, args) {
  if (name === 'plain') return (await import('./plain.js')).open
  if (name === 'servo') return (await import('./servo.js')).open
  if (name === 'tab') return (await import('./tab.js')).openTab('firefox')
  return (await import('./browser.js')).openIn(name, args)
}
