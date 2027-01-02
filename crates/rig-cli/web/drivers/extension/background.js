// As content blockers do it: a script by its text, whose origin Firefox then names as `blob`.
const code = `{
  const script = Object.assign(document.createElement('script'), { textContent: 'window.injected = true' })
  document.documentElement.append(script)
  script.remove()
}`
browser.contentScripts.register({ matches: ['<all_urls>'], allFrames: true, runAt: 'document_start', js: [{ code }] })
