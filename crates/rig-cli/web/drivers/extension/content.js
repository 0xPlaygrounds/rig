// The same from a file of the extension, once the page listens. The page's policy blocks both, and what it blocked is noted for the test.
const blocked = []
document.addEventListener('securitypolicyviolation', ({ sourceFile }) => { blocked.push(sourceFile); document.documentElement.dataset.blocked = JSON.stringify(blocked) })
for (const ms of [300, 1500]) setTimeout(() => {
  const script = Object.assign(document.createElement('script'), { textContent: 'window.injected = true' })
  document.documentElement.append(script)
  script.remove()
}, ms)
