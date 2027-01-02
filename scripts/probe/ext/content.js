const put = (tag, more) => { const s = Object.assign(document.createElement(tag), more); document.documentElement.append(s); return s }
put('script', { textContent: '/*EXT inline*/ window.extInline = 1' })
put('script', { src: URL.createObjectURL(new Blob(['/*EXT blob*/'], { type: 'text/javascript' })) })
put('script', { src: browser.runtime.getURL('none.js') })
put('img', { src: 'http://127.0.0.1:1/EXT-img.png' })
put('div', {}).setAttribute('onclick', '/*EXT attr*/')
try { window.wrappedJSObject.eval('/*EXT eval*/ null.x') } catch {}
