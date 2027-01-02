// One version of the interface in a sandboxed frame. The tab keeps the node
// credentials and passes messages to frame.js over a private port.
import { sleep, within } from './play.js'
import { title } from './title.js'

const [START, ANSWER, FLOOD] = [5000, 3000, 500]

/** Opens a version. Without `use`, which hears what it asks for and how it fails, it is on trial: nobody sees it, and its keys are made up. */
export async function open(src, use) {
  const frame = Object.assign(document.createElement('iframe'), { title: 'Interface', src: use ? src : `${src}?trial` })
  frame.setAttribute('sandbox', 'allow-scripts')
  const [said, faults, waits] = [[], [], new Map()]
  let [port, ready, count] = [null, false, 0]
  const page = {
    frame, said,
    fault() { if (faults.length) throw new Error(faults[0]) },
    call: message => within(ANSWER, new Promise((resolve, reject) => { waits.set(++count, { resolve, reject }); port.postMessage({ ...message, n: count }) }), 'The page did not answer').catch(error => { throw Object.assign(error, { silent: error.message.startsWith('The page did not answer') }) }),
    ask: (what, value) => page.call({ t: 'ask', what, value }),
    tell(messages) {
      if (use) for (const message of messages) if (message.t === 'world') title(message.agents)
      return page.call({ t: 'tell', messages })
    },
    count: word => page.ask('count', word),
    settle: () => page.ask('drawn'),
    async box() { return (await page.find()).text },
    async find() { return await page.ask('textBox') ?? Promise.reject(new Error('There is no text box')) },
    async press(words) { const at = await page.ask('control', words); if (!at) throw new Error(`Nothing is labelled ${words.join(' ')}`); await page.ask('click', at) },
    key: chord => page.ask('press', chord),
    async write(text) { await page.ask('click', (await page.find()).at); await page.ask('type', text) },
    async enter() { await page.ask('click', (await page.find()).at); await page.ask('press', 'Enter') },
    async close() { removeEventListener('message', greeted); port?.close(); frame.remove() },
  }
  const greeted = ({ source, data }) => {
    if (source !== frame.contentWindow || port || data !== 'rig') return
    const { port1, port2 } = new MessageChannel()
    let since = performance.now(), received = 0
    port = port1
    port.onmessage = ({ data }) => {
      const now = performance.now()
      if (now - since > 1000) { since = now; received = 0 }
      if (data?.flood || ++received > FLOOD) {
        // Closing the port alone can leave messages already queued in Firefox.
        port.onmessage = null
        port.close()
        faults.push('It says too much')
        use?.floods(page)
        return
      }
      let { n, value, error, action, call, fault, ready: listens } = data ?? {}
      if (listens) ready = true
      else if (call) use?.calls(call, page)
      else if (fault) { faults.push(fault); use?.fails(new Error(fault), page) }
      else if (action) {
        // As frame.js sends it. What is no JSON could not be told to Rig, nor anything after it.
        // Half of a pair of letters is none, and nobody but JavaScript can read it.
        try { action = JSON.parse(JSON.stringify(action), (_, value) => typeof value === 'string' ? value.toWellFormed() : value) } catch { return }
        if (Object(action) !== action) return
        if (use) use.asked(action, page); else if (action.t !== 'paint') said.push(action) // on trial it counts what the page does for the person
      }
      else { const { resolve, reject } = waits.get(n) ?? {}; waits.delete(n); if (error === undefined) resolve?.(value); else reject?.(new Error(error)) }
    }
    source.postMessage('rig', '*', [port2]) // a sandboxed frame has no address to name
  }
  addEventListener('message', greeted)
  document.body.append(frame)
  try {
    for (const end = performance.now() + START; !ready; await sleep(5)) {
      page.fault()
      if (performance.now() > end) throw new Error(`It never called rig.listen (${START} ms)`)
    }
    return page
  } catch (error) { await page.close(); throw error }
}
