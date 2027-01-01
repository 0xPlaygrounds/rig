// The two-node control: a client, the trusted half and two made-up nodes.
// Each case must pass, and must fail for the fault planted in the trusted half.
import { deepStrictEqual } from 'node:assert'
import { readFile } from 'node:fs/promises'
import { isDeepStrictEqual } from 'node:util'
import { fakeNodes } from './seam/nodes.js'
import { play, sleep } from './seam/play.js'

const [BURROW, DEN] = ['burrow', 'den'].map(node => ({ node, session: 's', agent: 'main' }))
const source = await readFile(new URL('seam/shell.js', import.meta.url), 'utf8')
const load = text => import(`data:text/javascript,${encodeURIComponent(text)}`)

/** A client on two nodes. `turn` lets what it asked for reach them, and what they say reach it. */
async function begin(code, open, files, { write = true, many } = {}) {
  const { openShell } = code
  // Two nodes as the first protocol has them, or many agents of one session with a list of them.
  const targets = many ? Array.from({ length: many }, (_, i) => ({ node: 'burrow', session: 's', agent: `a${i}` })) : [BURROW, DEN]
  const nodes = fakeNodes(targets, { rows: 7 })
  const heard = []
  let page = await open(files)
  let told = Promise.resolve()
  let problem = null
  let ids = 0
  const shell = openShell({
    grants: targets.map(target => ({ target, node: target.node, name: target.agent, write })),
    call: nodes.call, ...many ? { status: nodes.status } : {}, newId: () => `id${++ids}`,
    tell: messages => { heard.push(JSON.stringify(messages)); const to = page; told = told.then(() => to.tell(messages)).catch(error => { problem ??= error }) },
  })
  const settle = async () => { await told; if (problem) throw problem }
  const turn = async wanted => {
    // What a page sends comes a moment later, and in order.
    for (const end = performance.now() + 3000; !page.said.some(said => isDeepStrictEqual(said, wanted)); await sleep(20)) {
      if (performance.now() > end) throw new Error(`The page never asked for ${JSON.stringify(wanted)}`)
    }
    for (const action of page.said.splice(0)) await shell.asked(action)
    await settle()
  }
  const at = { nodes, shell, code, targets, heard, settle, turn,
    play: steps => play(steps, page, 0),
    async ask(target, text) { await play([{ write: text }, { enter: true }], page, 0); await turn({ t: 'prompt', target, text }) },
    async replace() { await page.close(); page = await open(files); shell.greet(); await settle() },
    close: () => page.close() }
  shell.greet()
  await shell.show('k1')
  await settle()
  return at
}
const sent = (target, text) => ({ at: `${target.node}/s/main`, kind: 'Submit', text })

/** [what happens, the code to spoil, what it is spoiled to, what must then be wrong, the options] */
const cases = {
  'speaks to the one shown, while the fox is with the other': [async it => {
    it.shell.follow('k1')
    await it.play([{ press: ['den', 'main'] }])
    await it.turn({ t: 'show', target: 'k2' })
    await it.ask('k2', 'hello')
    it.nodes.add(DEN, 'answer', 'found')
    await it.shell.read(); await it.settle()
    await it.play([{ once: 'hello' }, { once: 'found' }, { box: '' }])
    deepStrictEqual(it.nodes.ledger, [sent(DEN, 'hello')])
  }, 'call(view.target, submission', 'call(views.get("k1").target, submission', /hello should be there once/],
  'drops an answer to an earlier selection': [async it => {
    it.nodes.add(BURROW, 'answer', 'late')
    let release
    it.nodes.faults.holdNextRead = new Promise(resolve => { release = resolve })
    const late = it.shell.read()
    it.nodes.add(DEN, 'answer', 'found')
    await it.shell.show('k2'); await it.settle()
    release()
    await late; await it.settle()
    await it.play([{ once: 'found' }, { hides: 'late' }])
  }, 'from !== generation || ', '', /found should be there once/],
  'asks again with the same ID after a lost receipt': [async it => {
    it.nodes.faults.loseNextReply = true
    await it.ask('k1', 'hello')
    it.nodes.faults.down = true
    await it.shell.read(); await it.settle()
    await it.play([{ shows: 'not reachable' }, { shows: 'the link was lost' }])
    it.nodes.add(BURROW, 'answer', 'found')
    it.nodes.faults.down = false
    await it.shell.resume(); await it.settle()
    await it.play([{ once: 'hello' }, { once: 'found' }, { hides: 'the link was lost' }, { hides: 'not reachable' }])
    deepStrictEqual(it.nodes.ledger, [sent(BURROW, 'hello')])
  }, 'Submit: { id, text }', 'Submit: { id: globalThis.crypto.randomUUID(), text }', /hello should be there once/],
  'keeps a prompt when the page is replaced': [async it => {
    it.nodes.faults.loseNextReply = true
    await it.ask('k1', 'hello')
    await it.replace()
    await it.play([{ once: 'hello' }, { box: '' }, { write: 'half' }])
    await it.turn({ t: 'draft', target: 'k1', text: 'half' })
    await it.replace()
    await it.play([{ once: 'hello' }, { box: 'half' }])
    deepStrictEqual(it.nodes.ledger, [sent(BURROW, 'hello')])
  }, "draft: view?.draft ?? ''", "draft: ''", /message box holds/],
  'forgets the draft with the prompt': [async it => {
    await it.ask('k1', 'hello')
    await it.replace()
    await it.play([{ once: 'hello' }, { box: '' }])
  }, "if (t === 'prompt') view.draft = ''\n", '\n', /message box holds "hello"/],
  'keeps where one was reading': [async it => {
    await it.shell.asked({ t: 'place', target: 'k1', at: '12:-5' })
    await it.shell.asked({ t: 'place', target: 'k1', at: 'x'.repeat(101) })
    await it.shell.show('k2')
    deepStrictEqual(it.shell.all()[1].place, '')
    await it.shell.show('k1')
    deepStrictEqual(it.shell.all()[1].place, '12:-5')
  }, 'if (action.at.length <= 100) view.place = action.at', 'view.place = action.at', /12:-5/],
  'asks a session one thing at a time': [async it => {
    it.nodes.add(DEN, 'answer', 'first')
    let release
    it.nodes.faults.holdNextRead = new Promise(resolve => { release = resolve })
    const from = it.nodes.asked.length
    const all = [it.shell.show('k2'), it.shell.read(), it.shell.read(), it.shell.round()]
    await sleep(50)
    it.nodes.add(DEN, 'answer', 'second')
    release()
    await Promise.all(all); await it.settle()
    deepStrictEqual([it.nodes.most, it.nodes.asked.length - from], [1, 2], 'at once, and in all')
    await it.play([{ once: 'first' }, { once: 'second' }])
  }, 'if (lane.under) return lane.under', '', /at once, and in all/],
  'asks a busy session again, and says nothing of it': [async it => {
    it.nodes.add(BURROW, 'answer', 'found')
    it.nodes.faults.busy = 3
    await it.shell.read(); await it.settle()
    await it.play([{ once: 'found' }])
    deepStrictEqual(it.heard.filter(text => /is busy|reachable|up to date/.test(text)), [])
  }, "if (reply.Rejected !== 'Busy') return reply", 'return reply', /found should be there once/],
  'shows at a glance what each of twenty does': [async it => {
    const agent = i => it.targets[i]
    const started = JSON.stringify({ run: 'a', call: 'm1/0', tool: 'bash', arguments_json: '{}' })
    for (let i = 1; i < 20; i++) it.nodes.add(agent(i), 'prompt', 'go')
    for (const [i, kind, text] of [[1, 'started', started], [2, 'answer', 'yes'], [3, 'approval', '{}'], [4, 'failed', ''], [5, 'uncertain', '{}']]) it.nodes.add(agent(i), kind, text)
    const from = it.nodes.asked.length
    await it.shell.round(); await it.settle()
    const statuses = () => it.shell.all()[0].agents.slice(0, 7).map(({ name, status }) => `${name}, ${status}`)
    deepStrictEqual(statuses(), ['title a0, idle', 'title a1, runs bash', 'title a2, done', 'title a3, waits for you', 'title a4, failed', 'title a5, not known how it ended', 'title a6, working'])
    await it.play([{ shows: 'title a1' }, { shows: 'runs bash' }, { shows: 'done' }, { shows: 'waits for you' }, { shows: 'failed' }, { shows: 'not known how it ended' }, { shows: 'working' }, { hides: 'up to date' }])
    // Twenty agents in pages of seven, and no events but of the one shown, which has none.
    deepStrictEqual(it.nodes.asked.slice(from).map(({ kind }) => kind), ['status', 'status', 'status'], 'asked for')
    it.nodes.add(agent(6), 'answer', 'yes')
    it.nodes.add(agent(0), 'answer', 'found')
    await it.shell.round(); await it.settle()
    deepStrictEqual(statuses()[6], 'title a6, done')
    await it.play([{ once: 'found' }])
    await it.shell.round(); await it.settle()
    deepStrictEqual(it.nodes.asked.slice(from + 3).map(({ kind }) => kind), ['status', 'read', 'status'], 'asked for')
    deepStrictEqual(it.nodes.most, 1)
  }, 'view.row.through > view.at)', 'true)', /asked for/, { many: 20 }],
  'says when the list is old, and when an agent is gone or new': [async it => {
    it.nodes.add(it.targets[1], 'prompt', 'go')
    await it.shell.round(); await it.settle()
    await it.play([{ shows: 'title a1' }, { shows: 'working' }])
    it.nodes.faults.noStatus = true
    await it.shell.round(); await it.settle()
    await it.play([{ shows: 'working, not up to date' }, { shows: 'not reachable' }])
    it.nodes.faults.noStatus = false
    it.nodes.leave(it.targets[1])
    it.nodes.join({ ...it.targets[1], agent: 'new' })
    await it.shell.round(); await it.settle()
    await it.play([{ hides: 'not up to date' }, { hides: 'title a1' }, { shows: 'title new' }, { hides: 'not reachable' }])
  }, "old ? ', not up to date' : ''", "''", /not up to date cannot be read/, { many: 3 }],
  'keeps nothing of an agent one may no longer read': [async it => {
    it.nodes.add(it.targets[0], 'answer', 'secret')
    await it.shell.round(); await it.settle()
    await it.play([{ once: 'secret' }])
    it.nodes.leave(it.targets[0])
    await it.shell.round(); await it.settle()
    await it.play([{ hides: 'secret' }, { shows: 'no longer there' }])
    deepStrictEqual(await it.shell.asked({ t: 'prompt', target: 'k1', text: 'hello' }), false)
    deepStrictEqual(it.nodes.ledger, [])
    // Another of the same name, with as many events.
    it.nodes.join(it.targets[0])
    it.nodes.add(it.targets[0], 'answer', 'afresh')
    await it.shell.round(); await it.settle()
    await it.play([{ once: 'afresh' }, { hides: 'secret' }])
  }, 'known: false, at: 0, events: [] })', '})', /afresh should be there once/, { many: 3 }],
  'keeps no two windows in step': [async it => {
    // Two windows that open at once, each with its own luck.
    const windows = [.1, .6].map(luck => {
      const nodes = fakeNodes([BURROW])
      const { openShell } = it.code
      const shell = openShell({ grants: [{ target: BURROW, node: 'burrow', name: 'main' }], call: nodes.call, status: nodes.status, tell() {}, newId: () => 'id', random: () => luck })
      return { nodes, from: performance.now(), stop: shell.run(200) }
    })
    await sleep(700)
    for (const { stop } of windows) stop()
    const [a, b] = windows.map(({ nodes, from }) => nodes.asked.map(({ at }) => at - from))
    await sleep(300)
    deepStrictEqual(windows.map(({ nodes }) => nodes.asked.length), [a.length, b.length], 'it goes on after it was ended')
    deepStrictEqual([a.length >= 3, b.length >= 2, b[0] - a[0] > 50], [true, true, true], `in step: ${a.map(Math.round)} and ${b.map(Math.round)}`)
  }, 'setTimeout(round, every * random())', 'setTimeout(round, 0)', /in step/],
  'refuses a cursor JavaScript would round': [async it => {
    // 2^53 + 1, which JSON.parse reads as 2^53.
    it.nodes.faults.nextReply = JSON.parse('{"Delta":{"through":9007199254740993,"events":[{"seq":9007199254740993,"kind":"answer","text":"rounded"}]}}')
    await it.shell.read(); await it.settle()
    await it.play([{ shows: 'is no cursor' }, { hides: 'rounded' }])
  }, '!Number.isSafeInteger(value)', 'false', /is no cursor cannot be read/],
  'reads all again when events are missing': [async it => {
    it.nodes.add(BURROW, 'prompt', 'first')
    it.nodes.add(BURROW, 'answer', 'second')
    it.nodes.faults.nextReply = { Delta: { through: 2, events: [{ seq: 2, kind: 'answer', text: 'second' }] } }
    await it.shell.read(); await it.settle()
    await it.play([{ once: 'first' }, { once: 'second' }])
  }, 'if (!next) {', 'if (false) {', /first should be there once/],
  'never says more than it knows of a tool': [async it => {
    const approval = pending => JSON.stringify({ pending, title: `write ${pending}`, body: '', call: 'm1/0', tool: 'write', arguments: {} })
    it.nodes.add(BURROW, 'prompt', 'hello')
    for (const pending of ['one', 'two']) it.nodes.add(BURROW, 'approval', approval(pending))
    it.nodes.add(BURROW, 'approved', 'two')
    it.nodes.add(BURROW, 'later', 'new')
    await it.shell.read(); await it.settle()
    await it.play([{ shows: 'waits for you' }, { shows: 'approval received' }, { shows: 'not understood: later' }])
    it.nodes.add(BURROW, 'tool_result', JSON.stringify({ call: 'm1/0', tool: 'write', arguments_json: '{}', status: 'uncertain', output: '' }))
    it.nodes.add(BURROW, 'uncertain', '{"prompt":1}')
    await it.shell.read(); await it.settle()
    await it.play([{ shows: 'not known whether this happened' }, { shows: 'not known how it ended' }, { hides: 'waits for you' }, { hides: 'working' }])
  }, "'failed', 'uncertain']", "'failed']", /not known how it ended cannot be read/],
  'shows a call while it runs, and how it ended': [async it => {
    const call = (run, more) => JSON.stringify({ run, call: 'm1/0', tool: `tool${run}`, arguments_json: '{"n":9007199254740993}', ...more })
    it.nodes.add(BURROW, 'prompt', 'hello')
    for (const run of ['a', 'b', 'c']) it.nodes.add(BURROW, 'started', call(run))
    await it.shell.read(); await it.settle()
    await it.play([{ shows: 'running' }, { shows: 'runs toolc' }])
    it.nodes.add(BURROW, 'tool_result', call('b', { status: 'failed', output: 'outb' }))
    it.nodes.add(BURROW, 'tool_result', call('a', { status: 'done', output: 'outa' }))
    it.nodes.add(BURROW, 'tool_result', call('d', { status: 'refused', output: 'outd' }))
    it.nodes.add(BURROW, 'answer', 'found')
    it.nodes.add(BURROW, 'repaired', '')
    await it.shell.read(); await it.settle()
    await it.play([{ once: 'outa' }, { once: 'outb' }, { shows: 'failed' }, { shows: 'refused' }, { once: 'not known whether this happened' }, { once: 'found' }, { shows: 'was dropped' }, { hides: 'running' }, { hides: 'not understood' }])
    const tools = it.shell.all()[1].items.filter(({ k }) => k === 'tool')
    deepStrictEqual(tools.map(({ name, status }) => `${name} ${status}`), ['toola done', 'toolb failed', 'toolc uncertain', 'toold refused'])
    deepStrictEqual(tools[0].args, '{"n":9007199254740993}')
  }, 'running.get(run) ?? first', 'first', /running is still there/],
  'says so when a stop is refused': [async it => {
    it.nodes.add(BURROW, 'prompt', 'hello')
    await it.shell.read(); await it.settle()
    it.nodes.faults.refuseNext = 'Denied'
    await it.play([{ press: ['Stop'] }])
    await it.turn({ t: 'stop', target: 'k1' })
    await it.play([{ shows: 'Not stopped: not allowed' }])
    deepStrictEqual(it.nodes.ledger, [])
  }, "if (why) tell([{ t: 'notice'", "if (false) tell([{ t: 'notice'", /Not stopped: not allowed cannot be read/],
  // Each of these takes more bytes as JSON than it has letters.
  'sends all that fits the link and not a byte more': [async it => {
    const empty = Buffer.byteLength(JSON.stringify({ target: BURROW, op: { Submit: { id: 'id1', text: '' } } }))
    for (const letter of ['"', 'ż', '🦊', '\u0001']) {
      const each = Buffer.byteLength(JSON.stringify(letter)) - 2
      const room = 65_536 - empty
      const text = letter.repeat(Math.floor(room / each)) + 'a'.repeat(room % each)
      const before = it.nodes.ledger.length
      deepStrictEqual(await it.shell.asked({ t: 'prompt', target: 'k1', text }), true)
      deepStrictEqual(it.nodes.ledger.length, before + 1)
      it.nodes.add(BURROW, 'answer', 'done')
      await it.shell.read(); await it.settle()
      deepStrictEqual(await it.shell.asked({ t: 'prompt', target: 'k1', text: `${text}a` }), false)
      await it.settle()
      deepStrictEqual(it.nodes.ledger.length, before + 1)
      await it.play([{ shows: 'not sent, as it is too long' }])
    }
  }, 'size(submission(view, entry)) > LONGEST', 'false', /true/],
  'knows what was not sent from what may have arrived': [async it => {
    it.nodes.faults.unsent = true
    await it.ask('k1', 'first')
    await it.play([{ shows: 'refused (not sent)' }])
    it.nodes.faults.unsent = false
    it.nodes.faults.loseNextReply = true
    await it.ask('k1', 'second')
    it.nodes.faults.unsent = true
    await it.shell.resume(); await it.settle()
    await it.play([{ shows: 'unknown (the link was lost)' }, { hides: 'not sent' }])
    it.nodes.faults.unsent = false
    it.nodes.faults.refuseNext = 'Denied'
    await it.shell.resume(); await it.settle()
    await it.play([{ shows: 'unknown (the link was lost)' }, { hides: 'not allowed' }])
    await it.shell.resume(); await it.settle()
    await it.play([{ once: 'second' }, { hides: 'the link was lost' }])
    deepStrictEqual(it.nodes.ledger, [sent(BURROW, 'second')])
  }, ' && !entry.lost', '', /the link was lost\) cannot be read/],
  'sends nothing without the right to': [async it => {
    await it.ask('k1', 'hello')
    await it.play([{ shows: 'you may only read here' }])
    deepStrictEqual([await it.shell.asked({ t: 'prompt', target: 'den/s/main', text: 'forged' }), await it.shell.asked({ t: 'approve', target: 'k1' })], [false, false])
    deepStrictEqual(it.nodes.ledger, [])
  }, '!view.write', 'false', /you may only read here cannot be read/, { write: false }],
}

/** Plays each case to the trusted half as it is and spoiled. Returns [name, whether that is right, what was wrong]. */
export async function control(open, files) {
  const attempt = async (shell, run, options) => {
    let it
    try { it = await begin(shell, open, files, options); await run(it); return null } catch (error) { return error.message.split('\n').join(' ').slice(0, 300) } finally { await it?.close() }
  }
  const results = []
  for (const [name, [run, old, next, symptom, options]] of Object.entries(cases)) {
    if (source.split(old).length !== 2) throw new Error(`seam/shell.js does not read ${old} once`)
    const why = await attempt(await load(source), run, options)
    results.push([name, why === null, why])
    const caught = await attempt(await load(source.replace(old, () => next)), run, options)
    results.push([`${name}, spoiled`, caught !== null && symptom.test(caught), caught])
  }
  return results
}
