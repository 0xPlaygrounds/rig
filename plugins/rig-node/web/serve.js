// node serve.js
// The client without a browser in drivers/plain.js, for a test in another
// language: one JSON value per line each way.
//
//   in   { id, do: 'tell', messages } | write { text } | enter | press { words } | screen
//   out  { id, value } or { id, error }, and with each what it asked for: { asked: [...] }
import { createInterface } from 'node:readline'
import { open } from './drivers/plain.js'

const page = await open()
const acts = {
  tell: ({ messages }) => page.tell(messages),
  write: ({ text }) => page.write(text),
  enter: () => page.enter(),
  press: ({ words }) => page.press(words),
  screen: () => page.screen(),
}
for await (const line of createInterface({ input: process.stdin })) {
  const told = JSON.parse(line)
  let answer
  try { answer = { value: await acts[told.do](told) ?? null } } catch (error) { answer = { error: error.message } }
  process.stdout.write(`${JSON.stringify({ id: told.id, asked: page.said.splice(0), ...answer })}\n`)
}
