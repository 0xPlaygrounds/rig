// Keep the answer and its choices apart from the message box, even when the agent is working.
export function questions(page) {
  let current, shown, remove, pending, timer, polling
  function hide() {
    shown = undefined
    remove?.()
    remove = null
  }
  function mark({ state }) {
    if (current !== page.target) {
      current = page.target
      clearTimeout(timer)
      pending = timer = null
      hide()
    }
    const check = state === 'Waiting' || state === 'Working'
    if (check && current && page.call) {
      if (!polling || !pending && !timer) read()
    } else {
      clearTimeout(timer)
      timer = pending = null
      hide()
    }
    polling = check
  }
  async function read() {
    if (!current) return
    const target = current
    clearTimeout(timer)
    timer = null
    const request = pending = page.call(target, { op: 'question' })
    try {
      const { question } = await request
      if (request !== pending || target !== page.target) return
      if (question?.id === shown?.id && question?.allowed === shown?.allowed) return
      hide()
      if (question) display(target, question)
    } catch (error) {
      if (request !== pending) return
      if (error.why === 'refused' || error.why === 'invalid') pending = null
    } finally {
      if (request === pending) {
        pending = null
        timer = setTimeout(read, 1500)
      }
    }
  }
  function display(target, question) {
    shown = question
    const panel = page.row('session-question', '')
    panel.append(page.row('title', question.title), page.row('body', question.text))
    remove = page.over(panel)
    if (!question.allowed) {
      panel.append('This approval needs the terminal.')
      return
    }
    const text = document.createElement(question.multiline ? 'textarea' : 'input')
    text.value = question.initial ?? ''
    text.placeholder = 'Your answer'
    const items = []
    let sending = false
    async function answer() {
      if (sending || target !== page.target || shown !== question) return
      sending = true
      const choices = items.filter(item => item.checked).map(item => item.value)
      try {
        await page.call(target, { op: 'answer', question: question.id, choices, text: text.value || null })
        if (shown === question) { hide(); read() }
      } catch (error) {
        if (shown !== question) return
        sending = false
        page.notice(error.text)
        if (error.why === 'gone') read()
      }
    }
    for (const choice of question.choices) {
      const label = document.createElement('label')
      const input = Object.assign(document.createElement('input'), {
        type: question.multiple ? 'checkbox' : 'radio', name: question.id,
        value: choice.id, checked: choice.checked,
      })
      items.push(input)
      label.append(input, ' ', choice.label)
      if (choice.more) label.append(page.row('body', choice.more))
      panel.append(label)
    }
    if (question.free) panel.append(text)
    panel.append(Object.assign(document.createElement('button'), { type: 'button', textContent: 'Answer', onclick: answer }))
    panel.onkeydown = event => {
      if (event.isComposing) return
      if (event.key === 'Escape') page.line.focus()
      if (event.key === 'Enter' && (!question.multiline || event.ctrlKey)) { event.preventDefault(); answer() }
    }
  }
  return { mark }
}
