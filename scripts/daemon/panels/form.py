"""A scriptable owner for rejection paths that need an external edit during a write."""
from playwright.sync_api import expect


def settings(page):
    page.evaluate('''async () => {
      const {panels} = await import('./panels.js')
      const fields = [
        {path:['retry','limit'], default:4, description:'Requests allowed', kind:'number'},
        {path:['retry','token'], default:null, description:'Private', kind:'text', secret:true},
        {path:['retry','active'], default:false, description:'Active', kind:'switch'}]
      window.form = {revision:'one',sections:[{name:'retry',fields}]}
      const call = async (target, request) => {
        if (target !== 'paired') throw Error('wrong owner')
        if (request.op === 'settings') return structuredClone(request.revision === form.revision ? {revision:form.revision} : form)
        if (request.revision !== form.revision) throw {why:'conflict',text:'The file changed.'}
        const field = fields.find(it => it.path[1] === request.path[1])
        if (request.value === -1) throw {why:'invalid',text:'Not negative.',path:request.path}
        if (request.value === 6 && form.revision === 'one') {
          form.revision='two'; field.value=9; throw {why:'conflict',text:'The file changed.'}
        }
        if (request.op === 'reset') delete field.value
        else if (field.secret) field.set=true
        else field.value=request.value
        form.revision+='x'
        return structuredClone(form)
      }
      const plugin = panels({target:'paired',agent:{node:'bravo'},call})
      plugin.commands.find(it=>it.name==='settings').does()
    }''')
    panel = page.locator('.panel.settings')
    expect(panel).to_be_visible()
    key = page.keyboard.press
    field = panel.locator('.number input')
    def edit(value):
        key('Enter')
        expect(field).to_be_focused()
        key('Control+a')
        page.keyboard.type(value)
        key('Enter')
    edit('oops')
    expect(field).to_have_attribute('aria-invalid','true')
    edit('-1')
    expect(panel.locator('.wrong .why')).to_have_text('Not negative.')
    edit('6')
    expect(panel.locator('.wrong .why')).to_contain_text('changed')
    expect(field).to_have_value('6')
    edit('7')
    expect(field).to_have_value('7')
    page.wait_for_function('form.sections[0].fields[0].value === 7')
    key('Backspace')
    expect(field).to_have_value('4')
    key('ArrowDown')
    key('Enter')
    secret = panel.locator('[type=password]')
    expect(secret).to_be_focused()
    page.keyboard.type('TEST_PRIVATE')
    key('Enter')
    expect(secret).to_have_value('')
    assert 'TEST_PRIVATE' not in page.content()
    page.evaluate("form.revision='external'; form.sections[0].fields[0].value=2")
    expect(field).to_have_value('2')
    key('Escape')
    expect(panel).to_have_count(0)
