"""A scriptable owner for rejection paths that need an external edit during a write."""
from playwright.sync_api import expect


def settings(page):
    page.evaluate('''async () => {
      const {panels} = await import('./panels.js')
      const fields = [
        {path:['retry','limit'], default:4, description:'Requests allowed', kind:'number'},
        {path:['retry','token'], default:null, description:'Private', kind:'text', secret:true},
        {path:['retry','active'], default:false, description:'Active', kind:'switch'}]
      window.form = {changes:true,revision:'one',sections:[{name:'retry',fields}]}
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
      const plugin = panels({tooOld:()=>false,target:'paired',agent:{node:'bravo'},call,toLine:()=>{},rest:node=>node?.focus()})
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


def plugins(page):
    page.evaluate('''async () => {
      const {panels} = await import('./panels.js')
      window.owner = {revision:'one',plugins:[
        {id:'one',name:'Tree',wanted:true,on:true,needs:[],state:'Running'},
        {id:'two',parent:'one',name:'Fox',wanted:false,on:false,needs:['Tree'],why:'Needs restart',state:'Off'}]}
      window.requests = []
      const call = async (target, request) => {
        if (target !== 'paired') throw Error('wrong owner')
        if (request.op === 'plugins') return structuredClone(owner)
        requests.push(request)
        if (request.op === 'run' && request.line === '/reload cancel') { owner.build=null; return {} }
        if (request.revision !== owner.revision) throw {why:'conflict', text:'Changed elsewhere'}
        if (request.op === 'turn') {
          for (const {id,on} of request.changes) owner.plugins.find(it=>it.id===id).wanted=on
          owner.revision='two'
        } else if (request.op === 'build') owner.build={now:'Compiling',failed:false}
        return structuredClone(owner)
      }
      window.host = {tooOld:()=>false,target:'paired',agent:{node:'bravo'},call,toLine:()=>{},rest:node=>node?.focus()}
      window.part = panels(host)
      part.commands.find(it=>it.name==='plugins').does()
    }''')
    panel = page.locator('.panel.plugins')
    expect(panel).to_be_visible()
    key = page.keyboard.press
    expect(panel.locator('.apply.pending')).to_have_count(0)
    key('Space')
    expect(panel.locator('.apply.pending')).to_have_count(1)
    key('ArrowDown')
    key('Space')
    expect(panel.locator('.apply')).to_contain_text('2 changes')
    assert page.evaluate('requests') == []
    key('a')
    expect(panel.locator('.state')).to_contain_text('Compiling')
    assert page.evaluate('requests') == [dict(op='turn',revision='one',changes=[dict(id='one',on=False),dict(id='two',on=True)]),dict(op='build',revision='two')]
    panel.get_by_text('Stop',exact=True).click()
    expect(panel.locator('.state')).to_be_hidden()
    page.evaluate("owner.build={now:'Failed safely',failed:true}")
    expect(panel.locator('.state')).to_contain_text('Failed safely')
    panel.get_by_text('Try again',exact=True).click()
    expect(panel.locator('.state')).to_contain_text('Compiling')
    page.evaluate("host.target='elsewhere'; part.mark()")
    expect(panel).to_have_count(0)
    page.evaluate('''() => {
      host.target='paired'; owner.build=null
      part.commands.find(it=>it.name==='plugins').does()
    }''')
    expect(panel.locator('.box')).to_have_count(2)
    key('Space')
    page.evaluate("owner.revision='external'")
    key('a')
    expect(panel.get_by_role('alert')).to_contain_text('changed elsewhere', ignore_case=True)
    expect(panel.locator('.apply')).to_have_text('Build and reload')
    assert page.evaluate("requests.filter(it=>it.op==='build').length") == 2
    key('Escape')
    expect(panel).to_have_count(0)
