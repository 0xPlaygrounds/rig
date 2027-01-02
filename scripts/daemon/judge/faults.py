"""Negative controls on the mounted page and the receiving side of the wire."""
from copy import deepcopy
from compare import traffic

# Mutate one property at a time and undo before continuing the conversation.
changes = [
    ('older','empty older roster','#agents','hidden',True),
    ('older','overwritten draft','#composer textarea:visible','value','cedar'),
    ('caret','lost letter','#composer textarea:visible','value','cedr'),
    ('caret','caret jumped','#composer textarea:visible','selectionStart',0),
    ('thinking','lost reasoning','[data-id="thinking"]','hidden',True),
    ('shell','lost live output','.printing','hidden',True),
    ('form','forgot choice','.session-question input[type=radio]','checked',False),
    ('helpers','lost helper','#kin button:last-child','hidden',True),
    ('stale','stale shown idle','#doing','textContent','idle'),
]


def plant(scene,body,view):
    if scene == 'picker':
        field = body.locator('.agent-profile input')
        box = body.locator('#composer textarea:visible')
        before = view(body)
        field.evaluate("""e => e.addEventListener('keydown', event => {
            const other = [...document.querySelectorAll('#composer textarea')].find(n => !n.hidden)
            other.value += event.key
        }, {once:true})""")
        field.press('x')
        assert field.input_value() == box.input_value() == 'x'
        field.fill('')
        assert view(body) != before, 'missed second key owner'
        box.evaluate("e => e.value = ''")
        assert view(body) == before
        print('caught two key owners')
    if scene == 'ended':
        before = view(body)
        ghost = body.locator('#agents')
        ghost.evaluate("e => e.append(Object.assign(document.createElement('button'),{textContent:'Scout'}))")
        assert view(body) != before, 'missed closed helper looking alive'
        ghost.evaluate('e => e.lastChild.remove()')
        assert view(body) == before
        print('caught closed helper looking alive')
    for where,name,selector,key,value in changes:
        if scene != where: continue
        node = body.locator(selector)
        before = view(body)
        previous = node.evaluate('e => [e.value,e.selectionStart,e.selectionEnd]')
        old = node.evaluate('(e,k) => e[k]',key)
        def set_to(x):
            node.evaluate('(e,[k,v]) => e[k]=v',[key,x])
        set_to(value)
        assert view(body) != before, 'missed '+name
        set_to(old)
        if previous[1] is not None:
            node.evaluate('(e,[_,a,b]) => e.setSelectionRange(a,b)',previous)
        if key == 'hidden':
            # content-visibility can keep restored rows out of innerText until layout.
            node.evaluate('e => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done())))')
        restored = view(body)
        assert restored == before, (name, {k:(v,restored[k]) for k,v in before.items() if v != restored[k]})
        print('caught',name)


def duplicate(raw):
    extra = deepcopy(raw)
    extra['alpha'].append(next(deepcopy(r) for r in raw['alpha'] if 'Submit' in r.get('op',{})))
    assert traffic(extra) != traffic(deepcopy(raw)), 'missed duplicate send'
    print('caught duplicate send')
    late = deepcopy(raw)
    command = next(r for r in late['alpha'] if isinstance(r.get('op'),dict) and
                   r['op'].get('Command',{}).get('command',{}).get('op')=='answer')
    command['target']['agent'] = 'child'
    assert traffic(late) != traffic(deepcopy(raw)), 'missed answer delivered to wrong agent'
    print('caught answer delivered to wrong agent')
