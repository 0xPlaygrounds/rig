"""A virtual desktop owned by the other machine. Build with VIRTUAL=1."""
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
import os
import time
from lab import Machine, pair, wait
from model import desktops, serve


def call(op, session='', agent=''):
    return a.ask({'call':dict(node=peer,session=session,agent=agent,op=op)})


def desktop():
    wait(lambda:call('Sessions')=={'Sessions':[]})
    (b.work/'watch').mkdir()
    assert call({'Start':dict(id='watch',folder='watch',resume=None)})=='Starting'
    row,=wait(lambda:call('Sessions').get('Sessions'),450)
    target=row['id'],row['agents'][0]['agent']
    def picture(after=0,run=row['incarnation']):
        return call({'Desktop':dict(after=after,incarnation=run)},*target)
    def act(action):
        desktops[action]={'action':action}
        op={'Submit':dict(id=action,text=action,queue=False,**{'from':'person'})}
        assert 'Accepted' in call(op,*target)
        def done():
            data=call({'Read':{'after':None}},*target)['Snapshot']
            return not data.get('turn') and any(r['text']=='Answered '+action for r in data['rows'])
        wait(done)
        rows=call({'Read':{'after':None}},*target)['Snapshot']['rows']
        result=next(r for r in reversed(rows) if r['kind']=='tool')
        assert result['call']['status']=='done',result['text'][:500]
    assert picture()=={'Rejected':'Missing'}
    act('open')
    assert picture(run='wrong')=={'Rejected':'Stale'}
    result=picture()
    assert 'Picture' in result,result
    frame=result['Picture']
    image=b64decode(frame['png'],validate=True)
    assert image.startswith(b'\x89PNG\r\n\x1a\n') and len(image)<=375*1024
    print('PASS paired virtual desktop PNG',len(image),'bytes, stale run refused')
    with ThreadPoolExecutor(1) as pool:
        pending=pool.submit(picture,frame['frame'])
        time.sleep(.1)
        assert 'Snapshot' in call({'Read':{'after':None}},*target)
        assert not pending.done()
        assert pending.result()=={'Picture':dict(frame=frame['frame'],png='')}
    if os.environ.get("WATCH"):
        from watching import watch
        watch(a)
    act('close')
    assert picture()=={'Rejected':'Missing'}
    print('PASS quiet screen waited without blocking conversation; closed desktop gone')
    assert call({'Stop':dict(id='end',incarnation=row['incarnation'])},target[0])=='Stopping'
    wait(lambda:call('Sessions')=={'Sessions':[]})


serve()
a,b=Machine('alpha'),Machine('bravo')
a.start(); b.start()
try:
    pair(a,b)
    peer=a.ask({'status':True})['peers'][0][0]
    desktop()
finally:
    for machine in (a,b):
        machine.proc.terminate()
        machine.proc.wait(5)
