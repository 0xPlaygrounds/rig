"""Last complete roster for display, direct owner decisions for close and end."""
import json
import threading
import time
from terminal import ask, connect, send


def stale(home):
    agents=[dict(agent=name,title=name,state='idle') for name in ('main','helper')]
    row=dict(id='stalled',start='test',incarnation='test',pid=1,agents=agents)
    mode='list'
    requests=[]
    held=threading.Event()
    with connect(home) as owner:
        send(owner,dict(protocol=1,owner=row,commands=3,closes=True))
        def serve():
            for line in owner.makefile('rb'):
                _,request=json.loads(line)
                op=request['op']
                if op in ('List','ListAbout'):
                    if mode=='list': time.sleep(.6)
                    if mode=='held': held.wait(10)
                    send(owner,dict(Agents=dict(session='stalled',agents=agents)))
                elif 'Command' in op:
                    if op['Command']['command']['op']=='commands':
                        send(owner,dict(Rejected='Denied'))
                        continue
                    if mode=='tree': time.sleep(.6)
                    tree=[dict(agent='main',of=None),dict(agent='helper',of='main')]
                    send(owner,dict(Command=dict(ok=dict(agents=tree))))
                else:
                    requests.append(op)
                    send(owner,dict(Failed='Still working.') if 'CloseAgent' in op else 'Stopping')
        threading.Thread(target=serve,daemon=True).start()
        def call(op,session='',agent=''):
            return ask(home,{'call':dict(node='local',session=session,agent=agent,op=op)})
        def listed():
            return next(it for it in call('Sessions')['Sessions'] if it['id']=='stalled')
        time.sleep(.2)
        stop={'Stop':dict(id='stop',incarnation='test')}
        close={'CloseAgent':dict(id='close')}
        attached={'Attached':dict(incarnation='test',op=close)}
        for mode in ('list','tree'):
            before=listed()
            assert 'why' not in before and before['commands']==3, (mode,before)
            assert call(attached,'stalled','main')=={'Failed':'Still working.'}
            assert call(stop,'stalled')=='Stopping'
        mode='answered'
        live=listed()
        assert 'why' not in live and live['tree']=={'helper':'main'},live
        command=dict(incarnation='test',id='refuse',command=dict(op='commands'))
        assert call({'Command':command},'stalled','main')=={'Rejected':'Denied'}
        assert listed()['commands']==3
        print('PASS one refused call does not change the owner command mask')
        mode='held'
        start=time.monotonic()
        while True:
            old=listed()
            assert old['tree']==live['tree'] and old['commands']==3
            if 'why' in old: break
            assert time.monotonic()-start<7
        assert time.monotonic()-start>=3.9 and 'not answering since' in old['why'],old
        assert listed()['why']==old['why']
        held.set()
        assert call(attached,'stalled','main')=={'Failed':'Still working.'}
        assert call(stop,'stalled')=='Stopping'
        assert requests==[close,stop]*3,requests
        mode='answered'
        assert 'why' not in listed()
        print('PASS 600 ms list and tree misses, aged warning, owner decides close and end, recovery')
