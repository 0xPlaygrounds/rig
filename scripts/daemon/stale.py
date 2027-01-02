"""A delayed list or helper lookup cannot make an idle registration safe to close."""
import json
import threading
import time
from terminal import ask, connect, send


def stale(home):
    agents=[dict(agent=name,title=name,state='idle') for name in ('main','helper')]
    row=dict(id='stalled',start='test',incarnation='test',pid=1,agents=agents)
    mode='list'
    closed=[]
    with connect(home) as owner:
        send(owner,dict(protocol=1,owner=row,commands=2,closes=True))
        def serve():
            for line in owner.makefile('rb'):
                _,request=json.loads(line)
                op=request['op']
                if op in ('List','ListAbout'):
                    if mode=='list': time.sleep(.8)
                    send(owner,dict(Agents=dict(session='stalled',agents=agents)))
                elif 'Command' in op:
                    if mode=='tree': time.sleep(.8)
                    tree=[dict(agent='main',of=None),dict(agent='helper',of='main')]
                    send(owner,dict(Command=dict(ok=dict(agents=tree))))
                else:
                    closed.append(op)
                    send(owner,dict(Rejected='Denied'))
        threading.Thread(target=serve,daemon=True).start()
        def call(op,session='',agent=''):
            return ask(home,{'call':dict(node='local',session=session,agent=agent,op=op)})
        def listed():
            return next(it for it in call('Sessions')['Sessions'] if it['id']=='stalled')
        time.sleep(.2)
        for mode in ('list','tree'):
            before=listed()
            assert 'not answering since' in before.get('why',''), (mode,before)
            assert 'Failed' in call({'Stop':dict(id='stop',incarnation='test')},'stalled')
            close={'CloseAgent':dict(id='close')}
            assert 'Failed' in call({'Attached':dict(incarnation='test',op=close)},'stalled','main')
            assert not closed,closed
            time.sleep(.4)
        mode='answered'
        live=listed()
        assert 'why' not in live and live['tree']=={'helper':'main'},live
        mode='list'
        old=listed()
        assert old['why'] and old['tree']==live['tree']
        print('PASS unresponsive list and tree refuse stop and close, recovery preserves helpers')
