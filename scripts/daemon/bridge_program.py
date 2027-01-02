#!/usr/bin/python3 -I
"""Two local protocol peers for bridge.py. Never open an account or call a service."""
import json
from pathlib import Path
import sys


def send(**message):
    print(json.dumps(message),flush=True)


def claude():
    if '--no-session-persistence' in sys.argv:
        assert json.loads(input())['request_id']=='models'
        send(type='control_response',response=dict(request_id='models',subtype='success',response=dict(models=[dict(value='claude-test')])))
        return
    assert sys.argv[sys.argv.index('--tools')+1]==''
    assert '--strict-mcp-config' in sys.argv
    for line in sys.stdin:
        request=json.loads(line)
        if request['type']!='user':
            continue
        assert 'from the other machine' in str(request['message']['content'])
        send(type='assistant',message=dict(id=request['uuid'],model='claude-test',content=[dict(type='text',text='Claude bridge answered')],usage={}))
        send(type='result',subtype='success',is_error=False,stop_reason='end_turn')


def codex():
    if sys.argv[1:]==['debug','models']:
        send(models=[dict(slug='codex-test',visibility='list',context_window=128000)])
        return
    assert sys.argv[1]=='app-server'
    for line in sys.stdin:
        request=json.loads(line)
        method=request.get('method')
        if method=='initialized':
            continue
        if method=='initialize':
            result=dict(userAgent='test')
        elif method=='account/read':
            result=dict(account=dict(type='chatgpt'))
        elif method=='thread/start':
            assert request['params']['dynamicTools'] and request['params']['sandbox']=='read-only'
            result=dict(thread=dict(id='thread'))
        elif method=='turn/start':
            assert 'from the other machine' in str(request['params']['input'])
            result=dict(turn=dict(id='turn',status='inProgress'))
        else:
            raise ValueError(method)
        send(id=request['id'],result=result)
        if method=='turn/start':
            send(method='item/agentMessage/delta',params=dict(delta='Codex bridge answered'))
            send(method='turn/completed',params=dict(turn=dict(status='completed',error=None)))


{'claude':claude,'codex':codex}[Path(sys.argv[0]).name]()
