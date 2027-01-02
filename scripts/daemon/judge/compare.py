"""Raw traffic is retained. Compare transport-independent requests, not poll timing."""
import json
import sys
from pathlib import Path


def traffic(raw):
    # Wall-clock polling can overlap a keystroke. Keep each distinct poll with
    # its target and cursor, and preserve order and multiplicity of other calls.
    polls, ordered, files = set(), [], []
    def add(channel, event, poll=False):
        line = channel+' '+json.dumps(event, sort_keys=True,ensure_ascii=False)
        if poll: polls.add(line)
        else: ordered.append(line)

    def sampled(request):
        return request['op'] in ('work','question','terminal','status','picker')

    for event in raw['page']:
        if 'call' in event:
            call = event['call'].copy()
            del call['n']
            add('call',call,sampled(call['request']))
        else:
            add('page',event,event.get('action',{}).get('t') == 'commands')
    ids = {}
    sent = {}
    for method,path,body in raw['http']:
        if method == 'GET':
            files.append('/open' if path.startswith('/tmp/') else path)
        elif path == '/desktop':
            add(path,body,poll=True)
        elif path == '/call':
            assert body['id'] not in ids
            ids[body['id']] = body['request']
            add(path,[body['target'],body['request']],sampled(body['request']))
        elif path == '/did':
            for n,event in enumerate(body['did'],body['first']):
                event = event.copy()
                if event['t']=='prompt':
                    sent[f"{body['stream']}-{n}"] = event['text']
                    assert 0 <= event.pop('age') < 60000
                add(path,[n,event])
        else:
            add(path,dict.fromkeys(body,"redacted") if path in ("/enter","/hello","/prove") else body)
    for channel in ['alpha','bravo']:
        for event in raw[channel]:
            op = event.get('op',{})
            poll = 'Desktop' in event or op in ('List','ListAbout') or 'Read' in op
            if 'Command' in op:
                command = op['Command']
                key = command.pop('id')
                if key:
                    request = ids[key]
                    if request['op']=='choose': request = {'text':None,**request}
                    assert request == command['command']
                poll = sampled(command['command'])
            if 'Submit' in op:
                submit = op['Submit']
                assert sent[submit.pop('id')] == submit['text']
            add(channel,event,poll)
    return ordered+sorted(polls)+sorted(files)


def compare(before,after):
    def read(path):
        return traffic(json.loads((path/'raw.json').read_text()))
    expected, actual = read(before), read(after)
    changed = []
    for name in {p.name for root in (before,after) for p in root.iterdir()} - {'raw.json'}:
        if not all((root/name).is_file() for root in (before,after)) or (before/name).read_bytes() != (after/name).read_bytes():
            changed.append(name)
    if expected != actual:
        from difflib import unified_diff
        print('\n'.join(unified_diff(expected,actual,n=1))[:1600])
        changed.append('traffic')
    if changed: raise SystemExit('Changed: '+', '.join(sorted(changed)))
    print('Equal: 39 screenshots and views, picture, settings, page and owner requests')


if __name__ == '__main__':
    compare(*map(Path,sys.argv[1:]))
