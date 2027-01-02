"""Scripted model for the paired trial. User text never becomes a shell command or a path."""
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parent
PAGE = ROOT/'home/node/page'
UI = ROOT/'source/crates/rig-cli/web/ui'
STAMP = 'echo started >> starts; sleep 30; echo stamped >> stamps; echo stamp-complete'


class Trial(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, value, stream=False):
        data = json.dumps(value)
        if stream:
            data = f'data: {data}\n\ndata: [DONE]\n\n'
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if stream else 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data.encode())

    def do_GET(self):
        self.reply({'models':[{'name':'qwen3','model':'qwen3'}]})

    def do_POST(self):
        size = int(self.headers.get('Content-Length','0'))
        if not 0 < size <= 8*1024*1024:
            return self.send_error(413)
        req = json.loads(self.rfile.read(size))
        if self.path.startswith('/api/show'):
            return self.reply({'capabilities':['completion','tools'],
                               'model_info':{'general.context_length':131072}})
        if not self.path.endswith('/chat/completions'):
            return self.send_error(404)
        messages = req['messages']
        def text(content):
            if isinstance(content,str):
                return content
            return ' '.join(item.get('text','') for item in content)
        turns = [text(m['content']) for m in messages if m['role']=='user']
        prompt = turns[-1].strip().splitlines()[-1].casefold().rstrip('.!?')
        offers = {tool['function']['name'] for tool in req.get('tools',[])}
        answer = f'Turn {len(turns)}: {turns[-1]}'
        tool = None
        if (ROOT/'role').read_text().strip()=='ink':
            said=turns[-1].strip()
            answer='I heard: '+said
            if said.casefold().startswith('take a note ') and 'write' in offers:
                if messages[-1]['role']=='user':
                    path=ROOT/'work/notes'/f'{uuid.uuid4().hex}.txt'
                    tool=('write',{'path':str(path),'content':said[len('take a note '):]+'\n'})
                else:
                    answer='Check the trial notes folder. '+answer
        elif prompt == 'stamp':
            if 'shell' not in offers:
                answer = 'No shell on this machine.'
            elif messages[-1]['role']=='user':
                tool = ('shell', {'command':STAMP})
            else:
                answer = 'Stamp complete.' if 'stamp-complete' in str(messages[-1]) else 'Stamp failed.'
        elif prompt in ('blue panel','broken panel') and (ROOT/'role').read_text().strip()=='laptop':
            if messages[-1]['role']=='user':
                if prompt == 'blue panel':
                    name = 'style.css'
                    content = (UI/name).read_text()+'\n#agents { background: #164b9a !important; }\n'
                else:
                    name = 'app.js'
                    content = 'throw new Error("broken trial panel")\n'
                tool = ('write', {'path':str(PAGE/name),'content':content})
            else:
                answer = 'Check the page rehearsal.'
        stream = req.get('stream',False)
        message = {'role':'assistant','content':answer}
        if tool:
            function = {'name':tool[0], 'arguments':json.dumps(tool[1])}
            call = {'id':uuid.uuid4().hex,'index':0,'type':'function','function':function}
            message = {'role':'assistant','content':None,'tool_calls':[call]}
        choice = {'index':0,'delta' if stream else 'message':message,
                  'finish_reason':'tool_calls' if tool else 'stop'}
        self.reply({'id':'trial','created':0,'model':'qwen3','choices':[choice],
                    'object':'chat.completion.chunk' if stream else 'chat.completion',
                    'usage':{'prompt_tokens':10,'completion_tokens':5,'total_tokens':15}},stream)
