"""Loopback model with a shell call held until its working directory is released."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

requests=[]
models=[]
offers={}
writes={}
desktops={}
pauses={}
COMMAND='pwd >> began; while ! test -f release; do sleep .1; done; echo done >> effects; echo finished'


class Model(BaseHTTPRequestHandler):
    def do_GET(self):
        self.respond({'models': [{'name': name, 'model': name} for name in ('qwen3', 'qwen3-coder')]})

    def respond(self, body, stream=False):
        data = json.dumps(body)
        if stream:
            data = f'data: {data}\n\ndata: [DONE]\n\n'
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if stream else 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data.encode())

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path.startswith('/api/show'):
            return self.respond({'capabilities': ['completion', 'tools'],
                                 'model_info': {'general.context_length': 131072}})
        messages = req['messages']
        def text_of(content):
            if isinstance(content, str):
                return content
            return ' '.join(item.get('text', '') for item in content)
        turns = [text_of(m['content']) for m in messages if m['role'] == 'user']
        print('model turns:', turns)
        requests.append(turns)
        if turns[-1] in pauses:
            pauses[turns[-1]].wait(90)
            return
        models.append(req['model'])
        offers[turns[-1]] = {t['function']['name'] for t in req.get('tools', [])}
        finish = 'stop'
        message = {'role': 'assistant', 'content': 'Answered ' + turns[-1]}
        tool = None
        if turns[-1].endswith('PleaseHelp'):
            # A helper that runs the held command.
            tool = ('task', {'description': 'reads the roof plan', 'prompt': 'PleaseRun this'})
        elif 'PleaseRun' in turns[-1]:
            tool = ('shell', {'command':COMMAND})
        elif turns[-1] in desktops:
            tool = ('virtual_desktop',desktops[turns[-1]])
        elif turns[-1] in writes:
            tool = ('write',writes[turns[-1]])
        if tool and messages[-1]['role']=='user':
            function = {'name': tool[0], 'arguments': json.dumps(tool[1])}
            call = {'index': 0, 'id': 'one', 'type': 'function', 'function': function}
            message = {'role': 'assistant', 'content': None, 'tool_calls': [call]}
            finish = 'tool_calls'
        stream = req.get('stream', False)
        key = 'delta' if stream else 'message'
        choice = {'index': 0, key: message, 'finish_reason': finish}
        usage = {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}
        self.respond({'id': 'c', 'object': 'chat.completion.chunk' if stream else 'chat.completion',
                      'created': 0, 'model': 'qwen3', 'choices': [choice], 'usage': usage}, stream)


def serve():
    server=ThreadingHTTPServer(('127.0.0.1',11434),Model)
    threading.Thread(target=server.serve_forever,daemon=True).start()
