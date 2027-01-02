"""A loopback-only scripted Ollama endpoint for the packaged nodes trial."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time

# Use a catalog entry for the wire, not an installed model.
MODEL = 'qwen3'


class Trial(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({'models': [{'model': MODEL, 'name': MODEL}]})

    def do_POST(self):
        size = int(self.headers.get('Content-Length', '0'))
        if not 0 < size <= 8 * 1024 * 1024:
            return self.send_error(413)
        request = json.loads(self.rfile.read(size))
        if self.path.startswith('/api/show'):
            return self.reply({'capabilities': ['completion', 'tools'],
                               'model_info': {'general.context_length': 131072}})
        if not self.path.endswith('/chat/completions'):
            return self.send_error(404)
        stream = request.get('stream', False)
        started = time.monotonic()
        if stream:
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
        lines = []
        for second in range(0, 61, 3):
            time.sleep(max(0, started + second - time.monotonic()))
            line = f'Still working, {second} of 60.\n\n'
            if second == 0:
                line = 'Nodes trial: starting one minute of scripted work.\n\n'
            if second == 60:
                line = 'Finished, 60 of 60.'
            lines.append(line)
            if not stream and second < 60:
                continue
            message = {'content': line if stream else ''.join(lines)}
            if second == 0 or not stream:
                message['role'] = 'assistant'
            choice = {'index': 0, 'delta' if stream else 'message': message,
                      'finish_reason': 'stop' if second == 60 else None}
            body = {'id': 'trial', 'created': 0, 'model': MODEL, 'choices': [choice],
                    'object': 'chat.completion.chunk' if stream else 'chat.completion'}
            if second == 60:
                body['usage'] = {'prompt_tokens': 10, 'completion_tokens': 200, 'total_tokens': 210}
            if not stream:
                return self.reply(body)
            try:
                self.wfile.write(f'data: {json.dumps(body)}\n\n'.encode())
            except (BrokenPipeError, ConnectionResetError):
                return
        self.wfile.write(b'data: [DONE]\n\n')
