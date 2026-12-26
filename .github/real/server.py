# A llama.cpp server with a scripted answer. Keeps each request in the file it is given.
import http.server, json, sys, time
log = open(sys.argv[1], "a")
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers()
        self.wfile.write(b'{"object":"list","data":[{"id":"fake","object":"model"}]}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        text = lambda m: m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
        users = [text(m) for m in body.get("messages", []) if m["role"] == "user"]
        system = [text(m) for m in body.get("messages", []) if m["role"] in ("system", "developer")]
        last = " / ".join(users[-3:])
        print(json.dumps({"path": self.path, "last": last[-900:], "is33": "agent 33" in " ".join(system) or "orchestrator" in " ".join(system)}), file=log, flush=True)
        answer = "\n".join(f"- row {n} of the long one" for n in range(1, 91)) if "long" in users[-1] else "All fine, says 33: the note is read."
        self.send_response(200); self.send_header("content-type", "text/event-stream"); self.end_headers()
        def send(d): self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n"); self.wfile.flush()
        base = {"id": "a", "object": "chat.completion.chunk", "model": "fake"}
        for part in [answer[i:i + 40] for i in range(0, len(answer), 40)]:
            send({**base, "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}]}); time.sleep(0.02)
        send({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 9, "total_tokens": 18}})
        self.wfile.write(b"data: [DONE]\n\n")
http.server.ThreadingHTTPServer(("127.0.0.1", 8080), H).serve_forever()
