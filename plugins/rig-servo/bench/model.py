"""A scripted model: an OpenAI-compatible server for rig's llama.cpp provider.

What the last user message says decides the answer:
  "record N"         N steps of text and a `read` call, then a closing text
  "stream N RATE"    N words, RATE a second
  anything else      one short sentence
Each stream's start and end are appended to LOG with CLOCK_MONOTONIC times,
which the benchmark shares.

Usage: model.py PORT LOG
"""
import http.server
import json
import sys
import time

WORDS = ("The parser keeps a stack of open blocks and closes them when the indent falls. "
         "Each `token` carries its span, so an error can point at **the exact column**. ").split()
PARAGRAPH = """Step {n}: the scheduler wakes when a call settles, and `poll_ready` runs once per frame.

- the queue holds **{n}** entries
- each entry owns its task handle

```rust
fn step_{n}(queue: &mut Vec<Task>) -> Option<Task> {{
    let at = queue.iter().position(|task| task.ready())?;
    Some(queue.swap_remove(at))
}}
```
"""


def text_of(message):
    content = message.get("content") or ""
    return content if isinstance(content, str) else "\n".join(part.get("text", "") for part in content)


class Model(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def note(self, **what):
        with open(LOG, "a") as log:
            log.write(json.dumps({"at": time.monotonic(), **what}) + "\n")

    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": "LLaMA_CPP", "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def chunk(self, data):
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def event(self, delta, finish=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        event = {"id": "bench", "object": "chat.completion.chunk", "created": 0, "model": "LLaMA_CPP", "choices": [choice]}
        self.chunk(f"data: {json.dumps(event)}\n\n".encode())

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        messages = request["messages"]
        at = max(i for i, message in enumerate(messages) if message["role"] == "user")
        asked = text_of(messages[at]).split()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        self.event({"role": "assistant", "content": None})
        finish = "stop"
        try:
            if asked[:1] == ["record"]:
                done = sum(message["role"] == "tool" for message in messages[at:])
                before = sum(message["role"] == "tool" for message in messages)
                self.event({"content": PARAGRAPH.format(n=before)})
                if done < int(asked[1]):
                    call = {"index": 0, "id": f"call{before}", "type": "function",
                            "function": {"name": "read", "arguments": json.dumps({"path": "sample.rs"})}}
                    self.event({"tool_calls": [call]})
                    finish = "tool_calls"
            elif asked[:1] == ["stream"]:
                count, rate = int(asked[1]), float(asked[2])
                began = time.monotonic()
                self.note(event="start", count=count)
                for i in range(count):
                    late = began + i / rate - time.monotonic()
                    if late > 0:
                        time.sleep(late)
                    end = "\n\n" if i % 60 == 59 else " "
                    self.event({"content": WORDS[i % len(WORDS)] + end})
                self.note(event="end", count=count)
            else:
                self.event({"content": "A short answer."})
            self.event({}, finish)
            self.chunk(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            self.note(event="cut")


PORT, LOG = int(sys.argv[1]), sys.argv[2]
if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Model).serve_forever()
