"""Stub chat-completions server for one question: when the server stays
silent past the client's chunk timeout (300 s in OpenCode 1.18.31), does a
keep-alive on the stream stop the client from aborting?

argv: <log> <mode> <silence_s>
  mode none     : nothing is sent until the answer
  mode comment  : an SSE comment line (": keepalive") every 20 s
  mode delta    : an empty-content delta chunk every 20 s
Then one text answer. Every request and every disconnect is logged."""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG, MODE, SILENCE = open(sys.argv[1], "a"), sys.argv[2], float(sys.argv[3])
def log(**kw):
    LOG.write(json.dumps({"at": round(time.time(), 1), **kw}) + "\n"); LOG.flush()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps({"status": "healthy"}).encode()
        self.send_response(200); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        last = req["messages"][-1]
        text = last.get("content") if isinstance(last.get("content"), str) else json.dumps(last.get("content"))
        slow = "SLOWTURN" in (text or "")
        log(event="request", slow=slow, n_messages=len(req["messages"]))
        base = {"id": "chatcmpl-stub", "object": "chat.completion.chunk", "created": int(time.time()), "model": req.get("model", "agentic")}
        self.send_response(200); self.send_header("content-type", "text/event-stream"); self.end_headers()
        try:
            if slow:
                start = time.time()
                while time.time() - start < SILENCE:
                    time.sleep(20)
                    if MODE == "comment":
                        self.wfile.write(b": keepalive\n\n"); self.wfile.flush()
                    elif MODE == "delta":
                        c = {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(c)}\n\n".encode()); self.wfile.flush()
            answer = "Answered after the wait." if slow else "ok"
            for c in ({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": answer}, "finish_reason": None}]},
                      {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}):
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
            log(event="answered", slow=slow)
        except (BrokenPipeError, ConnectionResetError) as e:
            log(event="client_gone", slow=slow, error=type(e).__name__)

ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
