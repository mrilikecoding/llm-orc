"""A stub chat-completions server for one question: does the client apply
several write tool calls from ONE assistant message, and what does it send
back? First call: three writes in one message. Later calls: plain text."""
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

LOG = open(sys.argv[1], "a")
WRITES = [
    ("call_w1", {"filePath": "a.py", "content": "A = 1\n"}),
    ("call_w2", {"filePath": "pkg/b.py", "content": "B = 2\n"}),
    ("call_w3", {"filePath": "calc.py", "content": "# overwritten\nC = 3\n"}),
]

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps({"status": "healthy", "data": [{"id": "agentic", "object": "model"}]}).encode()
        self.send_response(200); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        LOG.write(json.dumps({"messages": req.get("messages"), "stream": req.get("stream"),
                              "tools": [t["function"]["name"] for t in req.get("tools", [])]}) + "\n"); LOG.flush()
        has_tool = any(m.get("role") == "tool" for m in req["messages"])
        base = {"id": "chatcmpl-stub", "object": "chat.completion.chunk", "created": int(time.time()), "model": req.get("model", "agentic")}
        chunks = []
        if not has_tool:
            calls = [{"index": i, "id": cid, "type": "function", "function": {"name": "write", "arguments": json.dumps(args)}} for i, (cid, args) in enumerate(WRITES)]
            chunks.append({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": None, "tool_calls": calls}, "finish_reason": None}]})
            chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
        else:
            chunks.append({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Done."}, "finish_reason": None}]})
            chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        self.send_response(200); self.send_header("content-type", "text/event-stream"); self.end_headers()
        for c in chunks:
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()

HTTPServer(("127.0.0.1", 8765), H).serve_forever()
