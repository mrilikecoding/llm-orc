"""Rebuild the spike's refused-write exchange (turn-2.jsonl) as the
chat-completions request Pi sent on the write continuation."""
import json, sys
src = sys.argv[1]
msgs = []
for l in open(src):
    e = json.loads(l)
    if e.get("type") != "message_end":
        continue
    m = e["message"]
    if m["role"] == "user":
        msgs.append({"role": "user", "content": m["content"][0]["text"]})
    elif m["role"] == "assistant":
        calls = [c for c in m["content"] if c.get("type") == "toolCall"]
        if calls:
            msgs.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {
                    "name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for c in calls]})
    elif m["role"] == "toolResult":
        msgs.append({"role": "tool", "tool_call_id": m["toolCallId"],
                     "content": m["content"][0]["text"]})
def tool(name, props):
    return {"type": "function", "function": {"name": name, "description": name,
            "parameters": {"type": "object", "properties": props}}}
s = {"type": "string"}
print(json.dumps({"model": "agentic-tier-cheap-general", "stream": False,
    "messages": msgs,
    "tools": [tool("read", {"path": s}), tool("bash", {"command": s}),
              tool("edit", {"path": s}), tool("write", {"path": s, "content": s}),
              tool("glob", {"pattern": s, "path": s})]}))
