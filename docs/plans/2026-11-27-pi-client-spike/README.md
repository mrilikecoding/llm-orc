# Pi as the serve's client: a spike (2026-11-27)

Question: the serve is developed and measured behind OpenCode. What
happens when a different harness is the client? Pi 0.85.1 ships four
tools (read, bash, edit, write) and takes more through extensions.

Setup: a local-seats serve (`benchmarks/agentic_serving/
serve_local_seats.sh`, v0.25.5 engine), the ladder's seeded fixture, the
ladder's first prompt ("write a function that adds a todo item to a list
in todo.py"), and Pi in print mode with a throwaway config (`models.json`
here) and no extensions, skills or context files:

```sh
PI_CODING_AGENT_DIR=<dir with models.json> PI_OFFLINE=1 \
  pi -p --mode json --provider llm-orc-local \
  --model agentic-tier-cheap-general --no-extensions --no-skills \
  --no-prompt-templates --no-context-files "<prompt>"
```

One turn each. A wiring check, not a measurement.

| Run | What the serve asked for | What Pi did | The serve's reply | Workspace |
|---|---|---|---|---|
| `turn-1.jsonl`, plain Pi | `glob {"pattern": "**/*py*"}` | "Tool glob not found" | "Another round needed: tests did not pass" | nothing written |
| `turn-2.jsonl`, Pi with `serve-tools.ts` (registers `glob`) | `glob`, then `write {"filePath": "todo.py", "content": ...}` | glob listed the four seed files; write refused: `path: must have required properties path` | "Wrote todo.py." | nothing written |

## What it shows

1. **Discovery needs tools Pi does not ship.** The serve picks a tool
   name from the client's advertised list and falls back to its default
   when none matches, so it called a `glob` Pi does not have. A 25-line
   extension that registers `glob` was enough for that step.
2. **The serve sends OpenCode's argument names.** It writes with
   `filePath`; Pi's `write` takes `path`. The serve reads tool NAMES from
   the client's advertised list but not the argument schema that comes
   with them.
3. **The serve reported a write that did not happen.** In run 2 the
   client refused the write and the serve answered "Wrote todo.py.".
   `_write_continuation_ack` (serving_ensemble_caller.py) acks from the
   tool call the serve emitted and checks the result only on a fix-led
   turn. This is not specific to Pi: any client whose write fails gets
   the same claim. OpenCode's write did not fail in the recorded
   batteries, so they never exercised it.
4. Not reached here: the result formats. The serve parses OpenCode's
   exact text for capped reads and truncated listings in about two dozen
   places.

Pi's extension API has `registerTool`, and `tool_call` and `tool_result`
hooks that can block a call or rewrite a result, so a client-side
adapter is possible there in a way it is not with OpenCode.
