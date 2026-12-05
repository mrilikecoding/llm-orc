# Candidate architectures for the serve

Status: input for the architecture bench, 2026-12-04. Nothing here is
decided beyond "build the first candidate and run it". The reading of
the literature is a research subagent's, from sources it opened; most
are preprints on issue fixing (SWE-bench), not chat-style edit asks.

## Why

On the edit battery the serve is right on 7 or 8 asks of 15, the same
models bare in the client on 5 and 6 with 6 to 8 wrong ships, and
hosted models on 15. The serve passes the one kind of ask its pipeline
was built for (an edit inside one Python file) and has no route for the
others. A free tool loop covers every kind and is unreliable at this
model size; a fixed pipeline is reliable and covers only what it was
written to express. So each candidate is judged first on which kinds
of ask it can express, then on how well.

## What the literature says at small model sizes

- Decomposed pipelines beat free tool loops below about 32B unless the
  model was trained for agent work. Three 14B specialists (localizer,
  patcher, test writer) reach 46% on SWE-bench Verified (Co-PatcheR);
  a 14B in a free loop gets 4% untuned and 16% after fine-tuning on
  trajectories (SWE-Gym); an agent-trained 24B reaches 54% in the same
  loop (Devstral-Small's model card).
- Why small models fail in a free loop, measured at 7B and 14B
  (SWE-Gym): the same action repeated three times in a third or more of
  runs, and no edit at all in about 45%. The bare 8B arm here showed
  the first (20 and 23 edits of one file).
- Many candidates with an execution verifier keep scaling; voting
  without one plateaus. Reflection without external feedback does not
  self-correct.
- Constrain the form of an action, not the code inside it: strict
  output formats degrade reasoning, and code returned inside JSON
  scores worse than code in a fenced block (Aider's measurements).
- Edit formats: small open models gain little from any diff format;
  whole-file output, or a sketch merged by an apply model, avoids
  parsing the model's prose.
- Case memory (retrieving past solved cases) and searching over agent
  designs have results only with large models.

## Candidates

| | shape | classical method | status |
|---|---|---|---|
| A | the seat model bare in the client's own tool loop | production system, means-ends | measured: 8B 5 of 15, 14B 6 of 15 |
| B | the current serve: rules route, then generate and test | rule router plus generate and test | measured: 7, 7, 7, 8 of 15 |
| C | a seat names the files; a seat returns a closed form (files to change, or "nothing to change"); one call per file returns the whole file; the set is overlaid and tested; all files written at once | problem reduction plus generate and test | built as `spikes/arch_bench/files_seat/` on `spike/arch-bench-files-seat`, not yet run |
| D | a planner emits steps of closed kinds (read, edit a file, run, answer) and each step is dispatched by its kind | means-ends planning | not built |
| E | a next-action function: one grammar-limited action per client turn against a compact state object, with guards for repeats and empty edits | production system with guards | not built |
| F | specialist models in C's seats, plus an apply model | specialists per stage | not built; a seat swap, not a shape |

Case memory layers onto C or D. A router over shapes comes after two
shapes have been measured by kind of ask.

The research pass's stopping rule for the current pipeline: stop
investing if the bare model reaches 7 of 15 (it reached 6, with six
wrong ships, so the gate is earning its place) or if C reaches 11.

## Beyond coding

For research and search the parts map over: locate becomes retrieve
and rerank, edit becomes synthesize, verify becomes a grounding or
citation check; D maps onto plan, search, expand, synthesize; C's
fan-out and vote is the shape of query expansion. A candidate is worth
more if the same parts serve the search session's research map.

## The classical structures behind the candidates

From the practitioner's question, what the 1990s would have done with
a language model: the control structures existed and the knowledge was
the bottleneck. Blackboard systems (knowledge sources posting to a
shared structure under a scheduler); generic tasks and task-method
decomposition (a task is solved by a method that breaks into subtasks:
the ancestor of an ensemble that builds ensembles); heuristic
classification (abstract, match, refine: where a seat filling a closed
form fits); case-based reasoning (retrieve, reuse, revise, retain);
impasse-driven subgoaling with the result cached as a rule (the
roadmap's "behavior migrates downward"). In each, control stays
explicit and the model's judgment sits in bounded seats with typed
outputs.

## Sources the research pass opened

- Agentless (preprint): https://arxiv.org/abs/2407.01489
- SWE-Gym (preprint): https://arxiv.org/abs/2412.21139
- CodeAct (ICML 2024): https://arxiv.org/abs/2402.01030
- R2E-Gym (preprint): https://arxiv.org/abs/2504.07164
- Co-PatcheR (preprint): https://arxiv.org/abs/2505.18955
- Kimi-Dev (preprint): https://arxiv.org/abs/2509.23045
- SweRank (ICLR 2026): https://arxiv.org/abs/2505.07849
- LLMs Cannot Self-Correct Reasoning Yet (ICLR 2024): https://arxiv.org/abs/2310.01798
- Agent Workflow Memory (preprint): https://arxiv.org/abs/2409.07429
- SWE-Exp (preprint): https://arxiv.org/abs/2507.23361
- Plan-and-Act (ICML 2025): https://arxiv.org/abs/2503.09572
- AgentSquare (preprint): https://arxiv.org/abs/2410.06153
- Small LLMs Are Weak Tool Learners (preprint): https://arxiv.org/abs/2401.07324
- TinyAgent (EMNLP 2024 demo): https://arxiv.org/abs/2409.00608
- Let Me Speak Freely (preprint): https://arxiv.org/abs/2408.02442
- Diff-XYZ (preprint): https://arxiv.org/abs/2510.12487
- Aider on edit formats, architect mode, code in JSON, the repo map:
  https://aider.chat/docs/more/edit-formats.html ,
  https://aider.chat/2024/09/26/architect.html ,
  https://aider.chat/2024/08/14/code-in-json.html ,
  https://aider.chat/docs/repomap.html
- Model cards: https://huggingface.co/mistralai/Devstral-Small-2507 ,
  https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct ,
  https://huggingface.co/Kortix/FastApply-7B-v1.0 (accuracy unverified)

Earlier passes this week (2026-12-02), also from subagents: sampling
through an execution verifier scales (https://arxiv.org/abs/2407.21787);
self-repair gains are small (https://arxiv.org/abs/2306.09896); models
err more with their own earlier errors in context
(https://arxiv.org/abs/2509.09677); sampling one strong model beats
mixing models when aggregating answers
(https://arxiv.org/abs/2502.00674); a typed "decision model" read from
option logits (https://arxiv.org/abs/2611.32368, tested only at about
27B).
