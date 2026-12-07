# Candidate architectures for the serve

Status: input for the architecture bench (#210), first written
2026-12-04, extended 2026-12-07 with two further readings. It is a
source for ensemble cards, not a plan: a candidate goes on the bench
only with a card (library repository, `serving/README.md`). The
readings are research subagents'. The first opened its sources; the
later two mostly read pages through a summarizing fetch tool, and
several only as abstracts, so re-read a paper before leaning on a
number from it. Most sources are preprints.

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
| C | a seat names the files; a seat returns a closed form (files to change, or "nothing to change"); one call per file returns the whole file; the set is overlaid and tested; all files written at once | problem reduction plus generate and test | run: 12 to 14 of 15 on seed A, 0 of 8 on seed B; card in the library at `serving/files-seat/CARD.md` |
| D | a planner emits steps of closed kinds (read, edit a file, run, answer) and each step is dispatched by its kind | means-ends planning | not built |
| E | a next-action function: one grammar-limited action per client turn against a compact state object, with guards for repeats and empty edits | production system with guards | not built |
| F | specialist models in C's seats, plus an apply model | specialists per stage | not built; a seat swap, not a shape |

Case memory layers onto C or D. A router over shapes comes after two
shapes have been measured by kind of ask.

The research pass's stopping rule for the current pipeline: stop
investing if the bare model reaches 7 of 15 (it reached 6, with six
wrong ships, so the gate is earning its place) or if C reaches 11.

## Further candidates from the later readings

Each names its source and what that source would lead one to expect.
None is built. "Small-model evidence" says whether anyone has shown it
at or under about 30B.

| | shape | source | what to expect, and cautions | small-model evidence |
|---|---|---|---|---|
| G | staged localization with no agent loop: files from a tree, then elements from a skeleton (signatures only), then edit locations from full code; repair with a few lines of context; choose among several samples by tests | Agentless; LocAgent; SWE-Adept | the skeleton beat full files at choosing elements (58.3 against 53.7) at a seventh of the cost; skipping the middle level hurt (50.7 to 47.0); voting alone chose worse than voting plus tests | fine-tuned 7B and 32B localizers match a frontier model at localization (LocAgent); prompted small models untested |
| H | evidence on request, in bounded rounds: a seat asks for lookups from a closed set (search by name, traverse callers or imports, fetch an entity), code answers, a cap ends it | AutoCodeRover; LocAgent's tool ablation | search by name is the lookup that matters most (removing it took a 7B localizer from 88 to 69); graph traversal adds a few points; agents tend to fetch too much and then not use it (ContextBench) | LocAgent, with trained models |
| I | decompose only on failure: an executor tries the step; a planner splits it only when a check fails; a depth cap | ADaPT; ReCAP | gains on long tasks; ReCAP used depth about 3.4 and failed when capped at 2 or 3, cost about three times a flat loop, and gained nothing where there was no check (fact verification); nothing validates a decomposition | ReCAP held its gain at 32B |
| J | plan first, with placeholders for evidence: a planner writes the whole plan, workers fetch, a solver composes; or the next location to edit comes from a dependency and may-impact analysis in code | ReWOO; LLMCompiler; CodePlan | large token savings; a plan written before any result cannot react to one; CodePlan built 5 of 6 repositories where no-plan baselines built none | none seen |
| K | an escalation cascade: the small model plans and answers; when its own samples disagree or a check fails, a larger model writes the plan and the small one executes again; only then does the larger model do the work | COPE | on math, 74.4 at 60% of the large model's cost; "the large model plans once and the small one executes" alone scored 56.8, so a plan-only split needs the escalation | 2.4B with a small hosted model, math only |
| L | a blackboard: an orchestrator that reasons, sub-agents that act, and a structured shared record only the orchestrator reads | "Can Small Agents Collaborate to Beat a Single LLM?" (2601.11327); the classical blackboard | an 8B orchestrator with 1.7B sub-agents matched a 32B single agent on a general benchmark (23.0 against 23.0, a low level); the planner limits it, not the sub-agents; removing the structured record cost 8 to 18 points | yes, all Qwen3 1.7B to 32B; no frontier comparison |
| M | a library of verified procedures that grows: a procedure is stored only after a check passes, few are retrieved at a time, and an edit to the library is kept only if a validation score does not drop | Voyager; Agent Workflow Memory; Zhu and Simmons; Procedural Graphs | procedures a model writes for itself do not help it (SkillsBench: minus 1.3 points) while two or three focused curated ones do (plus 18.6) and long ones hurt; a stored rule can impose behavior nobody wanted | almost all with frontier models as both writer and reader; a weaker writer collapsed (Voyager) |
| N | many candidates from small models through a hard checker, with corrective feedback | LLM-Modulo; STARS; the 2026-12-02 pass on sampling through an execution verifier | sampling alone is worthless without the filter (STARS: the search tree did nothing, analysis and repair did the work); where there is no sound checker there is no guarantee, and self-critique does not reliably help | one workshop result with small commercial models and the benchmark's own checker |

### Findings that cut across candidates

- **Where the small-model evidence sits.** A frontier model rewriting
  a small model's harness took a 26B model from 31% to 80% and an 8B
  only from 9.5% to 25% (2607.08938). "Add context" was the fix 86% of
  the time, sub-agents never were, and no harness carried over to
  another small model. Positive results cluster at 26B to 32B.
- **Choosing among listed procedures.** With descriptions in context,
  models at or under 4B fail to choose and a 12B gains nothing; at 30B
  and above the choice is stable to 100 entries (2602.16653). Small
  models trained for tool selection beat a large prompted one and
  carry over to unseen tool sets (2610.31483).
- **The planner matters more than the executor.** A plan helps every
  model, and a bad or conflicting plan can be worse than none (From
  Plan to Action, ASE 2026). An earlier version of this note also
  cited 2601.11327 for sub-agents of three sizes scoring the same; the
  paper has no such comparison (see the correction below).
- **Small contexts.** Successful agent runs stay under about 20k
  tokens; one long context lost accuracy as it grew, 39 to 31 from
  100K to 1M (2505.08120, 2602.16069). A staged scaffold tuned for one
  model dropped to 11% on another: scaffolds are model-specific.
- **Checks.** Every mechanism above that works has an executable or
  programmatic check inside it. Without one the papers offer soft
  critics and say they guarantee nothing.
- **Not found.** A composed small-model system compared with a
  frontier model in a harness over many turns of repository work; a
  small model choosing evidence for a larger planner; procedures
  written by a large model and executed by a dense 8B to 14B model on
  held-out tasks.

### Memory and long-horizon options

Plexus is a viable store for what should persist (a map of a
repository or a research topic, a session record): llm-orc issue #127.
Pi Durable, a checkpointing harness on the client side, is a possible
strategy for runs that must survive a restart or wait on other work:
#126. The agent-memory literature offers a vocabulary (working,
episodic, semantic, procedural: CoALA, and a 2026 survey) and little
evidence at small model sizes.

### Corrections from re-reading (2026-12-07)

Four sources were opened again before cards were written.
- **L does not stand as written.** 2601.11327 ("Can Small Agent
  Collaboration Beat a Single Big LLM?") re-roles one model as three
  tool agents (search, code sandbox, mind map) on a general question
  benchmark, with models of 4B to 32B. It has no orchestrator and
  sub-agent split, no 1.7B model, no "23.0 against 23.0" and no
  ablation of a shared record. Its finding is that tools let a 4B
  model beat a 32B one without tools (18.2 against 12.7). L has no
  source until another is found.
- **K.** COPE's "56.8 for plan once, execute small" is not in the
  paper. The paper also reports code (MBPP: 62.2 against 57.6 for the
  large model alone), so K is not math only.
- **G and H.** The figures in the table held (Agentless's
  localization and selection ablations; LocAgent's tool ablation, on
  a fine-tuned 7B). The tables were read through a summarizing
  reader.
- **I.** ADaPT's executor judges its own success, its only open model
  is a 70B, and it has no coding task.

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

Later readings (2026-12-05 and 2026-12-06). Opened as page summaries
unless marked; "abstract" means only the abstract was read.
- Agentless (preprint): https://arxiv.org/abs/2407.01489
- CodePlan (abstract): https://arxiv.org/abs/2309.12499
- AutoCodeRover (ISSTA 2024): https://arxiv.org/abs/2404.05427
- LocAgent (preprint): https://arxiv.org/abs/2503.09089
- SWE-Adept (preprint): https://arxiv.org/abs/2603.01327
- ReWOO (abstract): https://arxiv.org/abs/2305.18323
- LLMCompiler (ICML 2024, abstract): https://arxiv.org/abs/2312.04511
- ADaPT (NAACL 2024 Findings, abstract): https://arxiv.org/abs/2311.05772
- ReCAP (NeurIPS 2025): https://arxiv.org/abs/2510.23822
- COPE (preprint): https://arxiv.org/abs/2506.11578
- Putting It All into Context (preprint): https://arxiv.org/abs/2505.08120
- Limits of long-context reasoning in bug fixing (workshop): https://arxiv.org/abs/2602.16069
- ContextBench (preprint): https://arxiv.org/abs/2602.05892
- Can Small Agents Collaborate to Beat a Single LLM? (preprint): https://arxiv.org/abs/2601.11327
- Better Harnesses, Smaller Models (preprint): https://arxiv.org/abs/2607.08938
- Agent Skill Framework, small to medium models (preprint): https://arxiv.org/abs/2602.16653
- Training small models for transferable tool selection (preprint): https://arxiv.org/abs/2610.31483
- SkillsBench (preprint): https://arxiv.org/abs/2602.12670
- From Plan to Action (ASE 2026): https://arxiv.org/abs/2604.12147
- Voyager: https://arxiv.org/abs/2305.16291
- Bootstrapping Cognitive Agents with a Large Language Model (AAAI 2024, read in full): https://arxiv.org/abs/2403.00810
- STARS, knowledge extraction for task learning (AAAI 2024): https://arxiv.org/abs/2306.06770
- Procedural Graphs (preprint): https://arxiv.org/abs/2609.09153
- LLM-Modulo (position): https://arxiv.org/abs/2402.01817
- Cognitive Architectures for Language Agents (not opened): https://arxiv.org/abs/2309.02427
- Query and harness optimizers, abstracts only: DSPy https://arxiv.org/abs/2310.03714 ,
  MIPRO https://arxiv.org/abs/2406.11695 , GEPA https://arxiv.org/abs/2507.19457
- Aider's repository map (documentation): https://aider.chat/docs/repomap.html
