# Serving roadmap: State block of 2026-12-07 (seat probes), frozen

Provenance only. This block describes probes that were run as scripts
beside the engine, not as ensembles through the serve. Its numbers are
facts about models in seats; it is not the plan and does not set
direction. See `docs/serving-roadmap.md` §State.

## State (2026-12-07 handoff)

**Ranked index:** the GitHub project "llm-orc kanban"
(https://github.com/users/mrilikecoding/projects/2). THIS DOCUMENT
GOVERNS; the board is its index. Moving a card to Done closes its issue
(a board automation), so a card goes to Done when the work is pushed,
and sits at "In review" while it is merged only locally. Pushing is
gated per push.

**Archives.** The handoff block as it stood before this rewrite
(2026-12-04 to 2026-12-06: the direction change, the edit battery rows
for the serve and the bare models, the files-seat candidates, the
first held-out seed, parked and paused branches, what is on main since
v0.30.0) is frozen verbatim in
`docs/serving-roadmap-archive-2026-12-07.md`. Earlier ones:
`-2026-12-04.md`, `-2026-12-02.md`, `-2026-11-25.md`. Read an archive
when a note or an issue cites a row from it; do not read it on entry.

### HANDOFF: read this first

**State.** Nothing is running; no serve is up. `main` is ahead of
`origin/main` (check `git status -sb`; pushing is the practitioner's
go) and now carries the edit battery's seeds C and D with the
verdict-based scorer, and the fix for the hosted subscription's moved
endpoint. v0.30.0 is released and deployed; no release is cut. The
spike work is on local branches, none pushed (table at the end of this
block). Tables and method for everything below:
`docs/plans/2026-12-06-planner-seat-spikes/README.md`. The run log:
`/Users/Shared/llm-orc-runs/2026-12-05-night-spikes/LOG.md`.

**The goal as the practitioner restated it (2026-12-05).** "I am
thinking bigger than working in a repo. I want an architecture that
composes small models in a way that can handle what a [frontier]-class
model can do. That's the crux and the north star. So without trillions
of parameters and endless compute, we are left with procedure and
memory steering targeted models of varying kinds." He keeps returning
to memory and to "varying levels of abstractions over tasks from meta
to minute". A bad result changes the path, never the target. Hosted
models are open for bootstrapping: "generally my aim is minimize
costs. If there is zero retention and we are using an openweight model
that is acceptable", and an Anthropic model is accepted for
tests. Nothing that trains on requests.

**The routine that came out of the spikes.**

```
request -> prompt (code: a map of the repository)
        -> plan (planner, call 1; may ask for evidence from a menu)
        -> gather (code) -> plan (planner, call 2, only if it asked)
        -> normalize (code) -> fill (worker, one function-sized call each)
        -> splice, repair imports (code)
        -> gate (code: parse, undefined names, the project's tests, one retry)
        -> ship or refuse
```

It ran as scripts over the edit battery with no client and no serve.
It is not in the serve.

**What each seat can do (8B and 14B on the rig).**

| seat | finding |
|---|---|
| the smallest step | Given one function and one instruction, both models write the correct change in 2 to 7 seconds, almost always. Whole-file output of a 460-line module times out at 300 s. |
| memory | A code-built map (symbols, callers, tests) stops the planner inventing names. It does not fix its judgment. |
| choosing a method | From a flat list of 50 methods over eight task families the 14B is right 0.94, the 8B 0.87, in about a second. Two levels (family, then method) are worse (0.87, 0.74). An embedding pre-filter hurts. |
| the planner | No local arm fills it: a free call, a chain of closed questions, the two-call evidence loop and pooling by the gate all end near 3 of 8 asks, with as many wrong ships as right ones. |
| the gate | Of 229 refusals across the plan-execution runs, 4 were of work that would have been correct. Wrong ships come where the project's tests do not cover the change, and from an unneeded change. |

**The planner seat, correct of 24 with the local 8B filling** (one
plan a request, three executions; a planner's seeds differ by up to 8):

| who plans | seed B | seed C | seed D |
|---|---|---|---|
| a frontier agent exploring with tools | 21 | | |
| a mid hosted model, two calls | 18 | 15 (unseen when run) | 15 (replicate) |
| hy4-flash (open weights, $0.07 per million input tokens), two calls | 15 | 18 | |
| hy4-flash, executor rebuilt from a replay of failures | 19 | 20 | 15 |
| a mid hosted model, one call from the map, no source shown | 13 | | |
| the local 8B, same two-call loop | about 3 of 8 asks | | |
| for scale: the smallest hosted model alone | 8 of 8 asks | 8 of 8 asks | |

- An open-weight, zero-retention model at a fraction of a cent a
  request plans as well as the mid hosted model. The planner need not
  be a closed frontier model. It will not run on the rig, and the
  subscription has no model near 30B dense.
- The hybrid gets about six of eight asks on these seeds with almost
  nothing shipped wrong. A small hosted model alone gets eight of
  eight for about the same tokens. Cost does not separate them at
  this task size; quality, privacy and where the work runs do.
- Development seeds overstate: 21 of 24 on the seed the plans were
  developed on was 13 to 15 on an unseen one. All four seeds are now
  seen, and D is a clone of C in wording and code shape.

**Start here.**
1. **A held-out set from a real repository's history (#136, P0).** Every number
   above is on authored seeds that have been seen or cloned. Take
   requests from real issues and the changes that closed them, score
   with the repository's own tests plus a check of the change, and
   run the routine (`spike/executor-v3`, planner hy4-flash) and the
   smallest hosted model alone on it under a protocol written before
   the result. Nothing below should be believed until this exists.
2. **Pooling by agreement (#207).** Five hy4-flash plans cost under a cent
   and one plan is right 64% of the time; pooled by the gate, seed C
   went to 7 of 8 and seed B shipped three wrong. Try: several plans,
   ship only the change independent plans agree on, refuse otherwise.
3. **Local first, hosted on a failed check (#208).** Untested. It is what
   would shrink the hosted share. The local planner is right on the
   two large-module asks every time, so a cheap first pass exists.
4. **The serve (#206).** Decide how the routine enters it: as a serving
   project of its own (the files-seat candidate shows the shape), with
   the planner as a hosted seat on the buy-back ledger (#119) and the
   gate run on the client's whole tree. Validate through the real
   client at the first runnable point.
5. **A second task class (#209).** The search session's research map is
   engaged. There a pool of varied plans beats one good plan (0.2 to
   0.5) because its check is cheap, and its first plan sees only the
   topic string. Three arms are proposed on its scorer (a hosted
   one-call planner, gather first then plan, cluster names by one
   schema call); that session owns the harness.
6. **The composer (#130).** Method choice is within a local model's
   reach; planning inside a method is not. A proposal can now be
   written in those terms: a library of methods, a flat choice among
   them, a planner seat inside each.

**Where each piece lives on the board (updated 2026-12-07).** New cards:
#206 the routine into the serve, #207 pooling by agreement, #208
buying back the planner seat, #209 the research map as a second task
class. Moved: #136 to Ready and P0 (the held-out set), #119 to In
progress and P1 (the ledger now has a measured hosted seat), #122 to
P1 (function-sized edits). Evidence comments went on #84 (gate
numbers), #122, #126, #127 (the repository map as a store), #149
(truncation), #165 (a load-sensitive test), #183 (turn time), and on
#130 and #182.

**Gated or waiting on the practitioner.**
- Pushing main.
- A release (v0.31.0) and the deploy that follows.
- Paid API runs (#167, #141), unchanged. Hosted subagent rows and the
  hosted subscription's open-weight, zero-retention models are
  pre-authorized within reason: state the call count and the bound
  first.
- Whether to keep or delete the spike worktrees below.

**Operations, each paid for this weekend.**
- Check the power source before a long run. A night was lost when the
  laptop, on battery, ran flat half an hour into the queue. A closed
  lid suspends a run whatever `caffeinate` says.
- One model server at a time. The embedding model would not load while
  two chat models were held.
- The hosted subscription's API base moved to `/inference/go`; the old
  path answers 401. The practitioner stores keys himself.
- A hosted planner's output limit must leave room for its reasoning.
  At 8,000 tokens nine of 24 plans were cut and came out empty.
- A subagent asked for several results in one go mislabels them; one
  call a request.
- The full suite takes 6 to 9 minutes; run it on main with a merge
  staged, before the merge commit.

**Spike branches (local, none pushed; each has a worktree under
`.claude/worktrees/`).**

| branch | holds | keep? |
|---|---|---|
| `spike/executor-v3` | the current routine and everything below it; 299 spike tests | yes |
| `spike/worker-units` | three worker-level changes that did not help | history only |
| `spike/schema-planner` | the earlier executor, the baseline for most rows | history only |
| `spike/seat-replays` | the first spikes: map, function-sized edit, method selection | history only |
| `spike/arch-bench-files-seat` | the files-seat serving candidates | until the serve decision |
| `feat/edit-battery-seed-b`, `-seed-c`, `-seed-d`, `fix/opencode-go-endpoint` | merged on main | worktrees can go |

Tests on `spike/executor-v3` for the last five commits were written
with the code, not seen failing first. Two untracked local profiles
name hosted models that no longer exist (`minimax-m2.5`,
`qwen3.6-plus`); their base path is updated, their model ids are not.

**Paused and parked.** Unchanged from the archive: the multi-file
slice inside the current round, the closed-form seats for a fix ask
and for "already there", the fix chain, the seat bake-off, and the
parked branches listed there. None should be resumed before the serve
decision in item 4: the routine above replaces what several of them
were for.

**Other sessions.** A search-ensemble session works on the research
map against the remote host and has the three proposed arms; tell it
when the rig is in use. worker5 handed this track over on 2026-12-04.

