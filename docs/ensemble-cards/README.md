# Ensemble cards

One card per candidate architecture on the bench (#210). A card is
written before anything is built and finished after one run. It fits on
one screen.

A card exists to make four things checkable at a glance: the candidate
is an ensemble, it comes from the research, it ran through the serve
with a real client, and it was judged coarsely against a prediction
made beforehand.

## Rules

- No card, no build. If a line cannot be filled in truthfully, stop and
  ask.
- The practitioner approves cards in batches of three or four. Nothing
  else needs his time until the results are in.
- "Engine primitives missing" is never worked around in scripts. A
  missing primitive is recorded on the card and brought to the
  practitioner; it may become engine work.
- One run per card. A second run needs a reason written on the card. A
  third means stop: the candidate is being tuned, not judged.
- The prediction is written before the run and not edited after.
- Every delegated build gets the card and these rules verbatim.

## Template

```markdown
# <name>

**Status:** proposed | approved | built | run | blocked on a primitive

**Idea and source.** The architecture in two sentences, and where it
comes from (paper, system or classical structure, with a reference).
What the source reports, at what model size.

**Shape.** One line per seat and per script node, in order. Which
steps are model calls and which are code.

**Serving project.** Path. Branch and commit once built.

**Client.** Pi | OpenCode.

**Models in seats.** Local or hosted for each seat. A hosted seat
names the model, its terms (open weights, zero retention, no training
on requests) and the call count expected for one battery run.

**Memory.** What persists within a turn, across turns, across
sessions. "None" is an answer.

**Engine primitives.** Used. Missing (and what was done instead:
nothing, or stopped).

**Prediction.** Written before the run: what result on which asks
would make this promising, and what would rule it out.

**Run.** Date, serve commit, client, asks, run directory.

| kind of ask | result |
|---|---|

**Verdict.** Promising | not | blocked. One paragraph: what the run
showed against the prediction, and the next step if any.
```

## Report line

Every result reported to the practitioner starts with this line:

```
<card> | ensemble: yes | client: <Pi or OpenCode> | source: <ref> | primitives missing: <none or list> | <right>/<asked>, <wrong ships> wrong
```

## Cards

- [files-seat](files-seat.md): run, seed A and seed B
