# Memory retrieval system for the memeval Memory Systems Challenge

A self-contained retrieval system (Python 3 standard library only, no
network, no model calls) that answers memeval retrieval cases: it reads
one case from `/input/<id>.in` and writes the ranked evidence ids to
`/output/<id>.out`.

## How it works

1. **Eligibility filter** — exactly memeval/PMB's `relevantBeliefs` tier:
   an event can be evidence only if it belongs to the asking user, is not
   superseded, archived, resolved, an open question, or pinned, is not a
   `user:universal` preference, and shares a scope domain with the query
   (an event with no scope is in every scope). Pinned facts, open
   questions, superseded beliefs and other users' beliefs are never
   returned, so queries that only they speak to correctly answer `[]`.
2. **BM25** over weighted fields: content x1, `canonical_name` x3,
   `aliases` x2. Queries usually name the thing they ask about, and PMB
   beliefs are filed under those names.
3. **Fuzzy matching** for query tokens that match nothing exactly
   anywhere in the case: typos (`typsecript` -> `typescript`), prefixes
   (`mongod` -> `mongodb`), near-miss aliases (`mongoose` ~
   `moongoose`). Only `SequenceMatcher` ratio >= 0.85 counts, which keeps
   real near-words such as `mango` (0.80 vs `mongo`) out.
4. **Phrase bonus** for query bigrams appearing in the event text.
5. **Relation expansion**: participants of a high-scoring relation event
   inherit half its score (e.g. "auth service dependencies" matches the
   auth -> redis relation, and the redis entity it points at is evidence).
6. **Location questions** ("which city does the user live in?") boost
   events naming a place from a small built-in gazetteer of world cities
   and countries ("I moved to Lisbon in March").
7. **Empty-result gate**: when the best score is below a fixed threshold
   the answer is `[]`. A non-empty answer to a case with no evidence
   fails it, so weak matches are rejected rather than guessed.

Everything is deterministic: fixed weights and thresholds, ties broken
by the event's sequence number. The same input always yields the same
output bytes. Worst per-case wall time on the 77 public dev cases is
~0.3 s including interpreter start-up (cap is 0.9 s).

## Results on the public dev suite (77 cases)

- 73/77 cases passed: **44/44** cases with evidence hit at least one
  gold id in the top 10, **29/33** cases without evidence correctly
  answered `[]`.
- For comparison, the memeval baselines ported to this form score 65
  (`bm25`), 27 (`null`) and 25 (`recent`) on the hidden suite.

## Run locally

```sh
python3 main.py <case>.in <out>.out
# or, as the grader does: place <id>.in in /input and run with no args,
# the answer lands in /output/<id>.out
python3 main.py
```

## Files

- `main.py` — the whole system (stdlib only).
- `LICENSE` — MIT.
