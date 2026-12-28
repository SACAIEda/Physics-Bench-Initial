# Old judging schema — archived baseline

> **Location.** This folder is part of `initial-set/`. Every relative path below (`results/`,
> `reports/`, `data/`, `comparison_tables/`) means `initial-set/`'s copy, so run commands from
> inside `initial-set/`. The "Running the comparison" section is historical: the comparison was
> run and its output is in `comparison_tables/`.

Everything in this folder was produced by the **previous judge prompt**, before the judging
schema was switched to the master project's `eval_judge_*` templates on 2026-09-01. It is
kept so the two schemas can be compared on identical model answers.

The comparison this folder makes possible is clean, because **only the judge changed**:

```
data/ground_truth.csv ──┐
                        ├─> results/responses/*.csv ──┬─> OLD judge prompt ─> this folder
   (same 50 questions)  ┘   (same answers, run once)  └─> NEW judge prompt ─> results/judged/
```

`results/responses/` was deliberately **not** moved. Stage 1 never sees the judge prompt, so
the same raw model answers are the shared input to both gradings. Any difference in scores is
attributable to the judge prompt alone.

## Contents

| Path | What it is |
|---|---|
| `judge_prompt_previous.py` | **The prompt, word for word.** Standalone and runnable — `python "old judging schema/judge_prompt_previous.py"` prints it rendered |
| `judged/*.csv` | The 350 graded rows (7 models × 50 questions × 1 run) this prompt produced |
| `reports/` | Every report table built from those grades, including `leaderboard.csv` and `summary.md` |
| `run_manifest/` | The run's JSON manifest and log — models, endpoint, and settings that produced the above |
| `rendered_example.txt` | Both prompts rendered on one real graded item, side by side |

`judge_prompt_previous.py` carries no project imports, so it stays renderable even as
`src/` moves on. Its two constants were verified byte-identical to the copy you recovered:
`JUDGE_SYSTEM_PROMPT` (210 chars) and `JUDGE_USER_TEMPLATE` (2,056 chars).

## The archived baseline

Macro accuracy under the old prompt, `n_graded = 50` for every model, zero refusals and zero
ungraded rows throughout. Judge: `nemotron-3-super-120b-a12b`.

| rank | model | macro acc | rubric mean | n_correct | n_partial |
|---:|---|---:|---:|---:|---:|
| 1 | gpt-oss-120b | 0.96 | 0.98 | 48 | 2 |
| 2 | nemotron-3-nano-30b-a3b | 0.94 | 0.96 | 47 | 2 |
| 3 | gpt-oss-20b | 0.92 | 0.97 | 46 | 3 |
| 4 | gemma-4-31b-it | 0.88 | 0.93 | 44 | 5 |
| 5 | llama-3.3-70b-instruct | 0.86 | 0.92 | 43 | 6 |
| 6 | gemma-3-27b-it | 0.82 | 0.91 | 41 | 9 |
| 7 | granite-3.3-8b-instruct | 0.68 | 0.83 | 34 | 15 |

Note how compressed the top is: ranks 1–5 sit inside overlapping Wilson intervals at n=50.
A judge-prompt change can plausibly reorder them without any model having changed, which is
precisely what makes the comparison worth running.

## What changed in the prompt

The **output schema is unchanged** — both prompts ask for `{"binary", "rubric", "rationale"}`
with the same value domains, so `judged/*.csv` from the two runs are column-compatible and can
be joined on `(question_id, run)` directly. What changed is the grading *instructions*:

1. **The explicit "count as correct" list is gone.** The old prompt enumerated five ways an
   answer still counts as correct — same physics in different words, numbers agreeing after
   unit conversion / rounding / sig-fig differences, algebraically equivalent expressions or a
   different valid derivation, different accepted terminology, and extra correct detail
   ("Never penalize additional correct information"). The new prompt says only *"ignore style,
   length, and the fact that wording differs from the reference."* **Expect the new schema to
   be stricter**, most visibly on numeric answers given in other units and on answers that go
   beyond the reference.

2. **Partial credit narrowed.** Old: a missing part of a multi-part answer, *a correct
   conclusion reached through faulty physics reasoning*, or a minor error alongside correct
   content. New: *"some correct content but incomplete or with a minor error."* The
   right-answer-wrong-reasoning case is no longer named. Watch `n_partial` — it is where
   granite-3.3-8b (15 partials) and gemma-3-27b (9) have the most to lose or gain.

3. **The old prompt licensed the binary/rubric split explicitly.** It stated that
   `binary=0, rubric=0.5` is "expected and valid". The new prompt derives the two scores
   independently with no such note, which may tighten their correlation.

4. **Standard and NGSS standard are no longer shown to the judge.** The master's template has
   slots for question type only. The old prompt passed all three as a header block, with a
   `(not specified)` fallback. `Qtype` still reaches the judge, as `Question ($question_type):`.

5. **Framing widened from physics to high-school science**, and the instruction to grade
   against a reference answer that "itself appears to be wrong" was dropped.

6. **The prompt got ~34% shorter** — 3,841 → 2,537 characters on the sample item in
   `rendered_example.txt`.

7. **The system message changed too.** The old prompt paired the user message with a
   grader-specific system prompt: *"You are a meticulous physics grader… You always reply
   with a single JSON object and nothing else."* The master's judge call sends its generic
   `SYSTEM_PROMPTS["default"]` instead — *"You are a helpful, accurate science assistant."*
   (master `src/evaluate.py`, `_judge_response`). The new schema therefore drops both the
   grader framing and the explicit JSON-only instruction; the JSON demand now survives only
   in the user message's closing "Return ONLY valid JSON" line.

8. **The rubric is now gated by question type.** The master sets
   `grading.rubric_for: [conceptual, applied]`, so its recall items get the binary-only
   schema. Matching that, this project's `RUBRIC_FOR` defaults to `conceptual,applied`, and
   the 15 `vocab` items per model — the local equivalent of recall — are now judged on the
   binary-only prompt with **no rubric block and an empty `rubric_score`**. Under the old
   prompt all 50 items got a rubric score. So:

   - `binary_score` remains comparable across all 350 rows in both runs.
   - `rubric_score` is comparable on the 245 `conceptual` + `applied` rows only. The archived
     `rubric_mean` is over 50 items per model; the new one will be over 35. **Do not compare
     the two rubric means directly.**

9. **Judge failures are no longer excluded — they score 0.** The archived run used a
   pre-registered ungraded policy: a failed or unparseable judge call was recorded with
   `judge_ok=0` and no score, and dropped from accuracy denominators. The master has no such
   state, so the new schema scores those rows 0 and counts them wrong. The archived run had
   **0 ungraded rows across all 350** (`n_ungraded = 0` for every model), so this cannot
   distort the archived baseline — but it can distort the new one. Check
   `n_scored_0_by_fallback` in the new `reports/refusals_and_errors.csv` before comparing;
   if it is non-zero, `--regrade-failed` those rows first, or the comparison will attribute
   judge infrastructure failures to the models.

Unchanged and therefore not a confound: the judge model, and the refusal short-circuit
(empty / errored / refusing answers still score 0 with `is_refusal=1` and never reach the
judge — though the recorded rationale string changed to the master's `refusal/empty/error`).

## Running the comparison

`results/judged/` and `reports/` are now empty, so a normal run regrades from scratch under
the new schema — no `--fresh` needed, and no stage-1 API spend, since the responses are still
in place:

```bash
python -m src.pipeline --stage judge --stage report
```

That costs 350 judge calls. Then diff the two leaderboards, or join at the item level to find
the rows where the schemas disagree:

```python
import pandas as pd, glob, os

def load(d):
    return pd.concat(
        [pd.read_csv(f, dtype=str, keep_default_na=False).assign(model=os.path.basename(f)[:-4])
         for f in sorted(glob.glob(f"{d}/*.csv"))],
        ignore_index=True)

old = load("old judging schema/judged")
new = load("results/judged")
keys = ["model", "question_id", "run"]
both = old.merge(new, on=keys, suffixes=("_old", "_new"))
flips = both[both.binary_score_old != both.binary_score_new]
print(f"{len(flips)} of {len(both)} verdicts flipped")
print(flips[[*keys, "binary_score_old", "binary_score_new",
             "judge_rationale_old", "judge_rationale_new"]].to_string(index=False))
```

Both rationale columns survive the join, so every flip can be read and adjudicated by hand —
which is the only way to tell which schema is actually the better grader.

For rubric comparisons, restrict to the rubric-eligible rows first, since `vocab` now has no
rubric score under the new schema:

```python
rub = both[both.qtype_old.str.lower().isin(["conceptual", "applied"])]
```

## Caveats

- **n = 50, one run per model.** With `RUNS_PER_MODEL=1` there is no way to separate a
  schema-driven flip from ordinary judge nondeterminism. If a flip count matters to a
  conclusion, set `RUNS_PER_MODEL=3` and regrade both schemas before drawing it.
- **A flip is not evidence of which schema is right.** It only locates disagreement. The old
  rationale and the new one are both recorded so you can adjudicate against the physics.
- This folder is a record, not live code. `judge_prompt_previous.py` should never be imported
  by `src/`.
