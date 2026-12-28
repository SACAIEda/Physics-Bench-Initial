# comparison_tables

> **Location.** This folder is part of `initial-set/`. `results/`, `reports/` and
> `old judging schema/` below mean `initial-set/`'s copies. The script resolves them relative to
> its own location, so it can be run from any directory.

Side-by-side comparison of the two judging schemas, over identical model answers.

| | grading | source |
|---|---|---|
| **old** | the previous physics-specific judge prompt | `old judging schema/judged/` |
| **new** | the master project's `eval_judge_*` schema | `results/judged/` |

Both were produced from the same `results/responses/` — stage 1 never sees the judge prompt —
so every difference in these tables is caused by the judge prompt alone. The join is on
`(model, question_id, run)` and is verified: question text, reference answer, and model
response are identical on all 350 joined rows.

**Start with [`summary.md`](summary.md).** Then `verdict_flips.csv` for the disagreements.

| File | What it holds |
|---|---|
| `summary.md` | The rollup: headline counts, every table below in Markdown, and a worked example of one flip |
| `leaderboard_side_by_side.csv` | Per model: old vs new rank, macro/micro accuracy, correct and partial counts, and each delta |
| `flip_summary.csv` | Per model: agreement rate, flips split by direction, and a paired McNemar p-value |
| `verdict_flips.csv` | **Every row the two schemas scored differently**, with the question, reference answer, model response, and both judges' rationales |
| `accuracy_by_qtype_side_by_side.csv` | Accuracy per model per question type, tagged with which output schema that type received |
| `rubric_side_by_side.csv` | Rubric comparison on `conceptual` + `applied` only — the rows the new schema actually scores on the rubric |
| `item_disagreement.csv` | Questions whose verdict changed for at least one model: the schema-sensitive items |

## Regenerating

```bash
python comparison_tables/build_comparison.py
```

Re-run after any regrade — for example after `--regrade-failed`, or after raising
`RUNS_PER_MODEL`. It reads both judged directories and rewrites every table here.

## Two things the tables cannot tell you

**Which schema is right.** A flip only locates disagreement. Both judges' rationales are in
`verdict_flips.csv` precisely so a human can adjudicate against the physics.

**Whether a flip is caused by the schema at all.** `RUNS_PER_MODEL=1`, so a single grading
per item under each prompt. Judge nondeterminism produces flips too, and nothing here can
separate the two. To measure that floor, set `RUNS_PER_MODEL=3` and regrade under both.

## Comparing rubric means

Do **not** compare `rubric_mean` between the two `leaderboard.csv` files. The old run scored
all 50 items on the rubric; the new one scores only the 35 `conceptual` + `applied` items,
because `vocab` now takes the master's binary-only schema. `rubric_side_by_side.csv` restricts
both sides to the same 35 rows and is the only fair comparison.
