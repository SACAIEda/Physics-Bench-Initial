# Physics Education LLM Benchmark — how the harness works

> How the code in this folder works, as documented when the initial set was run. For what
> this set contains and its results, see [README.md](README.md).
>
> **In this repository, the pipeline writes into the published record.** Read
> [Before you run anything](README.md#before-you-run-anything) before running any command below.

Measures how accurately LLMs answer physics-education questions aligned to the Next Generation
Science Standards (NGSS)\*. The standards are cited in
[README.md](README.md#ngss-source-and-citation).

Each model under test answers your question bank under an identical protocol. A **separate
judge model** then grades every answer against your reference answer — on physics *meaning*,
not wording — and the results are tabulated into report CSVs you can read, chart, or cite.

```
data/ground_truth.csv  ->  results/responses/  ->  results/judged/  ->  reports/
    your question bank      what each model said     the judge's grades    the analysis
```

---

## Quickstart

```bash
cp .env.example .env          # then edit: endpoint, key, models, judge
# put your question bank at data/ground_truth.csv

./run.sh                      # that's it - answers, judging, and reports
```

Then open `reports/summary.md` and `reports/leaderboard.csv`.

`./run.sh` checks your `.env`, prints the models and settings it is about to use, and runs
all three stages. Any flag is passed through to the pipeline, so a cheap smoke test before
the real thing is:

```bash
./run.sh --limit 5 --models <one-model>       # ~5 questions, one model, a few cents
```

In this repository, run the smoke test only in a copy. `--limit` rewrites
`data/_ground_truth_normalized.csv` and `reports/dataset_summary.csv` with just the first N
questions; see [Before you run anything](README.md#before-you-run-anything).

Interrupting is safe. Re-run the same command and it resumes where it stopped.

Dependencies (`pip install -r requirements.txt`) are `openai`, `python-dotenv`, `pandas`,
`numpy`, `tenacity`, `tqdm`, `statsmodels`, `scipy`, `pytest`.

---

## Your ground truth file

`data/ground_truth.csv` needs these five columns. Header matching is case- and
whitespace-insensitive, so `NGSS standard` and `ngss_standard` both work.

| Column | Purpose |
|---|---|
| `Standard` | Coarse grouping — your topic or unit. A reporting dimension. |
| `NGSS Standard` | Fine grouping, e.g. `HS-PS2-1`. A reporting dimension. |
| `Qtype` | Question type. Free-form: whatever values you use become report rows. |
| `Question` | Sent to each model, verbatim and alone. |
| `Answer` | Your reference answer. Shown **only** to the judge, never to models under test. |

The file needs no id column — each question gets a stable `question_id` derived from a hash
of its own text. Because ids come from content rather than row position, you can re-sort your
CSV or insert rows mid-run without invalidating work already paid for. An audit copy showing
the assigned ids is written to `data/_ground_truth_normalized.csv`.

Rows with an empty `Question` or `Answer` are dropped with a warning — they cannot be scored.

---

## Configuring which LLMs run

Everything lives in `.env`. Swapping models never requires touching code.

```dotenv
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=sk-...
BENCHMARK_MODELS=gpt-oss-120b,gpt-oss-20b,llama-3.3-70b-instruct
JUDGE_MODEL=nemotron-3-super-120b-a12b
RUNS_PER_MODEL=1
MAX_PARALLEL_REQUESTS=4
```

Any OpenAI-compatible endpoint works — change `OPENAI_BASE_URL`.

**Blank means omit.** `TEMPERATURE=` and `MAX_TOKENS=` send no such parameter, so each model
uses its own default. This is deliberate: several reasoning models reject an explicit
temperature, and a shared output cap truncates models that think before answering, which
would quietly score them wrong for a configuration choice rather than for their physics.

**Mixing providers.** Any model can override the global settings using its slug — the model
id uppercased with non-alphanumerics replaced by underscores. `python -m src.config --check`
prints the exact slug for each of your models:

```dotenv
MODEL__GPT_OSS_120B__BASE_URL=https://other-provider/v1
MODEL__GPT_OSS_120B__API_KEY=sk-...
MODEL__GPT_OSS_120B__OMIT_TEMPERATURE=true
MODEL__GPT_OSS_120B__LABEL=GPT-OSS 120B      # pretty name in reports
```

Full variable list with comments: [`.env.example`](.env.example).

---

## Commands

| Command | Does |
|---|---|
| `./run.sh` | **Everything, in one line.** Preflight check, then all three stages |
| `python -m src.pipeline --all` | The same, without the preflight check |
| `python -m src.pipeline --stage judge` | One stage (`responses`, `judge`, `report`) |
| `python -m src.run_models` | Stage 1 only |
| `python -m src.judge` | Stage 2 only |
| `python -m src.report` | Stage 3 only (no API calls, no key needed) |
| `python -m src.config --check` | Validate `.env`, print resolved models and slugs |
| `python -m src.dataset --check` | Validate the question bank, print its composition |

Useful flags: `--models a,b` (subset), `--limit N` (first N questions — smoke tests),
`--fresh` (ignore checkpoints), `--regrade-failed` (retry only rows the judge could not score).

**Everything is resumable.** Each stage checkpoints per `(question_id, run)`. If a run is
interrupted, re-run the same command and it only pays for the rows it is missing. `--fresh`
does not delete: the previous file is moved to a `_backups/` subdirectory first.

**Progress.** Each stage shows one bar covering every model, so the percentage and ETA
describe the whole stage rather than restarting at each model. The description names the
model currently running, and the trailing counters update live as problems occur:

```
Stage 1/3 - collecting answers from the models under test
Answers: 4 model(s) x 240 question(s) x 3 run(s) = 2880 request(s); 0 already done, 2880 to do (4 in parallel).
answers [2/4] gpt-oss-20b:  38%|########    | 1095/2880 [04:21<07:06, 4.19req/s, errors=2]
```

Judging shows `refusals` and `fallback_0` counts the same way (`fallback_0` counts rows
scored 0 because the judge call failed or returned unusable output). Each stage prints a per-model
summary when its bar finishes, and the whole run is logged to `results/_runs/`.

---

## Reports

All in `reports/`. Start with `summary.md`, then `leaderboard.csv`, then `error_analysis.csv`.

| File | What it tells you |
|---|---|
| `summary.md` | Human-readable rollup: leaderboard, accuracy by type, weakest standards, significance |
| `leaderboard.csv` | **The headline.** Per model: macro/micro accuracy, 95% CI, rubric mean, refusals, run stability, latency, tokens |
| `accuracy_by_standard.csv` | Accuracy per model per `Standard` |
| `accuracy_by_ngss_standard.csv` | Accuracy per model per `NGSS Standard` |
| `accuracy_by_qtype.csv` | Accuracy per model per `Qtype` — where recall vs applied diverge |
| `accuracy_by_standard_qtype.csv` | The full crosstab |
| `accuracy_matrix.csv` | Wide view: standards as rows, models as columns |
| `rubric_distribution.csv` | Split of each model's answers into correct / partial / incorrect |
| `item_stats.csv` | Per question: how many models got it, and whether it discriminates |
| `head_to_head.csv` | Win/loss/tie counts for every model pair |
| `significance.csv` | Which accuracy gaps are real (McNemar, Holm-corrected) |
| `run_variance.csv` | Accuracy per run — how stable each model is (needs `RUNS_PER_MODEL > 1`) |
| `token_usage.csv`, `token_usage_by_qtype.csv` | Provider-reported token counts — the cost picture |
| `latency.csv` | Mean/median/p95 response time, overall and by question type |
| `refusals_and_errors.csv` | Refusals, API errors, empty and truncated responses |
| `error_analysis.csv` | **Every answer that wasn't fully correct**, with question, reference, response, and the judge's reasoning |
| `dataset_summary.csv` | Composition of your corpus: items per standard and type |

Raw data stays in `results/`: `responses/<model>.csv` (what each model said, with tokens and
latency) and `judged/<model>.csv` (the judge's verdict per response). Each run also writes a
log and a JSON manifest to `results/_runs/`, so any number in `reports/` traces back to the
models and settings that produced it.

### Reading two numbers carefully

- **macro vs micro accuracy.** Micro weights every question equally. Macro averages the
  per-standard accuracies, so a standard with 4 questions counts as much as one with 40. The
  leaderboard ranks by macro, because otherwise a model wins by being good at whichever
  standard you happened to write the most questions for.
- **Wilson intervals.** `wilson_low` / `wilson_high` are the 95% confidence interval on the
  accuracy. When two models' intervals overlap heavily, check `significance.csv` before
  claiming one is better.

---

## Methodology

Worth stating explicitly if you write this up.

**Fair comparison.** Every model receives an identical system prompt, identical decoding
settings, zero-shot, and sees the question *only* — never the reference answer, the standard,
or the question type. Any score difference is a difference in the model, not in its briefing.

**Judging.** A separate model (`JUDGE_MODEL`) compares each answer to your reference answer
and returns a one-sentence rationale plus one or two scores:

- `binary_score` — 1 if it would be marked right, 0 if wrong. The headline metric.
- `rubric_score` — 1 fully correct, 0.5 partially correct, 0 incorrect. **Only for the
  question types in `RUBRIC_FOR`** (default `conceptual,applied`). Other types — recall and
  vocabulary items, which are right or wrong with little middle ground — are judged on the
  binary-only schema and leave `rubric_score` empty. `rubric_mean` and
  `rubric_distribution.csv` are therefore computed over the rubric-eligible rows only.

The judge is instructed to grade the correctness of the science content only, and to ignore
style, length, and the fact that the wording differs from the reference. An answer is marked
0 if it is incorrect, off-topic, a refusal, or empty. Partial credit (`0.5`) is for an answer
with some correct content that is incomplete or carries a minor error.

The judge prompt is the master project's `eval_judge_*` schema, reproduced verbatim in
[`src/prompts.py`](src/prompts.py) so that a score here means the same thing it means there.
Read it — it defines what "accurate" means for every number in `reports/`.

**Refusals** (pre-registered). An empty, errored, or explicitly refusing response scores 0
without consuming a judge call, and is tagged `is_refusal=1` so "refused" is reported
separately from "got the physics wrong".

**Judge failures score 0.** If the judge call fails or returns output that is not one of the
accepted values, the row is scored **0 — counted wrong** — and stays in the accuracy
denominator. This follows the master project exactly (it applies the same coercion, with no
ungraded state), which is what makes scores here comparable to scores there.

The cost of that choice is real: an infrastructure failure on our side is indistinguishable
from a model getting the physics wrong in every accuracy figure. Two guards are therefore
kept even though the master has neither — a `judge_error` note on every fallback row saying
why it scored 0, and an `n_scored_0_by_fallback` column in `refusals_and_errors.csv`.
**Check that column before quoting any accuracy number.** If it is non-zero, re-run with
`--regrade-failed` to retry just those rows, then rebuild the reports.

**Known limitation.** An LLM judge is not a human expert. Its agreement with your own grading
is unverified until you check it, so spot-check `error_analysis.csv` — the judge's rationale
is recorded on every row precisely so you can audit it. If the judge is also in
`BENCHMARK_MODELS` it grades its own answers, and the tools warn you about it.

---

## Tests

```bash
python -m pytest -q
```

Runs fully offline against a stubbed LLM client — no API calls, no keys. Covers question-id
stability, header normalization, checkpoint resume, judge JSON parsing, the refusal and
judge-failure (scored 0) policies, and generation of every report table.

## Layout

```
run.sh         one-line entry point for the whole pipeline
data/          your ground truth (+ the normalized audit copy)
results/
  responses/   raw model answers, one CSV per model
  judged/      judge verdicts, one CSV per model
  _runs/       per-run log + JSON manifest
reports/       the analysis tables
src/           config, dataset, llm_client, prompts, run_models, judge, report, pipeline
tests/         offline test suite
```

---

\* NGSS is a registered trademark of WestEd. Neither WestEd nor the lead states and partners that
developed the Next Generation Science Standards were involved in the production of this product,
and do not endorse it.
