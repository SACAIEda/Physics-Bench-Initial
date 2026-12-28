# Physics LLM ASEE Bench — 50 annotated questions

Data and code accompanying the paper *Towards A Human-Curated Benchmark for Next Generation
Science Standards-Aligned Physics Topics*.

How accurately do LLMs answer physics-education questions aligned to the Next Generation Science
Standards (NGSS)\*? Seven models answered 50
annotated physics questions, and a separate judge model graded each answer against the
question's reference answer.

This repository is a complete, stand-alone project. It holds the questions, every model answer and
grade, every report, and the exact code that produced them, and it runs without anything
outside it. It is a **frozen record**. Some files inside it call this project `initial-set/`,
its folder name when the results were produced; read that as the root of this repository.

Several files also mention "the master project". That is the larger benchmark project this set
was cut from. Its judge prompt is reproduced here verbatim, so a score here means what it means
there.

## Contents

| Path | What it is |
|---|---|
| `data/ground_truth.csv` | The 50 questions and reference answers, as given |
| `data/_ground_truth_normalized.csv` | The same rows with each question's id |
| [`data/README.md`](data/README.md) | The ground truth's columns, the NGSS text it quotes, and the NGSS citation |
| `results/responses/` | Every model answer, with tokens and latency — one CSV per model |
| `results/judged/` | The judge's verdict and rationale for every answer |
| `results/_runs/` | Run logs and manifests, plus `env.redacted`: the configuration used, with the API key and endpoint removed |
| `reports/` | Every report table — start with `summary.md`, then `leaderboard.csv` |
| `old judging schema/` | The same 350 answers graded under the previous judge prompt — see its README |
| `comparison_tables/` | The two judging schemas side by side, with every verdict flip — start with its `summary.md` |
| `src/`, `run.sh` | The benchmark code, exactly as it graded these results |
| `tests/` | The offline test suite. Last updated 2026-11-12, after the grading run; tests do not affect any result |
| [`PIPELINE.md`](PIPELINE.md) | How that code works: configuration, stages, every report, the methodology |
| `prompts_master project.py` | A reference copy of the master project's prompt module, kept to show that the judge prompt in `src/prompts.py` is verbatim. Nothing here imports it, and running it needs PyYAML, which `requirements.txt` does not install |
| [`.env.example`](.env.example) | The configuration template. Apart from the endpoint and key, it holds the published run's settings |
| `MANIFEST.json` | Question ids, corpus composition, and true row counts |
| `SHA256SUMS` | A checksum for every file except the docs written for publication (the top-level `*.md` files and `data/README.md`), `LICENSE`, `.gitignore` and `.env.example` |
| [`LICENSE`](LICENSE), [`LICENSE-DATA.md`](LICENSE-DATA.md) | MIT for the code, CC BY 4.0 for the data and results |

## Headline (master `eval_judge_*` schema)

| rank | model | macro acc | 95% Wilson | rubric mean |
|---:|---|---:|---|---:|
| 1 | gpt-oss-120b | 0.96 | 0.87–0.99 | 0.96 |
| 2 | nemotron-3-nano-30b-a3b | 0.94 | 0.84–0.98 | 0.93 |
| 3 | gemma-4-31b-it | 0.90 | 0.79–0.96 | 0.90 |
| 4 | gpt-oss-20b | 0.90 | 0.79–0.96 | 0.89 |
| 5 | llama-3.3-70b-instruct | 0.86 | 0.74–0.93 | 0.83 |
| 6 | gemma-3-27b-it | 0.80 | 0.67–0.89 | 0.74 |
| 7 | granite-3.3-8b-instruct | 0.72 | 0.58–0.83 | 0.71 |

`n_graded = 50` for every model. There were no refusals, no API errors, and no judge failures
scored 0 by fallback (`n_scored_0_by_fallback = 0` throughout). Rubric means cover only the 35
`conceptual` + `applied` items.

Under the previous judging schema, 339 of the 350 verdicts were the same (96.9%). The 11 flips
split 6 wrong→right and 5 right→wrong, with pooled McNemar p = 1.0, so there is no systematic
shift. The only rank change is gemma-4-31b-it and gpt-oss-20b swapping 3rd and 4th.

At n = 50, ranks 1–5 sit inside overlapping intervals. Read `reports/significance.csv` before
claiming any ordering among them.

## Provenance

- **Corpus.** 50 questions, 10 from each of `PS2-1` … `PS2-5`; 15 `vocab`, 15 `conceptual`,
  20 `applied`. A subset of the larger annotated dataset.
- **Answers** (stage 1) were collected on 2026-08-31, in the run logged as
  `results/_runs/20260831-090858.*`. That run also produced the old-schema grading.
- **Grading** (stage 2) under the master schema ran on 2026-09-01, logged as
  `results/_runs/20260901-112640.*`. It reused the answers above unchanged, and
  `results/judged/` and `reports/` come from it.
- **Code.** `src/` is the code as it stood for that grading run: every file in it was last
  modified before the run started. This was checked from file modification times before
  publication. Git does not keep those times, so a clone cannot show it.
- **Settings.** `TEMPERATURE` and `MAX_TOKENS` were blank, so each model used its own default.
  `JUDGE_TEMPERATURE` and `JUDGE_MAX_TOKENS` were blank too, so the judge also used its own
  defaults. `RUNS_PER_MODEL=1`, and the judge was `nemotron-3-super-120b-a12b`. Every model,
  including the judge, was served through one institutional OpenAI-compatible endpoint. The
  full configuration is in `results/_runs/env.redacted`.
- **Redactions.** Before publication (2026-12-28), 8 run-record files were redacted: the 4 JSON
  manifests in `results/_runs/` and `old judging schema/run_manifest/`, the 3 logs, and
  `env.redacted`. The local project path was replaced with `<original-project-root>` and the
  API endpoint with `<redacted-endpoint>`. Nothing else in them changed, and their lines in
  `SHA256SUMS` were regenerated. No data, results, report or code file was touched.

## Known quirks

- **`NGSS Standard` is blank on 44 of the 50 rows.** The source spreadsheet fills it only on
  the first row of each standard's block, as if from merged cells. So
  `reports/accuracy_by_ngss_standard.csv` and `macro_accuracy_by_ngss` mostly measure one
  blank bucket. Use the `Standard` breakdowns instead.
- **Row counts in `results/_runs/*.json` are wrong.** They count text lines, not CSV rows, so
  multi-line answers inflate them (e.g. 607 "rows" for 50). `MANIFEST.json` has the true
  counts: 50 per model in each stage. The manifests are left as recorded, apart from the
  redactions above.
- **Every line in the `.log` files appears twice.** The logging setup attached the run's file
  handler to both the root logger and each module's logger. Nothing is missing.
- **The manifests' `reports` lists name files that are not here.** `.gitkeep`, `.Rhistory` and
  a LibreOffice lock file were in the original `reports/` folder when the manifests were
  written. They were never part of the results.
- **`results/_runs/latest.json` is a copy of `20260901-112640.json`**, the last run's
  manifest.
- **`old judging schema/README.md` is historical.** It was written for the original maintainer
  during the schema switch, so it says things like "the copy you recovered" and describes
  `results/judged/` as empty. It is frozen with the rest of the record.

## Verify

```bash
sha256sum -c --quiet SHA256SUMS          # macOS: shasum -a 256 -c SHA256SUMS
```

No output means every data, results, report and code file is unchanged since publication.

## Before you run anything

The harness writes into the same folders that hold the published record, so most of its
commands change checksummed files. These commands leave the record intact:

| Command | Effect on the record |
|---|---|
| `sha256sum -c --quiet SHA256SUMS` | None (read-only) |
| `python -m pytest -q` | None. The tests build a throwaway project in a temporary folder |
| `REPORTS_DIR=/tmp/rebuilt python -m src.report` | None. The rebuilt reports go to `/tmp/rebuilt` |
| `python comparison_tables/build_comparison.py` | Rewrites `comparison_tables/` with byte-identical files |
| `python -m src.config --check` | None (read-only) |
| `python -m src.dataset --check` | Rewrites `data/_ground_truth_normalized.csv` with identical bytes. Do not add `--limit` |
| `python "old judging schema/judge_prompt_previous.py"` | None. Prints the old judge prompt |

Everything else rewrites files in the record:

- `./run.sh`, `python -m src.pipeline`, and `python -m src.report` without `REPORTS_DIR` rebuild
  `reports/` in place. `summary.md` gets a new date line, `results/_runs/latest.json` is
  overwritten, and a new log and manifest are added to `results/_runs/`.
- **`--limit N` damages the record.** The smoke test `./run.sh --limit 5` that `PIPELINE.md`
  describes rewrites `data/_ground_truth_normalized.csv` with only the first 5 questions, then
  rebuilds `reports/dataset_summary.csv` from it (`TOTAL 5`). `python -m src.dataset --check
  --limit N` truncates the normalized file the same way.
- New models, a new ground truth, or changed settings add result files to `results/` and
  change every report.

To experiment, work in a copy of the repository. If you changed the record by mistake in a git
clone, restore it:

```bash
git checkout -- data results reports comparison_tables   # restore the tracked record files
git clean -fd -- data results reports                    # delete new run files (ignored files such as .env are kept)
sha256sum -c --quiet SHA256SUMS                          # no output = the record is intact
```

## Working with it

Run every command from inside this folder, after installing the dependencies and creating
`.env`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # the offline commands accept the placeholder key as it is
```

```bash
python -m pytest -q                              # offline test suite
REPORTS_DIR=/tmp/rebuilt python -m src.report    # rebuild every report from results/, no API calls
python comparison_tables/build_comparison.py     # regenerate the schema comparison
```

The rebuild reproduces every CSV in `reports/` byte for byte. Writing it to a scratch
`REPORTS_DIR` leaves `reports/` untouched. Rebuilding in place changes only the date line in
`summary.md`, but that is enough to fail its checksum.

The API stages need a real endpoint and key in `.env`. Every answer and grade is already
present, so `./run.sh` makes no new API calls. It still rewrites files, as described in
[Before you run anything](#before-you-run-anything).

### Tested environment

On 2026-12-28 these versions passed all 43 tests and reproduced every file in `reports/` and
`comparison_tables/` byte for byte (apart from the date line in `reports/summary.md`):

```bash
pip install openai==2.38.0 python-dotenv==1.2.2 pandas==3.0.3 numpy==2.5.0 tenacity==9.1.4 \
    tqdm==4.67.3 scipy==1.18.0 statsmodels==0.14.6 pytest==9.0.3     # with Python 3.13.7
```

`requirements.txt` gives minimum versions only. The package versions used for the original
runs in August and September 2026 were not recorded.

### Publishing your own runs

If you run the harness yourself and share its output, check two things first:

- Each run's manifest in `results/_runs/` records your `OPENAI_BASE_URL` and the absolute path
  of your ground-truth file, and its log records the absolute path of your reports folder.
- The `error` column in `results/responses/*.csv` stores the provider's error text. Some
  providers include a masked fragment of the API key in an authentication error.

The published files were checked: every `error` cell is empty, and the path and endpoint are
redacted.

## Question ids

Question ids are a hash of the question text, so the same question gets the same id in any
file. `MANIFEST.json → ground_truth.question_ids` lists all 50. A question whose text is
edited, even just a typo fix, gets a new id.

## NGSS source and citation

The `Standard` column codes five NGSS high-school performance expectations, HS-PS2-1 to
HS-PS2-5, written without the `HS-` prefix. On 6 rows, the `NGSS Standard` column quotes their
statements. [`data/README.md`](data/README.md) lists the quoted text, which rows carry it, and
how it compares with the current NGSS website. The codes and text come from:

> NGSS Lead States. (2013). *Next Generation Science Standards: For States, By States*.
> Washington, DC: The National Academies Press. https://doi.org/10.17226/18290

The NGSS text is not covered by this repository's licenses; see
[`LICENSE-DATA.md`](LICENSE-DATA.md).

## License

The code (`src/`, `tests/`, `run.sh` and every `.py` file) is under the MIT License; see
[`LICENSE`](LICENSE). The questions, model outputs, grades, reports and run records are under
CC BY 4.0; see [`LICENSE-DATA.md`](LICENSE-DATA.md). That file also lists what the data license
does not cover: the quoted NGSS text, and any terms attached to third-party model outputs.

If you use this benchmark, please cite the paper.

---

\* NGSS is a registered trademark of WestEd. Neither WestEd nor the lead states and partners that
developed the Next Generation Science Standards were involved in the production of this product,
and do not endorse it.
