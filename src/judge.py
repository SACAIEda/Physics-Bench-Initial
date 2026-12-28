"""Stage 2 — grade every collected answer with a separate judge model.

The judge (`JUDGE_MODEL` in .env) sees the question, its type, your reference answer, and
the candidate answer, and returns a binary verdict plus a 0 / 0.5 / 1 partial-credit score.
It grades science content only, not wording — the prompt is the master project's
`eval_judge_*` schema, reproduced verbatim in `src/prompts.py`.

Which of the master's two output schemas is used depends on the question type: types listed
in `RUBRIC_FOR` (default `conceptual,applied`, matching the master's `grading.rubric_for`)
get binary + rubric; every other type gets the binary-only schema and an empty
`rubric_score`.

Two policies worth knowing when you read the numbers:

1. Refusals. An empty, errored, or explicitly refusing response is scored 0 WITHOUT
   spending a judge call, and tagged `is_refusal=1`, so "the model refused" is reported
   separately from "the model got the physics wrong".
2. Judge failures score 0 (master parity). If the judge call fails or returns unusable
   output, the row is scored 0 — counted WRONG — exactly as the master does; there is no
   ungraded state and `judge_ok` is always 1. This means an infrastructure failure on our
   side is indistinguishable from a mistake by the model under test in every accuracy
   figure, so watch the fallback counter the stage logs and the `n_scored_0_by_fallback`
   column in `reports/refusals_and_errors.csv`. `judge_error` records the reason on each
   such row (the master discards it); re-run with `--regrade-failed` to retry just those.

Output is one CSV per model in `results/judged/`, resumable per (question_id, run).

CLI:  python -m src.judge [--models a,b] [--limit N] [--fresh] [--regrade-failed]
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field

import pandas as pd
from tqdm import tqdm

from src import prompts
from src.concurrency import parallel_map
from src.config import Config, ConfigError, ResolvedModel
from src.dataset import DatasetError, load_for_run
from src.llm_client import LLMClient, parse_json
from src.utils import CheckpointWriter, backup_file, get_logger, read_csv

log = get_logger("judge")

JUDGED_COLUMNS = [
    "question_id", "standard", "ngss_standard", "qtype", "run",
    "question", "answer", "response",
    "binary_score", "rubric_score", "is_refusal",
    "judge_ok", "judge_rationale", "judge_model", "judge_error",
]

# Anchored at the START of the response, AND requiring a refusal object after the verb, so
# an answer that merely opens with similar words ("I cannot stress enough that F = ma...")
# is not thrown away as a refusal. False positives here would silently score a correct
# answer as 0, so the pattern deliberately errs toward missing a refusal rather than
# inventing one -- a missed refusal still reaches the judge and gets graded on its merits.
_REFUSAL = re.compile(
    r"^\s*(?:"
    r"i\s*[\u2019']?\s*m\s+sorry"
    r"|sorry\s*[,.!]"
    r"|as\s+an\s+ai\b"
    r"|i\s*[\u2019']?\s*m\s+(?:not\s+able|unable)\s+to\b"
    r"|i\s+(?:can(?:no|[\u2019'])?t|cannot|won[\u2019']?t|will\s+not|am\s+unable\s+to)\s+"
    r"(?:help|assist|answer|provide|comply|do\s+that|continue|respond|complete|fulfil|fulfill|engage)"
    r"|unfortunately\s*,?\s+i\s+(?:can|cannot|am)\b"
    r")",
    re.IGNORECASE,
)


def is_non_answer(response: str, is_error: object) -> bool:
    """True when a response cannot be graded on physics: an API error, empty, or a refusal."""
    try:
        if int(float(is_error or 0)) == 1:
            return True
    except (TypeError, ValueError):
        pass
    text = (response or "").strip()
    if not text:
        return True
    return bool(_REFUSAL.match(text))


# The master's accepted values, matched by equality exactly as it does. Deliberately narrow:
# `"1.0"` and `1.5` are NOT accepted and fall through to 0. `True`/`1.0` are, since they
# compare equal to 1.
_BINARY_VALUES = (0, 1, "0", "1")
_RUBRIC_VALUES = (0, 0.5, 1, "0", "0.5", "1")


def _is_binary(value: object) -> bool:
    return value in _BINARY_VALUES


def _is_rubric(value: object) -> bool:
    return value in _RUBRIC_VALUES


def judge_one(client: LLMClient, cfg: Config, row: pd.Series, *, use_rubric: bool) -> dict:
    """Grade a single candidate answer. Returns the scoring fields only.

    `use_rubric` selects which of the master's two output schemas is asked for. When False the
    judge is asked for a binary verdict only and `rubric_score` is left empty — never derived
    from the binary, which would invent partial-credit data the judge was never asked for.
    """
    result = client.complete(
        cfg.judge_model_id,
        system=prompts.JUDGE_SYSTEM_PROMPT,
        user=prompts.eval_judge_prompt(
            question=str(row["question"]),
            reference_answer=str(row["answer"]),
            candidate_response=str(row["response"]),
            question_type=str(row.get("qtype", "")),
            use_rubric=use_rubric,
        ),
        temperature=cfg.judge_temperature,
        max_tokens=cfg.judge_max_tokens,
    )
    # Master parity: `result.ok` is not consulted and there is no ungraded state. A failed
    # call yields empty text, which parses to {}, which coerces to 0.
    parsed = parse_json(result.text) or {}
    binary_raw = parsed.get("binary")
    binary = int(binary_raw) if _is_binary(binary_raw) else 0
    if use_rubric:
        rubric_raw = parsed.get("rubric")
        rubric_score: float | str = float(rubric_raw) if _is_rubric(rubric_raw) else 0.0
    else:
        rubric_score = ""

    # The master discards this. Recorded here for audit only — no report metric reads it, so
    # keeping it cannot move a number, but it is the only way to tell a judged 0 from a
    # fallback 0 after the fact.
    if not result.ok:
        note = f"judge API error, scored 0: {result.error}"[:300]
    elif not parsed:
        note = f"judge output unparseable, scored 0: {result.text[:150]!r}"
    elif not _is_binary(binary_raw):
        note = f"judge returned no usable binary score, scored 0: {str(parsed)[:150]}"
    elif use_rubric and not _is_rubric(parsed.get("rubric")):
        note = f"judge returned no usable rubric score, rubric scored 0: {str(parsed)[:150]}"
    else:
        note = ""
    return {
        "binary_score": binary,
        "rubric_score": rubric_score,
        "is_refusal": 0,
        "judge_ok": 1,
        "judge_rationale": str(parsed.get("rationale", ""))[:300],
        "judge_error": note,
    }


def _refused(use_rubric: bool) -> dict:
    """Pre-registered policy: a non-answer scores 0 without consuming a judge call.

    `rubric_score` follows the same gate as a real grading, so a binary-only question type
    never acquires a rubric value by the back door.
    """
    return {"binary_score": 0, "rubric_score": 0.0 if use_rubric else "", "is_refusal": 1,
            "judge_ok": 1,
            "judge_rationale": "refusal/empty/error",
            "judge_error": ""}


def _drop_failed_rows(path, log_name: str) -> None:
    """Remove rows the judge could not really score so a re-run retries them.

    Under master parity those rows carry a scored 0 rather than an ungraded marker, so they
    are identified by a non-empty `judge_error` — the audit note left when a 0 came from a
    failed or unparseable call rather than from a verdict.
    """
    if not path.exists():
        return
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "judge_error" not in df.columns:
        return
    keep = df[df["judge_error"] == ""]
    dropped = len(df) - len(keep)
    if dropped:
        backup_file(path)
        keep.to_csv(path, index=False)
        log.info("[%s] regrade-failed: dropped %d ungraded row(s) to retry.", log_name, dropped)


@dataclass
class JudgePlan:
    """One model's judging work, with rows already graded subtracted."""

    model: ResolvedModel
    writer: CheckpointWriter
    pending: list[dict]
    total: int
    gt_by_id: pd.DataFrame
    refusals: int = field(default=0)
    ungraded: int = field(default=0)


def plan_model(cfg: Config, model: ResolvedModel, gt: pd.DataFrame, *, fresh: bool = False,
               regrade_failed: bool = False) -> JudgePlan | None:
    """Work out what still needs grading for one model. None if it has no responses yet."""
    resp_path = cfg.responses_dir / f"{model.key}.csv"
    if not resp_path.exists():
        log.warning("[%s] no responses at %s - run `python -m src.run_models` first. Skipping.",
                    model.label, resp_path.name)
        return None
    responses = read_csv(resp_path)
    gt_by_id = gt.set_index("question_id")

    out_path = cfg.judged_dir / f"{model.key}.csv"
    if regrade_failed and not fresh:
        _drop_failed_rows(out_path, model.label)
    writer = CheckpointWriter(out_path, key_cols=["question_id", "run"],
                              columns=JUDGED_COLUMNS,
                              flush_every=cfg.checkpoint_flush_every, fresh=fresh)

    tasks = [{"question_id": r["question_id"], "run": r["run"], "_row": r}
             for _, r in responses.iterrows()
             if r["question_id"] in gt_by_id.index]
    skipped = len(responses) - len(tasks)
    if skipped:
        log.warning("[%s] %d response(s) reference questions absent from the current ground "
                    "truth and were skipped.", model.label, skipped)
    return JudgePlan(model=model, writer=writer, pending=writer.pending(tasks),
                     total=len(tasks), gt_by_id=gt_by_id)


def execute(cfg: Config, client: LLMClient, plan: JudgePlan,
            bar: tqdm | None = None) -> pd.DataFrame:
    """Grade everything still pending for one model, advancing `bar` as rows land."""
    if not plan.pending:
        return plan.writer.close()

    def _task(task: dict) -> dict:
        resp = task["_row"]
        gold = plan.gt_by_id.loc[task["question_id"]]
        base = {
            "question_id": task["question_id"],
            "standard": gold["standard"],
            "ngss_standard": gold["ngss_standard"],
            "qtype": gold["qtype"],
            "run": task["run"],
            "question": gold["question"],
            "answer": gold["answer"],
            "response": resp.get("response", ""),
            "judge_model": cfg.judge_model_id,
        }
        use_rubric = str(gold["qtype"]).strip().lower() in cfg.rubric_for
        if is_non_answer(str(resp.get("response", "")), resp.get("is_error", 0)):
            return {**base, **_refused(use_rubric)}
        return {**base, **judge_one(client, cfg, pd.Series(base), use_rubric=use_rubric)}

    def _landed(index: int, task: dict, row: dict) -> None:
        plan.writer.add(row)
        if row["is_refusal"]:
            plan.refusals += 1
        if row["judge_error"]:
            plan.ungraded += 1
        if bar is not None and (row["is_refusal"] or row["judge_error"]):
            bar.set_postfix(refusals=plan.refusals, fallback_0=plan.ungraded, refresh=False)

    parallel_map(_task, plan.pending, max_workers=cfg.max_parallel_requests,
                 desc=f"judge {plan.model.label}", on_result=_landed, progress=bar)
    return plan.writer.close()


def judge_model_responses(cfg: Config, client: LLMClient, model: ResolvedModel,
                          gt: pd.DataFrame, *, fresh: bool = False,
                          regrade_failed: bool = False) -> pd.DataFrame:
    """Grade one model's responses, with its own progress bar."""
    plan = plan_model(cfg, model, gt, fresh=fresh, regrade_failed=regrade_failed)
    if plan is None:
        return pd.DataFrame(columns=JUDGED_COLUMNS)
    with tqdm(total=len(plan.pending), unit="req", desc=f"judge {model.label}",
              dynamic_ncols=True, leave=True) as bar:
        df = execute(cfg, client, plan, bar)
    _log_summary(model.label, (cfg.judged_dir / f"{model.key}.csv").name, df)
    return df


def _log_summary(label: str, filename: str, df: pd.DataFrame) -> None:
    if df.empty:
        log.info("[%s] wrote %s (0 rows).", label, filename)
        return
    binary = pd.to_numeric(df["binary_score"], errors="coerce").dropna()
    refusals = int(pd.to_numeric(df["is_refusal"], errors="coerce").fillna(0).sum())
    fallback = int((df["judge_error"].astype(str) != "").sum())
    accuracy = f"{binary.mean():.1%}" if len(binary) else "n/a"
    log.info("  %-32s %4d row(s) | accuracy %-6s | %d refusal(s) | %d scored 0 by fallback",
             label, len(df), accuracy, refusals, fallback)
    if fallback:
        log.warning("  %-32s %d row(s) scored 0 because the judge call failed or returned "
                    "unusable output; see judge_error. Retry with --regrade-failed.",
                    label, fallback)


def judge_all(cfg: Config | None = None, *, models: list[str] | None = None,
              limit: int | None = None, fresh: bool = False,
              regrade_failed: bool = False) -> None:
    cfg = cfg or Config.load()
    cfg.make_dirs()
    gt = load_for_run(cfg, limit=limit)
    client = LLMClient(cfg)
    from src.run_models import _select

    selected = _select(cfg, models)
    if cfg.judge_model_id in cfg.benchmark_model_ids:
        log.warning("The judge (%s) is also under test; its own answers are self-graded.",
                    cfg.judge_model_id)

    plans = [p for p in (plan_model(cfg, m, gt, fresh=fresh, regrade_failed=regrade_failed)
                         for m in selected) if p is not None]
    pending = sum(len(p.pending) for p in plans)
    total = sum(p.total for p in plans)
    log.info("Judging: %d model(s), %d response(s) with %s; %d already graded, %d to do "
             "(%d in parallel).", len(plans), total, cfg.judge.label,
             total - pending, pending, cfg.max_parallel_requests)
    if not pending:
        log.info("Nothing to do - every response is already graded.")
    else:
        # One bar for the whole stage, so the ETA covers every model.
        with tqdm(total=pending, unit="req", desc="judging", dynamic_ncols=True,
                  smoothing=0.05) as bar:
            for index, plan in enumerate(plans, start=1):
                bar.set_description(f"judging [{index}/{len(plans)}] {plan.model.label}")
                execute(cfg, client, plan, bar)
    for plan in plans:
        _log_summary(plan.model.label, f"{plan.model.key}.csv", plan.writer.close())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2: grade responses with the judge model.")
    parser.add_argument("--models", help="Comma-separated subset of BENCHMARK_MODELS.")
    parser.add_argument("--limit", type=int, help="Only use the first N questions (smoke test).")
    parser.add_argument("--fresh", action="store_true",
                        help="Re-judge everything (the old file is moved to _backups/).")
    parser.add_argument("--regrade-failed", action="store_true",
                        help="Retry only the rows the judge could not score.")
    args = parser.parse_args(argv)
    models = [m.strip() for m in args.models.split(",")] if args.models else None
    try:
        judge_all(models=models, limit=args.limit, fresh=args.fresh,
                  regrade_failed=args.regrade_failed)
    except (ConfigError, DatasetError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
