"""Stage 3 — turn the judged results into tabulated report CSVs.

Reads `results/judged/*.csv` (plus `results/responses/*.csv` for cost and latency) and
writes every table in `reports/`. Each table is written independently and guarded, so the
stage still completes on partial data — a one-model smoke run simply produces no pairwise
comparison tables.

Two conventions used throughout:
  - Accuracy denominators contain every judged row. Following the master project, refusals
    AND rows whose judge call failed or returned unusable output are all scored 0, so they
    sit inside the denominator. `refusals_and_errors.csv` breaks out how many of each, since
    a fallback 0 is otherwise indistinguishable from a model getting the physics wrong.
  - "micro" accuracy weights every question equally; "macro" averages the per-standard
    accuracies, so a standard with few questions still counts as one standard.

CLI:  python -m src.report
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from src.config import Config, ConfigError
from src.utils import get_logger

log = get_logger("report")

TRIVIAL_THRESHOLD = 0.95   # every model gets it right -> the item separates nothing
HARD_THRESHOLD = 0.05      # almost every model fails -> genuinely hard, or a bad item


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _labels(cfg: Config) -> dict[str, str]:
    """Map each model's file key to its display label."""
    return {m.key: m.label for m in cfg.models.values()}


def load_judged(cfg: Config) -> pd.DataFrame:
    """Concatenate every per-model judged CSV, adding `model` (the display label)."""
    labels = _labels(cfg)
    frames = []
    for path in sorted(Path(cfg.judged_dir).glob("*.csv")):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if df.empty:
            continue
        df["model_key"] = path.stem
        df["model"] = labels.get(path.stem, path.stem)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"No judged results in {cfg.judged_dir}. Run `python -m src.judge` first."
        )
    ev = pd.concat(frames, ignore_index=True)
    for col in ("binary_score", "rubric_score", "is_refusal", "judge_ok", "run"):
        ev[col] = pd.to_numeric(ev.get(col), errors="coerce")
    ev["judge_ok"] = ev["judge_ok"].fillna(0).astype(int)
    ev["is_refusal"] = ev["is_refusal"].fillna(0).astype(int)
    return ev


def load_responses(cfg: Config) -> pd.DataFrame:
    """Concatenate the raw response CSVs — the source of token and latency stats."""
    labels = _labels(cfg)
    frames = []
    for path in sorted(Path(cfg.responses_dir).glob("*.csv")):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if df.empty:
            continue
        df["model_key"] = path.stem
        df["model"] = labels.get(path.stem, path.stem)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    resp = pd.concat(frames, ignore_index=True)
    for col in ("latency_s", "prompt_tokens", "completion_tokens", "reasoning_tokens",
                "total_tokens", "is_error", "run"):
        resp[col] = pd.to_numeric(resp.get(col), errors="coerce")
    return resp


def graded_only(ev: pd.DataFrame) -> pd.DataFrame:
    """Rows the judge actually scored — the denominator for every accuracy figure."""
    return ev[(ev["judge_ok"] == 1) & ev["binary_score"].notna()].copy()


def _wilson(correct: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval — the honest error bar on a proportion at small n."""
    if n == 0:
        return (float("nan"), float("nan"))
    low, high = proportion_confint(correct, n, alpha=0.05, method="wilson")
    return round(float(low), 4), round(float(high), 4)


# --------------------------------------------------------------------------- #
# Accuracy tables
# --------------------------------------------------------------------------- #
def accuracy_table(graded: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    """Accuracy for each model, broken down by `group` columns."""
    if graded.empty:
        return pd.DataFrame()
    rows = []
    for keys, sub in graded.groupby(["model", *group], dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        n = len(sub)
        correct = int(sub["binary_score"].sum())
        low, high = _wilson(correct, n)
        per_run = sub.groupby("run")["binary_score"].mean()
        record = dict(zip(["model", *group], keys))
        record.update({
            "n": n,
            "n_correct": correct,
            "accuracy": round(correct / n, 4) if n else 0.0,
            "wilson_low": low,
            "wilson_high": high,
            "rubric_mean": round(float(sub["rubric_score"].mean()), 4)
            if sub["rubric_score"].notna().any() else "",
            "refusal_rate": round(float(sub["is_refusal"].mean()), 4),
            "run_acc_sd": round(float(per_run.std(ddof=0)), 4) if len(per_run) > 1 else 0.0,
        })
        rows.append(record)
    return pd.DataFrame(rows).sort_values(["model", *group]).reset_index(drop=True)


def accuracy_matrix(graded: pd.DataFrame, group: str = "standard") -> pd.DataFrame:
    """Wide at-a-glance view: one row per standard, one column per model."""
    if graded.empty:
        return pd.DataFrame()
    matrix = (graded.pivot_table(index=group, columns="model", values="binary_score",
                                 aggfunc="mean").round(4))
    counts = graded.groupby(group)["binary_score"].size().rename("n_responses")
    matrix = matrix.join(counts).reset_index()
    overall = {group: "ALL STANDARDS", "n_responses": len(graded)}
    for model, sub in graded.groupby("model"):
        overall[model] = round(float(sub["binary_score"].mean()), 4)
    return pd.concat([matrix, pd.DataFrame([overall])], ignore_index=True)


def leaderboard(graded: pd.DataFrame, ev: pd.DataFrame, responses: pd.DataFrame) -> pd.DataFrame:
    """The headline table: one row per model, ranked by macro accuracy across standards."""
    if graded.empty:
        return pd.DataFrame()
    rows = []
    for model, sub in graded.groupby("model"):
        n = len(sub)
        correct = int(sub["binary_score"].sum())
        low, high = _wilson(correct, n)
        all_rows = ev[ev["model"] == model]
        per_run = sub.groupby("run")["binary_score"].mean()
        record = {
            "model": model,
            # Macro first: equal weight per standard, so a model can't win by being good at
            # whichever standard happens to have the most questions.
            "macro_accuracy": round(float(sub.groupby("standard")["binary_score"].mean().mean()), 4),
            "micro_accuracy": round(correct / n, 4) if n else 0.0,
            "wilson_low": low,
            "wilson_high": high,
            "macro_accuracy_by_ngss": round(
                float(sub.groupby("ngss_standard")["binary_score"].mean().mean()), 4),
            "rubric_mean": round(float(sub["rubric_score"].mean()), 4)
            if sub["rubric_score"].notna().any() else "",
            "n_graded": n,
            "n_correct": correct,
            "n_partial": int((sub["rubric_score"] == 0.5).sum()),
            # Over every response, not just graded ones, so this agrees with
            # refusals_and_errors.csv rather than differing by the ungraded rows.
            "refusal_rate": round(float(all_rows["is_refusal"].mean()), 4),
            "n_refusals": int(all_rows["is_refusal"].sum()),
            "n_ungraded": int((all_rows["judge_ok"] == 0).sum()),
            "run_acc_sd": round(float(per_run.std(ddof=0)), 4) if len(per_run) > 1 else 0.0,
        }
        if not responses.empty:
            r = responses[responses["model"] == model]
            if len(r):
                record["api_error_rate"] = round(float(r["is_error"].fillna(0).mean()), 4)
                record["mean_latency_s"] = round(float(r["latency_s"].mean()), 2)
                record["mean_total_tokens"] = round(float(r["total_tokens"].mean()), 1)
                record["mean_completion_tokens"] = round(float(r["completion_tokens"].mean()), 1)
                record["mean_reasoning_tokens"] = round(float(r["reasoning_tokens"].mean()), 1)
                record["mean_response_chars"] = int(
                    r["response"].fillna("").astype(str).str.len().mean())
        rows.append(record)
    board = pd.DataFrame(rows).sort_values("macro_accuracy", ascending=False).reset_index(drop=True)
    board.insert(0, "rank", board.index + 1)
    return board


def rubric_distribution(graded: pd.DataFrame) -> pd.DataFrame:
    """How each model's answers split across fully correct / partial / incorrect."""
    if graded.empty or graded["rubric_score"].isna().all():
        return pd.DataFrame()
    rows = []
    for model, sub in graded.groupby("model"):
        scored = sub[sub["rubric_score"].notna()]
        n = len(scored)
        if not n:
            continue
        counts = {v: int((scored["rubric_score"] == v).sum()) for v in (0.0, 0.5, 1.0)}
        rows.append({
            "model": model, "n_graded": n,
            "n_incorrect": counts[0.0], "n_partial": counts[0.5], "n_correct": counts[1.0],
            "pct_incorrect": round(counts[0.0] / n, 4),
            "pct_partial": round(counts[0.5] / n, 4),
            "pct_correct": round(counts[1.0] / n, 4),
            "rubric_mean": round(float(scored["rubric_score"].mean()), 4),
            "n_refusals": int(scored["is_refusal"].sum()),
        })
    return pd.DataFrame(rows).sort_values("rubric_mean", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Item-level analysis
# --------------------------------------------------------------------------- #
def item_stats(graded: pd.DataFrame) -> pd.DataFrame:
    """Per-question difficulty and discrimination across the whole model field.

    `discrimination` is the spread of per-model accuracy on the item: near 0 means every
    model does the same thing (the item separates nothing), high means it splits the field.
    `hard` items are worth reading by hand — they are either genuinely difficult physics or
    a sign the reference answer needs another look.
    """
    if graded.empty:
        return pd.DataFrame()
    per_model = graded.groupby(
        ["question_id", "standard", "ngss_standard", "qtype", "question", "model"]
    )["binary_score"].mean()
    rows = []
    for keys, sub in per_model.groupby(level=[0, 1, 2, 3, 4]):
        qid, standard, ngss, qtype, question = keys
        frac = float(sub.mean())
        rows.append({
            "question_id": qid, "standard": standard, "ngss_standard": ngss, "qtype": qtype,
            "n_models": int(len(sub)),
            "fraction_correct": round(frac, 4),
            "discrimination": round(float(sub.std(ddof=0)), 4) if len(sub) > 1 else 0.0,
            "trivial": int(frac >= TRIVIAL_THRESHOLD),
            "hard": int(frac <= HARD_THRESHOLD),
            "question": question,
        })
    return pd.DataFrame(rows).sort_values(
        ["fraction_correct", "standard"]).reset_index(drop=True)


def _per_item_binary(graded: pd.DataFrame) -> pd.DataFrame:
    """Collapse runs to one 0/1 per (model, question) by majority, then pivot wide."""
    item = (graded.groupby(["model", "question_id"])["binary_score"]
            .mean().ge(0.5).astype(int).reset_index())
    return item.pivot(index="question_id", columns="model", values="binary_score").dropna()


def head_to_head(graded: pd.DataFrame) -> pd.DataFrame:
    """Win/loss/tie counts for every model pair over the questions both answered."""
    wide = _per_item_binary(graded)
    if wide.shape[1] < 2 or wide.empty:
        return pd.DataFrame()
    rows = []
    for a, b in itertools.combinations(list(wide.columns), 2):
        a_only = int(((wide[a] == 1) & (wide[b] == 0)).sum())
        b_only = int(((wide[a] == 0) & (wide[b] == 1)).sum())
        both = int(((wide[a] == 1) & (wide[b] == 1)).sum())
        neither = int(((wide[a] == 0) & (wide[b] == 0)).sum())
        rows.append({
            "model_a": a, "model_b": b, "n_items": int(len(wide)),
            "a_wins": a_only, "b_wins": b_only,
            "both_correct": both, "both_wrong": neither,
            "acc_a": round(float(wide[a].mean()), 4),
            "acc_b": round(float(wide[b].mean()), 4),
            "acc_diff": round(float(wide[a].mean() - wide[b].mean()), 4),
        })
    return pd.DataFrame(rows).sort_values("acc_diff", ascending=False).reset_index(drop=True)


def significance(graded: pd.DataFrame) -> pd.DataFrame:
    """Pairwise McNemar tests with Holm-Bonferroni correction.

    McNemar is the right test here because every model answers the SAME questions — the
    samples are paired, and only the questions the two models disagree on carry information.
    Holm correction guards against a false positive appearing somewhere in many pairs.
    """
    wide = _per_item_binary(graded)
    if wide.shape[1] < 2 or wide.empty:
        return pd.DataFrame()
    rows = []
    for a, b in itertools.combinations(list(wide.columns), 2):
        b_count = int(((wide[a] == 1) & (wide[b] == 0)).sum())   # a right, b wrong
        c_count = int(((wide[a] == 0) & (wide[b] == 1)).sum())   # a wrong, b right
        try:
            p = float(mcnemar([[0, b_count], [c_count, 0]],
                              exact=(b_count + c_count) < 25).pvalue)
        except Exception:  # noqa: BLE001 - degenerate tables (no discordant pairs)
            p = float("nan")
        rows.append({
            "model_a": a, "model_b": b,
            "acc_a": round(float(wide[a].mean()), 4), "acc_b": round(float(wide[b].mean()), 4),
            "discordant_a_only": b_count, "discordant_b_only": c_count,
            "p_value": p,
        })
    res = pd.DataFrame(rows)
    valid = res["p_value"].notna()
    res["p_holm"] = np.nan
    if valid.any():
        res.loc[valid, "p_holm"] = multipletests(res.loc[valid, "p_value"], method="holm")[1]
    res["significant_at_0.05"] = (res["p_holm"] < 0.05).astype("Int64")
    return res.sort_values("p_holm").reset_index(drop=True)


def run_variance(graded: pd.DataFrame) -> pd.DataFrame:
    """Accuracy per model per run — how stable a model is across repeated sampling."""
    if graded.empty or graded["run"].nunique() < 2:
        return pd.DataFrame()
    rows = []
    for (model, run), sub in graded.groupby(["model", "run"]):
        rows.append({"model": model, "run": int(run), "n": len(sub),
                     "accuracy": round(float(sub["binary_score"].mean()), 4),
                     "rubric_mean": round(float(sub["rubric_score"].mean()), 4)
                     if sub["rubric_score"].notna().any() else ""})
    df = pd.DataFrame(rows)
    spread = (df.groupby("model")["accuracy"]
              .agg(accuracy_mean="mean", accuracy_sd=lambda s: s.std(ddof=0),
                   accuracy_min="min", accuracy_max="max")
              .round(4).reset_index())
    spread["run"] = "ALL RUNS"
    out = pd.concat([df, spread], ignore_index=True)
    out["n"] = out["n"].astype("Int64")   # keep counts integral despite the summary rows
    return out.sort_values(["model", "run"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Cost, speed, and failure modes
# --------------------------------------------------------------------------- #
_TOKEN_COLS = [("prompt_tokens", "input"), ("completion_tokens", "output"),
               ("reasoning_tokens", "reasoning"), ("total_tokens", "total")]


def token_usage(responses: pd.DataFrame, group: list[str] | None = None) -> pd.DataFrame:
    """Mean/SD/total of the provider-reported token counts, optionally split by `group`."""
    if responses.empty:
        return pd.DataFrame()
    group = group or []
    rows = []
    for keys, sub in responses.groupby(["model", *group], dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        record = dict(zip(["model", *group], keys))
        record["n"] = int(len(sub))
        for col, label in _TOKEN_COLS:
            values = sub[col].fillna(0)
            record[f"{label}_mean"] = round(float(values.mean()), 1)
            record[f"{label}_sd"] = round(float(values.std(ddof=1)), 1) if len(sub) > 1 else 0.0
            record[f"{label}_total"] = int(values.sum())
        # Only meaningful when the provider actually reports reasoning tokens.
        record["reasoning_reported_frac"] = round(
            float((sub["reasoning_tokens"].fillna(0) > 0).mean()), 3)
        rows.append(record)
    return pd.DataFrame(rows).sort_values(["model", *group]).reset_index(drop=True)


def latency(responses: pd.DataFrame) -> pd.DataFrame:
    """Response time per model, overall and per question type."""
    if responses.empty or responses["latency_s"].isna().all():
        return pd.DataFrame()
    rows = []

    def _record(model: str, qtype: str, sub: pd.DataFrame) -> dict:
        values = sub["latency_s"].dropna()
        return {
            "model": model, "qtype": qtype, "n": int(len(values)),
            "mean_s": round(float(values.mean()), 2),
            "median_s": round(float(values.median()), 2),
            "p95_s": round(float(np.percentile(values, 95)), 2),
            "min_s": round(float(values.min()), 2),
            "max_s": round(float(values.max()), 2),
            "total_s": round(float(values.sum()), 1),
        }

    for model, sub in responses.groupby("model"):
        if sub["latency_s"].notna().any():
            rows.append(_record(model, "(all)", sub))
        for qtype, qsub in sub.groupby("qtype"):
            if qsub["latency_s"].notna().any():
                rows.append(_record(model, str(qtype), qsub))
    return pd.DataFrame(rows).sort_values(["model", "qtype"]).reset_index(drop=True)


def refusals_and_errors(ev: pd.DataFrame, responses: pd.DataFrame) -> pd.DataFrame:
    """Per model: how often it refused, errored, returned nothing, or could not be graded."""
    if ev.empty:
        return pd.DataFrame()
    rows = []
    for model, sub in ev.groupby("model"):
        n = len(sub)
        refusals = sub[sub["is_refusal"] == 1]
        # Master parity means a failed or unparseable judge call is scored 0 rather than
        # excluded, so these rows are inside every accuracy denominator. `judge_error` is the
        # only surviving marker; this table is where to notice them.
        fallback = sub[sub.get("judge_error", pd.Series(dtype=str)).astype(str) != ""]
        record = {
            "model": model, "n_responses": n,
            "n_refusal_or_nonanswer": int(len(refusals)),
            "refusal_rate": round(len(refusals) / n, 4) if n else 0.0,
            "n_scored_0_by_fallback": int(len(fallback)),
            "fallback_rate": round(len(fallback) / n, 4) if n else 0.0,
        }
        if not responses.empty:
            r = responses[responses["model"] == model]
            if len(r):
                errors = r["is_error"].fillna(0)
                empty = r["response"].fillna("").astype(str).str.strip() == ""
                truncated = r["finish_reason"].astype(str).str.lower() == "length"
                record.update({
                    "n_api_error": int(errors.sum()),
                    "api_error_rate": round(float(errors.mean()), 4),
                    "n_empty_response": int(empty.sum()),
                    "n_truncated": int(truncated.sum()),
                })
        examples = list(refusals["question_id"].head(5)) + list(fallback["question_id"].head(5))
        record["example_question_ids"] = "; ".join(dict.fromkeys(examples))
        record["example_judge_errors"] = "; ".join(
            fallback["judge_error"].astype(str).head(2))[:300]
        rows.append(record)
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def error_analysis(graded: pd.DataFrame) -> pd.DataFrame:
    """Every answer that was not fully correct, with the judge's reasoning.

    This is the qualitative table — the one to read when you want to know WHAT models get
    wrong in physics, rather than how often.
    """
    if graded.empty:
        return pd.DataFrame()
    wrong = graded[(graded["binary_score"] == 0) | (graded["rubric_score"] < 1.0)]
    if wrong.empty:
        return pd.DataFrame()
    columns = ["model", "question_id", "standard", "ngss_standard", "qtype", "run",
               "question", "answer", "response", "binary_score", "rubric_score",
               "is_refusal", "judge_rationale"]
    out = wrong[[c for c in columns if c in wrong.columns]].copy()
    return out.sort_values(["standard", "question_id", "model"]).reset_index(drop=True)


def dataset_summary(cfg: Config, ev: pd.DataFrame) -> pd.DataFrame:
    """Composition of the corpus being benchmarked: items per standard / NGSS / type."""
    source = (cfg.normalized_ground_truth if cfg.normalized_ground_truth.exists()
              else cfg.ground_truth)
    if source.exists():
        gt = pd.read_csv(source, dtype=str, keep_default_na=False)
        if "question" not in gt.columns:  # a raw file with original headers
            gt = gt.rename(columns={c: c.strip().lower().replace(" ", "_") for c in gt.columns})
    elif not ev.empty:
        gt = ev.drop_duplicates("question_id")
    else:
        return pd.DataFrame()
    if not {"standard", "ngss_standard", "qtype"}.issubset(gt.columns):
        return pd.DataFrame()
    counts = (gt.groupby(["standard", "ngss_standard", "qtype"])
              .size().rename("n_questions").reset_index())
    total = pd.DataFrame([{"standard": "TOTAL", "ngss_standard": "",
                           "qtype": "", "n_questions": len(gt)}])
    return pd.concat([counts, total], ignore_index=True)


# --------------------------------------------------------------------------- #
# Human-readable rollup
# --------------------------------------------------------------------------- #
def _md_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table.

    Hand-rolled rather than `DataFrame.to_markdown`, which would pull in `tabulate` as a
    dependency purely to format one summary file.
    """
    if df is None or df.empty:
        return "_(no data)_"
    headers = [str(c) for c in df.columns]
    rows = [[("" if pd.isna(v) else str(v)) for v in row] for row in df.itertuples(index=False)]
    widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    return "\n".join([line(headers),
                      "|" + "|".join("-" * (w + 2) for w in widths) + "|",
                      *(line(r) for r in rows)])


def summary_markdown(cfg: Config, board: pd.DataFrame, graded: pd.DataFrame,
                     ev: pd.DataFrame, by_qtype: pd.DataFrame,
                     by_standard: pd.DataFrame, sig: pd.DataFrame) -> str:
    from datetime import datetime

    lines = [
        "# Physics Benchmark — Summary",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"- Questions: **{graded['question_id'].nunique()}**",
        f"- Models compared: **{graded['model'].nunique()}**",
        f"- Runs per model: **{int(graded['run'].nunique())}**",
        f"- Judge: **{cfg.judge.label}**",
        f"- Graded responses: **{len(graded)}** of {len(ev)}"
        f" ({int((ev['judge_ok'] == 0).sum())} ungraded)",
        "",
        "## Leaderboard",
        "",
        "Ranked by macro accuracy (each standard weighted equally).",
        "",
    ]
    if not board.empty:
        cols = [c for c in ["rank", "model", "macro_accuracy", "micro_accuracy",
                            "wilson_low", "wilson_high", "rubric_mean", "refusal_rate",
                            "mean_latency_s"] if c in board.columns]
        lines += [_md_table(board[cols]), ""]

    if not by_qtype.empty:
        lines += ["## Accuracy by question type", "",
                  _md_table(by_qtype.pivot_table(
                      index="qtype", columns="model", values="accuracy")
                      .round(3).reset_index()), ""]

    if not by_standard.empty and not board.empty:
        best = board.iloc[0]["model"]
        sub = by_standard[by_standard["model"] == best].sort_values("accuracy")
        if len(sub):
            lines += [f"## Weakest standards for the top model ({best})", ""]
            lines += [_md_table(sub.head(5)[["standard", "n", "accuracy"]]), ""]

    if not sig.empty:
        significant = sig[sig["significant_at_0.05"] == 1]
        lines += ["## Statistical significance", "",
                  f"{len(significant)} of {len(sig)} model pairs differ significantly "
                  "(McNemar, Holm-corrected, alpha = 0.05).", ""]
        if len(significant):
            lines += [_md_table(significant.head(10)[
                ["model_a", "model_b", "acc_a", "acc_b", "p_holm"]].round(4)), ""]
    lines += ["---", "", "Full tables are in this directory as CSVs. "
              "Start with `leaderboard.csv`, then `error_analysis.csv` to see what the "
              "models actually got wrong."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def build_reports(cfg: Config | None = None) -> dict[str, int]:
    """Write every report table. Returns {filename: row count} for what was produced."""
    cfg = cfg or Config.load(require_keys=False)
    cfg.make_dirs()
    ev = load_judged(cfg)
    responses = load_responses(cfg)
    graded = graded_only(ev)
    if graded.empty:
        raise ValueError(
            "No gradable rows found. Every judged row is missing a score — check "
            "results/judged/*.csv and the judge_error column."
        )

    written: dict[str, int] = {}

    def write(name: str, df: pd.DataFrame) -> None:
        if df is None or len(df) == 0:
            log.info("  (skipped %s - not enough data)", name)
            return
        df.to_csv(cfg.reports_dir / name, index=False)
        written[name] = len(df)

    by_standard = accuracy_table(graded, ["standard"])
    by_qtype = accuracy_table(graded, ["qtype"])
    sig = significance(graded)

    write("leaderboard.csv", leaderboard(graded, ev, responses))
    write("accuracy_by_standard.csv", by_standard)
    write("accuracy_by_ngss_standard.csv", accuracy_table(graded, ["ngss_standard"]))
    write("accuracy_by_qtype.csv", by_qtype)
    write("accuracy_by_standard_qtype.csv", accuracy_table(graded, ["standard", "qtype"]))
    write("accuracy_matrix.csv", accuracy_matrix(graded, "standard"))
    write("rubric_distribution.csv", rubric_distribution(graded))
    write("item_stats.csv", item_stats(graded))
    write("head_to_head.csv", head_to_head(graded))
    write("significance.csv", sig)
    write("run_variance.csv", run_variance(graded))
    write("token_usage.csv", token_usage(responses))
    write("token_usage_by_qtype.csv", token_usage(responses, ["qtype"]))
    write("latency.csv", latency(responses))
    write("refusals_and_errors.csv", refusals_and_errors(ev, responses))
    write("error_analysis.csv", error_analysis(graded))
    write("dataset_summary.csv", dataset_summary(cfg, ev))

    board = leaderboard(graded, ev, responses)
    (cfg.reports_dir / "summary.md").write_text(
        summary_markdown(cfg, board, graded, ev, by_qtype, by_standard, sig))
    written["summary.md"] = len(board)

    log.info("Wrote %d report(s) to %s", len(written), cfg.reports_dir)
    for name in sorted(written):
        log.info("  %-32s %5d rows", name, written[name])
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3: build the report tables.")
    parser.parse_args(argv)
    try:
        build_reports()
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
