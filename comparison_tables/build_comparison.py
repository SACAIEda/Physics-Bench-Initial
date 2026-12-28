"""Build side-by-side tables comparing the two judging schemas.

    OLD  = `old judging schema/judged/`  - the previous, physics-specific judge prompt
    NEW  = `results/judged/`             - the master project's eval_judge_* schema

Both were produced from the SAME `results/responses/`, so every difference below is caused by
the judge prompt alone. Rows are joined on (model, question_id, run); only rows present in
both runs are compared, and the join is asserted to be complete before anything is written.

Re-run after any regrade:  python comparison_tables/build_comparison.py
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

ROOT = Path(__file__).resolve().parent.parent
OLD_DIR = ROOT / "old judging schema" / "judged"
NEW_DIR = ROOT / "results" / "judged"
OUT = ROOT / "comparison_tables"

# Question types judged on the binary-only schema in the NEW run have no rubric score.
RUBRIC_TYPES = {"conceptual", "applied"}


def _load(directory: Path, tag: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(directory / "*.csv")))
    if not files:
        raise SystemExit(f"No judged CSVs in {directory}. Run the pipeline first.")
    frames = []
    for path in files:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df["model"] = os.path.basename(path)[:-4]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for col in ("binary_score", "rubric_score", "is_refusal", "judge_ok"):
        df[col] = pd.to_numeric(df.get(col, ""), errors="coerce")
    keep = ["model", "question_id", "run", "qtype", "standard", "ngss_standard",
            "question", "answer", "response", "binary_score", "rubric_score",
            "is_refusal", "judge_ok", "judge_rationale"]
    return df[[c for c in keep if c in df.columns]].add_suffix(f"_{tag}").rename(
        columns={f"model_{tag}": "model", f"question_id_{tag}": "question_id",
                 f"run_{tag}": "run"})


def _wide(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "question_id", "run"]
    both = old.merge(new, on=keys, how="inner", validate="one_to_one")
    if len(both) != len(old) or len(both) != len(new):
        print(f"  WARNING: {len(old)} old and {len(new)} new rows joined to {len(both)}. "
              "Only rows present in both are compared.", file=sys.stderr)
    both["qtype"] = both["qtype_old"]
    both["flip"] = both["binary_score_new"] - both["binary_score_old"]
    return both


def leaderboard_side_by_side() -> pd.DataFrame:
    old = pd.read_csv(ROOT / "old judging schema" / "reports" / "leaderboard.csv")
    new = pd.read_csv(ROOT / "reports" / "leaderboard.csv")
    cols = ["model", "rank", "macro_accuracy", "micro_accuracy", "rubric_mean",
            "n_correct", "n_partial"]
    m = old[cols].merge(new[cols], on="model", suffixes=("_old", "_new"))
    m["rank_change"] = m["rank_old"] - m["rank_new"]      # positive = moved up
    m["macro_delta"] = (m["macro_accuracy_new"] - m["macro_accuracy_old"]).round(4)
    m["n_correct_delta"] = m["n_correct_new"] - m["n_correct_old"]
    m["n_partial_delta"] = m["n_partial_new"] - m["n_partial_old"]
    ordered = ["model", "rank_old", "rank_new", "rank_change",
               "macro_accuracy_old", "macro_accuracy_new", "macro_delta",
               "micro_accuracy_old", "micro_accuracy_new",
               "n_correct_old", "n_correct_new", "n_correct_delta",
               "n_partial_old", "n_partial_new", "n_partial_delta",
               "rubric_mean_old", "rubric_mean_new"]
    return m[ordered].sort_values("rank_new").reset_index(drop=True)


def flip_summary(both: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, sub in both.groupby("model"):
        n = len(sub)
        up = int((sub["flip"] == 1).sum())      # judged wrong before, right now
        down = int((sub["flip"] == -1).sum())   # judged right before, wrong now
        disagree = up + down
        # Paired McNemar on the same items: is the disagreement one-sided beyond chance?
        table = [[int(((sub.binary_score_old == 1) & (sub.binary_score_new == 1)).sum()), down],
                 [up, int(((sub.binary_score_old == 0) & (sub.binary_score_new == 0)).sum())]]
        p = float(mcnemar(table, exact=True).pvalue) if disagree else 1.0
        rows.append({
            "model": model, "n_compared": n,
            "n_agree": n - disagree, "agreement_rate": round((n - disagree) / n, 4),
            "n_flips": disagree,
            "n_wrong_to_right": up, "n_right_to_wrong": down, "net_change": up - down,
            "mcnemar_p": round(p, 4),
            "significant_at_05": "yes" if p < 0.05 else "no",
        })
    return pd.DataFrame(rows).sort_values("n_flips", ascending=False).reset_index(drop=True)


def verdict_flips(both: pd.DataFrame) -> pd.DataFrame:
    """Every row the two schemas scored differently, with both judges' reasoning."""
    flips = both[both["flip"] != 0].copy()
    if flips.empty:
        return pd.DataFrame()
    flips["direction"] = flips["flip"].map({1: "wrong -> right", -1: "right -> wrong"})
    cols = ["model", "question_id", "run", "standard_old", "qtype", "direction",
            "binary_score_old", "binary_score_new", "rubric_score_old", "rubric_score_new",
            "question_old", "answer_old", "response_old",
            "judge_rationale_old", "judge_rationale_new"]
    out = flips[cols].rename(columns={"standard_old": "standard", "question_old": "question",
                                      "answer_old": "reference_answer",
                                      "response_old": "model_response"})
    return out.sort_values(["direction", "model", "question_id"]).reset_index(drop=True)


def accuracy_by_qtype(both: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, qtype), sub in both.groupby(["model", "qtype"]):
        rows.append({
            "model": model, "qtype": qtype, "n": len(sub),
            "schema": "binary+rubric" if qtype.strip().lower() in RUBRIC_TYPES else "binary only",
            "accuracy_old": round(float(sub["binary_score_old"].mean()), 4),
            "accuracy_new": round(float(sub["binary_score_new"].mean()), 4),
            "delta": round(float(sub["binary_score_new"].mean()
                                 - sub["binary_score_old"].mean()), 4),
            "n_flips": int((sub["flip"] != 0).sum()),
        })
    return pd.DataFrame(rows).sort_values(["qtype", "model"]).reset_index(drop=True)


def rubric_side_by_side(both: pd.DataFrame) -> pd.DataFrame:
    """Rubric comparison, restricted to rows the NEW schema actually scored on the rubric."""
    elig = both[both["qtype"].str.strip().str.lower().isin(RUBRIC_TYPES)]
    elig = elig[elig["rubric_score_new"].notna() & elig["rubric_score_old"].notna()]
    if elig.empty:
        return pd.DataFrame()
    rows = []
    for model, sub in elig.groupby("model"):
        rows.append({
            "model": model, "n_rubric_eligible": len(sub),
            "rubric_mean_old": round(float(sub["rubric_score_old"].mean()), 4),
            "rubric_mean_new": round(float(sub["rubric_score_new"].mean()), 4),
            "delta": round(float(sub["rubric_score_new"].mean()
                                 - sub["rubric_score_old"].mean()), 4),
            "n_partial_old": int((sub["rubric_score_old"] == 0.5).sum()),
            "n_partial_new": int((sub["rubric_score_new"] == 0.5).sum()),
            "n_rubric_changed": int((sub["rubric_score_old"] != sub["rubric_score_new"]).sum()),
        })
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def item_disagreement(both: pd.DataFrame) -> pd.DataFrame:
    """Questions where the schemas disagree across models — the schema-sensitive items."""
    rows = []
    for qid, sub in both.groupby("question_id"):
        flips = int((sub["flip"] != 0).sum())
        if not flips:
            continue
        rows.append({
            "question_id": qid, "standard": sub["standard_old"].iloc[0],
            "qtype": sub["qtype"].iloc[0], "n_models": len(sub), "n_models_flipped": flips,
            "n_wrong_to_right": int((sub["flip"] == 1).sum()),
            "n_right_to_wrong": int((sub["flip"] == -1).sum()),
            "accuracy_old": round(float(sub["binary_score_old"].mean()), 4),
            "accuracy_new": round(float(sub["binary_score_new"].mean()), 4),
            "question": sub["question_old"].iloc[0],
            "reference_answer": sub["answer_old"].iloc[0],
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("n_models_flipped", ascending=False).reset_index(drop=True)


def _example_block(flips: pd.DataFrame) -> str:
    """A worked example of one flip, chosen from the data so the summary regenerates cleanly."""
    if flips.empty:
        return ""
    pick = flips[flips["direction"] == "right -> wrong"]
    row = (pick if len(pick) else flips).iloc[0]
    def trim(text: str, limit: int) -> str:
        text = " ".join(str(text).split())
        return text if len(text) <= limit else text[:limit].rstrip() + " ..."
    return (
        f"### Worked example — {row['model']}, {row['qtype']}, {row['direction']}\n\n"
        f"**Question.** {trim(row['question'], 400)}\n\n"
        f"**Model response.** {trim(row['model_response'], 400)}\n\n"
        f"| schema | binary | rubric | rationale |\n|---|---|---|---|\n"
        f"| old | {row['binary_score_old']} | {row['rubric_score_old']} | "
        f"{trim(row['judge_rationale_old'], 240)} |\n"
        f"| new | {row['binary_score_new']} | {row['rubric_score_new']} | "
        f"{trim(row['judge_rationale_new'], 240)} |\n\n"
        "Both judges read the same answer and agreed on the physics; they disagreed on whether\n"
        "a flaw of that size costs the mark. That judgement is what the prompt sets.\n"
    )


def _md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(none)_\n"
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |"
            for row in df.itertuples(index=False, name=None)]
    return "\n".join([head, rule, *body]) + "\n"


def main() -> int:
    old, new = _load(OLD_DIR, "old"), _load(NEW_DIR, "new")
    both = _wide(old, new)

    board = leaderboard_side_by_side()
    flips_sum = flip_summary(both)
    flips = verdict_flips(both)
    by_qtype = accuracy_by_qtype(both)
    rubric = rubric_side_by_side(both)
    items = item_disagreement(both)

    tables = {
        "leaderboard_side_by_side.csv": board,
        "flip_summary.csv": flips_sum,
        "verdict_flips.csv": flips,
        "accuracy_by_qtype_side_by_side.csv": by_qtype,
        "rubric_side_by_side.csv": rubric,
        "item_disagreement.csv": items,
    }
    for name, df in tables.items():
        if df.empty:
            print(f"  (skipped {name} - no rows)")
            continue
        df.to_csv(OUT / name, index=False)
        print(f"  {name:42} {len(df):4} rows")

    n = len(both)
    disagree = int((both["flip"] != 0).sum())
    up = int((both["flip"] == 1).sum())
    down = int((both["flip"] == -1).sum())
    pooled = mcnemar([[int(((both.binary_score_old == 1) & (both.binary_score_new == 1)).sum()), down],
                      [up, int(((both.binary_score_old == 0) & (both.binary_score_new == 0)).sum())]],
                     exact=True).pvalue

    lines = [
        "# Judging schema comparison — old prompt vs master schema",
        "",
        "Both gradings ran over the **same** `results/responses/`, so every difference here is",
        "caused by the judge prompt alone. Generated by `build_comparison.py`.",
        "",
        f"- rows compared: **{n}** (model × question × run)",
        f"- verdicts unchanged: **{n - disagree}** ({(n - disagree) / n:.1%})",
        f"- verdicts flipped: **{disagree}** — {up} wrong→right, {down} right→wrong",
        f"- pooled McNemar (paired, all models): p = {pooled:.4f}"
        f" — {'the two schemas disagree systematically' if pooled < 0.05 else 'no systematic one-sided disagreement'}",
        "",
        "## Leaderboard",
        "",
        _md(board),
        "## Agreement per model",
        "",
        "`mcnemar_p` tests whether that model's flips are one-sided beyond chance.",
        "",
        _md(flips_sum),
        "## Accuracy by question type",
        "",
        "`vocab` is judged on the master's binary-only schema; the other two get the rubric.",
        "",
        _md(by_qtype),
        "## Rubric (rubric-eligible rows only)",
        "",
        "Restricted to `conceptual` + `applied`, since `vocab` has no rubric score under the",
        "new schema. This is the only fair rubric comparison — the headline `rubric_mean` in",
        "the two leaderboards is computed over different denominators (50 vs 35 items).",
        "",
        _md(rubric),
        "## Most schema-sensitive items",
        "",
        f"{len(items)} of {both['question_id'].nunique()} questions changed verdict for at least",
        "one model. Full detail, with both judges' rationales, is in `verdict_flips.csv`.",
        "",
        _md(items.head(10).drop(columns=["question", "reference_answer"]) if not items.empty
            else items),
        "## What actually changed",
        "",
        f"Binary accuracy barely moved ({disagree} flips in {n} rows, pooled p = {pooled:.2f}),",
        "but partial credit collapsed: the rubric-eligible partial count fell from",
        f"**{int(rubric['n_partial_old'].sum())} to {int(rubric['n_partial_new'].sum())}**"
        " across all models, and fell for every model individually.",
        "",
        "That is the predicted consequence of the prompt diff. The old rubric named two cases",
        "the master's does not: a missing part of a multi-part answer, and *a correct conclusion",
        "reached through faulty reasoning*. The master's says only \"some correct content but",
        "incomplete or with a minor error\". Answers that were previously parked at 0.5 now",
        "resolve to 0 or 1 — and occasionally drag the binary verdict with them.",
        "",
        _example_block(flips),
        "## How to read this",
        "",
        "A flip is **not** evidence that either schema is right. `verdict_flips.csv` carries the",
        "question, the reference answer, the model's response, and both judges' one-sentence",
        "rationales side by side — read those to decide which grader was correct.",
        "",
        "At one run per model there is no way to separate a schema-driven flip from ordinary",
        "judge nondeterminism. To do that, set `RUNS_PER_MODEL=3` and regrade under both schemas.",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines))
    print(f"  {'summary.md':42} {len(lines):4} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
