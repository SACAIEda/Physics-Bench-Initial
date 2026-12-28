"""Load and normalize the ground-truth physics corpus.

Expected columns in `data/ground_truth.csv` (header matching is case- and
whitespace-insensitive, so `NGSS standard` and `ngss_standard` both work):

    Standard       -> standard        coarse grouping (topic / unit)
    NGSS Standard  -> ngss_standard   fine grouping (e.g. HS-PS2-1)
    Qtype          -> qtype           question type, free-form text
    Question       -> question        the prompt sent to each model
    Answer         -> answer          the reference answer, shown ONLY to the judge

The file has no id column, but the resume machinery needs a stable key per item, so one is
derived from the question text itself. That choice matters: because ids are content-derived
rather than positional, you can re-sort your CSV or insert rows mid-run without invalidating
work that has already been paid for.

CLI:  python -m src.dataset --check
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

from src.config import Config, ConfigError
from src.utils import get_logger

log = get_logger("dataset")

# Internal name -> the header we expect to find in your CSV.
COLUMN_MAP = {
    "standard": "Standard",
    "ngss_standard": "NGSS Standard",
    "qtype": "Qtype",
    "question": "Question",
    "answer": "Answer",
}
COLUMNS = list(COLUMN_MAP)
# Grouping columns carried through every downstream stage so reports can cut by them.
GROUP_COLUMNS = ["standard", "ngss_standard", "qtype"]


class DatasetError(Exception):
    """Raised when the ground-truth file is missing or malformed."""


def _canonical(name: str) -> str:
    """Fold a header to a comparison key: lowercase alphanumerics only."""
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def question_id(question: str) -> str:
    """Stable, content-derived id for a question.

    Whitespace is collapsed first so a reflowed or re-indented question keeps its id.
    """
    normalized = re.sub(r"\s+", " ", str(question)).strip().lower()
    return "q" + hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]


def _resolve_headers(df: pd.DataFrame) -> dict[str, str]:
    """Map each internal column name to the actual header in the file."""
    available = {_canonical(c): c for c in df.columns}
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for internal, expected in COLUMN_MAP.items():
        actual = available.get(_canonical(expected)) or available.get(internal)
        if actual is None:
            missing.append(expected)
        else:
            resolved[internal] = actual
    if missing:
        raise DatasetError(
            f"Ground truth is missing required column(s): {missing}.\n"
            f"Found: {list(df.columns)}\n"
            f"Expected headers: {list(COLUMN_MAP.values())}"
        )
    return resolved


def _assign_ids(questions: pd.Series) -> list[str]:
    """Assign a question_id per row, suffixing exact duplicates so keys stay unique."""
    seen: dict[str, int] = {}
    ids: list[str] = []
    for q in questions:
        base = question_id(q)
        seen[base] = seen.get(base, 0) + 1
        ids.append(base if seen[base] == 1 else f"{base}-{seen[base]}")
    return ids


def load_ground_truth(path: Path, *, limit: int | None = None,
                      write_normalized: Path | None = None) -> pd.DataFrame:
    """Read the corpus and return it with normalized columns plus a `question_id`.

    `limit` keeps only the first N rows — used by `--limit` for cheap end-to-end smoke runs.
    """
    path = Path(path)
    if not path.exists():
        raise DatasetError(
            f"Ground truth not found at {path}.\n"
            f"Drop your CSV there with columns: {', '.join(COLUMN_MAP.values())}"
        )
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if raw.empty:
        raise DatasetError(f"Ground truth at {path} has no rows.")

    headers = _resolve_headers(raw)
    df = pd.DataFrame({internal: raw[actual].fillna("").astype(str).str.strip()
                       for internal, actual in headers.items()})

    # Items with no question or no reference answer cannot be scored, so drop them loudly
    # rather than letting them show up later as mysterious zeros.
    usable = (df["question"] != "") & (df["answer"] != "")
    if (~usable).any():
        log.warning("Dropped %d row(s) with an empty Question or Answer.", int((~usable).sum()))
        df = df[usable]
    if df.empty:
        raise DatasetError(f"No usable rows in {path} (every row had an empty Question or Answer).")

    df = df.reset_index(drop=True)
    df.insert(0, "question_id", _assign_ids(df["question"]))
    dupes = int(df["question_id"].str.contains("-", regex=False).sum())
    if dupes:
        log.warning("%d duplicate question text(s) found; each was given a distinct id.", dupes)

    if limit is not None and limit > 0:
        df = df.head(limit).reset_index(drop=True)

    if write_normalized is not None:
        Path(write_normalized).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(write_normalized, index=False)

    log.info("Loaded %d question(s) from %s | %d standard(s), %d NGSS standard(s), %d type(s).",
             len(df), path.name, df["standard"].nunique(),
             df["ngss_standard"].nunique(), df["qtype"].nunique())
    return df


def load_for_run(cfg: Config, *, limit: int | None = None) -> pd.DataFrame:
    """Load the corpus for a benchmark run and write the audit copy with assigned ids."""
    return load_ground_truth(cfg.ground_truth, limit=limit,
                             write_normalized=cfg.normalized_ground_truth)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and summarize the ground truth.")
    parser.add_argument("--check", action="store_true", help="Validate and print a summary.")
    parser.add_argument("--limit", type=int, help="Only consider the first N rows.")
    args = parser.parse_args(argv)
    try:
        cfg = Config.load(require_keys=False)
        df = load_for_run(cfg, limit=args.limit)
    except (ConfigError, DatasetError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\n{len(df)} questions loaded from {cfg.ground_truth}")
    print(f"ids written to {cfg.normalized_ground_truth}\n")
    print("By Standard:")
    print(df["standard"].value_counts().to_string())
    print("\nBy Qtype:")
    print(df["qtype"].value_counts().to_string())
    print(f"\nDistinct NGSS Standards: {df['ngss_standard'].nunique()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
