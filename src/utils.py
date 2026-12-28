"""Shared helpers: logging, CSV I/O, and checkpoint/resume.

Checkpoint/resume model
-----------------------
Every stage writes a CSV keyed by a stable id (here: question_id + run). A CheckpointWriter
loads any existing rows on construction, exposes the already-completed keys so callers skip
finished work, and appends new rows, flushing periodically. Re-running an interrupted
command therefore resumes where it left off instead of re-paying for every API call; pass
`fresh=True` to start clean.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def ensure_parent(path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def backup_file(path: Path) -> Path | None:
    """Move an existing file into a sibling `_backups/` dir with a timestamped name, so a
    `--fresh` wipe is always RECOVERABLE instead of a permanent delete.

    Returns the backup path, or None if the file did not exist. Backups live in a subdir so
    the pipeline's non-recursive `*.csv` scans never pick them up as data.
    """
    path = Path(path)
    if not path.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    backup_dir = path.parent / "_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    dest = backup_dir / f"{path.stem}.{stamp}{path.suffix}"
    path.replace(dest)  # atomic move within the same filesystem
    return dest


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV, keeping every field as text so ids never get coerced to numbers."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Expected input {path} not found. Run the prior pipeline stage first."
        )
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def to_float_or_none(value: object) -> float | None:
    """Coerce a setting to float, or None if unset/blank.

    None means "do not send this parameter", so the model uses its own default — important
    for models that reject an explicit temperature or require a specific one.
    """
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return float(value)


def to_int_or_none(value: object) -> int | None:
    """Coerce a setting to int, or None if unset/blank (e.g. no max_tokens cap)."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return int(value)


class CheckpointWriter:
    """Append-only, resumable CSV writer keyed by one or more id columns."""

    def __init__(
        self,
        path: Path,
        key_cols: Sequence[str],
        columns: Sequence[str],
        *,
        flush_every: int = 25,
        fresh: bool = False,
    ) -> None:
        self.path = Path(path)
        self.key_cols = list(key_cols)
        self.columns = list(columns)
        self.flush_every = max(1, flush_every)
        self._buffer: list[dict] = []
        ensure_parent(self.path)
        if fresh and self.path.exists():
            # Don't delete on --fresh: move the old file to _backups/ so a wipe is recoverable.
            dest = backup_file(self.path)
            if dest is not None:
                get_logger("checkpoint").info(
                    "fresh: backed up %s -> %s (delete _backups/ once you're sure).",
                    self.path.name, dest)
        if self.path.exists():
            self._existing = pd.read_csv(self.path, dtype=str, keep_default_na=False)
        else:
            self._existing = pd.DataFrame(columns=self.columns)
        self._done: set[tuple] = self._load_done()

    def _load_done(self) -> set[tuple]:
        if self._existing.empty or not set(self.key_cols).issubset(self._existing.columns):
            return set()
        return {
            tuple(str(v) for v in vals)
            for vals in self._existing[self.key_cols].itertuples(index=False, name=None)
        }

    def _key(self, row: dict) -> tuple:
        return tuple(str(row[c]) for c in self.key_cols)

    @property
    def n_existing(self) -> int:
        return len(self._done)

    def is_done(self, row: dict) -> bool:
        return self._key(row) in self._done

    def pending(self, rows: Iterable[dict]) -> list[dict]:
        """The subset of `rows` not already present in the file."""
        return [r for r in rows if self._key(r) not in self._done]

    def add(self, row: dict) -> None:
        self._buffer.append(row)
        if len(self._buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        df = pd.DataFrame(self._buffer, columns=self.columns)
        header = not self.path.exists() or self.path.stat().st_size == 0
        df.to_csv(self.path, mode="a", header=header, index=False)
        self._buffer.clear()

    def close(self) -> pd.DataFrame:
        """Flush and return the complete file contents (existing + newly written)."""
        self.flush()
        if self.path.exists():
            return pd.read_csv(self.path, dtype=str, keep_default_na=False)
        return pd.DataFrame(columns=self.columns)

    def __enter__(self) -> "CheckpointWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.flush()
