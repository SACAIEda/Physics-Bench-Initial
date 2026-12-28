"""Load every model and run setting from `.env` — there is no other config file.

A "model" is just an id string in `BENCHMARK_MODELS` (or `JUDGE_MODEL`). Each id is
resolved into a `ResolvedModel` carrying the base_url / api_key / decoding behaviour it
should be called with: the global `OPENAI_BASE_URL` + `OPENAI_API_KEY` by default, or a
per-model `MODEL__<SLUG>__*` override when you want to mix providers in one benchmark.

Swapping which LLMs are benchmarked is therefore a `.env` edit, never a code change.

CLI:  python -m src.config --check
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = REPO_ROOT / ".env"


class ConfigError(Exception):
    """Raised when .env is missing something the run needs."""


def model_slug(model_id: str) -> str:
    """Env-variable slug for a model id: uppercase, non-alphanumerics -> underscore.

    `gpt-oss-120b` -> `GPT_OSS_120B`, so its overrides are `MODEL__GPT_OSS_120B__*`.
    """
    return re.sub(r"[^A-Za-z0-9]+", "_", model_id).strip("_").upper()


def model_key(model_id: str) -> str:
    """Filename-safe key for a model id, used to name its result CSVs.

    Provider-prefixed ids (`meta-llama/llama-3.3-70b`) contain a slash, which cannot go in
    a filename, so every unsafe character collapses to an underscore.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_")


# --------------------------------------------------------------------------- #
# .env readers. A BLANK value means "unset" everywhere, which for temperature and
# max_tokens specifically means "do not send this parameter at all".
# --------------------------------------------------------------------------- #
def _raw(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _str(name: str, default: str = "") -> str:
    return _raw(name) or default


def _int(name: str, default: int) -> int:
    value = _raw(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a whole number, got {value!r}.") from exc


def _float(name: str, default: float) -> float:
    value = _raw(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {value!r}.") from exc


def _float_or_none(name: str) -> float | None:
    """None means: omit the parameter, let the model use its own default."""
    value = _raw(name)
    if not value:
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number or blank, got {value!r}.") from exc


def _int_or_none(name: str) -> int | None:
    """None means: omit the parameter (no output cap)."""
    value = _raw(name)
    if not value:
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a whole number or blank, got {value!r}.") from exc


def _bool(name: str, default: bool = False) -> bool:
    value = _raw(name).lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


def _csv_list(name: str) -> list[str]:
    """Parse a comma-separated env var, dropping blanks and duplicates (order preserved)."""
    seen: list[str] = []
    for part in _raw(name).split(","):
        item = part.strip()
        if item and item not in seen:
            seen.append(item)
    return seen


def _qtype_set(name: str, default: str) -> frozenset[str]:
    """Parse a comma-separated set of question types, matched case-insensitively.

    Mirrors the master project's `grading.rubric_for`. Qtype is free-form text in the ground
    truth, so both sides are folded to lowercase rather than compared literally.
    """
    raw = _raw(name) or default
    return frozenset(part.strip().lower() for part in raw.split(",") if part.strip())


@dataclass(frozen=True)
class ResolvedModel:
    """One model id with everything needed to call it."""

    key: str                       # filename-safe; names its CSV in results/
    model_id: str                  # what the API is asked for
    base_url: str
    api_key: str
    label: str                     # display name used in reports
    temperature: float | None = None
    omit_temperature: bool = False


@dataclass
class Config:
    """Every setting for a benchmark run, resolved from .env."""

    base_url: str
    api_key: str
    benchmark_model_ids: list[str]
    judge_model_id: str
    runs_per_model: int
    max_parallel_requests: int
    request_timeout: float
    max_retry_attempts: int
    retry_backoff_seconds: float
    retry_max_backoff: float
    checkpoint_flush_every: int
    temperature: float | None
    max_tokens: int | None
    judge_temperature: float | None
    judge_max_tokens: int | None
    ground_truth: Path
    results_dir: Path
    reports_dir: Path
    rubric_for: frozenset[str] = frozenset({"conceptual", "applied"})
    models: dict[str, ResolvedModel] = field(default_factory=dict)

    # ---- derived paths ------------------------------------------------------
    @property
    def responses_dir(self) -> Path:
        return self.results_dir / "responses"

    @property
    def judged_dir(self) -> Path:
        return self.results_dir / "judged"

    @property
    def runs_dir(self) -> Path:
        return self.results_dir / "_runs"

    @property
    def normalized_ground_truth(self) -> Path:
        return self.ground_truth.parent / "_ground_truth_normalized.csv"

    # ---- accessors ----------------------------------------------------------
    @property
    def benchmark_models(self) -> list[ResolvedModel]:
        return [self.models[m] for m in self.benchmark_model_ids]

    @property
    def judge(self) -> ResolvedModel:
        return self.models[self.judge_model_id]

    def model(self, model_id: str) -> ResolvedModel:
        if model_id not in self.models:
            raise ConfigError(
                f"Model {model_id!r} is not configured. Add it to BENCHMARK_MODELS in .env."
            )
        return self.models[model_id]

    def make_dirs(self) -> None:
        for path in (self.responses_dir, self.judged_dir, self.runs_dir, self.reports_dir):
            path.mkdir(parents=True, exist_ok=True)

    # ---- loading ------------------------------------------------------------
    @classmethod
    def load(cls, env_path: Path | None = None, *, require_keys: bool = True) -> "Config":
        """Read .env and resolve everything, failing fast with an actionable message."""
        path = env_path or ENV_PATH
        load_dotenv(path)  # does not override variables already set in the environment

        benchmark_ids = _csv_list("BENCHMARK_MODELS")
        judge_id = _str("JUDGE_MODEL")
        if not benchmark_ids:
            raise ConfigError(
                "BENCHMARK_MODELS is empty. Set it in .env to a comma-separated list of "
                "model ids, e.g. BENCHMARK_MODELS=gpt-oss-120b,llama-3.3-70b-instruct "
                f"(expected .env at {path})."
            )
        if not judge_id:
            raise ConfigError("JUDGE_MODEL is not set in .env. It grades the benchmark answers.")

        runs = _int("RUNS_PER_MODEL", 1)
        if runs < 1:
            raise ConfigError(f"RUNS_PER_MODEL must be at least 1, got {runs}.")
        parallel = _int("MAX_PARALLEL_REQUESTS", 4)
        if parallel < 1:
            raise ConfigError(f"MAX_PARALLEL_REQUESTS must be at least 1, got {parallel}.")

        cfg = cls(
            base_url=_str("OPENAI_BASE_URL"),
            api_key=_str("OPENAI_API_KEY"),
            benchmark_model_ids=benchmark_ids,
            judge_model_id=judge_id,
            runs_per_model=runs,
            max_parallel_requests=parallel,
            request_timeout=_float("REQUEST_TIMEOUT", 120.0),
            max_retry_attempts=_int("MAX_RETRY_ATTEMPTS", 5),
            retry_backoff_seconds=_float("RETRY_BACKOFF_SECONDS", 2.0),
            retry_max_backoff=_float("RETRY_MAX_BACKOFF", 60.0),
            checkpoint_flush_every=_int("CHECKPOINT_FLUSH_EVERY", 25),
            temperature=_float_or_none("TEMPERATURE"),
            max_tokens=_int_or_none("MAX_TOKENS"),
            judge_temperature=_float_or_none("JUDGE_TEMPERATURE"),
            judge_max_tokens=_int_or_none("JUDGE_MAX_TOKENS"),
            ground_truth=_path("GROUND_TRUTH", "data/ground_truth.csv"),
            results_dir=_path("RESULTS_DIR", "results"),
            reports_dir=_path("REPORTS_DIR", "reports"),
            rubric_for=_qtype_set("RUBRIC_FOR", "conceptual,applied"),
        )
        cfg._resolve_models(require_keys=require_keys, env_path=path)
        return cfg

    def _resolve_models(self, *, require_keys: bool, env_path: Path) -> None:
        missing: list[str] = []
        for model_id in [*self.benchmark_model_ids, self.judge_model_id]:
            if model_id in self.models:
                continue
            slug = model_slug(model_id)
            base_url = _str(f"MODEL__{slug}__BASE_URL", self.base_url)
            api_key = _str(f"MODEL__{slug}__API_KEY", self.api_key)
            if require_keys and not api_key:
                missing.append(
                    f"{model_id} (set OPENAI_API_KEY, or MODEL__{slug}__API_KEY for just this model)"
                )
            if require_keys and not base_url:
                missing.append(
                    f"{model_id} (set OPENAI_BASE_URL, or MODEL__{slug}__BASE_URL for just this model)"
                )
            self.models[model_id] = ResolvedModel(
                key=model_key(model_id),
                model_id=model_id,
                base_url=base_url,
                api_key=api_key or "missing",
                label=_str(f"MODEL__{slug}__LABEL", model_id),
                temperature=_float_or_none(f"MODEL__{slug}__TEMPERATURE"),
                omit_temperature=_bool(f"MODEL__{slug}__OMIT_TEMPERATURE"),
            )
        if missing:
            raise ConfigError(
                "Missing API configuration for these models:\n  - "
                + "\n  - ".join(missing)
                + f"\nAdd them to {env_path} (see .env.example)."
            )
        # Distinct model ids can still collide once made filename-safe, which would make two
        # models overwrite each other's result CSV. Catch that here rather than at write time.
        by_key: dict[str, list[str]] = {}
        for model in self.models.values():
            by_key.setdefault(model.key, []).append(model.model_id)
        clashes = {k: v for k, v in by_key.items() if len(v) > 1}
        if clashes:
            raise ConfigError(
                "These model ids collapse to the same result-file name: "
                + "; ".join(f"{k} <- {v}" for k, v in clashes.items())
                + ". Rename one, or give it a distinct id."
            )


def _path(name: str, default: str) -> Path:
    """Resolve a path env var against the project root (absolute paths pass through)."""
    raw = _str(name, default)
    path = Path(raw).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate .env and print the resolved setup.")
    parser.add_argument("--check", action="store_true", help="Validate and print a summary.")
    parser.parse_args(argv)
    try:
        cfg = Config.load()
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 1

    if ENV_PATH.exists():
        print(f"Configuration OK  (read from {ENV_PATH})\n")
    else:
        # Settings can also come from the shell, but that is rarely what someone intends.
        print(f"Configuration OK, but no .env file exists at {ENV_PATH}\n"
              "  (values came from the environment; run `cp .env.example .env` to persist them)\n")
    print(f"  ground truth  : {cfg.ground_truth}"
          f"{'' if cfg.ground_truth.exists() else '   [MISSING - drop your CSV here]'}")
    print(f"  results dir   : {cfg.results_dir}")
    print(f"  reports dir   : {cfg.reports_dir}")
    print(f"\n  runs/model    : {cfg.runs_per_model}")
    print(f"  parallel reqs : {cfg.max_parallel_requests}")
    print(f"  temperature   : {'(omitted - model default)' if cfg.temperature is None else cfg.temperature}")
    print(f"  max tokens    : {'(omitted - no cap)' if cfg.max_tokens is None else cfg.max_tokens}")
    print(f"  rubric for    : {', '.join(sorted(cfg.rubric_for)) or '(none - binary only)'}"
          "   [other question types get the binary-only judge schema]")

    judge_name = cfg.judge.label
    if cfg.judge.label != cfg.judge.model_id:
        judge_name += f"  [{cfg.judge.model_id}]"
    print(f"\n  judge         : {judge_name}")
    print(f"                  {cfg.judge.base_url}")
    print(f"\n  models under test ({len(cfg.benchmark_model_ids)}):")
    for m in cfg.benchmark_models:
        print(f"    - {m.model_id:<40} override slug: MODEL__{model_slug(m.model_id)}__*")
        if m.base_url != cfg.base_url:
            print(f"      base_url override: {m.base_url}")
        if m.omit_temperature:
            print("      temperature: omitted for this model")
        elif m.temperature is not None:
            print(f"      temperature: pinned to {m.temperature}")

    if cfg.judge_model_id in cfg.benchmark_model_ids:
        print(f"\n  NOTE: the judge ({cfg.judge_model_id}) is also under test. It will be grading "
              "its own answers, which biases its score. Consider a separate judge.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
