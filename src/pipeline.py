"""Run the whole benchmark: answers -> judging -> reports.

Each stage is independently resumable, so `--all` can be interrupted and restarted without
re-paying for completed API calls. Every invocation writes a log and a JSON manifest to
`results/_runs/`, so any number in `reports/` can be traced back to the run, models, and
settings that produced it.

CLI:
    python -m src.pipeline --all                 # every stage
    python -m src.pipeline --stage judge         # one stage
    python -m src.pipeline --all --limit 10      # cheap end-to-end smoke test
    python -m src.pipeline --all --fresh         # ignore checkpoints (old files backed up)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

from src.config import Config, ConfigError
from src.dataset import DatasetError
from src.judge import judge_all
from src.report import build_reports
from src.run_models import run_models
from src.utils import LOG_FORMAT, get_logger

log = get_logger("pipeline")

STAGES = ("responses", "judge", "report")
STAGE_LABELS = {
    "responses": "collecting answers from the models under test",
    "judge": "grading those answers against your reference answers",
    "report": "building the report tables",
}


def _attach_file_log(path: Path) -> logging.Handler:
    """Tee every module's log output to the run's log file as well as the console."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%H:%M:%S"))
    handler.setLevel(logging.INFO)
    logging.getLogger().addHandler(handler)
    for name in ("pipeline", "run_models", "judge", "report", "dataset", "checkpoint"):
        get_logger(name).addHandler(handler)
    return handler


def _manifest(cfg: Config, stages: list[str], completed: list[str],
              models: list[str] | None, limit: int | None, elapsed: float) -> dict:
    """A record of exactly what produced the current reports."""
    def _count(directory: Path) -> dict[str, int]:
        counts = {}
        for path in sorted(directory.glob("*.csv")):
            with path.open(encoding="utf-8") as handle:
                counts[path.name] = max(0, sum(1 for _ in handle) - 1)
        return counts

    return {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed, 1),
        "stages_requested": stages,
        "stages_completed": completed,
        "benchmark_models": models or cfg.benchmark_model_ids,
        "judge_model": cfg.judge_model_id,
        "runs_per_model": cfg.runs_per_model,
        "max_parallel_requests": cfg.max_parallel_requests,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "judge_temperature": cfg.judge_temperature,
        "question_limit": limit,
        "ground_truth": str(cfg.ground_truth),
        "base_url": cfg.base_url,
        "response_rows": _count(cfg.responses_dir),
        "judged_rows": _count(cfg.judged_dir),
        "reports": sorted(p.name for p in cfg.reports_dir.glob("*")),
    }


def run_pipeline(*, stages: list[str], models: list[str] | None = None,
                 limit: int | None = None, fresh: bool = False,
                 regrade_failed: bool = False) -> dict:
    # Only the API stages need credentials; report-only runs work without them.
    needs_api = bool({"responses", "judge"} & set(stages))
    cfg = Config.load(require_keys=needs_api)
    cfg.make_dirs()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    handler = _attach_file_log(cfg.runs_dir / f"{stamp}.log")
    started = time.monotonic()
    completed: list[str] = []
    log.info("Starting stages %s | judge=%s | runs/model=%d | parallel=%d",
             stages, cfg.judge_model_id, cfg.runs_per_model, cfg.max_parallel_requests)
    try:
        for number, stage in enumerate(stages, start=1):
            log.info("%s", "=" * 72)
            log.info("Stage %d/%d - %s", number, len(stages), STAGE_LABELS[stage])
            log.info("%s", "=" * 72)
            stage_started = time.monotonic()
            if stage == "responses":
                run_models(cfg, models=models, limit=limit, fresh=fresh)
            elif stage == "judge":
                judge_all(cfg, models=models, limit=limit, fresh=fresh,
                          regrade_failed=regrade_failed)
            elif stage == "report":
                build_reports(cfg)
            completed.append(stage)
            log.info("Stage %d/%d finished in %.1fs.", number, len(stages),
                     time.monotonic() - stage_started)
    finally:
        elapsed = time.monotonic() - started
        manifest = _manifest(cfg, stages, completed, models, limit, elapsed)
        manifest_path = cfg.runs_dir / f"{stamp}.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))
        (cfg.runs_dir / "latest.json").write_text(json.dumps(manifest, indent=2))
        if completed == stages:
            log.info("Finished in %.1fs. Manifest: %s", elapsed, manifest_path)
            if "report" in completed:
                log.info("Reports are in %s - start with summary.md and leaderboard.csv.",
                         cfg.reports_dir)
        else:
            log.warning("Stopped after %.1fs having completed %s of %s. Manifest: %s",
                        elapsed, completed or "no stages", stages, manifest_path)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the physics benchmark end to end.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument("--all", action="store_true", help="Run every stage.")
    parser.add_argument("--stage", action="append", choices=STAGES,
                        help="Run just this stage (repeatable).")
    parser.add_argument("--models", help="Comma-separated subset of BENCHMARK_MODELS.")
    parser.add_argument("--limit", type=int, help="Only use the first N questions.")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore existing results (old files are moved to _backups/).")
    parser.add_argument("--regrade-failed", action="store_true",
                        help="Retry only the rows the judge could not score.")
    args = parser.parse_args(argv)

    if not args.all and not args.stage:
        parser.error("pass --all, or --stage {" + ",".join(STAGES) + "}")
    stages = list(STAGES) if args.all else [s for s in STAGES if s in set(args.stage)]
    models = [m.strip() for m in args.models.split(",")] if args.models else None

    try:
        run_pipeline(stages=stages, models=models, limit=args.limit, fresh=args.fresh,
                     regrade_failed=args.regrade_failed)
    except (ConfigError, DatasetError, FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command to resume where it stopped.",
              file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
