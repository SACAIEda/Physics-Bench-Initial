"""Stage 1 — collect answers from every model under test.

Each model answers every question `RUNS_PER_MODEL` times under an identical protocol
(same system prompt, same decoding settings, zero-shot, question only). Output is one CSV
per model in `results/responses/`, resumable per (question_id, run): interrupt it and re-run
the same command and it only pays for the rows it is missing.

Failed and empty responses are KEPT as rows rather than dropped, so refusals and API errors
stay visible in the reports instead of silently shrinking a model's denominator.

Progress is shown as a single bar spanning every model in the stage, so the percentage and
ETA describe the whole job rather than restarting at each model.

CLI:  python -m src.run_models [--models a,b] [--limit N] [--fresh]
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

import pandas as pd
from tqdm import tqdm

from src import prompts
from src.concurrency import parallel_map
from src.config import Config, ConfigError, ResolvedModel
from src.dataset import DatasetError, load_for_run
from src.llm_client import LLMClient
from src.utils import CheckpointWriter, get_logger

log = get_logger("run_models")

RESPONSE_COLUMNS = [
    "question_id", "standard", "ngss_standard", "qtype", "run",
    "response", "model_id", "model_label", "finish_reason",
    "is_error", "error", "latency_s",
    # Actual provider-reported token counts, not local estimates:
    "prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens",
]


@dataclass
class Plan:
    """One model's work for this stage, with the already-finished rows subtracted."""

    model: ResolvedModel
    writer: CheckpointWriter
    pending: list[dict]
    total: int
    errors: int = field(default=0)

    @property
    def done(self) -> int:
        return self.total - len(self.pending)


def plan_model(cfg: Config, model: ResolvedModel, gt: pd.DataFrame,
               *, fresh: bool = False) -> Plan:
    """Work out what still needs answering for one model, without calling anything."""
    writer = CheckpointWriter(cfg.responses_dir / f"{model.key}.csv",
                              key_cols=["question_id", "run"], columns=RESPONSE_COLUMNS,
                              flush_every=cfg.checkpoint_flush_every, fresh=fresh)
    tasks = [{"question_id": row["question_id"], "run": run, "_row": row}
             for _, row in gt.iterrows()
             for run in range(1, cfg.runs_per_model + 1)]
    return Plan(model=model, writer=writer, pending=writer.pending(tasks), total=len(tasks))


def execute(cfg: Config, client: LLMClient, plan: Plan, bar: tqdm | None = None) -> pd.DataFrame:
    """Answer everything still pending for one model, advancing `bar` as rows land."""
    model = plan.model
    if not plan.pending:
        return plan.writer.close()

    def _task(task: dict) -> dict:
        row = task["_row"]
        result = client.complete(
            model.model_id,
            system=prompts.ANSWER_SYSTEM_PROMPT,
            user=prompts.answer_prompt(str(row["question"])),
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )
        return {
            "question_id": row["question_id"],
            "standard": row["standard"],
            "ngss_standard": row["ngss_standard"],
            "qtype": row["qtype"],
            "run": task["run"],
            "response": result.text,
            "model_id": model.model_id,
            "model_label": model.label,
            "finish_reason": result.finish_reason,
            "is_error": int(not result.ok),
            "error": result.error,
            "latency_s": result.latency_s,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "reasoning_tokens": result.reasoning_tokens,
            "total_tokens": result.total_tokens,
        }

    def _landed(index: int, task: dict, row: dict) -> None:
        plan.writer.add(row)
        if row["is_error"]:
            plan.errors += 1
            if bar is not None:
                bar.set_postfix(errors=plan.errors, refresh=False)

    parallel_map(_task, plan.pending, max_workers=cfg.max_parallel_requests,
                 desc=f"answer {model.label}", on_result=_landed, progress=bar)
    return plan.writer.close()


def run_model(cfg: Config, client: LLMClient, model: ResolvedModel, gt: pd.DataFrame,
              *, fresh: bool = False) -> pd.DataFrame:
    """Answer every (question, run) for a single model, with its own progress bar."""
    plan = plan_model(cfg, model, gt, fresh=fresh)
    with tqdm(total=len(plan.pending), unit="req", desc=f"answer {model.label}",
              dynamic_ncols=True, leave=True) as bar:
        return execute(cfg, client, plan, bar)


def run_models(cfg: Config | None = None, *, models: list[str] | None = None,
               limit: int | None = None, fresh: bool = False) -> None:
    cfg = cfg or Config.load()
    cfg.make_dirs()
    gt = load_for_run(cfg, limit=limit)
    client = LLMClient(cfg)
    selected = _select(cfg, models)

    plans = [plan_model(cfg, model, gt, fresh=fresh) for model in selected]
    pending = sum(len(p.pending) for p in plans)
    total = sum(p.total for p in plans)
    log.info("Answers: %d model(s) x %d question(s) x %d run(s) = %d request(s); "
             "%d already done, %d to do (%d in parallel).",
             len(plans), len(gt), cfg.runs_per_model, total, total - pending, pending,
             cfg.max_parallel_requests)
    if not pending:
        log.info("Nothing to do - every answer is already collected.")
        return

    # One bar for the whole stage: the ETA covers all models, not just the current one.
    with tqdm(total=pending, unit="req", desc="answers", dynamic_ncols=True,
              smoothing=0.05) as bar:
        for index, plan in enumerate(plans, start=1):
            bar.set_description(f"answers [{index}/{len(plans)}] {plan.model.label}")
            execute(cfg, client, plan, bar)
    # Logged after the bar closes so progress output stays on one clean line.
    for plan in plans:
        log.info("  %-32s %4d row(s), %d API error(s)", plan.model.label, plan.total, plan.errors)


def _select(cfg: Config, models: list[str] | None) -> list[ResolvedModel]:
    """Resolve an optional --models subset against the configured benchmark models."""
    if not models:
        return cfg.benchmark_models
    unknown = [m for m in models if m not in cfg.benchmark_model_ids]
    if unknown:
        raise ConfigError(
            f"--models named {unknown}, which are not in BENCHMARK_MODELS "
            f"({cfg.benchmark_model_ids})."
        )
    return [cfg.model(m) for m in models]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1: collect answers from every model.")
    parser.add_argument("--models", help="Comma-separated subset of BENCHMARK_MODELS.")
    parser.add_argument("--limit", type=int, help="Only use the first N questions (smoke test).")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore existing results (the old file is moved to _backups/).")
    args = parser.parse_args(argv)
    models = [m.strip() for m in args.models.split(",")] if args.models else None
    try:
        run_models(models=models, limit=args.limit, fresh=args.fresh)
    except (ConfigError, DatasetError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
