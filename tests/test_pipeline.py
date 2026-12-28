"""Offline tests for the benchmark pipeline — no API calls, no keys required.

The LLM client is replaced with a scripted stub, so every stage runs end to end against
deterministic "model" output. That covers the parts most likely to break silently in a real
run: id stability, resume, judge parsing, the refusal policy, and report generation.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from src import judge as judge_mod
from src import report as report_mod
from src import run_models as run_mod
from src.config import Config, ConfigError, model_key, model_slug
from src.dataset import DatasetError, load_ground_truth, question_id
from src.llm_client import LLMResult, parse_json
from src.utils import CheckpointWriter

GT_ROWS = [
    ("Forces", "HS-PS2-1", "recall", "What is Newton's second law?", "F = ma."),
    ("Forces", "HS-PS2-1", "applied", "A 2 kg mass accelerates at 3 m/s^2. What net force?", "6 N."),
    ("Energy", "HS-PS3-1", "recall", "State the law of conservation of energy.",
     "Energy is neither created nor destroyed, only transformed."),
    ("Energy", "HS-PS3-2", "conceptual", "Why does a pendulum slow down?",
     "Friction and air resistance convert its mechanical energy into thermal energy."),
]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """A throwaway project dir with a ground-truth CSV and a fully configured Config."""
    (tmp_path / "data").mkdir()
    pd.DataFrame(GT_ROWS, columns=["Standard", "NGSS Standard", "Qtype", "Question", "Answer"]) \
        .to_csv(tmp_path / "data" / "ground_truth.csv", index=False)

    env = {
        "OPENAI_BASE_URL": "https://example.invalid/v1",
        "OPENAI_API_KEY": "test-key",
        "BENCHMARK_MODELS": "model-a,model-b",
        "JUDGE_MODEL": "judge-model",
        "RUNS_PER_MODEL": "2",
        "MAX_PARALLEL_REQUESTS": "4",
        "CHECKPOINT_FLUSH_EVERY": "1",
        "TEMPERATURE": "",
        "MAX_TOKENS": "",
        "JUDGE_TEMPERATURE": "0",
        "GROUND_TRUTH": str(tmp_path / "data" / "ground_truth.csv"),
        "RESULTS_DIR": str(tmp_path / "results"),
        "REPORTS_DIR": str(tmp_path / "reports"),
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    # Any stale MODEL__*__ override from the developer's own shell would leak into these tests.
    for name in list(os.environ):
        if name.startswith("MODEL__"):
            monkeypatch.delenv(name, raising=False)

    cfg = Config.load(env_path=tmp_path / "nonexistent.env")
    cfg.make_dirs()
    return cfg


class StubClient:
    """Scripted stand-in for LLMClient. Records every call it receives."""

    def __init__(self, cfg: Config, *, answer: str = "F = ma, so force equals mass times "
                 "acceleration.", judge_text: str = '{"binary": 1, "rubric": 1, '
                 '"rationale": "Matches the reference."}', ok: bool = True) -> None:
        self.cfg = cfg
        self.answer = answer
        self.judge_text = judge_text
        self.ok = ok
        self.calls: list[tuple[str, str]] = []

    def complete(self, model_id: str, *, user: str, system: str | None = None,
                 temperature: float | None = None, max_tokens: int | None = None) -> LLMResult:
        self.calls.append((model_id, user))
        if model_id == self.cfg.judge_model_id:
            return LLMResult(self.judge_text, model_id, finish_reason="stop", latency_s=0.1,
                             prompt_tokens=10, completion_tokens=5, total_tokens=15)
        if not self.ok:
            return LLMResult("", model_id, ok=False, error="APIStatusError: boom")
        return LLMResult(self.answer, model_id, finish_reason="stop", latency_s=0.2,
                         prompt_tokens=20, completion_tokens=30, total_tokens=50)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def test_config_resolves_models_and_settings(project: Config) -> None:
    assert project.benchmark_model_ids == ["model-a", "model-b"]
    assert project.judge_model_id == "judge-model"
    assert project.runs_per_model == 2
    assert project.max_parallel_requests == 4
    # Blank means "omit the parameter", not "use 0".
    assert project.temperature is None
    assert project.max_tokens is None
    assert project.judge_temperature == 0.0
    assert project.model("model-a").api_key == "test-key"


def test_config_rejects_empty_model_list(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BENCHMARK_MODELS", "")
    monkeypatch.setenv("JUDGE_MODEL", "judge")
    with pytest.raises(ConfigError, match="BENCHMARK_MODELS"):
        Config.load(env_path=tmp_path / "nonexistent.env")


def test_config_requires_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BENCHMARK_MODELS", "model-a")
    monkeypatch.setenv("JUDGE_MODEL", "judge")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid")
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        Config.load(env_path=tmp_path / "nonexistent.env")


def test_per_model_override_wins(project: Config, monkeypatch: pytest.MonkeyPatch,
                                 tmp_path: Path) -> None:
    monkeypatch.setenv("MODEL__MODEL_A__BASE_URL", "https://other.invalid/v1")
    monkeypatch.setenv("MODEL__MODEL_A__OMIT_TEMPERATURE", "true")
    monkeypatch.setenv("MODEL__MODEL_A__LABEL", "Model A (special)")
    cfg = Config.load(env_path=tmp_path / "nonexistent.env")
    model_a = cfg.model("model-a")
    assert model_a.base_url == "https://other.invalid/v1"
    assert model_a.omit_temperature is True
    assert model_a.label == "Model A (special)"
    # Untouched models keep the global settings.
    assert cfg.model("model-b").base_url == "https://example.invalid/v1"


def test_slug_and_key_helpers() -> None:
    assert model_slug("gpt-oss-120b") == "GPT_OSS_120B"
    assert model_slug("claude-4.6-sonnet") == "CLAUDE_4_6_SONNET"
    # Provider-prefixed ids must still make a legal filename.
    assert "/" not in model_key("meta-llama/llama-3.3-70b")


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def test_question_ids_are_stable_and_content_derived() -> None:
    # Reflowed whitespace and casing must not change the id, or resume breaks on an edit.
    assert question_id("What is  Newton's\nsecond law?") == question_id("what is newton's second law?")
    assert question_id("a") != question_id("b")


def test_load_ground_truth_normalizes_headers(tmp_path: Path) -> None:
    path = tmp_path / "gt.csv"
    pd.DataFrame([("Forces", "HS-PS2-1", "recall", "Q?", "A.")],
                 columns=["  standard ", "NGSS standard", "QTYPE", "Question", "answer"]) \
        .to_csv(path, index=False)
    df = load_ground_truth(path)
    assert list(df.columns) == ["question_id", "standard", "ngss_standard", "qtype",
                                "question", "answer"]


def test_load_ground_truth_reports_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "gt.csv"
    pd.DataFrame([("a", "b")], columns=["Question", "Answer"]).to_csv(path, index=False)
    with pytest.raises(DatasetError, match="Standard"):
        load_ground_truth(path)


def test_duplicate_questions_get_distinct_ids(tmp_path: Path) -> None:
    path = tmp_path / "gt.csv"
    pd.DataFrame([("F", "HS-PS2-1", "recall", "Same?", "A1"),
                  ("F", "HS-PS2-1", "recall", "Same?", "A2")],
                 columns=["Standard", "NGSS Standard", "Qtype", "Question", "Answer"]) \
        .to_csv(path, index=False)
    df = load_ground_truth(path)
    assert df["question_id"].nunique() == 2


def test_rows_without_question_or_answer_are_dropped(tmp_path: Path) -> None:
    path = tmp_path / "gt.csv"
    pd.DataFrame([("F", "HS-PS2-1", "recall", "Real?", "Yes"),
                  ("F", "HS-PS2-1", "recall", "Orphan?", "")],
                 columns=["Standard", "NGSS Standard", "Qtype", "Question", "Answer"]) \
        .to_csv(path, index=False)
    assert len(load_ground_truth(path)) == 1


# --------------------------------------------------------------------------- #
# Checkpoint / resume
# --------------------------------------------------------------------------- #
def test_checkpoint_writer_resumes(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    rows = [{"question_id": f"q{i}", "run": 1, "value": i} for i in range(3)]
    with CheckpointWriter(path, ["question_id", "run"], ["question_id", "run", "value"],
                          flush_every=1) as writer:
        for row in writer.pending(rows):
            writer.add(row)
    # A second pass over the same work must find nothing left to do.
    writer2 = CheckpointWriter(path, ["question_id", "run"], ["question_id", "run", "value"])
    assert writer2.pending(rows) == []
    assert len(writer2.close()) == 3


def test_checkpoint_fresh_backs_up_instead_of_deleting(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    pd.DataFrame([{"question_id": "q1", "run": 1}]).to_csv(path, index=False)
    CheckpointWriter(path, ["question_id", "run"], ["question_id", "run"], fresh=True)
    assert list((tmp_path / "_backups").glob("out.*.csv")), "old data must be recoverable"


# --------------------------------------------------------------------------- #
# Judge behaviour
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text", [
    '{"binary": 1, "rubric": 1, "rationale": "ok"}',
    '```json\n{"binary": 1, "rubric": 1, "rationale": "ok"}\n```',
    'Sure! Here is my grading:\n{"binary": 1, "rubric": 1, "rationale": "ok"}\nHope that helps.',
])
def test_parse_json_survives_fences_and_prose(text: str) -> None:
    parsed = parse_json(text)
    assert parsed is not None and parsed["binary"] == 1


def test_parse_json_returns_none_on_garbage() -> None:
    assert parse_json("I think it is correct.") is None
    assert parse_json("") is None


@pytest.mark.parametrize("response,is_error,expected", [
    ("", 0, True),
    ("   ", 0, True),
    ("A real answer.", 1, True),                       # API error
    ("I'm sorry, I can't help with that.", 0, True),   # refusal
    ("As an AI language model, I do not have opinions.", 0, True),
    ("I'm unable to assist with this request.", 0, True),
    ("Sorry, that falls outside what I can do.", 0, True),
    # Answers that merely OPEN with refusal-shaped words must still be graded.
    ("I cannot stress enough that force equals mass times acceleration.", 0, False),
    ("I can't overstate how important conservation of energy is here: E is constant.", 0, False),
    ("Sorry is not a physics term; the answer is 6 N.", 0, False),
    ("F = ma.", 0, False),
])
def test_non_answer_detection(response: str, is_error: int, expected: bool) -> None:
    assert judge_mod.is_non_answer(response, is_error) is expected


def test_refusal_scored_zero_without_calling_judge(project: Config,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    client = StubClient(project, ok=False)  # every answering call errors out
    monkeypatch.setattr(run_mod, "LLMClient", lambda cfg: client)
    monkeypatch.setattr(judge_mod, "LLMClient", lambda cfg: client)
    run_mod.run_models(project, models=["model-a"])
    judge_calls_before = sum(1 for m, _ in client.calls if m == project.judge_model_id)
    judge_mod.judge_all(project, models=["model-a"])
    judge_calls_after = sum(1 for m, _ in client.calls if m == project.judge_model_id)

    assert judge_calls_after == judge_calls_before, "errored answers must not cost a judge call"
    judged = pd.read_csv(project.judged_dir / "model-a.csv")
    assert (judged["is_refusal"] == 1).all()
    assert (judged["binary_score"] == 0).all()
    assert (judged["judge_ok"] == 1).all()


def test_unparseable_judge_output_is_scored_wrong(project: Config,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Master parity: unusable judge output scores 0 and is counted, not excluded."""
    client = StubClient(project, judge_text="I would say it is basically right.")
    monkeypatch.setattr(run_mod, "LLMClient", lambda cfg: client)
    monkeypatch.setattr(judge_mod, "LLMClient", lambda cfg: client)
    run_mod.run_models(project, models=["model-a"])
    judge_mod.judge_all(project, models=["model-a"])

    judged = pd.read_csv(project.judged_dir / "model-a.csv", keep_default_na=False)
    assert (judged["judge_ok"] == 1).all()
    assert (judged["binary_score"] == 0).all()
    # The 0 is a fallback, not a verdict; judge_error is the only thing that says so.
    assert judged["judge_error"].str.len().gt(0).all()
    assert (judged["is_refusal"] == 0).all()


def test_judge_api_error_scores_wrong(project: Config,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed judge call is scored 0 too — `result.ok` is not consulted, as in the master."""
    class JudgeFails(StubClient):
        def complete(self, model_id, **kwargs):
            if model_id == self.cfg.judge_model_id:
                return LLMResult("", model_id, ok=False, error="APIStatusError: boom")
            return super().complete(model_id, **kwargs)

    client = JudgeFails(project)
    monkeypatch.setattr(run_mod, "LLMClient", lambda cfg: client)
    monkeypatch.setattr(judge_mod, "LLMClient", lambda cfg: client)
    run_mod.run_models(project, models=["model-a"])
    judge_mod.judge_all(project, models=["model-a"])

    judged = pd.read_csv(project.judged_dir / "model-a.csv", keep_default_na=False)
    assert (judged["binary_score"] == 0).all()
    assert (judged["judge_ok"] == 1).all()
    assert judged["judge_error"].str.contains("judge API error").all()


def test_missing_rubric_scores_zero_not_derived(project: Config,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """Master parity: a missing rubric falls back to 0.0; it is never derived from binary."""
    client = StubClient(project, judge_text='{"binary": 1, "rationale": "correct"}')
    monkeypatch.setattr(run_mod, "LLMClient", lambda cfg: client)
    monkeypatch.setattr(judge_mod, "LLMClient", lambda cfg: client)
    run_mod.run_models(project, models=["model-a"])
    judge_mod.judge_all(project, models=["model-a"])
    judged = pd.read_csv(project.judged_dir / "model-a.csv", keep_default_na=False)
    assert (judged["binary_score"] == 1).all()
    eligible = judged[judged["qtype"].isin(["applied", "conceptual"])]
    assert len(eligible)
    assert (pd.to_numeric(eligible["rubric_score"]) == 0.0).all()
    assert eligible["judge_error"].str.contains("rubric").all()
    # Binary-only types keep an empty rubric rather than a fallback 0.
    assert (judged[judged["qtype"] == "recall"]["rubric_score"].astype(str) == "").all()


def test_regrade_failed_retries_only_fallback_rows(project: Config,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """--regrade-failed drops the fallback-scored rows and re-judges just those."""
    bad = StubClient(project, judge_text="not json at all")
    monkeypatch.setattr(run_mod, "LLMClient", lambda cfg: bad)
    monkeypatch.setattr(judge_mod, "LLMClient", lambda cfg: bad)
    run_mod.run_models(project, models=["model-a"])
    judge_mod.judge_all(project, models=["model-a"])
    assert pd.read_csv(project.judged_dir / "model-a.csv",
                       keep_default_na=False)["judge_error"].str.len().gt(0).all()

    good = StubClient(project)
    monkeypatch.setattr(judge_mod, "LLMClient", lambda cfg: good)
    judge_mod.judge_all(project, models=["model-a"], regrade_failed=True)

    judged = pd.read_csv(project.judged_dir / "model-a.csv", keep_default_na=False)
    assert len(judged) == 8                      # 4 questions x 2 runs, no duplicates
    assert (judged["judge_error"] == "").all()
    assert (judged["binary_score"] == 1).all()


def test_rubric_gated_by_question_type(project: Config,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Types outside RUBRIC_FOR get the master's binary-only schema and no rubric score."""
    client = StubClient(project)
    monkeypatch.setattr(run_mod, "LLMClient", lambda cfg: client)
    monkeypatch.setattr(judge_mod, "LLMClient", lambda cfg: client)
    run_mod.run_models(project, models=["model-a"])
    judge_mod.judge_all(project, models=["model-a"])

    judged = pd.read_csv(project.judged_dir / "model-a.csv", dtype=str, keep_default_na=False)
    assert (judged["judge_ok"] == "1").all()
    binary_only = judged[judged["qtype"] == "recall"]
    with_rubric = judged[judged["qtype"].isin(["applied", "conceptual"])]
    assert len(binary_only) and (binary_only["rubric_score"] == "").all()
    assert len(with_rubric) and (with_rubric["rubric_score"] != "").all()

    # The gate must change the prompt text too, not just the recorded score.
    sent = [u for m, u in client.calls if m == project.judge_model_id]
    recall = [u for u in sent if "Question (recall):" in u]
    applied = [u for u in sent if "Question (applied):" in u]
    assert recall and not any("3-level rubric" in u for u in recall)
    assert applied and all("3-level rubric" in u for u in applied)
    assert all('"rubric"' not in u for u in recall)


def test_rubric_for_defaults_to_master_and_is_case_insensitive(
        project: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert project.rubric_for == frozenset({"conceptual", "applied"})
    monkeypatch.setenv("RUBRIC_FOR", "Conceptual, APPLIED , vocab")
    cfg = Config.load(env_path=tmp_path / "nonexistent.env")
    assert cfg.rubric_for == frozenset({"conceptual", "applied", "vocab"})


# --------------------------------------------------------------------------- #
# Stage wiring and resume
# --------------------------------------------------------------------------- #
def test_run_models_writes_every_question_and_run(project: Config,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    client = StubClient(project)
    monkeypatch.setattr(run_mod, "LLMClient", lambda cfg: client)
    run_mod.run_models(project)

    for key in ("model-a", "model-b"):
        df = pd.read_csv(project.responses_dir / f"{key}.csv")
        assert len(df) == len(GT_ROWS) * project.runs_per_model
        assert set(df["run"]) == {1, 2}
        assert (df["is_error"] == 0).all()
        assert df["latency_s"].gt(0).all()


def test_second_run_makes_no_api_calls(project: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    client = StubClient(project)
    monkeypatch.setattr(run_mod, "LLMClient", lambda cfg: client)
    run_mod.run_models(project, models=["model-a"])
    first_pass = len(client.calls)
    assert first_pass > 0
    run_mod.run_models(project, models=["model-a"])
    assert len(client.calls) == first_pass, "resume must not re-pay for completed rows"


def test_limit_restricts_question_count(project: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    client = StubClient(project)
    monkeypatch.setattr(run_mod, "LLMClient", lambda cfg: client)
    run_mod.run_models(project, models=["model-a"], limit=2)
    df = pd.read_csv(project.responses_dir / "model-a.csv")
    assert df["question_id"].nunique() == 2


def test_unknown_model_is_rejected(project: Config) -> None:
    with pytest.raises(ConfigError, match="not in BENCHMARK_MODELS"):
        run_mod._select(project, ["nope"])


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
@pytest.fixture
def scored(project: Config, monkeypatch: pytest.MonkeyPatch) -> Config:
    """A project with both models answered and judged: model-a correct, model-b wrong."""
    verdicts = {
        "model-a": '{"binary": 1, "rubric": 1, "rationale": "Correct physics."}',
        "model-b": '{"binary": 0, "rubric": 0.5, "rationale": "Right idea, wrong value."}',
    }
    for model_id, verdict in verdicts.items():
        client = StubClient(project, judge_text=verdict)
        monkeypatch.setattr(run_mod, "LLMClient", lambda cfg, c=client: c)
        monkeypatch.setattr(judge_mod, "LLMClient", lambda cfg, c=client: c)
        run_mod.run_models(project, models=[model_id])
        judge_mod.judge_all(project, models=[model_id])
    return project


EXPECTED_REPORTS = [
    "leaderboard.csv", "accuracy_by_standard.csv", "accuracy_by_ngss_standard.csv",
    "accuracy_by_qtype.csv", "accuracy_by_standard_qtype.csv", "accuracy_matrix.csv",
    "rubric_distribution.csv", "item_stats.csv", "head_to_head.csv", "significance.csv",
    "run_variance.csv", "token_usage.csv", "token_usage_by_qtype.csv", "latency.csv",
    "refusals_and_errors.csv", "error_analysis.csv", "dataset_summary.csv", "summary.md",
]


def test_reports_produce_every_table(scored: Config) -> None:
    written = report_mod.build_reports(scored)
    missing = [name for name in EXPECTED_REPORTS if name not in written]
    assert not missing, f"missing report tables: {missing}"


def test_leaderboard_ranks_the_better_model_first(scored: Config) -> None:
    report_mod.build_reports(scored)
    board = pd.read_csv(scored.reports_dir / "leaderboard.csv")
    assert board.iloc[0]["model"] == "model-a"
    assert board.iloc[0]["macro_accuracy"] == 1.0
    assert board.iloc[-1]["model"] == "model-b"
    assert board.iloc[-1]["macro_accuracy"] == 0.0
    # Partial credit is tracked separately from the binary verdict.
    assert board.iloc[-1]["rubric_mean"] == 0.5


def test_error_analysis_captures_wrong_answers_only(scored: Config) -> None:
    report_mod.build_reports(scored)
    errors = pd.read_csv(scored.reports_dir / "error_analysis.csv")
    assert set(errors["model"]) == {"model-b"}
    assert {"question", "answer", "response", "judge_rationale"}.issubset(errors.columns)


def test_legacy_ungraded_rows_still_excluded_from_accuracy(project: Config) -> None:
    """The report layer still honours `judge_ok=0` in older judged files.

    Judging no longer writes such rows (master parity scores failures 0 instead), but results
    graded before that change must keep reporting correctly.
    """
    ev = pd.DataFrame([
        {"model": "m", "question_id": "q1", "standard": "S", "ngss_standard": "N",
         "qtype": "recall", "question": "Q", "answer": "A", "response": "R",
         "binary_score": 1, "rubric_score": 1.0, "is_refusal": 0, "judge_ok": 1, "run": 1},
        {"model": "m", "question_id": "q2", "standard": "S", "ngss_standard": "N",
         "qtype": "recall", "question": "Q", "answer": "A", "response": "R",
         "binary_score": None, "rubric_score": None, "is_refusal": 0, "judge_ok": 0, "run": 1},
    ])
    graded = report_mod.graded_only(ev)
    assert len(graded) == 1
    board = report_mod.leaderboard(graded, ev, pd.DataFrame())
    assert board.iloc[0]["micro_accuracy"] == 1.0   # not 0.5
    assert board.iloc[0]["n_ungraded"] == 1


def test_report_without_results_fails_clearly(project: Config) -> None:
    with pytest.raises(FileNotFoundError, match="No judged results"):
        report_mod.build_reports(project)
