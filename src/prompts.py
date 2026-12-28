"""The two prompts that define the benchmark: how models are asked, and how they are graded.

Both live here so the methodology is auditable in one place. Placeholders use `$name`
(string.Template) rather than `.format`, so the literal JSON braces in the judge prompt
need no escaping and stay readable.

The judging half is kept byte-identical to the master project's `eval_judge_*` templates
(`eval_judge_base`, `eval_judge_rubric_block`, `eval_judge_fields_plain`,
`eval_judge_fields_rubric`), to its `eval_judge_prompt` builder, and to the system message its
judge call actually sends, so grading here means exactly what it means there. Change it only by
copying a change from the master.

Fairness note: every model under test receives the IDENTICAL system prompt and sees the
question ONLY — never the reference answer, the standard, or the question type. Any
difference in score is therefore a difference in the model, not in what it was told.
"""
from __future__ import annotations

from string import Template

# --------------------------------------------------------------------------- #
# Answering — sent to every model under test, unchanged.
# --------------------------------------------------------------------------- #
ANSWER_SYSTEM_PROMPT = (
    "You are a knowledgeable physics teacher answering a student's question. "
    "Answer accurately and directly. Show the key reasoning or the relevant relationship "
    "when it matters, include units on any numerical result, and pitch the explanation at "
    "the level the question implies. Do not add disclaimers, meta-commentary, or offers of "
    "further help — just answer the question."
)

ANSWER_USER_TEMPLATE = "$question"

# --------------------------------------------------------------------------- #
# Judging — a separate model grades each answer against the reference answer.
#
# Verbatim from the master project's `templates` section. The rubric block and the field
# list are separate strings that get substituted into the base, so the same template serves
# both the binary-only and the binary+rubric schema.
# --------------------------------------------------------------------------- #
# The master sends its generic `SYSTEM_PROMPTS["default"]` as the judge's system message
# (master `src/evaluate.py`, `_judge_response`), NOT a grader-specific one. Reproduced verbatim.
JUDGE_SYSTEM_PROMPT = "You are a helpful, accurate science assistant."

EVAL_JUDGE_BASE = Template(
    "You are grading a candidate answer to a high-school science question against a "
    "known-correct reference answer. Judge only correctness of the science content; "
    "ignore style, length, and the fact that wording differs from the reference.\n\n"
    "Question ($question_type): $question\n"
    "Reference (correct) answer: $reference_answer\n"
    "Candidate answer: $candidate_response\n\n"
    "Give a BINARY score: 1 if the candidate answer is correct (agrees with the "
    "reference and would be marked right), 0 if it is incorrect, off-topic, refuses, or "
    "is empty.$rubric_block\n"
    "Return ONLY valid JSON: $fields"
)

EVAL_JUDGE_RUBRIC_BLOCK = (
    "\nAlso give a 3-level rubric score: 1 = fully correct, 0.5 = partially correct "
    "(some correct content but incomplete or with a minor error), 0 = incorrect.\n"
)

EVAL_JUDGE_FIELDS_PLAIN = '{"binary": 0 or 1, "rationale": "<one sentence>"}'

EVAL_JUDGE_FIELDS_RUBRIC = (
    '{"binary": 0 or 1, "rubric": 0, 0.5, or 1, "rationale": "<one sentence>"}'
)


def answer_prompt(question: str) -> str:
    """The user message sent to a model under test."""
    return Template(ANSWER_USER_TEMPLATE).safe_substitute(question=question)


def eval_judge_prompt(question: str, reference_answer: str, candidate_response: str,
                      question_type: str, use_rubric: bool = True) -> str:
    """The user message sent to the judge model.

    Mirrors the master project's builder of the same name. `use_rubric=False` asks for the
    binary verdict only; this pipeline keeps it True because `rubric_score` feeds
    `reports/rubric_distribution.csv`.
    """
    rubric_block = EVAL_JUDGE_RUBRIC_BLOCK if use_rubric else ""
    fields = EVAL_JUDGE_FIELDS_RUBRIC if use_rubric else EVAL_JUDGE_FIELDS_PLAIN
    return EVAL_JUDGE_BASE.safe_substitute(
        question_type=question_type, question=question, reference_answer=reference_answer,
        candidate_response=candidate_response, rubric_block=rubric_block, fields=fields)
