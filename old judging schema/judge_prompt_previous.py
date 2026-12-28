"""The judge prompt used for the archived run in this folder — verbatim, standalone.

This is the judging half of `src/prompts.py` exactly as it stood when `judged/*.csv` were
graded (run 20260831-090858). It is kept runnable and free of project imports so the exact
text sent to the judge can be re-rendered for any item at any time:

    python "old judging schema/judge_prompt_previous.py"

Do not edit. It is a record of what produced the numbers in this folder, not live code.
The prompt in use now is `src/prompts.py`.
"""
from __future__ import annotations

from string import Template

JUDGE_SYSTEM_PROMPT = (
    "You are a meticulous physics grader. You compare a student's answer against a known-correct "
    "reference answer and decide whether the physics is right. You always reply with a single "
    "JSON object and nothing else."
)

JUDGE_USER_TEMPLATE = Template(
    "Grade the candidate answer to a physics question against the reference (correct) answer.\n\n"
    "Standard: $standard\n"
    "NGSS standard: $ngss_standard\n"
    "Question type: $qtype\n\n"
    "QUESTION:\n$question\n\n"
    "REFERENCE (CORRECT) ANSWER:\n$answer\n\n"
    "CANDIDATE ANSWER:\n$candidate\n\n"
    "HOW TO GRADE\n"
    "Judge the physics content ONLY. The candidate does NOT need to match the reference "
    "wording — it will almost never match word for word, and that is fine. Ignore style, "
    "length, formatting, notation choices, and ordering.\n"
    "Count the candidate as CORRECT when:\n"
    "- it states the same physics as the reference, in any words;\n"
    "- its numbers agree with the reference allowing for unit conversion, rounding, or "
    "significant-figure differences (a value in km/h matching one in m/s is correct);\n"
    "- it uses an algebraically equivalent expression, or reaches the same result by a "
    "different but valid method;\n"
    "- it uses different but accepted terminology for the same concept;\n"
    "- it adds extra correct detail beyond the reference. Never penalize additional "
    "correct information.\n"
    "Count the candidate as INCORRECT when it contradicts the reference on the physics, "
    "states a wrong value or wrong relationship, answers a different question, or gives no "
    "real answer.\n"
    "If the reference answer itself appears to be wrong, still grade the candidate against "
    "the reference, and say so in your rationale.\n\n"
    "GIVE TWO SCORES\n"
    '1. "binary": 1 if you would mark this answer right, 0 if you would mark it wrong.\n'
    '2. "rubric": partial credit.\n'
    "   1   = fully correct and complete for what the question asked;\n"
    "   0.5 = partially correct — the core idea is right but part of a multi-part question is "
    "missing, or the final claim is correct but reached through faulty physics reasoning, or "
    "there is a minor error alongside otherwise correct content;\n"
    "   0   = incorrect.\n"
    "A binary score of 0 with a rubric of 0.5 is expected and valid: the answer was not good "
    "enough to mark right, but it was not worthless either.\n\n"
    'Reply with ONLY this JSON object:\n'
    '{"binary": 0 or 1, "rubric": 0, 0.5, or 1, "rationale": "<one sentence explaining the score>"}'
)


def judge_prompt(*, question: str, answer: str, candidate: str, standard: str = "",
                 ngss_standard: str = "", qtype: str = "") -> str:
    """The user message sent to the judge model."""
    return JUDGE_USER_TEMPLATE.safe_substitute(
        question=question,
        answer=answer,
        candidate=candidate,
        standard=standard or "(not specified)",
        ngss_standard=ngss_standard or "(not specified)",
        qtype=qtype or "(not specified)",
    )


if __name__ == "__main__":
    print("=== SYSTEM ===")
    print(JUDGE_SYSTEM_PROMPT)
    print("\n=== USER ===")
    print(judge_prompt(
        question="A 2 kg mass accelerates at 3 m/s^2. What is the net force?",
        answer="6 N.",
        candidate="F = ma = 2 * 3 = 6 newtons.",
        standard="Forces and Motion",
        ngss_standard="HS-PS2-1",
        qtype="applied",
    ))
