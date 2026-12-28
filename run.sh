#!/usr/bin/env bash
#
# One command to run the whole benchmark: answers -> judging -> reports.
#
#   ./run.sh                              # the full run
#   ./run.sh --limit 5                    # cheap smoke test over 5 questions
#   ./run.sh --models gpt-oss-120b        # just one model
#   ./run.sh --fresh                      # ignore checkpoints and redo everything
#
# Any flag accepted by `python -m src.pipeline` is passed straight through.
# Interrupting is safe: re-run the same command and it resumes where it stopped.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-python3}"

if [[ ! -f .env ]]; then
    echo "No .env file found." >&2
    echo "  Run: cp .env.example .env" >&2
    echo "  Then set OPENAI_BASE_URL, OPENAI_API_KEY, BENCHMARK_MODELS and JUDGE_MODEL." >&2
    exit 1
fi

# Show what is about to run (models, judge, settings) before spending anything on it.
"$PYTHON" -m src.config --check

echo
exec "$PYTHON" -m src.pipeline --all "$@"
