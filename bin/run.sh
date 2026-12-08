#!/usr/bin/env bash
# WSL entry point. This is what Windows Task Scheduler calls:
#
#   Program:   C:\Windows\System32\wsl.exe
#   Arguments: -d Ubuntu -u <wsl-user> -- /path/to/Meetings/bin/run.sh --stage all
#
# Exits immediately when there is nothing to do, so an hourly trigger is cheap.

set -euo pipefail

# The tree is wherever this script lives, so a checkout works from any path.
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
VENV="$ROOT/.venv"

if [[ ! -x "$VENV/bin/python" ]]; then
    echo "No venv at $VENV. Create it with:" >&2
    echo "  python3 -m venv $VENV" >&2
    echo "  $VENV/bin/pip install -r $ROOT/bin/requirements.txt" >&2
    exit 1
fi

# Cheap early exit: nothing in the inbox and nothing part-processed.
#
# Skipped for --stage report, whose queue lives in state.json rather than in a
# directory: reports stay pending long after the mp3 they came from is gone, and
# checking the inbox would exit before doing any of them.
if [[ "${*}" != *"--stage report"* && ( $# -eq 0 || "${1:-}" == "--stage" ) ]]; then
    shopt -s nullglob
    inbox=("$ROOT"/1_inbox/*.{mkv,mp4,m4v,mov,webm})
    pending=("$ROOT"/2_outbox/*.mp3 "$ROOT"/3_transcripts/_turboscribe_in/*.txt)
    if [[ ${#inbox[@]} -eq 0 && ${#pending[@]} -eq 0 ]]; then
        exit 0
    fi
    shopt -u nullglob
fi

# Keep HF model downloads next to the data rather than filling the WSL virtual disk.
export HF_HOME="${HF_HOME:-$ROOT/_state/hf}"
export TOKENIZERS_PARALLELISM=false
# Needed for CUDA to be visible to torch under WSL.
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

cd "$ROOT"
exec "$VENV/bin/python" "$ROOT/bin/run.py" "$@"
