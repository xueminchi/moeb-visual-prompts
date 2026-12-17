#!/bin/sh
# CPU replay from an independent checkout. First use installs the pinned analysis stack.
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
venv=.venv-replay
if [ ! -x "$venv/bin/python" ]; then
    base=$("${PYTHON:-python3.12}" -c 'from pathlib import Path; import sys; print(Path(sys.executable).resolve())')
    "$base" -m venv "$venv"
fi
py="$venv/bin/python"
if ! cmp -s requirements.txt "$venv/replay-requirements.txt"; then
    "$py" -m pip install --disable-pip-version-check -r requirements.txt
    cp requirements.txt "$venv/replay-requirements.txt"
fi
"$py" -m moeb replay
"$py" -m moeb figures runs/replay
"$py" -m moeb.prompt_search replay
printf '%s\n' 'Verified tables and figures are in runs/replay/'
