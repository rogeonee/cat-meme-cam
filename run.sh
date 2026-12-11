#!/bin/sh
set -eu

app_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$app_dir"

if [ ! -x .venv/bin/python ]; then
    if command -v python3.12 >/dev/null 2>&1; then
        python=python3.12
    elif [ -x /opt/homebrew/bin/python3.12 ]; then
        python=/opt/homebrew/bin/python3.12
    else
        printf '%s\n' 'Install Python 3.12 with: brew install python@3.12' >&2
        exit 1
    fi
    "$python" -m venv .venv
fi

if [ ! -f .venv/.installed ] || ! cmp -s requirements.txt .venv/.installed; then
    .venv/bin/python -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: -r requirements.txt
    cp requirements.txt .venv/.installed
fi

exec .venv/bin/python main.py "$@"
