#!/bin/bash
# Installs mini-swe-agent the way Harbor 0.27.0 does in a task sandbox
# (harbor/agents/installed/mini_swe_agent.py: system packages, uv, a uv-managed
# Python, the agent as a uv tool), with every distribution pinned to the file
# given as the first argument. The same pins are used on the Harbor side.
set -euo pipefail
constraints=$1
export DEBIAN_FRONTEND=noninteractive

missing=()
command -v curl >/dev/null 2>&1 || missing+=(curl)
command -v bash >/dev/null 2>&1 || missing+=(bash)
if ! command -v gcc >/dev/null 2>&1 || ! command -v make >/dev/null 2>&1; then
    missing+=(build-essential)
fi
command -v git >/dev/null 2>&1 || missing+=(git)
if ((${#missing[@]})); then
    apt-get update && apt-get install -y "${missing[@]}"
fi

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if ! grep -q 'export PATH="$HOME/.local/bin:$PATH"' "$HOME/.bashrc" 2>/dev/null; then
    echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"
fi
if [ -f "$HOME/.local/bin/env" ]; then source "$HOME/.local/bin/env"; fi
export PATH="$HOME/.local/bin:$PATH"

uv python install 3.12.16
uv tool install --force --python 3.12.16 --constraints "$constraints" \
    'mini-swe-agent==2.4.6' --with 'litellm[mcp]==1.111.0' --with orjson --with fastapi
mini-swe-agent --help >/dev/null

"$(uv tool dir)/mini-swe-agent/bin/python" - "$constraints" <<'PY'
import importlib.metadata as metadata
import sys
from pathlib import Path

expected = dict(line.split('==', 1) for line in Path(sys.argv[1]).read_text().splitlines() if line)
actual = {dist.metadata.get('Name').lower(): dist.version for dist in metadata.distributions()
          if dist.metadata.get('Name')}
if sys.version.split()[0] != '3.12.16' or actual != expected:
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    changed = {n: (expected[n], actual[n]) for n in expected.keys() & actual.keys() if expected[n] != actual[n]}
    raise SystemExit(f'agent toolchain differs from the pins: python {sys.version.split()[0]}, '
                     f'missing {missing}, extra {extra}, changed {changed}')
print(f'verified Python 3.12.16 and {len(actual)} pinned distributions')
PY
