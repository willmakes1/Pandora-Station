#!/bin/bash
# Pandora Station macOS entry point. Run from Finder or: bash Pandora.command setup
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [ "$(uname -s)" != "Darwin" ]; then
  echo 'This launcher is for macOS. On Windows use Pandora.cmd.' >&2
  exit 1
fi
# Finder has a minimal PATH. Do not replace the user's other search locations.
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
PANDORA_PYTHON=""
for candidate in .venv/bin/python python3.12 /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 \
                 python3.11 /Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(sys.version_info[:2] not in ((3,11),(3,12)))' 2>/dev/null; then
    PANDORA_PYTHON="$candidate"
    break
  fi
done
if [ -z "$PANDORA_PYTHON" ]; then
  echo 'Install native Python 3.12 from https://www.python.org/downloads/macos/.'
  echo 'If you use Homebrew, run: brew install python@3.12'
  echo 'Then run this launcher again. No models have been downloaded.'
  if [ -t 0 ]; then read -r -p 'Press Return to close. ' _; fi
  exit 1
fi
set +e
"$PANDORA_PYTHON" distribution/installer/macos.py "$@"
PANDORA_RESULT=$?
if [ "$PANDORA_RESULT" -ne 0 ] && [ -t 0 ]; then
  read -r -p 'Setup or launch did not finish. Read the message above; press Return to close. ' _
fi
exit "$PANDORA_RESULT"
