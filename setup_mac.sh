#!/usr/bin/env bash
# One-time setup for macOS / Linux: creates a virtual environment and installs everything.
# Usage:  bash setup_mac.sh
set -e
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 was not found. Install Python 3.10-3.13 from https://www.python.org/downloads/ and try again."
  exit 1
fi
echo "Using $(python3 --version)"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "Setup complete! Start the app with:  bash run_mac.sh"
