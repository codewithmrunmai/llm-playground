#!/usr/bin/env bash
# Starts the Tiny LLM Playground on macOS / Linux. Opens http://localhost:8501 in your browser.
# Usage:  bash run_mac.sh
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "Virtual environment not found - run 'bash setup_mac.sh' first."
  exit 1
fi
source .venv/bin/activate
streamlit run app.py
