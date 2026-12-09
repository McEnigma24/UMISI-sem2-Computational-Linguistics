#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
./shell.sh uv run python src/report.py
cd report
pdflatex -interaction=nonstopmode raport.tex >/dev/null
pdflatex -interaction=nonstopmode raport.tex >/dev/null
echo "PDF: $ROOT/report/raport.pdf"