#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build_dir="$script_dir/build"

mkdir -p "$build_dir"
export BIBINPUTS="$script_dir//:${BIBINPUTS:-}"

if command -v latexmk >/dev/null 2>&1; then
  (cd "$script_dir" && latexmk -pdf -interaction=nonstopmode -halt-on-error \
    -outdir="$build_dir" proposal.tex)
elif command -v tectonic >/dev/null 2>&1; then
  (cd "$script_dir" && XDG_CACHE_HOME="$build_dir/.cache" \
    tectonic --keep-logs --keep-intermediates \
    --outdir "$build_dir" proposal.tex)
elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
  (cd "$script_dir" && \
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$build_dir" proposal.tex && \
    bibtex "$build_dir/proposal" && \
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$build_dir" proposal.tex && \
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$build_dir" proposal.tex)
else
  echo "error: install latexmk (recommended), tectonic, or pdflatex+bibtex" >&2
  exit 1
fi

cp "$build_dir/proposal.pdf" "$script_dir/kernelpilot-proposal.pdf"
echo "Wrote $script_dir/kernelpilot-proposal.pdf"
