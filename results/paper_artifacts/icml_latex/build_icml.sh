#!/usr/bin/env bash
# Compile one ICML TeX source to an isolated output directory.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd -P)
src=$(realpath -e -- "${1:-$root/main.tex}")
out=$(realpath -m -- "${2:-$root/build}")
src_dir=$(dirname -- "$src")
input=$(basename -- "$src")
stem=${input%.tex}
tools_dir="$root/../../../.tools/icml2027"
if [[ "$stem" == "$input" || "$out" == "$src_dir" ]]; then
    printf '%s\n' 'Pass a .tex source and a separate output directory.' >&2
    exit 2
fi

mkdir -p -- "$out"
work=$(mktemp -d -- "$out/.tmp.XXXXXX")
echo "Compiling $src in $work"
cd -- "$src_dir"

if command -v pdflatex >/dev/null && command -v bibtex >/dev/null; then
    flags=(-interaction=nonstopmode -file-line-error -halt-on-error
           -no-shell-escape "-output-directory=$work")
    pdflatex "${flags[@]}" "./$input" >"$work/pass1.log"
    if grep -qF '\bibdata' "$work/$stem.aux"; then
        (cd "$work"
         BIBINPUTS="$src_dir:${BIBINPUTS:-}" BSTINPUTS="$src_dir:${BSTINPUTS:-}" \
             bibtex "$stem" >"$work/bibtex.log")
    fi
    pdflatex "${flags[@]}" "./$input" >"$work/pass2.log"
    pdflatex "${flags[@]}" "./$input" >"$work/pass3.log"
else
    engine="${ICML_TECTONIC:-$(command -v tectonic || true)}"
    if [[ -z "$engine" ]]; then
        engine="$tools_dir/tectonic"
        export XDG_CACHE_HOME="${ICML_TEX_CACHE:-$tools_dir/cache}"
    fi
    if [[ ! -x "$engine" ]]; then
        printf '%s\n' 'Install pdfLaTeX and BibTeX, or set ICML_TECTONIC to the Tectonic executable.' >&2
        exit 127
    fi
    "$engine" -X compile --untrusted --keep-logs --outdir "$work" "$input" \
        >"$work/tectonic.log" 2>&1
fi

test -s "$work/$stem.pdf"
mv -f -- "$work/$stem.pdf" "$out/$stem.pdf"
if [[ -f "$work/$stem.log" ]]; then
    cp -- "$work/$stem.log" "$out/$stem.log"
fi
echo "Built $out/$stem.pdf"
echo "Pass logs are in $work"
