#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s DIRECTORY_WITH_TEX_AND_FIGURES\n' "$0" >&2
    exit 2
fi
cd -- "$1"

for file in rom_spec_icml_next.tex serving_methods.tex serving_tables.tex serving_findings.tex next_stage_references.bib \
    figures/fig_rollout_decomposition.pdf figures/fig_openloop_goodput.pdf figures/fig_openloop_pareto.pdf; do
    test -f "$file"
done

for pass in 1 2 3; do
    pdflatex -halt-on-error -interaction=nonstopmode -file-line-error rom_spec_icml_next.tex > "pass$pass.out"
    if grep -nE 'Overfull \\[hv]box|LaTeX Error|Undefined control sequence' "pass$pass.out"; then
        exit 1
    fi
    if [[ $pass == 1 ]]; then
        bibtex rom_spec_icml_next > bibliography.out
    fi
done

if grep -nE 'Citation .* undefined|Reference .* undefined|There were undefined references|Label\(s\) may have changed' \
    rom_spec_icml_next.log; then
    exit 1
fi

pdfinfo rom_spec_icml_next.pdf
sha256sum rom_spec_icml_next.tex serving_methods.tex serving_tables.tex serving_findings.tex next_stage_references.bib figures/*.pdf \
    > source_sha256.txt
sha256sum rom_spec_icml_next.pdf > pdf_sha256.txt
