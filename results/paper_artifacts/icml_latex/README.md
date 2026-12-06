# ROM-Spec manuscript

Open `main.tex` in a TeX Live installation, or import the ZIP as a new Overleaf project with pdfLaTeX and `main.tex` selected. The anonymous ICML 2027 style and BibTeX style are included.

```sh
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

## Navigating the paper

`main.tex` contains the system, Theorem 1, evaluation design and interpretation. The `upgrade_timing`, `upgrade_external` and `upgrade_reliability` inputs supply the new measured results. `appendix_methods.tex` describes training and verification in detail, and `appendix_results.tex` preserves the earlier cohorts and components. The remaining appendix inputs document the long-horizon benchmark, external drafters and uncertainty estimates.

The main timing cohort contains 32 GSM8K and 32 HumanEval prompts. All policies generate 128 tokens per prompt. Full downstream scoring, four-draft representation fits, allocation controls and the earlier 32-token baseline matrix use their own independently documented protocols. The six ratio bins describe agreement with the stored BF16 teacher on aligned positions. The formal coverage event refers to the archived state and its FP32 reference head.

In the experiment repository, raw paired runs and calibration receipts are under `results/icml-upgrade/`. The run chronology and reproduction commands are in `EXPERIMENT_LOG.md`. The source ZIP contains the files needed to compile the paper.
