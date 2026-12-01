# ICML 2026 paper (Quarto -> LaTeX)

Build: `quarto render paper.qmd` -> `paper.pdf` (+ `paper.tex`, kept for Overleaf).

- `paper.qmd` main text: YAML front matter (title, authors, abstract) + markdown body with raw LaTeX
- `icml-template.tex` Quarto/Pandoc template around the official ICML 2026 style (`icml2026.sty/.bst`)
- `floats/*.tex` tables, figures and the algorithm (kept in .tex so Quarto doesn't rewrite their labels)
- `appendix.tex` training and evaluation settings
- `figures/` accuracy_cost.pdf and drift.pdf from the repo's `scripts/plot_paper.py`;
  confidence.pdf from `scripts/plot_confidence.py`
- `icml-option` in the YAML: `""` anonymous submission, `preprint` (current), `accepted` camera-ready.
  Remember the author contributions and acknowledgements must be removed for a double-blind submission.
