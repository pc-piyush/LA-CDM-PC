# LA-CDM project: paper, talk, methods

## paper/  (ICML 2026 format, Quarto -> LaTeX)
- `paper.qmd` main text (markdown + raw LaTeX); `floats/*.tex` tables, figures, algorithm; `appendix.tex`
- `icml-template.tex` Quarto/Pandoc template wrapping the official ICML 2026 style files
- Set `icml-option` in the YAML: `""` = anonymous submission, `preprint` (current), `accepted` = camera-ready
- Build: `quarto render paper.qmd` -> `paper.pdf` (also keeps `paper.tex` for Overleaf)
- Figures: `figures/` from the repo's `scripts/plot_paper.py`
- Still open (red \todo in the PDF): H3d defer accuracy, A7 result, Piyush's contributions, acknowledgements,
  DiagGym / CLM / Nori citations to verify

## slides/  (Quarto revealjs, UF colors, 37 slides, ~30 min)
- `slides.qmd` + `uf.scss`; speaker notes with timings (press S in the browser)
- `make_figs.py` (charts) and `make_diagrams.py` (SVG diagrams) regenerate `figs/`
- Build: `quarto render slides.qmd` -> self-contained `slides.html`

## slides/methods.qmd
- Theory behind every method, keyed by slide number -> `methods.html`, `methods.pdf`
