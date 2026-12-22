# paper/AGENTS.md

Research manuscript, vector SVG diagrams, empirical figures, and claim provenance:
- `main.tex` & `references.bib` — Two-column conference manuscript compiled via `tectonic -X compile main.tex`.
- `braidserve_paper.pdf` — Reader-ready compiled PDF (zero overfull hboxes).
- `index.html` — Offline HTML export with numerical parity.
- `generate_svg_diagrams.py` — Pure vector SVG diagrams (`fig1_architecture`, `fig_feedback_architecture`) converted via `rsvg-convert`.
- `generate_figures.py` — Empirical charts (`fig2_microbenchmarks`, `fig3_serving_roofline`, `fig4_m1pro_gpu_bench`, `fig5_feedback_loop`, `fig6_step_progression`) reading directly from `bench/` JSONs.
- `claims.json` & `manifest.json` — Claim provenance ledger.

## Rules
- Always assert `ZERO_OVERFULL_HBOXES` after `tectonic` compilation and visually inspect modified PDF pages.
- Keep `docs/assets/*.png` synced with `paper/figures/*.png` via `make figures`.
