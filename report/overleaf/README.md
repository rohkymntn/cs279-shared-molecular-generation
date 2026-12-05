# Editable NeurIPS manuscript

Upload the ZIP to Overleaf as a new project. Select `main.tex` as the main document and use pdfLaTeX.

Edit `abstract.tex` for the abstract, `body.tex` for the text, `author.tex` for the author details, `captions.tex` for captions and `references.bib` for references. The figures are included as PDF, PNG and editable SVG. The plotting script and source tables are included.

This project uses the unmodified official NeurIPS 2026 style with its preprint option. The author kit comes from https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip .

For a local build, use `tectonic main.tex`. With a standard TeX installation, run pdfLaTeX, BibTeX and then pdfLaTeX twice. To reproduce the figures with the installed Python dependencies, run `python make_figures.py`.

The manuscript uses the official NeurIPS style with a local override that reduces title and author spacing. Figures float alongside the text.
