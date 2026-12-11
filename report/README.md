# Publication Figures

This directory contains the final public figure generator and supporting visual artifacts.

- [`make_paper_figures.py`](make_paper_figures.py) generates the four publication-facing figures from committed CSV tables.
- [`figures/paper/`](figures/paper/) is the compact figure set used by the repository landing page.
- [`figures/phase2/`](figures/phase2/) contains detailed supporting plots. Their filenames preserve chronological internal labels so they still match analysis outputs and run records.

The final submission manuscript and rendered PDF are intentionally not tracked. This repository serves as its code, data, and figure supplement.

To regenerate the public figures from the repository root:

```bash
mkdir -p cache/matplotlib
MPLCONFIGDIR=cache/matplotlib python report/make_paper_figures.py
```

The generator writes matching PNG and PDF files and requires only NumPy and Matplotlib.
