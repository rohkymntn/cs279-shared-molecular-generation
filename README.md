# Shared generation of protein structures and small molecules

Kyle Roh, Stanford University  
rohk@stanford.edu

CS279 individual final project, December 2026.

This public package contains the research model, sampling and training entry points, evaluation results and report. Cloud-management scripts, private machine settings and operational notebooks are excluded. Paths in archived JSON metadata are relative to the original run directory.

This project extends a pretrained MultiFlow protein generator with ligand atom and bond representations and text conditioning. Protein residues and ligand atoms share spatial-attention blocks. The report evaluates structural consistency, molecular geometry and responses to text and molecular context.

## Report and downloads

- [Four-page report](report/writeup.pdf)
- [Overleaf ZIP](downloads/overleaf.zip)
- [Compact code and data ZIP](downloads/code.zip)
- [Editable LaTeX](report/overleaf/main.tex)

Upload the Overleaf ZIP as a new project and select `main.tex`. The report uses the NeurIPS 2026 preprint style with compact title spacing.

## Results

The evaluated model produced 29 of 32 proteins that passed structural checks and 50 of 64 small molecules that passed chemical-geometry checks. Further training improved ligand geometry during protein-conditioned generation. Generated ligands failed the complete-protein compatibility checks. Text conditioning controlled molecular composition more consistently than protein secondary structure. See the report for definitions, controls and sample sizes.

## Repository contents

- `experiments/` contains the shared model, training objective and sampler.
- `omnidit/`, `moldit/` and `scripts/` contain data preparation, model utilities, experiments and evaluation code.
- `external/multiflow/` contains the upstream source and its license.
- `archived_evaluation/` contains generated structures and recorded metrics.
- `training_records/` preserves the training configuration.
- `paper/` contains figure data, structure renders and plotting code.
- `report/overleaf/` contains the editable manuscript and figures.

## Reproduce the figures

With NumPy, pandas, Matplotlib and Pillow installed, run

```sh
cd paper
python make_figures.py
```

This uses the included measurements and structure renders. Model training is unnecessary for regenerating the figures.

## Run the model

See [README_CODE.md](README_CODE.md) for dependencies, sampling and evaluation commands, and [STARTER_CODE.md](STARTER_CODE.md) for upstream sources and project changes.

The trained checkpoint and large training-corpus manifests are excluded from this compact repository. [OMITTED_FILES.json](OMITTED_FILES.json) records their sizes and hashes. Sampling requires the separate checkpoint at `weights/shared_model.pt`. Full training also requires reconstructing the public datasets and recorded initialization.

The local model-loading check stopped at a missing `mdtraj` dependency. End-to-end execution in a fresh environment remains unverified. The packaged archives and source checksums were verified.
