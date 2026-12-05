# Starter code and project changes

## MultiFlow

Source https://github.com/jasonkyuyim/multiflow

Paper https://proceedings.mlr.press/v235/campbell24a.html

The released MultiFlow protein generator supplies the protein sequence and frame model, flow sampler and pretrained protein parameters. The archived revision is 6278899970523bad29953047e7a42b32a41dc813. Its source and license are retained under external/multiflow.

The project adds shared protein-residue and ligand-atom processing, atom and bond embeddings, interatomic-distance features, chain-aware pair features, text cross-attention, atom-coordinate outputs, ligand chemistry losses, task scheduling and evaluations. The main additions are in experiments/shared_multiflow.py, experiments/shared_flow.py and experiments/shared_sample.py. Scripts in scripts/ train, sample and evaluate the adapted model.

## Models and evaluation libraries

T5-small provides frozen text features through Hugging Face Transformers. Source https://huggingface.co/google-t5/t5-small and https://github.com/huggingface/transformers . Its pretrained parameters were used directly.

ESMFold provides sequence-based structure predictions. Source https://github.com/facebookresearch/esm . The project evaluates generated sequences with the released predictor.

PoseBusters provides molecular geometry checks. Source https://github.com/maabuu/posebusters . The project records molecule-only and receptor-aware checks for generated outputs.

RDKit, Biopython, PyDSSP and PyMOL support molecular parsing, sequence analysis, secondary-structure assignment and rendering. NumPy, SciPy, pandas, PyTorch and Matplotlib support numerical work, model execution and plotting. Their original APIs are used in project-specific scripts.

## Source records

Original MultiFlow headers and its license are retained under external/multiflow. MANIFEST_SHA256.json records checksums for the packaged files.
