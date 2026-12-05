# CS279 research code and data

This archive supports the report on shared protein and small-molecule generation. This compact archive contains generated evaluation structures and metrics, source code, training configuration, figure data and plotting code. The trained checkpoint and full CATH, QM9 and complex manifests are excluded to reduce upload size. Their hashes are listed in OMITTED_FILES.json. The complete archive remains available locally.

## Reproduce the figures from archived results

With Python, NumPy, pandas, Matplotlib and Pillow installed, run

```sh
cd paper
python make_figures.py
```

This reproduces the revised figures using the included source tables and coordinate renders. It does not run training or simulations. The reported model tests are in `archived_evaluation/`.

## Generate a protein with a separate checkpoint

Use an isolated Python environment. `requirements-local.lock.txt` documents package versions. `requirements.txt` lists the project dependencies. The shared flow model also uses Hydra, OmegaConf, pandas and the dependencies listed in `external/multiflow/multiflow.yml`. Existing compatible installations can be reused.

First copy the trained weights.pt checkpoint from the original run into weights/shared_model.pt. The checkpoint is separate from this compact archive. From the archive root, run

```sh
python -m scripts.generate_pretrained_shared \
  --checkpoint weights/shared_model.pt \
  --text-config data/multimodal_qm9/text_encoder.json \
  --out generated_example \
  --modality protein --length 96 --count 4 \
  --device cpu --seed 4000 \
  --prompt 'Generate a mainly alpha-helical protein.'
```

The frozen T5 model is retrieved from Hugging Face if absent from the local cache. CPU generation is supported. Use `--device cuda` with a compatible GPU installation. The generated example is a new sample. The archived 32-protein evaluation uses its recorded case prompts and batch configuration.

For a small molecule, use `--modality ligand --length 9` with a composition prompt. The scripts write raw structures, sequences and metadata.

## Evaluate saved structures

The archived measurements can be inspected directly. Recomputing ESMFold predictions requires its public weights and a compatible installation. PoseBusters evaluation uses the installed version recorded in the project requirements.

```sh
python -m omnidit.evaluate_protein archived_evaluation/protein_free --device cuda
python -m omnidit.evaluate_ligand archived_evaluation/ligand_free
```

Copy an evaluation directory before rerunning an evaluator if you want to preserve its original metric files.

## Training provenance

`training_records/protocol.json` records the actual model configuration, data hashes and initialization. The full-model continuation completed 3,100 updates. Its initialized protein prior and earlier adaptation precede that continuation.

The public raw training corpora and the complete upstream pretraining corpus are external. Full corpus manifests are separate from this compact archive. The included protocol preserves configuration and dataset hashes. Data-preparation code is in `omnidit/prepare.py` and `omnidit/prepare_qm9.py`. Dataset sources are CATH, https://www.cathdb.info, the PDB, https://www.rcsb.org, and QM9, https://doi.org/10.1038/sdata.2014.22. Repeating training also requires reconstructing those data and the recorded initialization. The archive supports inspecting the reported structures and regenerating figures. Sampling with the separate checkpoint requires the dependencies described above. A local source-loading smoke check stopped because mdtraj was absent from the available Python environment. End-to-end sampling from this packaged environment remains unverified.

## Attribution

See STARTER_CODE.md for upstream sources and project changes. File checksums are recorded in MANIFEST_SHA256.json. Cloud-management code and private machine metadata are excluded from this public package.
