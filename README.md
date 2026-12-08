# CHORD: Multi-resolution Compression for Multimodal Time Series

**AAAI 2027** · [Project page](https://bashlab.github.io/chord_project/)

Code for CHORD multimodal time-series compression.

![CHORD architecture](assets/chord_architecture.png)

*Overview of CHORD. Each modality is normalized and mapped to a modality-specific
latent sequence. At each scale, the pooled residual is projected into a shared
pathway (global dictionary) and a private pathway (modality- and scale-specific
dictionary). Both coefficient streams are quantized with FSQ, synthesized through
their temporal dictionaries, and returned to the stem latent width through learned
unprojections. The scale-wise corrections are accumulated and decoded by a
modality-specific subpixel decoder. Any coarse-to-fine prefix of the payload is a
valid reconstruction.*

The package includes the model, training losses, payload accounting, dataset
configuration, evaluation, and reconstruction export. Baselines and downstream
task models are not included.

## Installation

```bash
python -m pip install -e .
```

## Check the installation

```bash
python scripts/smoke_test.py
python -m unittest discover -s tests -v
```

The smoke test runs a forward pass, payload encode/decode, and one optimizer
step on generated inputs.

## Data

Each `.pt` file stores one window as a dictionary of modality tensors. Tensors
may be `(time, channels)` or `(channels, time)`. A file may also contain a
`label` entry. Subject and split directories are listed in
`configs/datasets/`.

## Training

```bash
python scripts/train.py \
  --dataset-config configs/datasets/uci.json \
  --rate-config configs/rates/uci_cr8.json \
  --data-root /path/to/UCI_Processed \
  --stage reconstruction \
  --epochs 150 \
  --output runs/uci_cr8_seed0

python scripts/train.py \
  --dataset-config configs/datasets/uci.json \
  --rate-config configs/rates/uci_cr8.json \
  --data-root /path/to/UCI_Processed \
  --stage hybrid \
  --epochs 50 \
  --initialize-from runs/uci_cr8_seed0/best.pt \
  --learning-rate 5e-5 \
  --disable-scale-dropout \
  --output runs/uci_cr8_seed0_hybrid
```

The first command trains the reconstruction stage. The second resumes its best
checkpoint for the hybrid stage.

## Evaluate and export

```bash
python scripts/evaluate.py \
  --dataset-config configs/datasets/uci.json \
  --rate-config configs/rates/uci_cr8.json \
  --data-root /path/to/UCI_Processed \
  --checkpoint runs/uci_cr8_seed0_hybrid/best.pt \
  --split test

python scripts/export_reconstructions.py \
  --dataset-config configs/datasets/uci.json \
  --rate-config configs/rates/uci_cr8.json \
  --data-root /path/to/UCI_Processed \
  --checkpoint runs/uci_cr8_seed0_hybrid/best.pt \
  --output reconstructed/uci/cr8 \
  --split test
```

Use `--prefix-length` to evaluate or export a shorter scale prefix.
