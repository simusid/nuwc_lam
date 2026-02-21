# NUWC Large Acoustic Model

A proof‑of‑concept for training a GPT‑style transformer on tokenized undersea acoustic time series. The goal is to move from narrow, context‑specific acoustic models (single sensor, single season, single region) toward a general model that can learn structure across diverse sources: biological, man‑made, broadband, narrowband, and modulated signals, under varying noise conditions and environments.

This repository is intentionally focused: one model, one task, one pipeline.

## Scope
- Single repository only; no external orchestration.
- Build and train **one** transformer‑attention model.
- Objective: **causal next‑token prediction** over acoustic tokens.
- Focus on demonstrating viability, not production deployment.

## Data And Tokenization
- Acoustic time series are encoded with a VQ‑VAE into **two token streams** per timestep.
- Each stream uses a **fixed 2048‑entry codebook**.
- Current representation is two PyTorch tensors (e.g., `tok1`, `tok2`) of equal length, such as shape `(T, 1)` or `(T,)`.
- Streams are currently kept separate, but can be merged or interleaved if desired.

### Expected Token File Format
`train.py` accepts either a single `.pt` file or a directory of `.pt` files. Each file should be created by `torch.save` with one of these formats:
- Dict with keys `tok1` and `tok2`
- Dict with keys `tokens_1` and `tokens_2` (your tokenizer output format)
- Tuple `(tok1, tok2)`

Both tensors must be the same length and contain integer token IDs in `[0, 2047]`. 2D token arrays are flattened into a 1D sequence (equivalent to `ravel()`).

## Modeling Approach
- Transformer decoder (GPT‑style) for causal modeling.
- **Primary hypothesis**: predict both codebooks with **two output heads**, one per stream, sharing the same backbone.
- Alternative architectures are welcome (examples: interleaved single head, conditional head, product quantization head).

## Metrics
At least one metric should indicate whether the model can predict the next token. Recommended:
- Cross‑entropy loss per codebook.
- Next‑token accuracy per codebook.
- Top‑k accuracy (k=5 or 10) per codebook.

## Baseline Expectations
A minimal viable result is improvement over a uniform or unigram token baseline on next‑token prediction. If that is not achieved, the modeling or data pipeline is likely broken.

## Framework And Dependencies
- PyTorch
- Hugging Face Transformers
- Common audio tooling as needed (e.g., `librosa`)

Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Layout
- `train.py` training entrypoint
- `lam/model.py` dual‑head transformer
- `lam/data.py` token dataset and loader
- `lam/metrics.py` accuracy utilities
- `scripts/make_dummy_data.py` dummy token generator
- `checkpoints/` saved checkpoints

## Training
Create dummy data (optional) and run a baseline training job:
```bash
python scripts/make_dummy_data.py --out data/dummy.pt --length 50000
python train.py --data data/dummy.pt --seq-len 1024 --batch-size 8 --epochs 5
```

Train on real tokens (single file):
```bash
python train.py --data /path/to/tokens.pt --seq-len 1024 --batch-size 8 --epochs 10
```

Train on real tokens (directory of `.pt` files):
```bash
python train.py --data /path/to/data_dir --seq-len 1024 --batch-size 8 --epochs 10
```

Key CLI flags:
- `--seq-len` context length
- `--max-seq-len` positional embedding limit
- `--d-model`, `--n-heads`, `--n-layers` model size
- `--val-split` fraction for validation
- `--save-dir` checkpoint output directory
- `--log-dir` TensorBoard log directory

TensorBoard:
```bash
tensorboard --logdir runs
```

Checkpoints:
- `checkpoints/last.pt` latest epoch
- `checkpoints/best.pt` lowest validation loss

## Design Notes
- Codebooks are fixed at size 2048; output heads reflect this.
- Streams are aligned in time and equal length.
- The model supports long sequences; for very long contexts, consider attention optimizations or chunking.

## License
Apache‑2.0. See `LICENSE`. Replace the copyright placeholder with the correct year and owner.

## Contact
Add a maintainer contact or issue tracker once public.
