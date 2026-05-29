# EpiSTLLM

EpiSTLLM is a spatiotemporal deep learning framework for epidemic forecasting. It
models temporal patterns, regional graph structure, and epidemic transmission
dynamics to predict future cases, influenza-like illness signals, or hospital
admission indicators across regions.

The final model used in this project is `epi_st_llm_plus` with the following
parameter-generator setting:

```bash
--epi_param_generator temporal_cross_attn \
--epi_temporal_gate_mode learnable \
--epi_temporal_gate_init -1.0
```

`Temporal Cross-Attention + Gate(-1.0)` is the final configuration. The
`epi_st_llm_plus_v2b` branch is kept as an experimental variant.

## Project Structure

```text
.
|-- train_plus.py          # Unified training and evaluation entry point
|-- EpiSTLLM.py            # Main EpiSTLLM model implementation
|-- baseline/              # Baseline models
|-- util.py                # Data loading, metrics, and utility functions
|-- ranger21.py            # Ranger21 optimizer
|-- dataset/               # Dataset directory
|-- logs/                  # Training logs and checkpoints
|-- scripts/
|   |-- data/              # Data fetching and preprocessing scripts
|   `-- plots/             # Plotting scripts
|-- requirements.txt
|-- env_ubuntu.yaml
`-- LICENSE.txt
```

## Environment

Conda is recommended:

```bash
conda env create -f env_ubuntu.yaml
conda activate stllm
```

Or install dependencies with pip:

```bash
pip install -r requirements.txt
```

If GPT-2 weights are stored locally, set `GPT2_WEIGHTS_PATH` before running the
model. If it is not set, the code falls back to the Hugging Face `gpt2` model
identifier.

## Data Preparation

Training expects datasets under `dataset/` with the following structure:

```text
dataset/
`-- DATASET_NAME/
    `-- DATASET_NAME/
        |-- train.npz
        |-- val.npz
        |-- test.npz
        |-- adj_mx.pkl
        `-- meta.json
```

Data fetching and preprocessing scripts are in `scripts/data/`.

Included prepared datasets:

- `us_states_nhsn_flu_hosp_h4`
- `us_states_nhsn_flu_hosp_h8`
- `us_states_nhsn_flu_hosp_h12`
- `ili_us_states`
- `ili_us_states_h4`
- `ili_us_states_h8`
- `ili_us_states_h12`

## Training

Run the final model:

```bash
python train_plus.py \
  --data DATASET_NAME \
  --model epi_st_llm_plus \
  --ablation_mode full \
  --llm_fusion_mode direct \
  --epi_param_generator temporal_cross_attn \
  --epi_temporal_gate_mode learnable \
  --epi_temporal_gate_init -1.0
```

Run baseline models:

```bash
python train_plus.py --data DATASET_NAME --model GRU
python train_plus.py --data DATASET_NAME --model DCRNN
python train_plus.py --data DATASET_NAME --model EpiGNN
```

By default, training outputs are saved under `logs/`, and the best checkpoint is
saved as `best_model.pth` inside the run directory.

## Plotting

Plotting scripts are in:

```text
scripts/plots/
```

Generated figures are written to `results/figures/` when the plotting scripts
are run.

## Main Files

- `EpiSTLLM.py`: model implementation, including encoders, parameter generators,
  mechanism propagation, and prediction heads.
- `train_plus.py`: unified training entry point for argument parsing, model
  construction, training, validation, and testing.
- `util.py`: data loading, normalization, metrics, and graph loading helpers.
- `baseline/`: time-series, graph neural network, and other comparison models.
- `scripts/data/`: raw data fetching and preprocessing scripts.
- `scripts/plots/`: result visualization scripts.
