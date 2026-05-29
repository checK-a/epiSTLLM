import os
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import util
from train_plus import Trainer, seed_it


DATASET = "us_states_nhsn_flu_hosp_h4"
DATA_DIR = Path("dataset") / DATASET / DATASET
OUTPUT_PATH = Path("results") / "figures" / "nhsn_flu_h4_prediction_overview_all_regions.png"
MAX_WEEKS = 80
ROLLING_AGG = "mean"

MODEL_SPECS = {
    "Ground Truth": None,
    "EpiSTLLM Full": {
        "model": "epi_st_llm_plus",
        "checkpoint_glob": "logs/*us_states_nhsn_flu_hosp_h4_epi_st_llm_plus_full_direct_param_temporal_cross_attn*/best_model.pth",
        "ablation_mode": "full",
        "llm_fusion_mode": "direct",
        "epi_param_generator": "temporal_cross_attn",
        "epi_param_attn_heads": 4,
    },
    "CausalGNN": {
        "model": "CausalGNN",
        "checkpoint_glob": "logs/*us_states_nhsn_flu_hosp_h4_CausalGNN*/best_model.pth",
        "causal_top_k": 8,
        "causal_gnn_layers": 2,
        "causal_graph_alpha_init": 0.0,
    },
    "STGCN": {
        "model": "STGCN",
        "checkpoint_glob": "logs/*us_states_nhsn_flu_hosp_h4_STGCN*/best_model.pth",
    },
    "cola_gnn": {
        "model": "cola_gnn",
        "checkpoint_glob": "logs/*us_states_nhsn_flu_hosp_h4_cola_gnn*/best_model.pth",
    },
}

COLORS = {
    "Ground Truth": "#111111",
    "EpiSTLLM Full": "#d7263d",
    "CausalGNN": "#2ca02c",
    "cola_gnn": "#ff7f0e",
    "STGCN": "#9467bd",
}


def load_state_labels():
    state_index_path = Path("dataset") / DATASET / "processed" / "state_index.csv"
    frame = pd.read_csv(state_index_path)
    return frame["state_code"].str.upper().tolist()


def build_args(model_name, extra):
    args = {
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "data": str(DATA_DIR),
        "model": model_name,
        "batch_size": 32,
        "lrate": 5e-4,
        "epochs": 200,
        "input_dim": 1,
        "num_nodes": 51,
        "input_len": 24,
        "output_len": 4,
        "target_day": None,
        "llm_layer": 6,
        "U": 1,
        "stllm_use_llm": True,
        "n_hidden": 64,
        "n_layer": 1,
        "dropout": 0.2,
        "rnn_model": "GRU",
        "dcrnn_filter_type": "dual_random_walk",
        "bi": False,
        "k": 10,
        "causal_top_k": 8,
        "causal_gnn_layers": 2,
        "causal_graph_alpha_init": 0.0,
        "epignn_k": 8,
        "epignn_hidA": 64,
        "epignn_hidP": 1,
        "epignn_gcn_layers": 2,
        "epignn_highway_window": 0,
        "epignn_residual_concat": 0,
        "optimizer": None,
        "print_every": 50,
        "wdecay": 0.0001,
        "save": "./logs/plot-temp-",
        "es_patience": 200,
        "min_epochs": 200,
        "warm_start_ckpt": None,
        "compartment_dim": 16,
        "lambda_wmape": 0.1,
        "lambda_mass": 0.01,
        "lambda_param": 0.01,
        "ablation_mode": "full",
        "llm_fusion_mode": "direct",
        "epi_param_generator": "mlp",
        "epi_param_attn_heads": 4,
        "temporal_patch_len": 4,
        "temporal_patch_stride": 4,
        "graph_bias_mode": None,
        "graph_bias_scale_init": 1.0,
        "full_output_len": 4,
        "window": 24,
        "horizon": 4,
        "cuda": torch.cuda.is_available(),
    }
    args.update(extra)
    return SimpleNamespace(**args)


def resolve_checkpoint(spec):
    checkpoint = spec.get("checkpoint")
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        if checkpoint.exists():
            return checkpoint

    pattern = spec.get("checkpoint_glob")
    if pattern is None:
        raise FileNotFoundError(f"No checkpoint or checkpoint_glob configured for {spec['model']}")

    matches = sorted(Path(".").glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No checkpoint matched pattern: {pattern}")
    return matches[0]


def run_prediction(spec, dataloader, scaler, adj_mx, device):
    checkpoint = resolve_checkpoint(spec)
    extra = {k: v for k, v in spec.items() if k not in {"model", "checkpoint", "checkpoint_glob"}}
    args = build_args(spec["model"], extra)
    engine = Trainer(args, scaler, adj_mx, device)
    state = torch.load(checkpoint, map_location=device)
    engine.model.load_state_dict(state)
    engine.model.eval()

    outputs = []
    for x, _, temporal_idx_x, _ in dataloader["test_loader"].get_iterator():
        testx = torch.Tensor(x).to(device)
        test_temporal_idx_x = (
            torch.LongTensor(temporal_idx_x).to(device) if temporal_idx_x is not None else None
        )
        preds = engine.predict(testx, test_temporal_idx_x)
        outputs.append(preds.squeeze(1))

    yhat = torch.cat(outputs, dim=0)
    yhat = yhat[: dataloader["y_test"].shape[0], ...]

    if engine.is_epi_model:
        pred = yhat
    else:
        pred = scaler.inverse_transform(yhat)

    return pred.cpu().numpy().transpose(0, 2, 1)  # [samples, horizon, nodes]


def align_rolling_forecasts(arr, agg="mean"):
    """
    Convert rolling multi-step forecasts from [sample, horizon, node] to
    [target_week, node] by aligning each horizon step to its true target week.

    Example for H=4:
      sample 0 predicts weeks 0,1,2,3
      sample 1 predicts weeks 1,2,3,4
      sample 2 predicts weeks 2,3,4,5

    The old flattening would concatenate these windows and create artificial
    jumps. This function instead aggregates all predictions made for the same
    target week.
    """
    samples, horizon, nodes = arr.shape
    aligned = np.full((samples + horizon - 1, nodes, horizon), np.nan, dtype=np.float32)

    for sample_idx in range(samples):
        for horizon_idx in range(horizon):
            target_idx = sample_idx + horizon_idx
            aligned[target_idx, :, horizon_idx] = arr[sample_idx, horizon_idx, :]

    if agg == "median":
        return np.nanmedian(aligned, axis=2)
    if agg == "first":
        return aligned[:, :, 0]
    if agg == "last":
        return aligned[:, :, -1]
    if agg != "mean":
        raise ValueError(f"Unsupported rolling aggregation: {agg}")
    return np.nanmean(aligned, axis=2)


def aligned_ground_truth(arr):
    """Ground truth is duplicated across overlapping rolling windows; align it once."""
    return align_rolling_forecasts(arr, agg="mean")


def limit_weeks(arr, max_weeks=MAX_WEEKS):
    if max_weeks is None or arr.shape[0] <= max_weeks:
        return arr
    return arr[:max_weeks]


def plot_all_regions(gt_aligned, pred_dict, state_labels, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_states = len(state_labels)
    ncols = 6
    nrows = int(np.ceil(n_states / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 4.5, nrows * 2.6),
        constrained_layout=True,
    )
    axes = np.array(axes).reshape(-1)
    gt_aligned = limit_weeks(gt_aligned)
    pred_dict = {name: limit_weeks(pred) for name, pred in pred_dict.items()}
    x = np.arange(gt_aligned.shape[0])

    for i, state in enumerate(state_labels):
        ax = axes[i]
        ax.plot(x, gt_aligned[:, i], color=COLORS["Ground Truth"], linewidth=1.8, label="Ground Truth")
        for name, pred_aligned in pred_dict.items():
            ax.plot(x, pred_aligned[:, i], color=COLORS[name], linewidth=1.0, alpha=0.9, label=name)
        ax.set_title(state, fontsize=9, fontweight="bold")
        ax.set_xlabel("Aligned target week", fontsize=6)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.25)

    for i in range(n_states, len(axes)):
        axes[i].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.01),
        frameon=False,
    )
    fig.suptitle(
        f"NHSN Flu H4 Multi-Step: All Regions Overview\n"
        f"EpiSTLLM Full vs CausalGNN, STGCN, and cola_gnn; "
        f"aligned by target week, aggregated by {ROLLING_AGG}, first {MAX_WEEKS} weeks",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")


def main():
    seed_it(6666)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dataloader = util.load_dataset(str(DATA_DIR), batch_size=32, valid_batch_size=32, test_batch_size=32)
    scaler = dataloader["scaler"]
    adj_mx = util.load_graph_data(str(DATA_DIR / "adj_mx.pkl"))
    state_labels = load_state_labels()

    gt = dataloader["y_test"][..., 0]  # [samples, horizon, nodes]
    gt_aligned = aligned_ground_truth(gt)

    pred_dict = {}
    for name, spec in MODEL_SPECS.items():
        if name == "Ground Truth":
            continue
        pred = run_prediction(spec, dataloader, scaler, adj_mx, device)
        pred_dict[name] = align_rolling_forecasts(pred, agg=ROLLING_AGG)

    plot_all_regions(gt_aligned, pred_dict, state_labels, OUTPUT_PATH)
    print(f"Saved figure to {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
