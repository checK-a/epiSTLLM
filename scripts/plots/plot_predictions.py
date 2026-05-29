"""
Generate prediction vs ground-truth overview plots for all models on the h14
COVID dataset.
"""
import glob
import json
import os
import sys
from types import SimpleNamespace

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DATASET = "us_states_covid_jhu_20200301_20230309_ma7_h14"
DATA_DIR = f"dataset/{DATASET}/{DATASET}"
LOGS_DIR = "logs"

MODEL_DIRS = {
    "EpiSTLLM": "*us_states_covid_jhu_20200301_20230309_ma7_h14_st_llm_plus",
    "AR": "*us_states_covid_jhu_20200301_20230309_ma7_h14_AR",
    "VAR": "*us_states_covid_jhu_20200301_20230309_ma7_h14_VAR",
    "cola_gnn": "*us_states_covid_jhu_20200301_20230309_ma7_h14_cola_gnn",
    "STGCN": "*us_states_covid_jhu_20200301_20230309_ma7_h14_STGCN",
}

COLORS = {
    "Ground Truth": "#333333",
    "EpiSTLLM": "#e6194b",
    "AR": "#3cb44b",
    "VAR": "#4363d8",
    "cola_gnn": "#f58231",
    "STGCN": "#911eb4",
}

STATE_NAMES = [
    "AL",
    "AK",
    "AZ",
    "AR",
    "CA",
    "CO",
    "CT",
    "DE",
    "FL",
    "GA",
    "HI",
    "ID",
    "IL",
    "IN",
    "IA",
    "KS",
    "KY",
    "LA",
    "ME",
    "MD",
    "MA",
    "MI",
    "MN",
    "MS",
    "MO",
    "MT",
    "NE",
    "NV",
    "NH",
    "NJ",
    "NM",
    "NY",
    "NC",
    "ND",
    "OH",
    "OK",
    "OR",
    "PA",
    "RI",
    "SC",
    "SD",
    "TN",
    "TX",
    "UT",
    "VT",
    "VA",
    "WA",
    "WV",
    "WI",
    "WY",
    "DC",
]


def load_scaler():
    with open(f"{DATA_DIR}/meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return meta["scaler_mean"], meta["scaler_std"]


def inverse(x, mean, std):
    return x * std + mean


def load_ground_truth(mean, std):
    """Return y with shape (num_samples, 14, 51) in original scale."""
    del mean, std
    data = np.load(f"{DATA_DIR}/test.npz")
    return data["y"][..., 0]


def resolve_model_dir(model_pattern):
    pattern = os.path.join(LOGS_DIR, model_pattern)
    matches = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No model directory matched pattern: {pattern}")
    return os.path.basename(matches[0])


def run_inference(model_name, model_dir, device, mean, std):
    """Load best_model.pth and return predictions with shape (N, 14, 51)."""
    path = os.path.join(LOGS_DIR, model_dir, "best_model.pth")
    data = np.load(f"{DATA_DIR}/test.npz")
    x_raw = data["x"]
    temporal = data.get("temporal_idx_x", None)

    x = x_raw.copy().astype(np.float32)
    x[..., 0] = (x[..., 0] - mean) / std

    import util

    adj_mx = util.load_graph_data(f"dataset/{DATASET}/{DATASET}/adj_mx.pkl")

    args = SimpleNamespace(
        model={
            "EpiSTLLM": "st_llm_plus",
            "AR": "AR",
            "VAR": "VAR",
            "cola_gnn": "cola_gnn",
            "STGCN": "STGCN",
        }[model_name],
        num_nodes=51,
        input_len=24,
        output_len=14,
        input_dim=1,
        window=24,
        horizon=14,
        n_hidden=64,
        n_layer=1,
        dropout=0.2,
        rnn_model="GRU",
        bi=False,
        k=10,
        llm_layer=6,
        U=1,
        cuda=(device.type == "cuda"),
    )

    from train_plus import build_model

    model = build_model(args, device, adj_mx)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    batch = 64
    num_samples = x.shape[0]
    preds = []
    with torch.no_grad():
        for start in range(0, num_samples, batch):
            xb = torch.tensor(x[start : start + batch]).to(device)
            if args.model == "st_llm_plus":
                xb_in = xb.transpose(1, 3)
                tb = None
                if temporal is not None:
                    tb = torch.LongTensor(temporal[start : start + batch]).to(device)
                out = model(xb_in, tb)
                out = out.transpose(1, 3).squeeze(1).permute(0, 2, 1)
            else:
                xb_in = xb[..., 0]
                out, _ = model(xb_in)
                out = out.transpose(1, 2).permute(0, 2, 1)
            preds.append(out.cpu().numpy())

    preds = np.concatenate(preds, axis=0)[:num_samples]
    return inverse(preds, mean, std)


def flatten_time(arr):
    """Flatten samples and horizon into a single time axis."""
    num_samples, horizon, num_states = arr.shape
    return arr.reshape(num_samples * horizon, num_states)


def plot_overview(gt_flat, pred_dict, out_path, n_states=12):
    indices = np.linspace(0, 50, n_states, dtype=int)
    ncols = 3
    nrows = (n_states + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 7, nrows * 3.2),
        constrained_layout=True,
    )
    axes = axes.flatten()

    x_axis = np.arange(gt_flat.shape[0])

    for plot_i, state_i in enumerate(indices):
        ax = axes[plot_i]
        ax.plot(
            x_axis,
            gt_flat[:, state_i],
            color=COLORS["Ground Truth"],
            lw=1.5,
            label="Ground Truth",
            zorder=5,
        )
        for model_name, pred_flat in pred_dict.items():
            ax.plot(
                x_axis,
                pred_flat[:, state_i],
                color=COLORS[model_name],
                lw=1.0,
                alpha=0.85,
                label=model_name,
            )
        ax.set_title(STATE_NAMES[state_i], fontsize=10, fontweight="bold")
        ax.set_xlabel("Time step (sample x horizon)", fontsize=7)
        ax.set_ylabel("Cases", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)

    for j in range(plot_i + 1, len(axes)):
        axes[j].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        fontsize=9,
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.suptitle(
        "COVID-19 14-day Prediction: All Models vs Ground Truth\n"
        "(12 representative US states)",
        fontsize=13,
        fontweight="bold",
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mean, std = load_scaler()
    gt_flat = flatten_time(load_ground_truth(mean, std))

    pred_dict = {}
    for model_name, model_pattern in MODEL_DIRS.items():
        print(f"Running inference: {model_name} ...")
        try:
            model_dir = resolve_model_dir(model_pattern)
            preds = run_inference(model_name, model_dir, device, mean, std)
            pred_dict[model_name] = flatten_time(preds)
            print(f"  {model_name} done, shape={preds.shape}")
        except Exception as exc:
            print(f"  {model_name} FAILED: {exc}")

    plot_overview(gt_flat, pred_dict, "results/figures/prediction_overview.png", n_states=12)


if __name__ == "__main__":
    main()
