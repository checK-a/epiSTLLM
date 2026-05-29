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


DATASET = "us_states_nhsn_flu_hosp_h12"
DATA_DIR = Path("dataset") / DATASET / DATASET
HORIZON = 12
LEADS_TO_PLOT = [1, 6]
SELECTED_STATES = ["MT", "WY"]

MODEL_SPECS = {
    "Ground Truth": None,
    "EpiSTLLM Full": {
        "model": "epi_st_llm_plus",
        "checkpoint_glob": "logs/*us_states_nhsn_flu_hosp_h12_epi_st_llm_plus_full_direct_param_temporal_cross_attn*/best_model.pth",
        "ablation_mode": "full",
        "llm_fusion_mode": "direct",
        "epi_param_generator": "temporal_cross_attn",
        "epi_param_attn_heads": 4,
    },
    "STGCN": {
        "model": "STGCN",
        "checkpoint_glob": "logs/*us_states_nhsn_flu_hosp_h12_STGCN*/best_model.pth",
    },
    "CausalGNN": {
        "model": "CausalGNN",
        "checkpoint_glob": "logs/*us_states_nhsn_flu_hosp_h12_CausalGNN*/best_model.pth",
        "causal_top_k": 8,
        "causal_gnn_layers": 2,
        "causal_graph_alpha_init": 0.0,
    },
    "DCRNN": {
        "model": "DCRNN",
        "checkpoint_glob": "logs/*us_states_nhsn_flu_hosp_h12_DCRNN*/best_model.pth",
        "dcrnn_filter_type": "dual_random_walk",
    },
    "cola_gnn": {
        "model": "cola_gnn",
        "checkpoint_glob": "logs/*us_states_nhsn_flu_hosp_h12_cola_gnn*/best_model.pth",
    },
    "AR": {
        "model": "AR",
        "checkpoint_glob": "logs/*us_states_nhsn_flu_hosp_h12_AR*/best_model.pth",
    },
    "GCNGPT": {
        "model": "GCNGPT",
        "checkpoint_glob": "logs/*us_states_nhsn_flu_hosp_h12_GCNGPT*/best_model.pth",
    },
}

COLORS = {
    "Ground Truth": "#111111",
    "EpiSTLLM Full": "#d7263d",
    "STGCN": "#9467bd",
    "CausalGNN": "#2ca02c",
    "DCRNN": "#1f77b4",
    "cola_gnn": "#ff7f0e",
    "AR": "#7f7f7f",
    "GCNGPT": "#17becf",
}

LINESTYLES = {
    "Ground Truth": "-",
    "EpiSTLLM Full": "-",
    "STGCN": "--",
    "CausalGNN": "--",
    "DCRNN": "-.",
    "cola_gnn": ":",
    "AR": (0, (4, 2, 1, 2)),
    "GCNGPT": (0, (3, 1, 1, 1)),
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
        "epochs": 400,
        "input_dim": 1,
        "num_nodes": 51,
        "input_len": 24,
        "output_len": HORIZON,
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
        "es_patience": 400,
        "min_epochs": 400,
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
        "full_output_len": HORIZON,
        "window": 24,
        "horizon": HORIZON,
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

    return pred.cpu().numpy().transpose(0, 2, 1)


def select_fixed_lead(arr, lead):
    lead_idx = lead - 1
    if lead_idx < 0 or lead_idx >= arr.shape[1]:
        raise ValueError(f"lead must be in [1, {arr.shape[1]}], got {lead}")
    return arr[:, lead_idx, :]


def output_path_for_lead(lead):
    state_suffix = "_".join(SELECTED_STATES)
    return Path("results") / "figures" / f"nhsn_flu_h12_prediction_fixed_lead{lead}_{state_suffix}.png"


def selected_state_indices(state_labels):
    label_to_index = {label: index for index, label in enumerate(state_labels)}
    missing = [label for label in SELECTED_STATES if label not in label_to_index]
    if missing:
        raise ValueError(f"Selected states not found in state_index.csv: {missing}")
    return [label_to_index[label] for label in SELECTED_STATES]


def plot_all_regions(gt_lead, pred_by_model, state_labels, lead, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_states = len(state_labels)
    ncols = 6
    nrows = int(np.ceil(n_states / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 2.55))
    axes = np.array(axes).reshape(-1)
    x = np.arange(lead - 1, lead - 1 + gt_lead.shape[0])

    for state_idx, ax in enumerate(axes[:n_states]):
        ax.plot(
            x,
            gt_lead[:, state_idx],
            color=COLORS["Ground Truth"],
            linewidth=2.0,
            label="Ground Truth",
            zorder=5,
        )
        for name, pred_lead in pred_by_model.items():
            ax.plot(
                x,
                pred_lead[:, state_idx],
                color=COLORS[name],
                linewidth=1.35,
                alpha=0.9,
                label=name,
            )
        ax.set_title(state_labels[state_idx], fontsize=9, fontweight="bold")
        ax.set_xlabel(f"Target week index, lead={lead}", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25)

    for ax in axes[n_states:]:
        ax.set_visible(False)

    axes[0].set_ylabel("Weekly admissions", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        fontsize=9,
        bbox_to_anchor=(0.5, 0.985),
        frameon=False,
    )
    fig.suptitle(
        f"NHSN Flu H12 Fixed-Lead Prediction Overview (lead={lead})",
        fontsize=14,
        fontweight="bold",
        y=0.952,
    )
    fig.subplots_adjust(left=0.04, right=0.995, bottom=0.055, top=0.90, wspace=0.22, hspace=0.45)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    print(f"Saved figure to {out_path.resolve()}")


def plot_selected_states(gt_lead, pred_by_model, state_labels, lead, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state_indices = selected_state_indices(state_labels)
    fig, axes = plt.subplots(1, len(state_indices), figsize=(13.8, 4.8), sharex=True)
    axes = np.atleast_1d(axes)
    x = np.arange(lead - 1, lead - 1 + gt_lead.shape[0])

    for ax, state_idx in zip(axes, state_indices):
        ax.plot(
            x,
            gt_lead[:, state_idx],
            color=COLORS["Ground Truth"],
            linestyle=LINESTYLES["Ground Truth"],
            linewidth=2.7,
            label="Ground Truth",
            zorder=8,
        )
        for name, pred_lead in pred_by_model.items():
            ax.plot(
                x,
                pred_lead[:, state_idx],
                color=COLORS[name],
                linestyle=LINESTYLES[name],
                linewidth=1.85 if name == "EpiSTLLM Full" else 1.45,
                alpha=0.95 if name == "EpiSTLLM Full" else 0.86,
                label=name,
            )
        ax.set_title(state_labels[state_idx], fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel(f"Target week index (fixed lead {lead})", fontsize=10)
        ax.grid(True, alpha=0.24)
        ax.tick_params(labelsize=9)

    axes[0].set_ylabel("Weekly admissions", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        f"NHSN Flu H12 Fixed-Lead Prediction: MT and WY (lead={lead})",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.925),
        frameon=False,
        handlelength=3.0,
        columnspacing=1.4,
    )
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.13, top=0.78, wspace=0.18)
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    print(f"Saved figure to {out_path.resolve()}")


def main():
    seed_it(6666)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dataloader = util.load_dataset(str(DATA_DIR), batch_size=32, valid_batch_size=32, test_batch_size=32)
    scaler = dataloader["scaler"]
    adj_mx = util.load_graph_data(str(DATA_DIR / "adj_mx.pkl"))
    state_labels = load_state_labels()

    gt = dataloader["y_test"][..., 0]
    pred_full = {}
    for name, spec in MODEL_SPECS.items():
        if name == "Ground Truth":
            continue
        pred_full[name] = run_prediction(spec, dataloader, scaler, adj_mx, device)

    for lead in LEADS_TO_PLOT:
        gt_lead = select_fixed_lead(gt, lead)
        pred_by_model = {name: select_fixed_lead(pred, lead) for name, pred in pred_full.items()}
        plot_selected_states(gt_lead, pred_by_model, state_labels, lead, output_path_for_lead(lead))


if __name__ == "__main__":
    main()
