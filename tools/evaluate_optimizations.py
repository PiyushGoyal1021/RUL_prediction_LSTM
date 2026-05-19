from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


CMAPSS_COLUMNS = [
    "unit_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
] + [f"s_{i}" for i in range(1, 22)]


class RULPredictionLSTM(nn.Module):
    def __init__(
        self,
        input_size: int = 24,
        hidden_size: int = 96,
        dropout: float = 0.30,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
        )
        self.dropout1 = nn.Dropout(p=dropout)
        self.lstm2 = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
        )
        self.dropout2 = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        x = self.dropout2(x)
        last_hidden = x[:, -1, :]
        return self.fc(last_hidden)


def load_cmapss_split(cmaps_dir: Path, subset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_path = cmaps_dir / f"test_{subset}.txt"
    rul_path = cmaps_dir / f"RUL_{subset}.txt"

    if not test_path.exists():
        raise FileNotFoundError(f"Missing test file: {test_path}")
    if not rul_path.exists():
        raise FileNotFoundError(f"Missing RUL file: {rul_path}")

    test_df = pd.read_csv(test_path, sep=r"\s+", header=None)
    test_df = test_df.iloc[:, : len(CMAPSS_COLUMNS)].copy()
    test_df.columns = CMAPSS_COLUMNS

    rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None)
    rul_df = rul_df.iloc[:, :1].copy()
    rul_df.columns = ["rul"]
    rul_df["unit_id"] = np.arange(1, len(rul_df) + 1)

    return test_df, rul_df


def build_last_windows(
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unit_ids = np.sort(test_df["unit_id"].unique())

    x_windows: list[np.ndarray] = []
    y_true: list[float] = []
    kept_units: list[int] = []

    rul_map = dict(zip(rul_df["unit_id"].astype(int).tolist(), rul_df["rul"].astype(float).tolist()))

    for uid in unit_ids:
        u = test_df[test_df["unit_id"] == uid].sort_values("cycle")
        if len(u) < window_size:
            # Pad short sequences with the first row to keep deterministic behavior.
            pad_count = window_size - len(u)
            pad = pd.concat([u.iloc[[0]]] * pad_count, ignore_index=True)
            u_features = pd.concat([pad[feature_cols], u[feature_cols]], ignore_index=True)
        else:
            u_features = u[feature_cols].iloc[-window_size:].copy()

        x_windows.append(u_features.to_numpy(dtype=np.float32))
        y_true.append(rul_map[int(uid)])
        kept_units.append(int(uid))

    return np.stack(x_windows), np.asarray(y_true, dtype=np.float32), np.asarray(kept_units, dtype=np.int32)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def load_model_any(model_path: Path, input_size: int, device: torch.device) -> nn.Module:
    obj = torch.load(model_path, map_location=device)

    if isinstance(obj, nn.Module):
        model = obj
        model.eval()
        return model

    if isinstance(obj, dict):
        model = RULPredictionLSTM(input_size=input_size)
        model.load_state_dict(obj)
        model.eval()
        return model

    raise RuntimeError(f"Unsupported model object type in {model_path}: {type(obj)}")


@torch.no_grad()
def predict_model(model: nn.Module, x_np: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    pred = model(x)
    if pred.ndim == 2 and pred.shape[1] == 1:
        pred = pred[:, 0]
    return pred.detach().cpu().numpy().astype(np.float32)


def evaluate_single(
    label: str,
    model_path: Path,
    x_scaled: np.ndarray,
    y_true: np.ndarray,
    input_size: int,
    device: torch.device,
) -> dict[str, Any]:
    model = load_model_any(model_path, input_size=input_size, device=device)
    y_pred = predict_model(model, x_scaled, device=device)

    return {
        "model": label,
        "path": str(model_path),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare baseline vs optimized model RMSE/MAE on CMAPSS test split."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("artifacts/deployment/deployment_metadata.json"),
        help="Path to deployment metadata JSON.",
    )
    parser.add_argument(
        "--cmaps-dir",
        type=Path,
        default=Path("CMaps"),
        help="Path to CMAPSS data directory.",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default=None,
        help="Single subset to evaluate (backward-compatible).",
    )
    parser.add_argument(
        "--subsets",
        type=str,
        nargs="+",
        default=None,
        help="One or more subsets to evaluate together, e.g. --subsets FD001 FD002.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Baseline model path (overrides metadata model_file).",
    )
    parser.add_argument("--pruned", type=Path, default=None, help="Pruned model path.")
    parser.add_argument("--quantized", type=Path, default=None, help="Quantized model path.")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("artifacts/deployment/optimization_eval_metrics.csv"),
        help="Where to save the long-format metrics CSV.",
    )
    parser.add_argument(
        "--output-summary-csv",
        type=Path,
        default=Path("artifacts/deployment/optimization_eval_summary.csv"),
        help="Where to save the pivoted summary CSV.",
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=Path("artifacts/deployment/optimization_eval_comparison.png"),
        help="Where to save comparison visualization (RMSE/MAE bars).",
    )
    return parser.parse_args()


def create_comparison_plot(df: pd.DataFrame, output_plot: Path) -> None:
    subsets = sorted(df["subset"].unique().tolist())
    models = sorted(df["model"].unique().tolist())

    rmse_pivot = (
        df.pivot(index="subset", columns="model", values="rmse")
        .reindex(index=subsets, columns=models)
    )
    mae_pivot = (
        df.pivot(index="subset", columns="model", values="mae")
        .reindex(index=subsets, columns=models)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    rmse_pivot.plot(kind="bar", ax=axes[0])
    axes[0].set_title("RMSE Comparison by Subset")
    axes[0].set_xlabel("Subset")
    axes[0].set_ylabel("RMSE")
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)

    mae_pivot.plot(kind="bar", ax=axes[1])
    axes[1].set_title("MAE Comparison by Subset")
    axes[1].set_xlabel("Subset")
    axes[1].set_ylabel("MAE")
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)

    for ax in axes:
        ax.legend(title="Model", loc="best")

    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    if not args.metadata.exists():
        raise FileNotFoundError(f"Missing metadata file: {args.metadata}")

    with open(args.metadata, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    feature_cols = list(metadata["features"])
    window_size = int(metadata["window_size"])

    scaler_path = Path(metadata["scaler_file"])
    if not scaler_path.exists():
        # Resolve relative-to-repo fallback.
        scaler_path = args.metadata.parent.parent / Path(metadata["scaler_file"]).name
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found: {metadata['scaler_file']}")

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    subsets: list[str]
    if args.subsets and len(args.subsets) > 0:
        subsets = args.subsets
    elif args.subset:
        subsets = [args.subset]
    else:
        subsets = ["FD001"]

    baseline_path = args.baseline if args.baseline else Path(metadata["model_file"])
    candidates: list[tuple[str, Path | None]] = [
        ("baseline", baseline_path),
        ("pruned", args.pruned),
        ("quantized", args.quantized),
    ]

    device = torch.device("cpu")
    results: list[dict[str, Any]] = []

    for subset in subsets:
        test_df, rul_df = load_cmapss_split(args.cmaps_dir, subset)
        x_raw, y_true, _ = build_last_windows(test_df, rul_df, feature_cols, window_size)

        n_units, t_steps, n_features = x_raw.shape
        x_flat = x_raw.reshape(-1, n_features)
        x_scaled_flat = scaler.transform(x_flat)
        x_scaled = x_scaled_flat.reshape(n_units, t_steps, n_features).astype(np.float32)

        subset_results: list[dict[str, Any]] = []
        for label, path in candidates:
            if path is None:
                continue
            if not path.exists():
                print(f"[WARN] Skipping {label}: file not found -> {path}")
                continue
            res = evaluate_single(
                label=label,
                model_path=path,
                x_scaled=x_scaled,
                y_true=y_true,
                input_size=len(feature_cols),
                device=device,
            )
            res["subset"] = subset
            subset_results.append(res)

        if not subset_results:
            print(f"[WARN] No model results for subset {subset}")
            continue

        subset_df = pd.DataFrame(subset_results)
        base_rows = subset_df[subset_df["model"] == "baseline"]
        if not base_rows.empty:
            base_rmse = float(base_rows.iloc[0]["rmse"])
            base_mae = float(base_rows.iloc[0]["mae"])
            subset_df["delta_rmse_vs_baseline"] = subset_df["rmse"] - base_rmse
            subset_df["delta_mae_vs_baseline"] = subset_df["mae"] - base_mae
        else:
            subset_df["delta_rmse_vs_baseline"] = np.nan
            subset_df["delta_mae_vs_baseline"] = np.nan

        results.extend(subset_df.to_dict(orient="records"))

    if not results:
        raise RuntimeError("No valid model files were evaluated.")

    df = (
        pd.DataFrame(results)
        .sort_values(["subset", "rmse"], ascending=[True, True])
        .reset_index(drop=True)
    )

    summary = (
        df.pivot_table(
            index="subset",
            columns="model",
            values=["rmse", "mae", "delta_rmse_vs_baseline", "delta_mae_vs_baseline"],
            aggfunc="first",
        )
        .sort_index()
    )
    summary.columns = [f"{metric}_{model}" for metric, model in summary.columns]
    summary = summary.reset_index()

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    args.output_summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_summary_csv, index=False)
    create_comparison_plot(df, args.output_plot)

    print("\nOptimization evaluation results")
    print("-" * 80)
    print(df.to_string(index=False))
    print("-" * 80)
    print(f"Saved CSV: {args.output_csv}")
    print(f"Saved summary CSV: {args.output_summary_csv}")
    print(f"Saved plot: {args.output_plot}")


if __name__ == "__main__":
    main()
