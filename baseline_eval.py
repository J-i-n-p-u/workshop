import argparse
import csv
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


@dataclass
class EvalRow:
    plan_id: str
    model: str
    doors_gt: int
    windows_gt: int
    doors_pred: int
    windows_pred: int
    doors_abs_error: int
    windows_abs_error: int
    doors_exact: bool
    windows_exact: bool
    both_exact: bool


def _utc_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _load_ground_truth(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    # Expected columns in this workshop data:
    # - Drawing Name (e.g. drawing1)
    # - Window Number
    # - Door Number
    required = ["Drawing Name", "Window Number", "Door Number"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"ground truth file missing columns: {missing}. Found: {list(df.columns)}")

    out = df[required].copy()
    out = out.rename(
        columns={
            "Drawing Name": "plan_id",
            "Window Number": "windows_gt",
            "Door Number": "doors_gt",
        }
    )
    out["plan_id"] = out["plan_id"].astype(str)
    out["doors_gt"] = out["doors_gt"].fillna(0).astype(int)
    out["windows_gt"] = out["windows_gt"].fillna(0).astype(int)
    return out


def _load_predictions_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["plan_id", "doors_count", "windows_count"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"predictions csv missing columns: {missing}. Found: {list(df.columns)}")

    out = df.copy()
    out["plan_id"] = out["plan_id"].astype(str)
    out["doors_pred"] = out["doors_count"].fillna(0).astype(int)
    out["windows_pred"] = out["windows_count"].fillna(0).astype(int)
    if "model" not in out.columns:
        out["model"] = "unknown"
    out["model"] = out["model"].fillna("unknown").astype(str)
    return out[["plan_id", "model", "doors_pred", "windows_pred"]]


def _latest_predictions_csv(outputs_dir: Path) -> Path:
    candidates = sorted(outputs_dir.glob("predictions_*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No predictions_*.csv found in {outputs_dir}")
    return candidates[-1]


def evaluate(*, gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    merged = gt_df.merge(pred_df, on="plan_id", how="inner")
    if merged.empty:
        raise ValueError("No overlapping plan_id between ground truth and predictions.")

    merged["doors_abs_error"] = (merged["doors_pred"] - merged["doors_gt"]).abs()
    merged["windows_abs_error"] = (merged["windows_pred"] - merged["windows_gt"]).abs()
    merged["doors_exact"] = merged["doors_abs_error"] == 0
    merged["windows_exact"] = merged["windows_abs_error"] == 0
    merged["both_exact"] = merged["doors_exact"] & merged["windows_exact"]

    # Aggregate metrics (overall, across all rows)
    metrics = {
        "n": float(len(merged)),
        "doors_mae": float(merged["doors_abs_error"].mean()),
        "windows_mae": float(merged["windows_abs_error"].mean()),
        "doors_exact_rate": float(merged["doors_exact"].mean()),
        "windows_exact_rate": float(merged["windows_exact"].mean()),
        "both_exact_rate": float(merged["both_exact"].mean()),
    }
    return merged, metrics


def _write_metrics(metrics: dict[str, float], out_path: Path) -> None:
    out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_eval_rows(df: pd.DataFrame, out_path: Path) -> None:
    cols = [
        "plan_id",
        "model",
        "doors_gt",
        "windows_gt",
        "doors_pred",
        "windows_pred",
        "doors_abs_error",
        "windows_abs_error",
        "doors_exact",
        "windows_exact",
        "both_exact",
    ]
    df[cols].to_csv(out_path, index=False)


def _plot_true_vs_pred(df: pd.DataFrame, *, out_dir: Path) -> None:
    # Scatter with y=x reference line
    def _one(kind: str, gt_col: str, pred_col: str, filename: str) -> None:
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(df[gt_col], df[pred_col], alpha=0.9)
        max_v = int(max(df[gt_col].max(), df[pred_col].max()))
        ax.plot([0, max_v], [0, max_v], linestyle="--", linewidth=1)
        ax.set_xlabel(f"{kind} (ground truth)")
        ax.set_ylabel(f"{kind} (predicted)")
        ax.set_title(f"True vs Predicted ({kind})")
        ax.set_xlim(-0.5, max_v + 0.5)
        ax.set_ylim(-0.5, max_v + 0.5)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)

    _one("Doors", "doors_gt", "doors_pred", "scatter_doors_true_vs_pred.png")
    _one("Windows", "windows_gt", "windows_pred", "scatter_windows_true_vs_pred.png")


def _plot_counts_by_plan(df: pd.DataFrame, *, out_dir: Path) -> None:
    # Bar chart per plan, side-by-side GT vs Pred for doors/windows.
    plans = list(df["plan_id"])
    x = range(len(plans))

    def _one(kind: str, gt_col: str, pred_col: str, filename: str) -> None:
        fig, ax = plt.subplots(figsize=(max(7, len(plans) * 1.2), 4.5))
        w = 0.4
        ax.bar([i - w / 2 for i in x], df[gt_col], width=w, label="Ground truth")
        ax.bar([i + w / 2 for i in x], df[pred_col], width=w, label="Predicted")
        ax.set_xticks(list(x))
        ax.set_xticklabels(plans, rotation=0)
        ax.set_ylabel("Count")
        ax.set_title(f"{kind} counts by plan (GT vs Pred)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)

    _one("Door", "doors_gt", "doors_pred", "bars_doors_by_plan.png")
    _one("Window", "windows_gt", "windows_pred", "bars_windows_by_plan.png")


def _plot_abs_error(df: pd.DataFrame, *, out_dir: Path) -> None:
    plans = list(df["plan_id"])
    x = range(len(plans))

    fig, ax = plt.subplots(figsize=(max(7, len(plans) * 1.2), 4.5))
    w = 0.4
    ax.bar([i - w / 2 for i in x], df["doors_abs_error"], width=w, label="Doors |error|")
    ax.bar([i + w / 2 for i in x], df["windows_abs_error"], width=w, label="Windows |error|")
    ax.set_xticks(list(x))
    ax.set_xticklabels(plans, rotation=0)
    ax.set_ylabel("Absolute error")
    ax.set_title("Absolute error by plan")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "bars_abs_error_by_plan.png", dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate baseline window/door counting predictions vs ground truth and produce plots."
    )
    parser.add_argument(
        "--ground_truth",
        default="demo_data/ground_truth.xlsx",
        help="Path to ground_truth.xlsx",
    )
    parser.add_argument(
        "--predictions_csv",
        default="",
        help="Path to predictions CSV (default: latest predictions_*.csv in outputs/).",
    )
    parser.add_argument(
        "--outputs_dir",
        default="outputs",
        help="Directory containing predictions_*.csv and where eval outputs will be written.",
    )
    parser.add_argument(
        "--out_subdir",
        default="",
        help="Optional explicit eval output subdir name (default: eval_<timestamp>).",
    )
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    gt_path = Path(args.ground_truth)
    if not gt_path.exists():
        print(f"ERROR: ground truth file not found: {gt_path}", file=sys.stderr)
        return 2

    if args.predictions_csv:
        pred_path = Path(args.predictions_csv)
    else:
        pred_path = _latest_predictions_csv(outputs_dir)

    if not pred_path.exists():
        print(f"ERROR: predictions CSV not found: {pred_path}", file=sys.stderr)
        return 2

    out_subdir = args.out_subdir or f"eval_{_utc_ts()}"
    out_dir = outputs_dir / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_df = _load_ground_truth(gt_path)
    pred_df = _load_predictions_csv(pred_path)

    merged, metrics = evaluate(gt_df=gt_df, pred_df=pred_df)

    _write_metrics(metrics, out_dir / "metrics.json")
    _write_eval_rows(merged, out_dir / "eval_rows.csv")

    # If multiple models/trials exist, plots can get confusing; default to plotting the first model.
    # For baseline single-pass runs, this is fine.
    first_model = merged["model"].iloc[0]
    plot_df = merged[merged["model"] == first_model].copy()

    _plot_true_vs_pred(plot_df, out_dir=out_dir)
    _plot_counts_by_plan(plot_df, out_dir=out_dir)
    _plot_abs_error(plot_df, out_dir=out_dir)

    print("Evaluation complete.")
    print(f"- predictions: {pred_path}")
    print(f"- wrote: {out_dir / 'metrics.json'}")
    print(f"- wrote: {out_dir / 'eval_rows.csv'}")
    print(f"- plots: {out_dir}")
    print("")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"- {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

