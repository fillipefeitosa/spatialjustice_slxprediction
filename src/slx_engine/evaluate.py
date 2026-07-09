import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mae(actual, predicted):
    return float(np.mean(np.abs(actual - predicted)))


def report(gdf, masked_idx, y_true, y_pred, target_col, district_col="district_name"):
    table = (
        pd.DataFrame(
            {
                "district": gdf.loc[masked_idx, district_col].values,
                "actual": y_true.round(2),
                "predicted": y_pred.round(2),
                "error": (y_pred - y_true).round(2),
            }
        )
        .sort_values("actual")
        .reset_index(drop=True)
    )

    print("=" * 60)
    print(f"  PREDICTING HIDDEN VALUES — {target_col}")
    print("=" * 60)
    print(table.to_string(index=False))
    print("-" * 60)
    print(f"  RMSE = {rmse(y_true, y_pred):.3f}   MAE = {mae(y_true, y_pred):.3f}")
    print(
        f"  (average rate = {y_true.mean():.2f}%, "
        f"so typical error is ~{mae(y_true, y_pred)/y_true.mean()*100:.0f}% off)"
    )
    print("=" * 60)
    return table


def plot_results(
    gdf,
    masked_idx,
    y_true,
    y_pred,
    target_col,
    district_col="district_name",
    output_dir="reports",
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # --- scatter: predicted vs actual ---
    lim = [min(y_true.min(), y_pred.min()) - 1, max(y_true.max(), y_pred.max()) + 1]
    ax1.plot(lim, lim, "r--", alpha=0.6, label="perfect prediction")
    ax1.scatter(y_true, y_pred, s=80, color="steelblue", edgecolors="white", zorder=3)
    for idx, t, p in zip(masked_idx, y_true, y_pred):
        ax1.annotate(
            gdf.loc[idx, district_col],
            (t, p),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax1.set_xlabel(f"Actual {target_col} (%)")
    ax1.set_ylabel(f"Predicted {target_col} (%)")
    ax1.set_title(
        f"Hidden districts: predicted vs actual\nRMSE = {rmse(y_true, y_pred):.2f}"
    )
    ax1.legend()

    # --- map: hidden districts outlined ---
    gdf.plot(
        column=target_col,
        cmap="RdYlGn_r",
        legend=True,
        edgecolor="white",
        linewidth=0.5,
        ax=ax2,
    )
    gdf.loc[masked_idx].plot(
        ax=ax2, facecolor="none", edgecolor="black", linewidth=2, linestyle="--"
    )
    ax2.set_title("Hidden districts (dashed border)")
    ax2.set_axis_off()

    plt.tight_layout()
    Path(output_dir).mkdir(exist_ok=True)
    filepath = f"{output_dir}/slx_prediction.png"
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    print(f"\nSaved {filepath}")
    return fig
