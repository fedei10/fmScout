"""Static figures for the experiment records and oral defense."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_results(task: str, folder: Path, output: Path, frame: pd.DataFrame) -> None:
    output.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    if task == "classification":
        for ax, name, fmt in zip(axes, ["counts", "normalized"], ["d", ".1%"]):
            sns.heatmap(
                pd.read_csv(folder / f"{name}.csv", index_col=0),
                annot=True,
                fmt=fmt,
                cmap="BuGn",
                ax=ax,
                cbar=False,
            )
            ax.set(xlabel="Predicted", ylabel="Recorded", title=name.title())
    else:
        axes[0].scatter(frame.actual, frame.predicted, alpha=0.55, color="#098463")
        lo, hi = (
            frame[["actual", "predicted"]].to_numpy().min(),
            frame[["actual", "predicted"]].to_numpy().max(),
        )
        axes[0].plot([lo, hi], [lo, hi], "--", color="#26374a")
        axes[0].set(xlabel="Actual G+A /90", ylabel="Predicted G+A /90")
        axes[1].hist(frame.residual, bins=20, color="#098463")
        axes[1].axvline(0, color="#26374a")
        axes[1].set(xlabel="Actual minus predicted", ylabel="Players")
    fig.savefig(output / "diagnostics.png", dpi=140)
    plt.close(fig)
    if (folder / "importance.csv").exists():
        table = pd.read_csv(folder / "importance.csv").sort_values("importance")
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.barh(table.feature, table.importance, xerr=table["std"], color="#098463")
        ax.set_xlabel("Decrease in macro F1" if task == "classification" else "Increase in MAE")
        fig.savefig(output / "importance.png", dpi=140)
        plt.close(fig)
