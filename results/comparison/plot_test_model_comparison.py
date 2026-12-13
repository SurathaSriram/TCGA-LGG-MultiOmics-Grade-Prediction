import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


METRICS = {
    "accuracy": "Accuracy",
    "auroc": "AUROC",
    "macro_f1": "Macro F1",
}
BAR_STYLES = (
    ("white", "//"),
    ("#D0D0D0", ""),
    ("white", "xx"),
    ("#164879", ""),
    ("#626262", ""),
)
TEST_SAMPLE_SIZE = 102


def main():
    folder = Path(__file__).resolve().parent
    csv_path = folder / "test_model_metrics.csv"
    output_path = folder / "test_model_comparison.png"

    with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"model", *METRICS}
        missing_columns = required_columns.difference(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing_columns))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{csv_path.name} has no model rows.")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": "#1F2834",
        "axes.labelcolor": "#1F2834",
        "xtick.color": "#1F2834",
        "ytick.color": "#45505E",
    })
    fig, ax = plt.subplots(figsize=(11, 4.6))
    fig.subplots_adjust(left=0.079, right=0.976, top=0.718, bottom=0.15)
    fig.text(0.079, 0.929, "Test Performance by Model", fontsize=20, weight="bold")
    fig.text(0.079, 0.868, f"Held-out test set (n = {TEST_SAMPLE_SIZE})",
             fontsize=11, color="#45505E")

    centers = range(len(METRICS))
    spacing = 0.785 / len(rows)
    for index, row in enumerate(rows):
        scores = [float(row[metric]) for metric in METRICS]
        if not all(0 <= score <= 1 for score in scores):
            raise ValueError(f"Scores for {row['model']} must be between 0 and 1.")
        offset = (index - (len(rows) - 1) / 2) * spacing
        positions = [center + offset for center in centers]
        color, hatch = BAR_STYLES[index % len(BAR_STYLES)]
        bars = ax.bar(positions, scores, width=spacing * 0.87,
                      color=color, edgecolor="#262626", linewidth=0.8, hatch=hatch,
                      label=row["model"], zorder=3)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9.3, color="#1F2834")

    ax.set(xlim=(-0.48, len(METRICS) - 0.52), ylim=(0, 1), ylabel="Test score",
           xticks=list(centers), xticklabels=list(METRICS.values()))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter("{x:.1f}")
    ax.grid(axis="y", color="#E6EBF0", linewidth=0.9)
    ax.tick_params(axis="both", length=0, pad=7)
    for label in ax.get_xticklabels():
        label.set_weight("bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color("#9AA7B4")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncol=len(rows), frameon=False,
              borderaxespad=0, handlelength=1.05, handletextpad=0.45, columnspacing=1.18,
              fontsize=9.4)

    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
