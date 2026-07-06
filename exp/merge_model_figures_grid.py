import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt


def merge_model_figures_grid(
    out_path="models_loss_and_fit_merged.png",
    grid_paths=None,
    labels=None,
):
    if grid_paths is None:
        grid_paths = [
            ["loss_curve_transformer.png", "Transformer_test_fit.png"],
            ["loss_curve_mlp.png", "MLP_test_fit.png"],
            ["loss_curve_transformer_RFR.png", "Transformer_RFR_test_fit.png"],
        ]

    paths = [[Path(p) for p in row] for row in grid_paths]
    for row in paths:
        for p in row:
            if not p.exists():
                raise FileNotFoundError(f"未找到图片：{p}")

    imgs = [[mpimg.imread(str(p)) for p in row] for row in paths]
    rows = len(imgs)
    cols = len(imgs[0]) if rows else 0

    if labels is None:
        labels = [chr(ord("a") + i) for i in range(rows * cols)]
    if len(labels) < rows * cols:
        raise ValueError("labels 数量不足")

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(6.4 * cols, 4.9 * rows),
        constrained_layout=True,
    )
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]

    k = 0
    for r in range(rows):
        for c in range(cols):
            ax = axes[r][c]
            ax.imshow(imgs[r][c])
            ax.text(
                0.5,
                1.02,
                f"{labels[k]}",
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=14,
                color="black",
            )
            ax.set_axis_off()
            k += 1

    out_path = Path(out_path)
    fig.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


if __name__ == "__main__":
    out = merge_model_figures_grid()
    print("Saved:", str(Path(out).resolve()))

