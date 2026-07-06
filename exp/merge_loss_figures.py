import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


def merge_loss_figures(
    paths=None,
    out_path="loss_curves_merged.png",
    layout="row",
):
    if paths is None:
        paths = ["loss_curve_mlp.png", "loss_curve_transformer_RFR.png", "loss_curve_transformer.png"]

    paths = [Path(p) for p in paths]
    out_path = Path(out_path)

    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"未找到图片：{p}")

    imgs = [mpimg.imread(str(p)) for p in paths]

    if layout not in {"row", "col"}:
        raise ValueError("layout 只能为 'row' 或 'col'")

    if layout == "row":
        fig, axes = plt.subplots(1, len(imgs), figsize=(6.4 * len(imgs), 4.2), constrained_layout=True)
    else:
        fig, axes = plt.subplots(len(imgs), 1, figsize=(6.4, 4.2 * len(imgs)), constrained_layout=True)

    axes = axes.ravel()
    for i, (ax, img) in enumerate(zip(axes, imgs)):
        ax.imshow(img)
        ax.text(
            0.98,
            0.98,
            chr(ord("a") + i),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=14,
            color="black",
        )
        ax.set_axis_off()

    fig.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


if __name__ == "__main__":
    out = merge_loss_figures()
    print("Saved:", str(Path(out).resolve()))
