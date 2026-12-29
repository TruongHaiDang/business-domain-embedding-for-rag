"""Run with %run /content/business-domain-embedding-for-rag/visualize_groups.py"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent / "runs/groups"
COLORS = {
    "Khoản": "#2362cc",
    "Điểm": "#e25124",
    "Hotel": "#2362cc",
    "Resort": "#e25124",
    "Villa": "#008562",
    "Homestay": "#9c34b1",
}


def plot_groups(root=ROOT, perplexity=25, seed=42):
    fig = plt.figure(figsize=(13, 12), facecolor="#f4f7fb")
    ink = "#172f49"
    for row, (key, title) in enumerate([("tax", "Vietnam Tax QA"), ("vihorec", "ViHoRec")]):
        folder = root / key
        data = json.loads((folder / "rows.json").read_text())
        scores = json.loads((folder / "test.json").read_text())
        labels = np.array([r["label"] for r in data])
        test = np.array([r["split"] == "test" for r in data])
        groups = sorted(set(labels), key=lambda g: -(labels == g).sum())
        y = 0.953 - 0.48 * row
        fig.text(0.04, y, f"{title}   ·   {len(data)} mẫu", color=ink, weight="bold", fontsize=17)
        legend = [
            Line2D(
                [], [], marker="o", ls="", color=COLORS[g], markersize=9, label=f"{g} ({sum(labels == g)})"
            )
            for g in groups
        ]
        legend.append(
            Line2D([], [], marker="D", ls="", color=ink, markersize=7, label=f"Test ({test.sum()})")
        )
        fig.legend(
            handles=legend,
            loc="center right",
            bbox_to_anchor=(0.97, y + 0.006),
            ncol=len(legend),
            frameon=False,
            fontsize=11,
            handletextpad=0.3,
            columnspacing=1,
        )
        for col, (stage, name) in enumerate([("base", "Trước"), ("tuned", "Sau")]):
            v = np.load(folder / f"{stage}.npy")
            assert len(v) == len(data)
            with threadpool_limits(limits=1):
                xy = TSNE(
                    n_components=2,
                    metric="cosine",
                    perplexity=perplexity,
                    init="random",
                    learning_rate="auto",
                    random_state=seed,
                ).fit_transform(v)
            ax = fig.add_axes([0.04 + col * 0.47, y - 0.414, 0.45, 0.37], facecolor="white")
            for held in (False, True):
                for g in groups:
                    mask = (labels == g) & (test == held)
                    ax.scatter(
                        *xy[mask].T,
                        c=COLORS[g],
                        marker="D" if held else "o",
                        s=35 if held else 24,
                        alpha=1 if held else 0.68,
                        edgecolors=ink if held else "white",
                        linewidths=0.6 if held else 0.25,
                    )
            ax.set_aspect("equal", adjustable="datalim")
            ax.margins(0.08)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            ax.set_title(
                f"{name} fine-tune    ·    Macro P@5  {scores[stage]['macro_p5']:.2%}",
                fontsize=13,
                color=ink,
                weight="bold",
                pad=6,
            )
    fig.text(
        0.04,
        0.022,
        f"t-SNE riêng từng hình   ·   cosine   ·   perplexity {perplexity}   ·   Hình thoi là mẫu test. Macro P@5 tính trên vector gốc.",
        color=ink,
        fontsize=11,
    )
    fig.savefig(root / "tsne.png", dpi=160)
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    plot_groups()
