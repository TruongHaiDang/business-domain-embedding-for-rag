"""Static Matplotlib and offline Plotly diagnostics."""

import textwrap
from collections import defaultdict
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import plotly.graph_objects as go
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from .retrieval import search
from .utils import write_json, write_records

BLUE, GREEN, RED, GRAY = "#2463cf", "#07835a", "#d43843", "#8895a7"
NOTE = (
    "Projections compress distances and can distort neighborhoods. Only original-space cosine "
    "scores are used for retrieval. Unlabeled documents may still be relevant."
)


def color(role: str) -> str:
    return {"Query": BLUE, "Positive": GREEN, "Hard negative": RED}.get(role, GRAY)


def role(q: dict, key: str) -> str:
    if key in q["positives"]:
        return "Positive"
    return "Hard negative" if key in q["negatives"] else "Unlabeled"


def canvas(title: str, dimensions: int = 2, size=(9, 5.4)):
    fig = plt.figure(figsize=size, layout="constrained")
    ax = fig.add_subplot(projection="3d" if dimensions == 3 else None)
    ax.set_title(title, loc="left", pad=15, fontsize=14, weight="bold", color="#142745")
    if dimensions == 2:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
    return fig, ax


def save(fig, path: Path, interactive=None) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    if interactive is not None:
        fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
        interactive.update_layout(
            template="plotly_white", font_family="DejaVu Sans, Arial, sans-serif", margin=dict(t=75, b=80)
        )
        interactive.write_html(path.with_suffix(".html"), include_plotlyjs="directory", full_html=True)
    plt.close(fig)


def metric_plot(scores: dict, path: Path) -> None:
    fig, ax = canvas("Full-corpus retrieval")
    for key, label in zip(
        ("recall", "precision", "ndcg", "hitrate"), ("Recall", "Precision", "nDCG", "Hit rate")
    ):
        ax.plot([1, 3, 5, 10], [scores[f"{key}@{k}"] for k in (1, 3, 5, 10)], "o-", label=label)
    ax.set(xlabel="Cutoff K", ylabel="Mean score", xticks=[1, 3, 5, 10], ylim=(-0.02, 1.05))
    ax.legend()
    save(fig, path)


def training_plots(history: list[dict], out: Path) -> None:
    out.mkdir(exist_ok=True)
    for key, title in (
        ("loss", "Training loss"),
        ("lr", "Learning rate"),
        ("recall", "Validation recall"),
        ("mrr", "Validation MRR"),
        ("ndcg", "Validation nDCG"),
        ("history", "Training and validation"),
    ):
        fig, ax = canvas(title)
        keys = [k for k in history[0] if k == key or k.startswith(key + "@")]
        if key == "history":
            keys = ["loss", "recall@10", "mrr@10", "ndcg@10"]
        for k in keys:
            ax.plot([r["epoch"] for r in history], [r[k] for r in history], "o-", label=k)
        ax.set_xlabel("Epoch")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.legend()
        save(fig, out / key)


def project(vectors: np.ndarray, method: str, dim: int, seed: int) -> tuple[np.ndarray, str]:
    n = len(vectors)
    if n <= dim + 1 or np.all(vectors == vectors[0]):
        method = "pca"
    if method == "umap":
        from umap import UMAP

        reducer = UMAP(
            n_components=dim,
            n_neighbors=min(15, n - 1),
            random_state=seed,
            n_jobs=1,
            init="random",
            metric="cosine",
        )
    elif method == "tsne":
        reducer = TSNE(
            n_components=dim,
            random_state=seed,
            perplexity=min(30, max(1, (n - 1) / 3)),
            init="random",
            learning_rate="auto",
        )
    else:
        reducer = PCA(n_components=min(n, dim, vectors.shape[1]), random_state=seed)
    coords = (
        reducer.fit_transform(vectors) if n > 1 and not np.all(vectors == vectors[0]) else np.zeros((n, dim))
    )
    return np.pad(coords, ((0, 0), (0, dim - coords.shape[1]))), method


def select_ids(rows: list[dict], docs: list[dict], args) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(args.seed)
    selected = getattr(args, "query_id", None)
    if selected is not None:
        qi = [i for i, q in enumerate(rows) if q["id"] == selected]
        if not qi:
            raise ValueError(f"No query {selected} in split {args.split}")
    else:
        qi = sorted(rng.choice(len(rows), min(len(rows), args.sample_size), replace=False).tolist())
    wanted = {key for i in qi for key in rows[i]["positives"] + rows[i]["negatives"]}
    labeled = [i for i, d in enumerate(docs) if d["id"] in wanted]
    other = [i for i, d in enumerate(docs) if d["id"] not in wanted]
    rng.shuffle(other)
    return qi, labeled + other[: max(0, args.sample_size - len(labeled))]


def embedding_plot(rows, docs, qv, dv, args, out: Path) -> None:
    dim = args.dimensions
    coords, method = project(np.vstack([qv, dv]), args.method, dim, args.seed)
    focus = rows[0] if args.query_id is not None else None
    title = f"Embedding space · {method.upper()} · {dim}D"
    fig, ax = canvas(title, dim, (10, 7))
    plot = go.Figure()
    groups = defaultdict(list)
    data = []
    for i, obj in enumerate(rows + docs):
        query = i < len(rows)
        label = "Query" if query else role(focus, obj["id"]) if focus else "Document"
        category = obj.get("category") or obj.get("metadata", {}).get("category")
        group = str(category) if category and args.color_by_category and not focus else label
        groups[(group, query)].append(i)
        text = obj["query" if query else "text"]
        if focus:
            score = float(qv[0] @ (qv[i] if query else dv[i - len(rows)]))
            similarity = f"Cosine to {escape(focus['id'])}: {score:.4f}"
        elif query:
            similarity = "Reference query"
        else:
            scores = qv @ dv[i - len(rows)]
            j = int(scores.argmax())
            similarity = (
                f"Nearest query {escape(rows[j]['id'])}: {scores[j]:.4f} ({role(rows[j], obj['id'])})"
            )
        hover = (
            f"<b>{escape(obj['id'])}</b> · {label}<br>"
            + "<br>".join(textwrap.wrap(escape(text), 52))
            + "<br>"
            + similarity
        )
        data.append(dict(id=obj["id"], role=label, text=text, hover=hover, coordinates=coords[i].tolist()))
    trace = go.Scatter3d if dim == 3 else go.Scatter
    axes = "xyz"[:dim]
    if args.connect:
        lookup = {d["id"]: len(rows) + i for i, d in enumerate(docs)}
        for i, q in enumerate(rows):
            for key in q["positives"] + q["negatives"]:
                pair = coords[[i, lookup[key]]].T
                c = color(role(q, key))
                ax.plot(*pair, color=c, alpha=0.35, lw=1)
                plot.add_trace(
                    trace(
                        **dict(zip(axes, pair)),
                        mode="lines",
                        line=dict(color=c, width=1),
                        opacity=0.45,
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
    palette = {}
    for (group, query), indices in groups.items():
        c = color(group)
        if args.color_by_category and not focus:
            c = palette.setdefault(group, matplotlib.colors.to_hex(plt.cm.tab20(len(palette) % 20)))
        name = group + (" · query" if query and group != "Query" else "")
        points = coords[indices].T
        ax.scatter(
            *points,
            color=c,
            marker="D" if query else "o",
            s=88 if query else 49,
            edgecolors="white",
            linewidths=0.6,
            label=name,
        )
        plot.add_trace(
            trace(
                **dict(zip(axes, points)),
                mode="markers",
                name=name,
                marker=dict(
                    color=c,
                    size=(8 if query else 5) if dim == 3 else (14 if query else 10),
                    symbol="diamond" if query else "circle",
                ),
                text=[data[i]["hover"] for i in indices],
                hovertemplate="%{text}<extra></extra>",
            )
        )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax.set(xlabel="Component 1", ylabel="Component 2")
    if dim == 3:
        ax.set_zlabel("Component 3")
    plot.update_layout(title=title)
    plot.add_annotation(
        text="Distances in this projection can be distorted. Hover scores use original vectors.",
        xref="paper",
        yref="paper",
        x=0,
        y=-0.13,
        showarrow=False,
    )
    write_json(out / "projection.json", dict(method=method, note=NOTE, points=data))
    save(fig, out / "embedding_space", plot)


def similarities(rows, docs, qv, dv, seed: int) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    lookup = {d["id"]: i for i, d in enumerate(docs)}
    values, margins = [], []
    keys = list(lookup)
    for q, vec in zip(rows, qv):
        ids = list(dict.fromkeys(q["positives"] + q["negatives"]))
        excluded = set(ids)
        count = min(5, len(keys) - len(excluded))
        if len(excluded) * 2 >= len(keys):
            pool = [key for key in keys if key not in excluded]
            ids.extend(rng.choice(pool, size=count, replace=False).tolist())
        else:
            while len(ids) < count + len(excluded):
                key = keys[rng.integers(len(keys))]
                if key not in ids:
                    ids.append(key)
        groups = defaultdict(list)
        for key in ids:
            label = role(q, key) if key in excluded else "Random negative"
            score = float(vec @ dv[lookup[key]])
            groups[label].append(score)
            values.append(dict(query=q["id"], document=key, role=label, cosine=score))
        if groups["Hard negative"]:
            margin = max(groups["Positive"]) - max(groups["Hard negative"])
            margins.append(dict(query=q["id"], margin=margin, negative_wins=margin < 0))
    return values, margins


def distribution_panel(ax, values, plot=None) -> None:
    bins = np.histogram_bin_edges([v["cosine"] for v in values], bins=14)
    for group in ("Positive", "Hard negative", "Random negative"):
        scores = [v["cosine"] for v in values if v["role"] == group]
        if scores:
            ax.hist(scores, bins=bins, color=color(group), alpha=0.58, label=group)
            if plot is not None:
                plot.add_histogram(
                    x=scores,
                    name=group,
                    marker_color=color(group),
                    opacity=0.65,
                    xbins=dict(start=bins[0], end=bins[-1] + 1e-8, size=bins[1] - bins[0]),
                )
    ax.set(xlabel="Cosine similarity", ylabel="Pairs")
    ax.legend(fontsize=8)


def ranking_panel(ax, ranks: list[dict], plot=None) -> None:
    names = [f"{i}. {r['document']} · {r['role']}" for i, r in enumerate(ranks, 1)]
    scores = [r["cosine"] for r in ranks]
    colors = [color(r["role"]) for r in ranks]
    bars = ax.barh(names, scores, color=colors)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    ax.margins(x=0.18)
    ax.invert_yaxis()
    ax.set_xlabel("Cosine similarity")
    if plot is not None:
        plot.add_bar(
            y=names, x=scores, orientation="h", marker_color=colors, hovertext=[r["text"] for r in ranks]
        )
        plot.update_yaxes(autorange="reversed")


def diagnostics(rows, docs, qv, dv, args, out: Path) -> None:
    qi, di = select_ids(rows, docs, args)
    chosen, subset = [rows[i] for i in qi], [docs[i] for i in di]
    embedding_plot(chosen, subset, qv[qi], dv[di], args, out)
    qids = [r["id"] for r in chosen[:20]]
    dids = [d["id"] for d in subset[:32]]
    matrix = qv[qi[:20]] @ dv[di[:32]].T
    title = "Original cosine similarity"
    fig, ax = canvas(title, size=(12, 6))
    im = ax.imshow(matrix, cmap="viridis", aspect="auto")
    ax.set(xticks=range(len(dids)), yticks=range(len(qids)), yticklabels=qids)
    ax.set_xticklabels(dids, rotation=50, ha="right")
    ax.grid(False)
    fig.colorbar(im, ax=ax)
    plot = go.Figure(go.Heatmap(z=matrix, x=dids, y=qids, colorscale="Viridis"))
    plot.update_layout(title=title)
    save(fig, out / "heatmap", plot)
    values, margins = similarities(chosen, docs, qv[qi], dv, args.seed)
    write_records(out / "similarities.csv", values)
    write_json(out / "margins.json", margins)
    fig, ax = canvas("Similarity by relevance")
    plot = go.Figure()
    distribution_panel(ax, values, plot)
    plot.update_layout(title="Similarity by relevance", barmode="overlay", xaxis_title="Cosine similarity")
    save(fig, out / "distribution", plot)
    title = "Best positive minus best explicit negative"
    fig, ax = canvas(title)
    plot = go.Figure()
    if margins:
        vals = [r["margin"] for r in margins]
        bound = max(max(map(abs, vals)), 0.001)
        bins = np.linspace(-bound, bound, 21)
        for wins, label, c in ((True, "Negative wins", RED), (False, "Positive wins or ties", GREEN)):
            group = [r["margin"] for r in margins if r["negative_wins"] == wins]
            ax.hist(group, bins=bins, color=c, label=label)
            plot.add_histogram(
                x=group,
                marker_color=c,
                name=label,
                xbins=dict(start=-bound, end=bound + 1e-8, size=bound / 10),
            )
        ax.axvline(0, color="#253455", lw=1)
        ax.legend()
        ax.set(xlabel="Cosine margin", ylabel="Queries")
    else:
        title = "No selected queries with explicit negatives"
        ax.set_title(title, loc="left")
        plot.add_annotation(text=title, showarrow=False)
    plot.update_layout(title=title, barmode="overlay")
    save(fig, out / "margins", plot)
    q = chosen[0]
    indices, scores, _ = next(
        search(qv[qi[:1]], dv, args.top_k, args.chunk_size, args.batch_size, device=args.device)
    )
    ranks = [
        dict(document=docs[i]["id"], text=docs[i]["text"], cosine=s, role=role(q, docs[i]["id"]))
        for i, s in zip(indices, scores)
    ]
    title = f"Ranking · {q['id']}"
    fig, ax = canvas(title, size=(10, max(4, len(ranks) * 0.42 + 2)))
    plot = go.Figure()
    ranking_panel(ax, ranks, plot)
    plot.update_layout(title=title)
    save(fig, out / "ranking", plot)
    write_json(out / "ranking.json", dict(query=q, ranks=ranks))
    (out / "README.md").write_text(
        f"# Retrieval diagnostics\n\n{NOTE}\n\nRanking query: {q['id']} — {q['query']}\n\n"
        "Heatmap shows at most 20 queries and 32 documents. Margins use only explicit negatives. "
        "Random negatives are sampled from unlabeled documents. Keep plotly.min.js beside the HTML files.\n",
        encoding="utf-8",
    )
