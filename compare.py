"""Cross-domain comparisons against the first supplied model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.dataset import load_dataset
from src.evaluator import evaluate
from src.model import Encoder
from src.utils import METRICS, experiment, main, parse_args, write_json, write_records
from src.visualizer import (
    BLUE,
    GRAY,
    NOTE,
    canvas,
    distribution_panel,
    project,
    ranking_panel,
    role,
    save,
    select_ids,
    similarities,
)


def table(out: Path, name: str, records: list[dict]) -> None:
    write_records(out / f"{name}.csv", records)
    write_json(out / f"{name}.json", records)


def matrix_plots(out: Path, rows: list[dict], models: list[str], domains: list[str]) -> None:
    for metric in (
        "ndcg@10",
        "recall@1",
        "mrr@10",
        "map@10",
        "query_latency_ms",
        "documents_per_second",
        "storage_bytes",
    ):
        values = np.array([r[metric] for r in rows]).reshape(len(models), len(domains))
        if metric in METRICS:
            if metric == "ndcg@10":
                table(
                    out,
                    "cross_domain_matrix",
                    [dict(model=m, **dict(zip(domains, v.tolist()))) for m, v in zip(models, values)],
                )
            fig, ax = canvas(metric, size=(max(7, len(domains) * 2), max(4, len(models) * 0.75)))
            ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.grid(False)
            ax.set(
                xticks=range(len(domains)), xticklabels=domains, yticks=range(len(models)), yticklabels=models
            )
            for (i, j), value in np.ndenumerate(values):
                ax.text(
                    j,
                    i,
                    f"{value:.4f}",
                    color="white" if value > 0.6 else "#142745",
                    ha="center",
                    va="center",
                )
            save(fig, out / f"heatmap_{metric}")
        fig, ax = canvas(metric)
        width = 0.8 / len(models)
        for i, model in enumerate(models):
            ax.bar(
                np.arange(len(domains)) + (i - (len(models) - 1) / 2) * width, values[i], width, label=model
            )
        ax.set(xticks=range(len(domains)), xticklabels=domains)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        save(fig, out / f"bars_{metric}")


def panels(
    out: Path,
    names: list[str],
    vectors: list[np.ndarray],
    objects: list[dict],
    pairs: list[list],
    ranks: list[list],
    seed: int,
) -> None:
    same_dimension = len({v.shape[1] for v in vectors}) == 1
    if same_dimension:
        shared, _ = project(np.vstack(vectors), "pca", 2, seed)
        projections = np.split(shared, len(names))
    else:
        projections = [project(v, "pca", 2, seed)[0] for v in vectors]
    points = []
    for kind in ("embeddings", "similarities", "rankings"):
        height = max(4, len(ranks[0]) * 0.42 + 2) if kind == "rankings" else 4
        fig, axes = plt.subplots(
            len(names),
            1,
            figsize=(10, height * len(names)),
            layout="constrained",
            squeeze=False,
            sharex=kind != "embeddings" or same_dimension,
            sharey=kind == "embeddings" and same_dimension,
        )
        for i, model in enumerate(names):
            ax = axes[i, 0]
            ax.set_title(model, loc="left", weight="bold")
            if kind == "embeddings":
                for obj, xy in zip(objects, projections[i]):
                    points.append(dict(model=model, **obj, x=float(xy[0]), y=float(xy[1])))
                for label, marker, c in (("Document", "o", GRAY), ("Query", "D", BLUE)):
                    mask = [obj["type"] == label for obj in objects]
                    ax.scatter(*projections[i][mask].T, label=label, marker=marker, color=c, alpha=0.8)
                ax.legend()
            elif kind == "similarities":
                distribution_panel(ax, pairs[i])
            else:
                ranking_panel(ax, ranks[i])
        title = {
            "embeddings": "Joint PCA" if same_dimension else "Independent PCA · axes are not comparable",
            "rankings": f"Top results for {ranks[0][0]['query']}",
            "similarities": "Original cosine scores",
        }
        fig.suptitle(title[kind])
        save(fig, out / kind)
    table(out, "projections", points)


def run() -> None:
    args = parse_args("compare")
    if len(args.models) < 2:
        raise ValueError("Provide at least two models, baseline first")
    datasets = [load_dataset(p) for p in args.data]
    domains = [f"D{i + 1} · {d.name}" for i, d in enumerate(datasets)]
    labels = []
    for i, identifier in enumerate(args.models, 1):
        path = Path(identifier)
        name = path.parent.parent.name if path.parent.name == "weights" else path.name
        labels.append(f"M{i} · {name}")
    out = experiment("compare", args, dataset_fingerprints=[d.digest for d in datasets])
    summaries, changes, per_query, all_ranks, all_pairs, all_margins = [], [], [], [], [], []
    plots = [dict(vectors=[], pairs=[], ranks=[]) for d in datasets]
    baseline = {}
    for i, model in enumerate(args.models):
        encoder = Encoder(model, args)
        for j, data in enumerate(datasets):
            folder = out / f"dataset{j + 1}"
            summary, results, qv, dv = evaluate(encoder, data, args.split, args, folder / f"model{i + 1}")
            info = dict(dataset=domains[j], model=labels[i])
            summaries.append(info | summary)
            rows, docs = data.splits[args.split], list(data.corpus.values())
            qi, di = select_ids(rows, docs, args)
            plots[j]["vectors"].append(np.vstack([qv[qi], dv[di]]))
            plots[j]["objects"] = [dict(type="Query", id=rows[k]["id"]) for k in qi] + [
                dict(type="Document", id=docs[k]["id"]) for k in di
            ]
            pairs, margins = similarities(rows, docs, qv, dv, args.seed)
            plots[j]["pairs"].append(pairs)
            all_pairs.extend(info | p for p in pairs)
            all_margins.extend(info | p for p in margins)
            for q, result in zip(rows, results):
                key = (j, result["id"])
                record = (
                    info
                    | dict(query=q["id"], text=q["query"], rank=result["first_relevant_rank"])
                    | result["metrics"]
                )
                per_query.append(record)
                if i == 0:
                    baseline[key] = record
                else:
                    old = baseline[key]
                    delta = record["ndcg@10"] - old["ndcg@10"]
                    outcome = "improved" if delta > 0 else "regressed" if delta < 0 else "unchanged"
                    changes.append(
                        record
                        | dict(
                            baseline_rank=old["rank"],
                            baseline_ndcg=old["ndcg@10"],
                            delta_ndcg=delta,
                            outcome=outcome,
                        )
                    )
                ranks = [
                    info
                    | dict(
                        query=q["id"],
                        rank=r,
                        document=doc,
                        role=role(q, doc),
                        text=data.corpus[doc]["text"],
                        cosine=score,
                    )
                    for r, (doc, score) in enumerate(zip(result["retrieved"], result["scores"]), 1)
                ]
                all_ranks.extend(ranks)
                if q is rows[0]:
                    plots[j]["ranks"].append(ranks[: args.top_k])
        del encoder
    for name, items in (
        ("results", summaries),
        ("per_query", per_query),
        ("changes", changes),
        ("rankings", all_ranks),
        ("similarities", all_pairs),
        ("margins", all_margins),
    ):
        table(out, name, items)
    matrix_plots(out, summaries, labels, domains)
    for j, plot in enumerate(plots):
        panels(out / f"dataset{j + 1}", labels, seed=args.seed, **plot)
    (out / "README.md").write_text(
        "# Cross-domain comparison\n\nThe matrix and per-query changes use nDCG@10 relative to M1. "
        "One joint PCA per dataset uses the same sampled texts across equal-width models. "
        "Interpret movement only for related checkpoints sharing a coordinate system. Equal width alone "
        "does not establish alignment. Different widths use independent plots with incomparable axes. "
        f"{NOTE} Rankings show the first query. Full rankings are in rankings.csv.\n",
        encoding="utf-8",
    )
    for row in summaries:
        print(row["model"], row["dataset"], f"nDCG@10={row['ndcg@10']:.4f}")


if __name__ == "__main__":
    main(run)
