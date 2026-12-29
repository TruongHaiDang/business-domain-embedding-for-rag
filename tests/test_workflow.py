import json
import runpy
import sys

import numpy as np
import pytest
import torch
from sentence_transformers import SentenceTransformer

from src.trainer import load_checkpoint, train
from src.utils import parse_args

DATA = "templates/data.yaml"
HOTEL = "datasets/hotel/data.yaml"


def read(path):
    return json.loads(path.read_text())


def test_workflow(tmp_path, tiny, monkeypatch):
    def run(script, *argv, model=tiny):
        args = [script + ".py", "--data", DATA, "--device", "cpu", "--offline", "--project", str(tmp_path)]
        if model:
            args.extend(["--model", model])
        monkeypatch.setattr(sys, "argv", args + list(argv))
        runpy.run_path(script + ".py", run_name="__main__")

    run("validate")
    run("evaluate", "--chunk-size", "1")
    out = tmp_path / "evaluate/exp"
    assert read(out / "metrics.json")["dimension"] == 16
    assert len(read(out / "per_query_results.jsonl")["retrieved"]) == 3
    run("train", "--epochs", "1", "--batch-size", "2")
    root = tmp_path / "train/exp"
    best = str(root / "weights/best")
    assert (root / "weights/last/model.safetensors").is_file()
    assert len(list((root / "plots").glob("*.png"))) == 6
    model = SentenceTransformer(best, device="cpu", local_files_only=True)
    assert np.isfinite(model.encode(["query: test"])).all()
    checkpoint = str(root / "checkpoints/epoch1.pt")
    with pytest.raises(ValueError, match="differ"):
        load_checkpoint(checkpoint, {})
    run("train", "--epochs", "2", "--resume", checkpoint, "--batch-size", "2")
    assert read(tmp_path / "train/exp2/metrics.json")["last"]["epoch"] == 2
    run("evaluate", model=best)
    assert read(tmp_path / "evaluate/exp2/metrics.json")["query_prefix"] == "query: "
    run("visualize", "--method", "pca", "--dimensions", "3", "--connect", "--query-id", "q3", model=best)
    folder = tmp_path / "visualize/exp"
    for name in ("embedding_space", "heatmap", "distribution", "margins", "ranking"):
        for suffix in (".png", ".html", ".svg"):
            assert (folder / (name + suffix)).stat().st_size > 500
    assert len(read(folder / "projection.json")["points"]) == 4
    run("predict", "--query", "giờ", "--cache", "--top-k", "2", model=best)
    assert len(read(tmp_path / "predict/exp/predictions.jsonl")["hits"]) == 2
    run("predict", "--input", "templates/train.jsonl", "--cache", model=best)
    assert len((tmp_path / "predict/exp2/predictions.jsonl").read_text().splitlines()) == 2
    responses = iter(["test", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(responses))
    run("predict", "--interactive", model=best)
    shop = "datasets/ecommerce/data.yaml"
    for name, datasets in (("shop", [shop]), ("hotel", [HOTEL]), ("joint", [shop, HOTEL])):
        run("train", "--epochs", "1", "--data", *datasets, "--name", name)
    exports = [str(tmp_path / "train" / name / "weights/best") for name in ("shop", "hotel", "joint")]
    run("compare", "--models", tiny, *exports, "--data", shop, HOTEL, model=None)
    comparison = tmp_path / "compare/exp"
    assert len(read(comparison / "results.json")) == 8
    assert len(read(comparison / "changes.json")) == 48
    assert (comparison / "dataset1/embeddings.png").exists()


@pytest.mark.parametrize("loss", ["triplet", "cached_multiple_negatives_ranking"])
def test_losses_and_multiple_domains(tmp_path, tiny, loss):
    args = parse_args(
        "train",
        [
            "--model",
            tiny,
            "--device",
            "cpu",
            "--offline",
            "--project",
            str(tmp_path),
            "--loss",
            loss,
            "--epochs",
            "1",
            "--batch-size",
            "10",
            "--data",
            DATA,
            HOTEL,
            "--sampling-ratios",
            "1",
            "2",
            "--gradient-accumulation-steps",
            "2",
        ],
    )
    out = train(args)
    metrics = read(out / "metrics.json")
    assert len(metrics["validation_by_dataset"]) == 2
    before = SentenceTransformer(tiny, device="cpu", local_files_only=True)
    after = SentenceTransformer(str(out / "weights/best"), device="cpu", local_files_only=True)
    assert any(not torch.equal(a, b) for a, b in zip(before.parameters(), after.parameters()))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple Silicon")
def test_cached_mps(tmp_path, tiny):
    args = parse_args(
        "train",
        [
            "--model",
            tiny,
            "--device",
            "mps",
            "--offline",
            "--project",
            str(tmp_path),
            "--loss",
            "cached_multiple_negatives_ranking",
            "--epochs",
            "1",
            "--data",
            DATA,
        ],
    )
    out = train(args)
    assert read(out / "metrics.json")["best"]["epoch"] == 1


def test_resume_matches_uninterrupted(tmp_path, tiny):
    opts = [
        "--model",
        tiny,
        "--device",
        "cpu",
        "--offline",
        "--project",
        str(tmp_path),
        "--epochs",
        "3",
        "--data",
        DATA,
        "--seed",
        "42",
        "--patience",
        "0",
        "--batch-size",
        "2",
    ]
    full = train(parse_args("train", opts))
    for epoch in (1, 2):
        restart = train(
            parse_args(
                "train",
                [
                    "--config",
                    str(full / "config.yaml"),
                    "--resume",
                    str(full / f"checkpoints/epoch{epoch}.pt"),
                ],
            )
        )
        for name in ("best", "last"):
            a = SentenceTransformer(str(full / f"weights/{name}"), device="cpu", local_files_only=True)
            b = SentenceTransformer(str(restart / f"weights/{name}"), device="cpu", local_files_only=True)
            assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_gpu_training_and_search(tmp_path, tiny, device):
    from src.retrieval import search

    backend = torch.cuda if device == "cuda" else torch.backends.mps
    if not backend.is_available():
        pytest.skip(f"{device} unavailable")
    args = parse_args(
        "train",
        [
            "--model",
            tiny,
            "--data",
            DATA,
            "--offline",
            "--device",
            device,
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--project",
            str(tmp_path),
        ],
    )
    train(args)
    assert (tmp_path / "train/exp/weights/best/model.safetensors").is_file()
    q = np.eye(2, dtype=np.float32)
    docs = q[[0, 0, 0, 1]]
    hits = list(search(q, docs, 2, 2, 2, [{3}, {2}], device=device))
    assert hits == [([0, 1], [1.0, 1.0], 4), ([3, 0], [1.0, 0.0], 4)]
