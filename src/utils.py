"""Configuration, reproducibility and local experiment files."""

import argparse
import csv
import hashlib
import json
import math
import random
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import yaml

DEFAULT = Path(__file__).resolve().parents[1] / "configs/default.yaml"
LOSSES = ("multiple_negatives_ranking", "cached_multiple_negatives_ranking", "triplet")
METRICS = tuple(f"{m}@{k}" for m in ("precision", "recall", "hitrate", "ndcg") for k in (1, 3, 5, 10)) + (
    "mrr@10",
    "map@10",
)


def read_yaml(path: str | Path) -> dict:
    try:
        obj = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return obj


def parse_args(command: str, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"{command.capitalize()} domain embeddings", argument_default=argparse.SUPPRESS
    )
    parser.add_argument("--config")
    parser.add_argument("--data", nargs="+" if command in ("train", "compare") else None)
    if command == "compare":
        parser.add_argument("--models", nargs="+")
    else:
        parser.add_argument("--model")
    for name in ("device", "name", "project", "query-prefix", "passage-prefix"):
        parser.add_argument("--" + name)
    for name in ("batch-size", "seed", "max-seq-length", "chunk-size"):
        parser.add_argument("--" + name, type=int)
    for name in ("normalize-embeddings", "offline"):
        parser.add_argument("--" + name, action=argparse.BooleanOptionalAction)
    defaults = read_yaml(DEFAULT)
    if command == "train":
        for name in ("epochs", "gradient-accumulation-steps", "patience", "save-every"):
            parser.add_argument("--" + name, type=int)
        for name in ("learning-rate", "warmup-ratio", "weight-decay"):
            parser.add_argument("--" + name, type=float)
        parser.add_argument("--sampling-ratios", nargs="+", type=float)
        parser.add_argument("--loss", choices=LOSSES)
        parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"))
        parser.add_argument("--selection-metric", choices=METRICS)
        parser.add_argument("--resume", metavar="CHECKPOINT")
    if command in ("evaluate", "compare", "visualize"):
        parser.add_argument("--split", choices=("train", "val", "test"))
        defaults["split"] = "val" if command == "visualize" else "test"
    if command in ("visualize", "compare", "predict"):
        parser.add_argument("--top-k", type=int)
        defaults["top_k"] = 5
    if command in ("visualize", "compare"):
        parser.add_argument("--sample-size", type=int)
        defaults["sample_size"] = 500
    if command == "visualize":
        parser.add_argument("--method", choices=("pca", "tsne", "umap"))
        parser.add_argument("--dimensions", type=int, choices=(2, 3))
        parser.add_argument("--query-id")
        parser.add_argument("--connect", action="store_true")
        parser.add_argument("--color-by-category", action="store_true")
        defaults.update(method="umap", dimensions=2, query_id=None, connect=False, color_by_category=False)
    if command == "predict":
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--query")
        group.add_argument("--input", metavar="JSONL")
        group.add_argument("--interactive", action="store_true")
        parser.add_argument("--cache", action="store_true")
    cli = vars(parser.parse_args(argv))
    custom = read_yaml(cli["config"]) if "config" in cli else {}
    for field in (
        "model_info",
        "dataset_fingerprints",
        "dataset_fingerprint",
        "versions",
        "config",
        "resume",
    ):
        custom.pop(field, None)
    if unknown := custom.keys() - defaults.keys() - {"data", "models"}:
        parser.error(f"Unknown settings: {sorted(map(str, unknown))}")
    config = defaults | custom | cli
    if not config.get("data"):
        parser.error("Provide --data or set data in YAML")
    if command in ("train", "compare") and isinstance(config["data"], str):
        config["data"] = [config["data"]]

    def valid_paths(value):
        return isinstance(value, list) and value and all(isinstance(v, str) and v.strip() for v in value)

    if command in ("train", "compare") and not valid_paths(config["data"]):
        parser.error("data must be a path or list of paths")
    if command not in ("train", "compare") and not isinstance(config["data"], str):
        parser.error("Provide one dataset path")
    if command == "compare" and not valid_paths(config.get("models")):
        parser.error("Provide --models")
    for key in ("name", "project", "model"):
        if not isinstance(config[key], str) or not config[key].strip():
            parser.error(f"{key} must be a nonempty string")
    for key in ("query_prefix", "passage_prefix"):
        if config[key] is not None and not isinstance(config[key], str):
            parser.error(f"{key} must be a string or null")
    for key in ("normalize_embeddings", "offline", "connect", "color_by_category"):
        if key in config and type(config[key]) is not bool:
            parser.error(f"{key} must be true or false")
    for key in ("learning_rate", "weight_decay", "warmup_ratio"):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]):
            parser.error(f"{key} must be a finite number")
    for key in ("patience", "seed"):
        if type(config[key]) is not int or config[key] < 0:
            parser.error(f"{key} must be a nonnegative integer")
    if config.get("split", "test") not in ("train", "val", "test"):
        parser.error("Use train, val or test for split")
    if config.get("method", "pca") not in ("pca", "tsne", "umap") or config.get("dimensions", 2) not in (
        2,
        3,
    ):
        parser.error("Use pca, tsne or umap with 2 or 3 dimensions")
    for key in (
        "epochs",
        "batch_size",
        "max_seq_length",
        "gradient_accumulation_steps",
        "save_every",
        "chunk_size",
        "top_k",
        "sample_size",
    ):
        if key in config and (type(config[key]) is not int or config[key] < 1):
            parser.error(f"{key} must be a positive integer")
    a = argparse.Namespace(**config)
    if a.loss not in LOSSES or a.selection_metric not in METRICS:
        parser.error("Invalid loss or selection metric")
    if not 0 <= a.warmup_ratio <= 1 or a.learning_rate <= 0 or a.weight_decay < 0 or a.patience < 0:
        parser.error("Invalid warmup ratio, learning rate, weight decay or patience")
    if a.device == "auto":
        a.device = (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if (
        a.device not in ("cpu", "cuda", "mps")
        or (a.device == "cuda" and not torch.cuda.is_available())
        or (a.device == "mps" and not torch.backends.mps.is_available())
    ):
        parser.error(f"Unsupported or unavailable device: {a.device}")
    if command != "train":
        a.precision = "fp32"
    if a.precision == "auto":
        a.precision = "fp16" if a.device == "cuda" else "fp32"
    if (
        a.precision not in ("fp32", "fp16", "bf16")
        or (a.precision != "fp32" and a.device != "cuda")
        or (a.precision == "bf16" and not torch.cuda.is_bf16_supported())
    ):
        parser.error("Use fp32 on CPU/MPS or a supported CUDA precision")
    random.seed(a.seed)
    np.random.seed(a.seed % 2**32)
    torch.manual_seed(a.seed)
    return a


def fingerprint(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_records(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        if path.suffix == ".csv":
            if rows:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        else:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def experiment(command: str, a: argparse.Namespace, **info) -> Path:
    if not a.name or Path(a.name).name != a.name or a.name == "..":
        raise ValueError("Experiment name must be a single directory name")
    parent = Path(a.project) / command
    index = 1
    while True:
        path = parent / (a.name if index == 1 else f"{a.name}{index}")
        try:
            path.mkdir(parents=True)
            break
        except FileExistsError:
            index += 1
    versions = {
        p: version(p)
        for p in (
            "torch",
            "transformers",
            "sentence-transformers",
            "numpy",
            "scikit-learn",
            "matplotlib",
            "plotly",
            "umap-learn",
            "PyYAML",
            "tqdm",
        )
    }
    config = vars(a) | info | {"versions": versions}
    (path / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    print(f"Run: {path}", flush=True)
    return path


def main(function) -> None:
    try:
        function()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
