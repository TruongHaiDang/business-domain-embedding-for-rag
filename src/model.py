"""Sentence Transformers adapter shared by training and retrieval."""

import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from transformers.utils.hub import cached_file

from .utils import write_json


def prefixed(text: str, prefix: str) -> str:
    return text if not prefix or text.startswith(prefix) else prefix + text


def prefixes(source: str, args, prompts: dict | None = None) -> tuple[str, str]:
    meta = Path(source) / "retrieval_config.json"
    prompts = prompts or {}
    if meta.is_file():
        saved = json.loads(meta.read_text(encoding="utf-8"))
        q, d = saved["query_prefix"], saved["passage_prefix"]
    elif "e5" in Path(source).name.lower().split("-") or "intfloat--multilingual-e5" in source:
        q, d = "query: ", "passage: "
    else:
        q, d = prompts.get("query", ""), prompts.get("document", prompts.get("passage", ""))
    return (
        args.query_prefix if args.query_prefix is not None else q,
        args.passage_prefix if args.passage_prefix is not None else d,
    )


def validate_lengths(data, args) -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, cache_dir="models/hub", local_files_only=args.offline
    )
    limit = min(tokenizer.model_max_length, args.max_seq_length)

    def read_optional(name: str) -> dict:
        path = cached_file(
            args.model,
            name,
            cache_dir="models/hub",
            local_files_only=args.offline,
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
        return json.loads(Path(path).read_text(encoding="utf-8")) if path else {}

    model_config = read_optional("sentence_bert_config.json")
    prompts = read_optional("config_sentence_transformers.json").get("prompts", {})
    limit = min(limit, model_config.get("max_seq_length") or limit)
    data.check_lengths(tokenizer, prefixes(args.model, args, prompts)[1], limit)


class Encoder:
    def __init__(self, source: str, args):
        self.source = source
        self.device = args.device
        self.batch_size = args.batch_size
        self.normalize = args.normalize_embeddings
        self.model = SentenceTransformer(
            source, device=args.device, cache_folder="models/hub", local_files_only=args.offline
        )
        self.model.max_seq_length = min(self.model.max_seq_length, args.max_seq_length)
        self.query_prefix, self.passage_prefix = prefixes(source, args, self.model.prompts)
        self.root = Path(source)
        if not self.root.is_dir():
            from huggingface_hub import snapshot_download

            repo = source if "/" in source else f"sentence-transformers/{source}"
            self.root = Path(snapshot_download(repo, cache_dir="models/hub", local_files_only=True))
        self.files = sorted(
            p
            for p in self.root.rglob("*")
            if p.is_file() and ".cache" not in p.relative_to(self.root).parts and p.suffix != ".md"
        )

    def info(self) -> dict:
        return dict(
            model_id=self.source,
            query_prefix=self.query_prefix,
            passage_prefix=self.passage_prefix,
            max_seq_length=self.model.max_seq_length,
            dimension=self.model.get_sentence_embedding_dimension(),
            parameters=sum(p.numel() for p in self.model.parameters()),
            storage_bytes=sum(p.stat().st_size for p in self.files),
        )

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        prefix = self.query_prefix if query else self.passage_prefix
        vectors = self.model.encode(
            [prefixed(t, prefix) for t in texts],
            prompt="",
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        # Every retrieval and diagnostic uses cosine, even for unnormalized encoders.
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    def features(self, texts: list[str], query: bool) -> dict:
        prefix = self.query_prefix if query else self.passage_prefix
        inputs = self.model.tokenize([prefixed(t, prefix) for t in texts])
        return {k: v.to(self.device) for k, v in inputs.items()}

    def sync(self) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def export(self, path: Path) -> None:
        self.model.save_pretrained(str(path), safe_serialization=True, create_model_card=False)
        write_json(
            path / "retrieval_config.json",
            dict(
                query_prefix=self.query_prefix,
                passage_prefix=self.passage_prefix,
                normalize_embeddings=self.normalize,
            ),
        )
