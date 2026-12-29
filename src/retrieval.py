"""Exact cosine search on unit vectors. Ties follow corpus order."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .utils import fingerprint


def cache_key(encoder, docs: list[dict]) -> str:
    settings = dict(
        model=fingerprint(encoder.files),
        settings=encoder.info(),
        normalize=encoder.normalize,
        device=encoder.device,
        batch_size=encoder.batch_size,
        documents=[(d["id"], d["text"]) for d in docs],
        preprocessing=1,
    )
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def document_vectors(encoder, docs: list[dict], cache: Path | None = None) -> np.ndarray:
    if cache is None:
        return encoder.encode([d["text"] for d in docs])
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{cache_key(encoder, docs)}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)
    vectors = document_vectors(encoder, docs)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
        np.save(tmp, vectors)
    Path(tmp.name).replace(path)
    return vectors


def search(
    queries: np.ndarray,
    docs: np.ndarray,
    k: int,
    chunk_size: int,
    batch_size: int,
    relevant: list[set[int]] | None = None,
    *,
    device: str = "cpu",
):
    """Yield top indices, scores and exact first-hit rank, including hits below k."""
    def score_block(batch, offset):
        chunk = docs[offset : offset + chunk_size]
        if device == "cpu":
            return batch @ chunk.T
        vectors = torch.as_tensor(chunk, device=device)
        return (batch @ vectors.T).cpu().numpy()

    for start in range(0, len(queries), batch_size):
        batch = queries[start : start + batch_size]
        if device != "cpu":
            batch = torch.as_tensor(batch, device=device)
        scores = np.empty((len(batch), 0), dtype=docs.dtype)
        indices = np.empty((len(batch), 0), dtype=int)
        best = np.full(len(batch), -np.inf)
        first = np.full(len(batch), len(docs), dtype=int)
        for offset in range(0, len(docs), chunk_size):
            block = score_block(batch, offset)
            ids = np.arange(offset, offset + block.shape[1])
            if relevant is not None:
                for i in range(len(batch)):
                    for j in relevant[start + i]:
                        if offset <= j < offset + block.shape[1]:
                            value = block[i, j - offset]
                            if value > best[i] or (value == best[i] and j < first[i]):
                                best[i], first[i] = value, j
            combined = np.concatenate((scores, block), axis=1)
            candidates = np.concatenate((indices, np.broadcast_to(ids, block.shape)), axis=1)
            order = np.argsort(-combined, axis=1, kind="stable")[:, :k]
            indices = np.take_along_axis(candidates, order, axis=1)
            scores = np.take_along_axis(combined, order, axis=1)
        ranks = [None] * len(batch)
        if relevant is not None:
            missed = []
            for i, row in enumerate(indices):
                hits = np.flatnonzero(row == first[i])
                if hits.size:
                    ranks[i] = int(hits[0]) + 1
                else:
                    ranks[i] = 1
                    missed.append(i)
            # Reuse the same GEMM shape to preserve floating-point ties.
            if missed:
                for offset in range(0, len(docs), chunk_size):
                    block = score_block(batch, offset)
                    ids = np.arange(offset, offset + block.shape[1])
                    for i in missed:
                        ranks[i] += int(
                            np.sum((block[i] > best[i]) | ((block[i] == best[i]) & (ids < first[i])))
                        )
        yield from zip(indices.tolist(), scores.tolist(), ranks)
