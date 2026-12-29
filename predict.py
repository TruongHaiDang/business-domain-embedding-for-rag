"""Retrieval only. No answer generation."""

import json
from pathlib import Path

from src.dataset import load_dataset, nonempty, records
from src.model import Encoder
from src.retrieval import document_vectors, search
from src.utils import experiment, main, parse_args


def query_rows(args):
    if hasattr(args, "query"):
        yield {"query": args.query}
    elif hasattr(args, "input"):
        errors = []
        for loc, row in records(Path(args.input), errors):
            if errors:
                raise ValueError(errors[0])
            if not nonempty(row.get("query")):
                raise ValueError(f"{loc}: expected nonempty query string")
            yield row
        if errors:
            raise ValueError(errors[0])
    else:
        while True:
            try:
                value = input("Query (empty to quit): ").strip()
            except EOFError:
                return
            if not value:
                return
            yield {"query": value}


def run() -> None:
    args = parse_args("predict")
    data = load_dataset(args.data)
    encoder = Encoder(args.model, args)
    output = experiment("predict", args, dataset_fingerprint=data.digest, model_info=encoder.info())
    docs = list(data.corpus.values())
    cache = Path(args.project) / ".cache" if getattr(args, "cache", False) else None
    dv = document_vectors(encoder, docs, cache)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in query_rows(args):
            query = row["query"]
            if not nonempty(query):
                raise ValueError("Query cannot be empty")
            qv = encoder.encode([query], True)
            indices, scores, _ = next(
                search(qv, dv, args.top_k, args.chunk_size, args.batch_size, device=args.device)
            )
            hits = []
            print(query)
            for rank, (idx, score) in enumerate(zip(indices, scores), 1):
                doc = docs[idx]
                hits.append(dict(rank=rank, id=doc["id"], text=doc["text"], score=score))
                print(f"{rank:2}  {doc['id']}  {score:.5f}  {doc['text']}")
            print(
                json.dumps(dict(id=row.get("id"), query=query, hits=hits), ensure_ascii=False),
                file=stream,
                flush=True,
            )


if __name__ == "__main__":
    main(run)
