"""Read-only JSONL loading, validation and ID isolation."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .utils import fingerprint, read_yaml

SPLITS = ("train", "val", "test")


def canonical(value: str) -> str:
    return " ".join(value.casefold().split())


def distribution(values: list[int]) -> dict:
    if not values:
        return {}
    return {
        "min": min(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": max(values),
    }


@dataclass
class Dataset:
    name: str
    corpus: dict[str, dict]
    splits: dict[str, list[dict]]
    digest: str
    stats: dict
    warnings: list[str]

    def check_lengths(self, tokenizer, prefix: str, limit: int) -> None:
        from .model import prefixed

        lengths = []
        docs = list(self.corpus.values())
        for start in range(0, len(docs), 256):
            batch = docs[start : start + 256]
            tokens = tokenizer(
                [prefixed(d["text"], prefix) for d in batch], truncation=False, padding=False, verbose=False
            )["input_ids"]
            for doc, ids in zip(batch, tokens, strict=True):
                lengths.append(len(ids))
                if len(ids) > limit:
                    self.warnings.append(f"{doc['id']}: {len(ids)} tokens exceeds limit {limit}")
        self.stats["document_tokens"] = distribution(lengths)
        self.stats["token_limit"] = limit


def records(path: Path, errors: list[str]):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            location = f"{path}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{location}: invalid JSON: {exc.msg}")
                continue
            if not isinstance(row, dict):
                errors.append(f"{location}: expected a JSON object")
                continue
            yield location, row


def nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def load_dataset(path: str | Path) -> Dataset:
    path = Path(path)
    cfg = read_yaml(path)
    for key in ("name", "corpus", *SPLITS, "description", "language", "task"):
        if key in ("description", "language", "task") and key not in cfg:
            continue
        if not nonempty(cfg.get(key)):
            raise ValueError(f"{path}: missing or invalid '{key}', expected a nonempty string")
    files = {s: path.parent / cfg[s] for s in ("corpus", *SPLITS)}
    errors, warnings = [], []
    corpus, splits = {}, {}
    seen_queries, seen_docs, ids = {}, {}, set()
    duplicates = 0
    for split, file in files.items():
        is_doc = split == "corpus"
        field = "text" if is_doc else "query"
        seen = seen_docs if is_doc else seen_queries
        rows = []
        for loc, row in records(file, errors):
            if not nonempty(row.get("id")) or not nonempty(row.get(field)):
                errors.append(f"{loc}: id and {field} must be nonempty strings")
                continue
            if not isinstance(row.get("metadata", {}), dict) or not nonempty(row.get("category", "_")):
                errors.append(f"{loc}: expected object metadata and string category")
            key = row["id"]
            if key in (corpus if is_doc else ids):
                errors.append(f"{loc}: duplicate {'document' if is_doc else 'query'} ID {key}")
            normalized = canonical(row[field])
            if normalized in seen:
                duplicates += 1
                other, old_id = seen[normalized]
                if split != other:
                    errors.append(f"{loc}: query leakage from {other} ({old_id})")
                else:
                    warnings.append(f"{loc}: duplicate {field} text of {old_id}")
            seen[normalized] = (split, key)
            rows.append(row)
            if is_doc:
                corpus[key] = row
                continue
            ids.add(key)
            row.setdefault("negatives", [])
            for role in ("positives", "negatives"):
                refs = row.get(role)
                if (
                    not isinstance(refs, list)
                    or not all(map(nonempty, refs))
                    or (role == "positives" and not refs)
                ):
                    errors.append(f"{loc}: invalid {role}, expected document ID list (positives required)")
                    break
                if len(set(refs)) != len(refs):
                    errors.append(f"{loc}: duplicate ID in {role}")
                if missing := set(refs).difference(corpus):
                    errors.append(f"{loc}: missing documents {sorted(missing)}")
                    break
            else:
                pos, neg = (
                    {canonical(corpus[i]["text"]) for i in row[r]} for r in ("positives", "negatives")
                )
                if pos & neg:
                    errors.append(f"{loc}: positive and negative overlap by ID or text")
        if not rows:
            errors.append(f"{file}: no valid records")
        if not is_doc:
            splits[split] = rows
    if errors:
        raise ValueError("Dataset errors:\n" + "\n".join(errors))
    # Compare cross-split candidates only. Shared character n-grams also work without whitespace.
    index = {split: defaultdict(list) for split in SPLITS}
    for text, (split, key) in seen_queries.items():
        grams = {text[i : i + 4] for i in range(len(text) - 3)} or {text}
        shared = Counter(
            item
            for other_split, table in index.items()
            if other_split != split
            for gram in sorted(grams)
            for item in table.get(gram, ())
        )
        for (old, other), count in shared.most_common():
            if count < max(1, len(grams) // 6):
                break
            ratio = SequenceMatcher(None, text, other)
            if ratio.real_quick_ratio() >= 0.9 and ratio.quick_ratio() >= 0.9 and ratio.ratio() >= 0.9:
                warnings.append(f"Potential near-duplicate queries: {old}, {key}")
                break
        for gram in grams:
            index[split][gram].append((key, text))
    stats = {
        "documents": len(corpus),
        "queries": {s: len(q) for s, q in splits.items()},
        "document_characters": distribution([len(d["text"]) for d in corpus.values()]),
        "duplicate_ratio": duplicates / (len(corpus) + len(ids)),
        "samples": {
            s: {r: dict(Counter(len(q[r]) for q in rows)) for r in ("positives", "negatives")}
            for s, rows in splits.items()
        },
    }
    return Dataset(cfg["name"], corpus, splits, fingerprint([path, *files.values()]), stats, warnings)


def combine(datasets: list[Dataset]) -> tuple[dict, list[list[dict]]]:
    corpus, groups = {}, []
    train_texts = {canonical(q["query"]) for d in datasets for q in d.splits["train"]}
    for number, dataset in enumerate(datasets):
        prefix = f"{number}:{dataset.name}:"
        for split in ("val", "test"):
            for q in dataset.splits[split]:
                if canonical(q["query"]) in train_texts:
                    raise ValueError(f"Cross-domain query leakage: {prefix}{q['id']}")
        for key, doc in dataset.corpus.items():
            corpus[prefix + key] = dict(doc, id=prefix + key)
        group = []
        for q in dataset.splits["train"]:
            refs = {r: [prefix + i for i in q[r]] for r in ("positives", "negatives")}
            group.append(dict(q, id=prefix + q["id"], **refs))
        groups.append(group)
    return corpus, groups
