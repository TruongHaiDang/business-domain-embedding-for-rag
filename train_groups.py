"""Learn document neighborhoods from a selected attribute, without query templates."""

import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from src.model import Encoder
from src.utils import write_json

TYPES = {
    "Hotel": "hotels?|khách sạn",
    "Resort": "resorts?",
    "Villa": "villas?",
    "Homestay": "homestays?",
    "Other": "apartments?|căn hộ|hostels?|bungalows?",
}


def attribute(text, task):
    if task == "tax":
        head = text.partition(":")[0]
        match = re.search(r"Khoản \d+(, điểm \w+)?$", head)
        return ("Điểm" if match[1] else "Khoản") if match else None
    name = text.partition(" | ")[0]
    hits = [key for key, pattern in TYPES.items() if re.search(r"\b(?:" + pattern + r")\b", name, re.I)]
    return hits[0] if len(hits) == 1 and hits[0] != "Other" else None


def prepare(path, task):
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        label = attribute(row["text"], task)
        if label:
            rows.append(dict(row, label=label))
    labels = np.array([r["label"] for r in rows])
    if task == "tax":
        laws = np.array([r["text"].partition(" — ")[0] for r in rows])
        titles = list(dict.fromkeys(laws))
        if len(titles) != 5:
            raise ValueError("Expected Vietnam Tax QA with five law titles")
        # Hold out entire laws. The original CSV orders VAT first and personal income tax second.
        val, test = laws == titles[0], laws == titles[1]
        indices = [np.flatnonzero(mask) for mask in [~(val | test), val, test]]
    else:
        train, rest = train_test_split(np.arange(len(rows)), test_size=0.30, stratify=labels, random_state=42)
        val, test = train_test_split(rest, test_size=0.5, stratify=labels[rest], random_state=42)
        indices = [train, val, test]
    for name, idx in zip(("train", "val", "test"), indices):
        for j in idx:
            rows[j]["split"] = name
    if len({r["text"].casefold() for r in rows}) != len(rows):
        raise ValueError("Duplicate texts")
    return rows, labels, indices


def contrastive(z, y):
    # Each other document of the same class is positive, including within a batch.
    z = F.normalize(z.float())
    mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positive = (y[:, None] == y[None, :]) & ~mask
    logits = (z @ z.T / 0.05).masked_fill(mask, -torch.inf)
    logp = logits.log_softmax(1)
    return -(logp.masked_fill(~positive, 0).sum(1) / positive.sum(1)).mean()


def metrics(v, y, train, idx):
    sim = v[idx] @ v[train].T
    match = y[idx, None] == y[train]
    order = np.argsort(-sim, axis=1, kind="stable")[:, :5]
    hits = np.take_along_axis(match, order, axis=1)
    by = {str(c): float(hits[y[idx] == c].mean()) for c in np.unique(y[idx])}
    return dict(
        macro_p5=float(np.mean(list(by.values()))),
        by_class=by,
        top1=float(hits[:, 0].mean()),
        gap=float((np.where(match, sim, -np.inf).max(1) - np.where(~match, sim, -np.inf).max(1)).mean()),
    )


def run(args):
    rows, y, (train, val, test) = prepare(args.corpus, args.task)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "rows.json", rows)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = "intfloat/multilingual-e5-small"
    opts = SimpleNamespace(
        device=args.device,
        batch_size=12,
        normalize_embeddings=True,
        offline=True,
        query_prefix=None,
        passage_prefix=None,
        max_seq_length=512,
    )
    enc = Encoder(model, opts)
    texts = [r["text"] for r in rows]

    def vectors(idx):
        return enc.encode([texts[i] for i in idx])

    base = vectors(range(len(rows)))
    np.save(out / "base.npy", base)
    groups = [train[y[train] == c] for c in np.unique(y)]
    size = 12 // len(groups)
    steps = int(np.ceil(max(map(len, groups)) / size))
    opt = torch.optim.AdamW(enc.model.parameters(), lr=1e-5)
    history = []
    best = -1
    for epoch in range(args.epochs + 1):
        if epoch:
            enc.model.train()
            pools = [
                np.concatenate([rng.permutation(g) for _ in range(steps * size // len(g) + 1)])
                for g in groups
            ]
            for step in range(steps):
                batch = np.concatenate([g[step * size : (step + 1) * size] for g in pools])
                features = enc.features([texts[i] for i in batch], False)
                labels = torch.arange(len(groups), device=args.device).repeat_interleave(size)
                opt.zero_grad(set_to_none=True)
                z = enc.model(features)["sentence_embedding"]
                loss = contrastive(z, labels)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(enc.model.parameters(), 1.0)
                opt.step()
        v = base.copy()
        if epoch:
            active = np.r_[train, val]
            v[active] = vectors(active)
        score = metrics(v, y, train, val)
        print(args.task, epoch, score, flush=True)
        history.append(dict(epoch=epoch, **score))
        write_json(out / "history.json", history)
        if epoch and score["macro_p5"] > best:
            best = score["macro_p5"]
            chosen = epoch
            enc.export(out / "best")
    del opt, enc, features, z, loss
    tuned = Encoder(str(out / "best"), opts).encode(texts)
    np.save(out / "tuned.npy", tuned)
    result = dict(epoch=chosen, base=metrics(base, y, train, test), tuned=metrics(tuned, y, train, test))
    write_json(out / "test.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["tax", "vihorec"])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--epochs", type=int, default=5, choices=range(1, 101))
    ap.add_argument("--device", default="cuda")
    run(ap.parse_args())
