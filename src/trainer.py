"""Full fine-tuning with collision-aware batches and epoch-boundary checkpoints."""

import random
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from sentence_transformers import losses
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from .dataset import canonical, combine, load_dataset
from .evaluator import evaluate
from .model import Encoder, prefixed
from .utils import METRICS, experiment, write_json, write_records


@dataclass
class Sample:
    query: str
    positive: str
    relevant: set[str]
    negatives: list[str]
    alternatives: tuple[str, ...] = ()


def sample_groups(groups: list[list], ratios: list[float] | None, rng: random.Random) -> list:
    counts = [len(g) for g in groups]
    if ratios is not None:
        weights = np.asarray(ratios, dtype=float)
        if weights.shape != (len(groups),) or not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("Supply one positive sampling ratio per dataset")
        quotas = sum(counts) * weights / weights.sum()
        counts = np.floor(quotas).astype(int)
        counts[np.argsort(counts - quotas)[: sum(map(len, groups)) - sum(counts)]] += 1
    rows = []
    for group, count in zip(groups, counts):
        while count > 0:
            n = min(len(group), count)
            rows.extend(rng.sample(group, n))
            count -= n
    rng.shuffle(rows)
    return rows


def samples(
    corpus: dict,
    groups: list[list[dict]],
    ratios,
    seed: int,
    epoch: int,
    query_prefix: str = "",
    passage_prefix: str = "",
) -> list[Sample]:
    """Cycle positives across epochs and union judgments for identical training queries."""

    def document(i: str) -> str:
        return prefixed(corpus[i]["text"], passage_prefix)

    known = defaultdict(set)
    for group in groups:
        for q in group:
            known[canonical(prefixed(q["query"], query_prefix))].update(
                canonical(document(i)) for i in q["positives"]
            )
    rows = sample_groups(groups, ratios, random.Random(seed + epoch))
    result = []
    for q in rows:
        positive = q["positives"][(epoch - 1) % len(q["positives"])]
        query = prefixed(q["query"], query_prefix)
        relevant = known[canonical(query)]
        negatives = [document(i) for i in q["negatives"] if canonical(document(i)) not in relevant]
        alternatives = tuple(document(i) for i in q["positives"] if i != positive)
        result.append(Sample(query, document(positive), relevant, negatives, alternatives))
    return result


def batches(rows: list[Sample], size: int, triplet: bool, epoch: int):
    """The two ranking losses concatenate candidate columns, including a ragged extra pool."""

    def fallback(row: Sample) -> str:
        for other in rows:
            for candidate in (other.positive, *other.alternatives):
                if canonical(candidate) not in row.relevant:
                    return candidate
        raise ValueError(f"No safe training negative for '{row.query}'. Add explicit negatives.")

    pending = deque(rows)
    while pending:
        batch, skipped, protected = [], [], set()
        while pending and len(batch) < size:
            row = pending.popleft()
            if not triplet and protected.intersection(row.relevant):
                skipped.append(row)
                continue
            batch.append(row)
            protected.update(row.relevant)
        pending.extendleft(reversed(skipped))
        columns = [[r.query for r in batch], [r.positive for r in batch]]
        if triplet:
            columns.append(
                [r.negatives[(epoch - 1) % len(r.negatives)] if r.negatives else fallback(r) for r in batch]
            )
        else:
            extra = {}
            for r in batch:
                for text in r.negatives:
                    if canonical(text) not in protected:
                        extra[canonical(text)] = text
            if extra:
                columns.append(list(extra.values()))
            elif len(batch) == 1:
                columns.append([fallback(batch[0])])
        yield columns


@contextmanager
def replay_mps(cpu_state: torch.Tensor, mps_state: torch.Tensor):
    """Replay dropout for the cached forward pass without advancing the training RNG."""
    current = torch.mps.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(cpu_state)
        torch.mps.set_rng_state(mps_state)
        try:
            yield
        finally:
            torch.mps.set_rng_state(current)


class MPSCachedLoss(losses.CachedMultipleNegativesRankingLoss):
    # PyTorch get_device_states assumes an indexed device context that MPS lacks.
    def embed_minibatch(self, sentence_feature, begin, end, with_grad, copy_random_state, random_state=None):
        state = replay_mps(torch.get_rng_state(), torch.mps.get_rng_state()) if copy_random_state else None
        reps, _ = super().embed_minibatch(sentence_feature, begin, end, with_grad, False, random_state)
        return reps, state


def objective(model, loss: str):
    if loss == "triplet":
        return losses.TripletLoss(
            model, distance_metric=losses.TripletDistanceMetric.COSINE, triplet_margin=0.2
        )
    if loss == "cached_multiple_negatives_ranking":
        cached = MPSCachedLoss if model.device.type == "mps" else losses.CachedMultipleNegativesRankingLoss
        return cached(model, mini_batch_size=8)
    return losses.MultipleNegativesRankingLoss(model)


def load_checkpoint(path: str | Path, signature: dict) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("signature") != signature:
        raise ValueError("Checkpoint dataset, base model or training settings differ from this run")
    return state


def save_checkpoint(
    path: Path, encoder, optimizer, scheduler, scaler, history, best_epoch, signature
) -> None:
    state = dict(
        signature=signature,
        history=history,
        best_epoch=best_epoch,
        model=encoder.model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        scaler=scaler.state_dict(),
        rng=torch.get_rng_state(),
    )
    if encoder.device == "cuda":
        state["device_rng"] = torch.cuda.get_rng_state()
    elif encoder.device == "mps":
        state["device_rng"] = torch.mps.get_rng_state()
    if best_epoch != len(history):
        from safetensors.torch import load_file

        # Keep a portable previous best for resumes from any epoch.
        best = path.parent.parent / "weights/best"
        state["best_files"] = {str(p.relative_to(best)): load_file(p) for p in best.rglob("*.safetensors")}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(args) -> Path:
    datasets = [load_dataset(path) for path in args.data]
    corpus, groups = combine(datasets)
    triplet = args.loss == "triplet"

    encoder = Encoder(args.model, args)

    def epoch_batches(epoch: int):
        return batches(
            samples(
                corpus,
                groups,
                args.sampling_ratios,
                args.seed,
                epoch,
                encoder.query_prefix,
                encoder.passage_prefix,
            ),
            args.batch_size,
            triplet,
            epoch,
        )

    counts = [sum(1 for _ in epoch_batches(e)) for e in range(1, args.epochs + 1)]
    accum = args.gradient_accumulation_steps
    steps = sum(ceil(n / accum) for n in counts)
    for data in datasets:
        data.check_lengths(encoder.model.tokenizer, encoder.passage_prefix, encoder.model.max_seq_length)
        for warning in data.warnings:
            print(f"Warning: {data.name}: {warning}")
    model = encoder.model
    model.requires_grad_(True)
    criterion = objective(model, args.loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * args.warmup_ratio), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    digests = [d.digest for d in datasets]
    signature = {
        k: getattr(args, k)
        for k in (
            "model",
            "loss",
            "batch_size",
            "seed",
            "learning_rate",
            "gradient_accumulation_steps",
            "weight_decay",
            "warmup_ratio",
            "selection_metric",
            "sampling_ratios",
            "precision",
            "device",
        )
    }
    signature.update(data=digests, model_info=encoder.info())
    history, best_epoch = [], 0
    resume = getattr(args, "resume", None)
    if resume:
        state = load_checkpoint(resume, signature)
        history, best_epoch = state["history"], state["best_epoch"]
        if len(history) >= args.epochs:
            raise ValueError("--epochs must exceed the completed checkpoint epoch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        # Recompute the next LR if the user extended the schedule.
        for group, base, fn in zip(optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas):
            group["lr"] = base * fn(scheduler.last_epoch)

    out = experiment("train", args, model_info=encoder.info(), dataset_fingerprints=digests)
    (out / "checkpoints").mkdir()
    write_json(
        out / "validation.json", [dict(name=d.name, stats=d.stats, warnings=d.warnings) for d in datasets]
    )
    best_path = out / "weights/best"
    if resume:
        encoder.export(best_path)
        if "best_files" in state:
            from safetensors.torch import save_file

            for name, tensors in state["best_files"].items():
                target = (best_path / name).resolve()
                if not target.is_relative_to(best_path.resolve()) or target.suffix != ".safetensors":
                    raise ValueError("Invalid checkpoint weight path")
                save_file(tensors, target, metadata={"format": "pt"})
        torch.set_rng_state(state["rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["device_rng"])
        elif args.device == "mps":
            torch.mps.set_rng_state(state["device_rng"])
        del state
    start = monotonic()
    first_epoch = len(history) + 1
    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        total = counts[epoch - 1]
        train_loss = 0.0
        progress = tqdm(epoch_batches(epoch), total=total, desc=f"Epoch {epoch}/{args.epochs}")
        optimizer.zero_grad(set_to_none=True)
        for i, columns in enumerate(progress):
            features = [encoder.features(col, n == 0) for n, col in enumerate(columns)]
            dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
            with torch.autocast(device_type="cuda", enabled=args.precision != "fp32", dtype=dtype):
                loss = criterion(features, None)
            value = loss.item()
            if not np.isfinite(value):
                raise RuntimeError("Non-finite training loss. Try fp32 or a lower learning rate.")
            train_loss += value
            group_size = min(accum, total - (i // accum) * accum)
            # Cached loss recomputes the forward pass from a backward hook.
            with torch.autocast(
                "cuda", enabled=args.precision != "fp32" and args.loss.startswith("cached"), dtype=dtype
            ):
                scaler.scale(loss / group_size).backward()
            lr = optimizer.param_groups[0]["lr"]
            if (i + 1) % accum == 0 or i + 1 == total:
                previous = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= previous:
                    scheduler.step()
            progress.set_postfix(loss=f"{value:.4f}", lr=f"{lr:.3g}")
        scores = [evaluate(encoder, d, "val", args)[0] for d in datasets]
        val = {key: float(np.mean([s[key] for s in scores])) for key in METRICS}
        elapsed = monotonic() - start
        row = dict(epoch=epoch, loss=train_loss / total, lr=lr, seconds=elapsed, **val)
        history.append(row)
        key = args.selection_metric
        if not best_epoch or val[key] > history[best_epoch - 1][key]:
            best_epoch = epoch
            encoder.export(best_path)
        encoder.export(out / "weights/last")
        remaining = elapsed / (epoch - first_epoch + 1) * (args.epochs - epoch)
        message = (
            f"Epoch {epoch} loss={row['loss']:.5f} lr={lr:.3g} recall@10={val['recall@10']:.4f} "
            f"mrr@10={val['mrr@10']:.4f} {key}={val[key]:.4f} best={best_epoch} "
            f"elapsed={elapsed:.1f}s ETA={remaining:.1f}s"
        )
        print(message, flush=True)
        with (out / "train.log").open("a", encoding="utf-8") as log:
            print(message, file=log)
        write_records(out / "results.csv", history)
        write_json(
            out / "metrics.json", dict(best=history[best_epoch - 1], last=row, validation_by_dataset=scores)
        )
        stop = args.patience > 0 and epoch - best_epoch >= args.patience
        if epoch % args.save_every == 0 or epoch == args.epochs or stop:
            save_checkpoint(
                out / "checkpoints" / f"epoch{epoch}.pt",
                encoder,
                optimizer,
                scheduler,
                scaler,
                history,
                best_epoch,
                signature,
            )
        if stop:
            break
    from .visualizer import training_plots

    training_plots(history, out / "plots")
    return out
