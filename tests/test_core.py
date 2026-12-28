import math
import random
import shutil
from pathlib import Path

import numpy as np
import pytest

from src.dataset import combine, load_dataset
from src.evaluator import metrics
from src.model import Encoder, prefixed, prefixes
from src.retrieval import cache_key, document_vectors, search
from src.trainer import Sample, batches, sample_groups, samples
from src.utils import experiment, parse_args
from src.visualizer import project, similarities

DATA = "templates/data.yaml"


def test_examples_and_namespaces():
    for path in Path("datasets").glob("*/data.yaml"):
        data = load_dataset(path)
        assert data.stats["queries"] == {"train": 17, "val": 6, "test": 8}
        assert not data.warnings
    data = load_dataset(DATA)
    corpus, groups = combine([data, data])
    assert len(corpus) == 6
    assert groups[0][0]["id"] != groups[1][0]["id"]
    for i, group in enumerate(groups):
        for row in group:
            assert all(
                ref.startswith(f"{i}:") and ref in corpus for ref in row["positives"] + row["negatives"]
            )


@pytest.mark.parametrize(
    "file,change,error",
    [
        ("data.yaml", "name: [", "Invalid YAML"),
        ("corpus.jsonl", "bad", "invalid JSON"),
        ("corpus.jsonl", '{"id":"d1","text":"a"}', "duplicate document"),
        ("corpus.jsonl", '{"id":"d4","text":" "}', "nonempty strings"),
        ("val.jsonl", '{"id":"q1","query":"new","positives":["d1"]}', "duplicate query"),
        ("val.jsonl", '{"id":"z","query":" ","positives":["d1"]}', "nonempty strings"),
        ("val.jsonl", '{"id":"z","query":"x","positives":[]}', "invalid positives"),
        ("val.jsonl", '{"id":"z","query":"x","positives":["d1"],"negatives":1}', "invalid negatives"),
        ("val.jsonl", '{"id":"z","query":"x","positives":["d1"],"negatives":["d1"]}', "overlap"),
        ("val.jsonl", '{"id":"z","query":"x","positives":["d5"]}', "missing documents"),
        ("test.jsonl", '{"id":"z","query":"Đến quầy thì cần trình gì?","positives":["d3"]}', "leakage"),
    ],
)
def test_rejected(tmp_path, file, change, error):
    shutil.copytree("templates", tmp_path, dirs_exist_ok=True)
    with (tmp_path / file).open("a", encoding="utf-8") as stream:
        print(change, file=stream)
    with pytest.raises(ValueError, match=error):
        load_dataset(tmp_path / "data.yaml")


def test_warnings(tmp_path, tiny):
    shutil.copytree("templates", tmp_path, dirs_exist_ok=True)
    path = tmp_path / "corpus.jsonl"
    content = path.read_text() + path.read_text().splitlines()[0].replace("d1", "d4") + "\n"
    path.write_text(content)
    with (tmp_path / "test.jsonl").open("a") as stream:
        print('{"id":"q5","query":"Đến quầy thì cần trình gì!","positives":["d3"]}', file=stream)
    data = load_dataset(tmp_path / "data.yaml")
    enc = Encoder(tiny, parse_args("validate", ["--device", "cpu", "--data", DATA]))
    data.check_lengths(enc.model.tokenizer, "passage: ", 3)
    assert all(
        any(word in w for w in data.warnings) for word in ("duplicate text", "near-duplicate", "exceeds")
    )
    assert path.read_text() == content


def test_config_prefix_and_directory(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(f"epochs: 11\nbatch_size: 7\ndata: {DATA}\nproject: {tmp_path}\n")
    args = parse_args("train", ["--config", str(p), "--epochs", "2", "--no-normalize-embeddings"])
    assert args.epochs == 2 and args.batch_size == 7 and not args.normalize_embeddings
    assert args.data == [DATA]
    assert prefixes(args.model, args) == ("query: ", "passage: ")
    assert prefixes("other", args) == ("", "")
    assert prefixed("query: áo", "query: ") == "query: áo"
    args.passage_prefix = ""
    assert prefixes(args.model, args)[1] == ""
    assert [experiment("train", args).name for _ in range(3)] == ["exp", "exp2", "exp3"]


def test_sampling_and_collision():
    chosen = sample_groups([[1, 1], [2, 2]], [1, 3], random.Random(1))
    assert sorted(chosen) == [1, 2, 2, 2]
    rows = [
        Sample("a", "p", {"p", "q"}, ["r", "z"]),
        Sample("b", "r", {"r"}, ["p", "s"]),
        Sample("c", "q", {"q"}, ["p"]),
    ]
    first, second = batches(rows, 4, False, 1)
    assert first == [["a", "b"], ["p", "r"], ["z", "s"]]
    assert second == [["c"], ["q"], ["p"]]
    assert list(batches(rows, 3, True, 2))[0][-1] == ["z", "s", "p"]
    corpus, groups = combine([load_dataset(DATA)])
    groups[0][0]["positives"].append(groups[0][0]["negatives"].pop())
    a, b = [next(s for s in samples(corpus, groups, None, 42, e) if len(s.relevant) == 2) for e in (1, 2)]
    assert a.positive != b.positive
    assert len(next(batches([a, Sample("x", "xx", {"xx"}, [])], 2, False, 1))) == 2


def test_metrics_and_exact_chunked_ranks():
    m = metrics(["a", "b", "c", "d"], ["b", "d"])
    assert m["recall@3"] == 0.5 and m["precision@3"] == pytest.approx(1 / 3)
    assert m["mrr@10"] == m["map@10"] == 0.5
    assert m["hitrate@1"] == 0 and m["hitrate@5"] == 1
    assert m["ndcg@10"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)))
    assert metrics(["a"], ["z"])["mrr@10"] == 0
    q = np.eye(2)
    docs = np.array([[1.0, 0.0]] * 11 + [[0.0, 1.0]])
    hits = list(search(q, docs, 3, 2, 1, [{11}, {1}]))
    assert hits[0] == ([0, 1, 2], [1.0, 1.0, 1.0], 12)
    assert hits[1] == ([11, 0, 1], [1.0, 0.0, 0.0], 3)


def test_cache(tmp_path, tiny, monkeypatch):
    enc = Encoder(tiny, parse_args("predict", ["--device", "cpu", "--data", DATA, "--query", "q"]))
    docs = list(load_dataset(DATA).corpus.values())
    key = cache_key(enc, docs)
    values = document_vectors(enc, docs, tmp_path)
    monkeypatch.setattr(enc, "encode", lambda texts: pytest.fail("cache miss"))
    np.testing.assert_array_equal(document_vectors(enc, docs, tmp_path), values)
    assert key != cache_key(enc, docs[::-1])
    enc.normalize = False
    assert key != cache_key(enc, docs)
    enc.normalize = True
    enc.passage_prefix = "text: "
    assert key != cache_key(enc, docs)
    enc.passage_prefix = "passage: "
    extra = tmp_path / "model.bin"
    extra.write_bytes(b"a")
    enc.files.append(extra)
    old = cache_key(enc, docs)
    extra.write_bytes(b"b")
    assert old != cache_key(enc, docs)


def test_projections_and_margins():
    coords, used = project(np.eye(2), "umap", 3, 42)
    assert coords.shape == (2, 3) and used == "pca"
    q = [{"id": "q", "positives": ["a"], "negatives": ["b"]}]
    _, margins = similarities(q, [{"id": "a"}, {"id": "b"}], np.array([[0.0, 1.0]]), np.eye(2), 42)
    assert margins == [{"query": "q", "margin": -1.0, "negative_wins": True}]


def test_overlapping_alternatives_and_prefixed_duplicates():
    corpus = {k: {"text": v} for k, v in zip("abcd", ["one", "passage: one", "two", "three"])}
    groups = [
        [
            {"query": "a", "positives": ["a", "c"], "negatives": ["b"]},
            {"query": "b", "positives": ["b", "d"], "negatives": []},
        ]
    ]
    rows = samples(corpus, groups, None, 1, 1, "query: ", "passage: ")
    assert all(not r.negatives for r in rows)
    columns = list(batches(rows, 2, False, 1))
    assert len(columns) == 2
    for query, positive, negative in columns:
        assert positive == ["passage: one"]
        assert negative == (["passage: three"] if query == ["query: a"] else ["passage: two"])
