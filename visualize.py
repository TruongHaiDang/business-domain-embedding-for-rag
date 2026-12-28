from src.dataset import load_dataset
from src.model import Encoder
from src.retrieval import document_vectors
from src.utils import experiment, main, parse_args
from src.visualizer import diagnostics, select_ids


def run() -> None:
    args = parse_args("visualize")
    data = load_dataset(args.data)
    rows = data.splits[args.split]
    docs = list(data.corpus.values())
    ids, _ = select_ids(rows, docs, args)
    rows = [rows[i] for i in ids]
    encoder = Encoder(args.model, args)
    out = experiment("visualize", args, dataset_fingerprint=data.digest, model_info=encoder.info())
    diagnostics(
        rows,
        docs,
        encoder.encode([q["query"] for q in rows], True),
        document_vectors(encoder, docs),
        args,
        out,
    )


if __name__ == "__main__":
    main(run)
