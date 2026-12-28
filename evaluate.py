import json

from src.dataset import load_dataset
from src.evaluator import evaluate
from src.model import Encoder
from src.utils import experiment, main, parse_args


def run() -> None:
    args = parse_args("evaluate")
    data = load_dataset(args.data)
    encoder = Encoder(args.model, args)
    output = experiment("evaluate", args, dataset_fingerprint=data.digest, model_info=encoder.info())
    scores, *_ = evaluate(encoder, data, args.split, args, output)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main(run)
