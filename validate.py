import json

from src.dataset import load_dataset
from src.utils import main, parse_args


def validate() -> None:
    args = parse_args("validate")
    data = load_dataset(args.data)
    from src.model import validate_lengths

    validate_lengths(data, args)
    print(json.dumps(data.stats, indent=2, ensure_ascii=False))
    for warning in data.warnings:
        print(f"Warning: {warning}")
    print(f"Valid dataset: {data.name} ({len(data.warnings)} warnings)")


if __name__ == "__main__":
    main(validate)
