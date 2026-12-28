from src.trainer import train
from src.utils import main, parse_args

if __name__ == "__main__":
    main(lambda: train(parse_args("train")))
