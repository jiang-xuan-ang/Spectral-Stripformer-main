import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import add_common_eval_args, evaluate_dataset


def main():
    parser = add_common_eval_args(argparse.ArgumentParser("Evaluate Spectral Stripformer on GoPro"))
    args = parser.parse_args()
    evaluate_dataset(args, "GoPro")


if __name__ == "__main__":
    main()

