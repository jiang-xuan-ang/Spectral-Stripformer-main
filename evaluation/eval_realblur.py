import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import add_common_eval_args, evaluate_dataset


def main():
    parser = add_common_eval_args(argparse.ArgumentParser("Evaluate Spectral Stripformer on RealBlur"))
    parser.add_argument("--dataset", choices=["RealBlur_J", "RealBlur_R"], required=True)
    args = parser.parse_args()
    evaluate_dataset(args, args.dataset)


if __name__ == "__main__":
    main()

