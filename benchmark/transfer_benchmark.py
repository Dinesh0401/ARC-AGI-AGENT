"""Run controlled action-memory transfer experiment."""
import argparse
import json
from pathlib import Path
from learning.action_transfer import run_transfer_experiment

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=20)
    parser.add_argument("--test", type=int, default=30)
    parser.add_argument("--mapping-seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_transfer_experiment(args.train, args.test, args.mapping_seed)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))

if __name__ == "__main__":
    main()
