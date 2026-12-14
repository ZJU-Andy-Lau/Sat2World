"""Build a node-local mirror from a stage-four all-scenes data manifest."""

import argparse
import json
from pathlib import Path

from dataset.stage4_mirror import build_mirror


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    build_mirror(json.loads(args.manifest.read_text(encoding="utf-8")), args.destination, args.workers)


if __name__ == "__main__":
    main()
