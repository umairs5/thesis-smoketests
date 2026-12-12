"""Fetch a PASCAL RAW subset (all annotations + selected NEFs) from the official SDR archive.

Usage (Colab):
  python scripts/download_pascalraw.py --out /content/drive/MyDrive/thesis_smoketests/data/pascalraw

The archive is one gzip stream, so bytes are read sequentially from the start; only the
selected files are written. Re-running resumes (existing files are kept) but re-reads
the stream from the beginning. --max-number restricts the pool to the first images
(the archive stores RAW files in id order) and bounds how far the stream must be read.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.compander.pascalraw import fetch_subset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-calibration", type=int, default=300)
    parser.add_argument("--n-test", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-number", type=int, default=None, help="only images 2014_000001..N")
    args = parser.parse_args()
    split = fetch_subset(args.out, args.n_calibration, args.n_test, args.seed, args.max_number)
    print(f"done: {len(split['calibration'])} calibration + {len(split['test'])} test RAW files in {args.out / 'raw'}")


if __name__ == "__main__":
    main()
