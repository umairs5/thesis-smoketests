"""Pull the final JSON summary out of saved .ipynb files into results/.

Usage:  python scripts/extract_summary.py path/to/notebook.ipynb [...]

Writes results/<exp>__<run timestamp>.json and prints the summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.io import save_json  # noqa: E402
from src.common.summary import extract_summary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="+", type=Path)
    args = parser.parse_args()
    for nb_path in args.notebooks:
        summary = extract_summary(json.loads(nb_path.read_text(encoding="utf-8")))
        run_name = Path(summary["run_dir"]).name
        out = REPO_ROOT / "results" / f"{summary['exp']}__{run_name}.json"
        save_json(out, summary)
        print(f"{nb_path.name} -> {out.relative_to(REPO_ROOT)}  verdict={summary['verdict']}")


if __name__ == "__main__":
    main()
