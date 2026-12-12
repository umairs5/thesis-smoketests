"""The one-line JSON summary every notebook prints last, and how to read it back."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from src.common.io import save_json
from src.common.paths import SUMMARY_FILE

Verdict = Literal["STRONG-GO", "GO", "BORDERLINE", "NO-GO"]
VERDICTS = ("STRONG-GO", "GO", "BORDERLINE", "NO-GO")
SUMMARY_MARKER = "THESIS_SUMMARY"  # first key of the printed JSON, used to find it


def build_summary(
    exp: str,
    run_dir: str,
    metrics: dict[str, Any],
    verdict: Verdict,
    verdict_reason: str,
    env: dict[str, Any],
) -> dict[str, Any]:
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}, got {verdict!r}")
    return {
        SUMMARY_MARKER: 1,
        "exp": exp,
        "run_dir": run_dir,
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "metrics": metrics,
        "env": env,
    }


def format_summary(summary: dict[str, Any]) -> str:
    """Compact single-line JSON with the marker key first."""
    ordered = {SUMMARY_MARKER: summary[SUMMARY_MARKER], **summary}
    return json.dumps(ordered, separators=(",", ":"), default=str)


def finalize_run(run_dir: Path, summary: dict[str, Any]) -> str:
    """Write summary.json (marks the run finished) and return the line to print."""
    save_json(run_dir / SUMMARY_FILE, summary)
    return format_summary(summary)


def _output_text(output: dict[str, Any]) -> str:
    if output.get("output_type") == "stream":
        text = output.get("text", "")
    elif output.get("output_type") in ("execute_result", "display_data"):
        text = output.get("data", {}).get("text/plain", "")
    else:
        return ""
    return "".join(text) if isinstance(text, list) else text


def extract_summary(notebook: dict[str, Any]) -> dict[str, Any]:
    """Find the last printed summary line in a saved .ipynb (parsed JSON dict).

    Raises ValueError if the notebook contains no summary (e.g. it crashed earlier).
    """
    found: dict[str, Any] | None = None
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            for line in _output_text(output).splitlines():
                line = line.strip()
                if line.startswith("{") and f'"{SUMMARY_MARKER}"' in line:
                    found = json.loads(line)
    if found is None:
        raise ValueError("no summary line found; did the final cell run?")
    return found
