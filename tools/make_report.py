#!/usr/bin/env python3
"""Aggregate run outputs into artifacts/results.json and artifacts/report.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tabulate import tabulate

from robust_wav2vec2_consistency.utils.io import write_json, write_text


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_eval_files(runs_dir: Path) -> list[Path]:
    return sorted(runs_dir.glob("**/eval.json"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--artifacts", required=True)
    args = ap.parse_args()

    runs_dir = Path(args.runs)
    artifacts_dir = Path(args.artifacts)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    eval_files = _collect_eval_files(runs_dir)
    rows = []
    all_results = []

    for p in eval_files:
        r = _read_json(p)
        all_results.append(r)

        kind = r.get("kind")
        run = r.get("run")
        group = r.get("group")

        for split, clean in (r.get("clean") or {}).items():
            wer_clean = clean.get("wer")
            rob = r.get("robustness", {}).get(split, {})
            # Common SNRs
            w20 = rob.get("20", {}).get("wer")
            w10 = rob.get("10", {}).get("wer")
            w0 = rob.get("0", {}).get("wer")
            rows.append([group, run, kind, split, wer_clean, w20, w10, w0])

    results_json = {
        "schema_version": 1,
        "n_runs": len(eval_files),
        "runs": all_results,
    }
    write_json(artifacts_dir / "results.json", results_json)

    md = "# Results\n\n"
    if not rows:
        md += "No `eval.json` files found under runs/. Run `make train` then `make eval`.\n"
    else:
        md += "WER (lower is better). Robustness is additive-noise corruption at target SNR.\n\n"
        md += tabulate(
            rows,
            headers=["group", "run", "kind", "split", "WER clean", "WER@20dB", "WER@10dB", "WER@0dB"],
            tablefmt="github",
            floatfmt=".4f",
        )
        md += "\n"

    write_text(artifacts_dir / "report.md", md)


if __name__ == "__main__":
    main()
