#!/usr/bin/env python3
"""Legacy helper to format eval.json files into a markdown table.

The primary outputs required by this project are produced by `tools/make_report.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tabulate import tabulate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="Glob or directory")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = Path(args.runs)
    eval_files = sorted(runs.glob("**/eval.json")) if runs.is_dir() else sorted(Path().glob(args.runs))

    rows = []
    for p in eval_files:
        r = json.loads(p.read_text(encoding="utf-8"))
        for split, clean in (r.get("clean") or {}).items():
            rob = r.get("robustness", {}).get(split, {})
            rows.append(
                [
                    r.get("group"),
                    r.get("run"),
                    r.get("kind"),
                    split,
                    clean.get("wer"),
                    rob.get("20", {}).get("wer"),
                    rob.get("10", {}).get("wer"),
                    rob.get("0", {}).get("wer"),
                ]
            )

    md = tabulate(
        rows,
        headers=["group", "run", "kind", "split", "WER clean", "WER@20", "WER@10", "WER@0"],
        tablefmt="github",
        floatfmt=".4f",
    )
    Path(args.out).write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
