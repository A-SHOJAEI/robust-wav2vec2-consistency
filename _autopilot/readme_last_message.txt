Overwrote `README.md` with a project-specific, code-and-artifacts-grounded writeup.

It is based directly on:
- `artifacts/report.md` and `artifacts/results.json` (includes the exact WER table from the current artifacts)
- the implemented training/eval code under `src/robust_wav2vec2_consistency/` plus the suite driver `tools/run_suite.py`
- the data pipelines in `scripts/` and configs in `configs/`

README now includes: problem statement, dataset provenance (smoke + LibriSpeech ingestion), methodology (losses/view construction with file pointers), baselines/ablations as actually run, exact results table reference and inline table, reproducibility commands, limitations of the current artifact results, and concrete next research steps.