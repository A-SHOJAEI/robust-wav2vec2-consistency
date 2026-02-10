#!/usr/bin/env python3
"""Run baseline/method/ablation suite for this project.

This is intentionally a small orchestration layer (YAML config in `configs/*`).
It supports:
- Train: supervised Conformer-CTC baseline, SSL pretrain baseline/method, fine-tuning.
- Eval: clean WER + noise robustness WER vs SNR curve.

Outputs are written under `runs/`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from robust_wav2vec2_consistency.data.manifest import read_manifest
from robust_wav2vec2_consistency.data.tokenizer import SentencePieceTokenizer, train_sentencepiece
from robust_wav2vec2_consistency.eval.asr_eval import (
    EvalConfig,
    evaluate_ctc_model,
    load_conformer_checkpoint,
    load_w2v2_ctc_checkpoint,
)
from robust_wav2vec2_consistency.models.conformer_ctc import ConformerCtcConfig
from robust_wav2vec2_consistency.models.wav2vec2_ssl import ConsistencyConfig, W2v2Config
from robust_wav2vec2_consistency.train.common import TrainConfig
from robust_wav2vec2_consistency.train.finetune_ctc import FinetuneConfig, train_finetune_ctc
from robust_wav2vec2_consistency.train.ssl_pretrain import SslPretrainConfig, train_ssl_pretrain
from robust_wav2vec2_consistency.train.supervised_conformer import SupervisedConfig, train_supervised_conformer
from robust_wav2vec2_consistency.utils.io import write_json
from robust_wav2vec2_consistency.utils.repro import ReproConfig, seed_everything


def _ts() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _ensure_tokenizer(manifest_path: Path, tok_dir: Path, vocab_size: int) -> SentencePieceTokenizer:
    model_path = tok_dir / "spm.model"
    if model_path.exists():
        return SentencePieceTokenizer(model_path)

    items = read_manifest(manifest_path)
    transcripts = [it.transcript for it in items]
    paths = train_sentencepiece(transcripts=transcripts, out_dir=tok_dir, vocab_size=vocab_size)
    return SentencePieceTokenizer(paths.model)


def _run_dir(runs_dir: Path, name: str, *, group: str) -> Path:
    return runs_dir / group / name


def _maybe_skip(ckpt: Path, *, resume: bool) -> bool:
    return resume and ckpt.exists()


def _write_meta(run_dir: Path, meta: dict[str, Any]) -> None:
    write_json(run_dir / "meta.json", meta)


def train_stage(cfg: dict[str, Any], *, resume: bool) -> None:
    runs_dir = Path(cfg["project"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    group = cfg["project"].get("run_group", f"smoke-{_ts()}")

    repro = ReproConfig(**cfg.get("repro", {}))
    seed_everything(repro)

    manifests_dir = Path(cfg["project"]["manifests_dir"])
    train_split = cfg["project"].get("train_split", "train")
    train_manifest = manifests_dir / f"{train_split}.jsonl"

    tok_dir = Path(cfg["project"]["tokenizer_dir"])
    tok = _ensure_tokenizer(train_manifest, tok_dir, vocab_size=int(cfg["tokenizer"]["vocab_size"]))

    train_items = read_manifest(train_manifest)

    # 1) Supervised baseline: log-mel Conformer-CTC
    if cfg["suite"].get("supervised", {}).get("enabled", True):
        sup_name = "baseline_supervised_conformer_ctc"
        sup_dir = _run_dir(runs_dir, sup_name, group=group)
        ckpt = sup_dir / "checkpoints" / "last.pt"
        if not _maybe_skip(ckpt, resume=resume):
            sup_cfg = SupervisedConfig(
                model=ConformerCtcConfig(**cfg["suite"]["supervised"]["model"]),
                train=TrainConfig(**cfg["suite"]["supervised"]["train"]),
                sample_rate=int(cfg["project"].get("sample_rate", 16000)),
                max_seconds=float(cfg["suite"]["supervised"].get("max_seconds", 3.0)),
            )
            ckpt_path = train_supervised_conformer(items=train_items, tokenizer=tok, run_dir=sup_dir, cfg=sup_cfg)
            _write_meta(sup_dir, {"ckpt": str(ckpt_path), "group": group})

    # 2) SSL baseline: no consistency (lambda=0.0), then identical CTC finetune
    base_ssl_dir = _run_dir(runs_dir, "baseline_ssl_wav2vec2_pretrain", group=group)
    base_ssl_ckpt = base_ssl_dir / "checkpoints" / "last.pt"
    if not _maybe_skip(base_ssl_ckpt, resume=resume):
        ssl_cfg = SslPretrainConfig(
            model=W2v2Config(**cfg["suite"]["ssl"]["model"]),
            consistency=ConsistencyConfig(
                **{
                    **cfg["suite"]["ssl"]["consistency"],
                    "consistency_lambda": 0.0,
                    "view_mode": "masking_only",
                    "view_corruptions": False,
                    "mask_schedule": "fixed",
                }
            ),
            train=TrainConfig(**cfg["suite"]["ssl"]["pretrain_train"]),
            max_seconds=float(cfg["suite"]["ssl"].get("max_seconds", 3.0)),
        )
        ckpt_path = train_ssl_pretrain(items=train_items, run_dir=base_ssl_dir, cfg=ssl_cfg)
        _write_meta(base_ssl_dir, {"ckpt": str(ckpt_path), "group": group})

    base_ft_dir = _run_dir(runs_dir, "baseline_ssl_wav2vec2_finetune_ctc", group=group)
    base_ft_ckpt = base_ft_dir / "checkpoints" / "last.pt"
    if not _maybe_skip(base_ft_ckpt, resume=resume):
        ft_cfg = FinetuneConfig(
            model=W2v2Config(**cfg["suite"]["ssl"]["model"]),
            train=TrainConfig(**cfg["suite"]["ssl"]["finetune_train"]),
            max_seconds=float(cfg["suite"]["ssl"].get("max_seconds", 3.0)),
        )
        ckpt_path = train_finetune_ctc(
            items=train_items,
            tokenizer=tok,
            ssl_ckpt=base_ssl_ckpt,
            run_dir=base_ft_dir,
            cfg=ft_cfg,
        )
        _write_meta(base_ft_dir, {"ckpt": str(ckpt_path), "group": group, "ssl_pretrain": str(base_ssl_ckpt)})

    # 3) Proposed method: consistency regularization (default lambda=0.5) + corruption views
    method = cfg["suite"].get("method", {})
    method_lambda = float(method.get("consistency_lambda", 0.5))
    method_view_mode = str(method.get("view_mode", "masking_plus_corruption"))

    method_ssl_dir = _run_dir(runs_dir, f"method_ssl_wav2vec2_pretrain_l{method_lambda}", group=group)
    method_ssl_ckpt = method_ssl_dir / "checkpoints" / "last.pt"
    if not _maybe_skip(method_ssl_ckpt, resume=resume):
        ssl_cfg = SslPretrainConfig(
            model=W2v2Config(**cfg["suite"]["ssl"]["model"]),
            consistency=ConsistencyConfig(
                **{
                    **cfg["suite"]["ssl"]["consistency"],
                    "consistency_lambda": method_lambda,
                    "view_mode": method_view_mode,
                    "view_corruptions": True,
                    "mask_schedule": str(method.get("mask_schedule", "fixed")),
                }
            ),
            train=TrainConfig(**cfg["suite"]["ssl"]["pretrain_train"]),
            max_seconds=float(cfg["suite"]["ssl"].get("max_seconds", 3.0)),
        )
        ckpt_path = train_ssl_pretrain(items=train_items, run_dir=method_ssl_dir, cfg=ssl_cfg)
        _write_meta(method_ssl_dir, {"ckpt": str(ckpt_path), "group": group})

    method_ft_dir = _run_dir(runs_dir, f"method_ssl_wav2vec2_finetune_l{method_lambda}", group=group)
    method_ft_ckpt = method_ft_dir / "checkpoints" / "last.pt"
    if not _maybe_skip(method_ft_ckpt, resume=resume):
        ft_cfg = FinetuneConfig(
            model=W2v2Config(**cfg["suite"]["ssl"]["model"]),
            train=TrainConfig(**cfg["suite"]["ssl"]["finetune_train"]),
            max_seconds=float(cfg["suite"]["ssl"].get("max_seconds", 3.0)),
        )
        ckpt_path = train_finetune_ctc(
            items=train_items,
            tokenizer=tok,
            ssl_ckpt=method_ssl_ckpt,
            run_dir=method_ft_dir,
            cfg=ft_cfg,
        )
        _write_meta(method_ft_dir, {"ckpt": str(ckpt_path), "group": group, "ssl_pretrain": str(method_ssl_ckpt)})

    # 4) Ablation: consistency weight sweep lambda in {0.0, 0.25, 0.5, 1.0}
    ab = cfg["suite"].get("ablation", {})
    if ab.get("enabled", True):
        lambdas = ab.get("consistency_lambdas", [0.0, 0.25, 0.5, 1.0])
        for lam in lambdas:
            lam = float(lam)
            name = f"ablation_lambda_pretrain_l{lam}"
            rdir = _run_dir(runs_dir, name, group=group)
            ckpt = rdir / "checkpoints" / "last.pt"
            if not _maybe_skip(ckpt, resume=resume):
                ssl_cfg = SslPretrainConfig(
                    model=W2v2Config(**cfg["suite"]["ssl"]["model"]),
                    consistency=ConsistencyConfig(
                        **{
                            **cfg["suite"]["ssl"]["consistency"],
                            "consistency_lambda": lam,
                            "view_mode": str(ab.get("view_mode", "masking_plus_corruption")),
                            "view_corruptions": bool(ab.get("view_corruptions", True)),
                            "mask_schedule": str(ab.get("mask_schedule", "fixed")),
                        }
                    ),
                    train=TrainConfig(**cfg["suite"]["ssl"]["pretrain_train"]),
                    max_seconds=float(cfg["suite"]["ssl"].get("max_seconds", 3.0)),
                )
                ckpt_path = train_ssl_pretrain(items=train_items, run_dir=rdir, cfg=ssl_cfg)
                _write_meta(rdir, {"ckpt": str(ckpt_path), "group": group, "lambda": lam})

            ft_name = f"ablation_lambda_finetune_l{lam}"
            ft_dir = _run_dir(runs_dir, ft_name, group=group)
            ft_ckpt = ft_dir / "checkpoints" / "last.pt"
            if not _maybe_skip(ft_ckpt, resume=resume):
                ft_cfg = FinetuneConfig(
                    model=W2v2Config(**cfg["suite"]["ssl"]["model"]),
                    train=TrainConfig(**cfg["suite"]["ssl"]["finetune_train"]),
                    max_seconds=float(cfg["suite"]["ssl"].get("max_seconds", 3.0)),
                )
                ckpt_path = train_finetune_ctc(
                    items=train_items,
                    tokenizer=tok,
                    ssl_ckpt=ckpt,
                    run_dir=ft_dir,
                    cfg=ft_cfg,
                )
                _write_meta(ft_dir, {"ckpt": str(ckpt_path), "group": group, "ssl_pretrain": str(ckpt), "lambda": lam})

        # View construction ablation: masking-only vs masking+corruption vs corruption-only
        if ab.get("view_construction_enabled", False):
            view_modes = ab.get("view_modes", ["masking_only", "masking_plus_corruption", "corruption_only"])
            lam = float(ab.get("view_construction_lambda", method_lambda))
            for vm in view_modes:
                vm = str(vm)
                if vm == "masking_only":
                    vc = False
                elif vm in ("masking_plus_corruption", "corruption_only"):
                    vc = True
                else:
                    raise ValueError(f"Unknown view_mode: {vm}")

                name = f"ablation_view_pretrain_{vm}_l{lam}"
                rdir = _run_dir(runs_dir, name, group=group)
                ckpt = rdir / "checkpoints" / "last.pt"
                if not _maybe_skip(ckpt, resume=resume):
                    ssl_cfg = SslPretrainConfig(
                        model=W2v2Config(**cfg["suite"]["ssl"]["model"]),
                        consistency=ConsistencyConfig(
                            **{
                                **cfg["suite"]["ssl"]["consistency"],
                                "consistency_lambda": lam,
                                "view_mode": vm,
                                "view_corruptions": vc,
                                "mask_schedule": str(ab.get("view_construction_mask_schedule", "fixed")),
                            }
                        ),
                        train=TrainConfig(**cfg["suite"]["ssl"]["pretrain_train"]),
                        max_seconds=float(cfg["suite"]["ssl"].get("max_seconds", 3.0)),
                    )
                    ckpt_path = train_ssl_pretrain(items=train_items, run_dir=rdir, cfg=ssl_cfg)
                    _write_meta(rdir, {"ckpt": str(ckpt_path), "group": group, "lambda": lam, "view_mode": vm})

                ft_name = f"ablation_view_finetune_{vm}_l{lam}"
                ft_dir = _run_dir(runs_dir, ft_name, group=group)
                ft_ckpt = ft_dir / "checkpoints" / "last.pt"
                if not _maybe_skip(ft_ckpt, resume=resume):
                    ft_cfg = FinetuneConfig(
                        model=W2v2Config(**cfg["suite"]["ssl"]["model"]),
                        train=TrainConfig(**cfg["suite"]["ssl"]["finetune_train"]),
                        max_seconds=float(cfg["suite"]["ssl"].get("max_seconds", 3.0)),
                    )
                    ckpt_path = train_finetune_ctc(
                        items=train_items,
                        tokenizer=tok,
                        ssl_ckpt=ckpt,
                        run_dir=ft_dir,
                        cfg=ft_cfg,
                    )
                    _write_meta(
                        ft_dir,
                        {"ckpt": str(ckpt_path), "group": group, "ssl_pretrain": str(ckpt), "lambda": lam, "view_mode": vm},
                    )

        # Mask schedule ablation: fixed vs linear warmup
        if ab.get("mask_schedule_enabled", False):
            schedules = ab.get("mask_schedules", ["fixed", "linear_warmup"])
            lam = float(ab.get("mask_schedule_lambda", method_lambda))
            vm = str(ab.get("mask_schedule_view_mode", "masking_plus_corruption"))
            vc = bool(ab.get("mask_schedule_view_corruptions", True))
            for sched in schedules:
                sched = str(sched)
                name = f"ablation_mask_schedule_pretrain_{sched}_l{lam}"
                rdir = _run_dir(runs_dir, name, group=group)
                ckpt = rdir / "checkpoints" / "last.pt"
                if not _maybe_skip(ckpt, resume=resume):
                    ssl_cfg = SslPretrainConfig(
                        model=W2v2Config(**cfg["suite"]["ssl"]["model"]),
                        consistency=ConsistencyConfig(
                            **{
                                **cfg["suite"]["ssl"]["consistency"],
                                "consistency_lambda": lam,
                                "view_mode": vm,
                                "view_corruptions": vc,
                                "mask_schedule": sched,
                            }
                        ),
                        train=TrainConfig(**cfg["suite"]["ssl"]["pretrain_train"]),
                        max_seconds=float(cfg["suite"]["ssl"].get("max_seconds", 3.0)),
                    )
                    ckpt_path = train_ssl_pretrain(items=train_items, run_dir=rdir, cfg=ssl_cfg)
                    _write_meta(rdir, {"ckpt": str(ckpt_path), "group": group, "lambda": lam, "mask_schedule": sched})

                ft_name = f"ablation_mask_schedule_finetune_{sched}_l{lam}"
                ft_dir = _run_dir(runs_dir, ft_name, group=group)
                ft_ckpt = ft_dir / "checkpoints" / "last.pt"
                if not _maybe_skip(ft_ckpt, resume=resume):
                    ft_cfg = FinetuneConfig(
                        model=W2v2Config(**cfg["suite"]["ssl"]["model"]),
                        train=TrainConfig(**cfg["suite"]["ssl"]["finetune_train"]),
                        max_seconds=float(cfg["suite"]["ssl"].get("max_seconds", 3.0)),
                    )
                    ckpt_path = train_finetune_ctc(
                        items=train_items,
                        tokenizer=tok,
                        ssl_ckpt=ckpt,
                        run_dir=ft_dir,
                        cfg=ft_cfg,
                    )
                    _write_meta(
                        ft_dir,
                        {"ckpt": str(ckpt_path), "group": group, "ssl_pretrain": str(ckpt), "lambda": lam, "mask_schedule": sched},
                    )

    # Persist group pointer for later stages.
    (runs_dir / "LATEST_GROUP").write_text(group + "\n", encoding="utf-8")


def eval_stage(cfg: dict[str, Any], *, resume: bool) -> None:
    runs_dir = Path(cfg["project"]["runs_dir"])
    manifests_dir = Path(cfg["project"]["manifests_dir"])
    train_split = cfg["project"].get("train_split", "train")

    group = cfg["project"].get("run_group")
    if not group:
        latest = runs_dir / "LATEST_GROUP"
        if latest.exists():
            group = latest.read_text(encoding="utf-8").strip()
        else:
            raise SystemExit("No run_group set and runs/LATEST_GROUP missing; run train first")

    tok = SentencePieceTokenizer(Path(cfg["project"]["tokenizer_dir"]) / "spm.model")
    vocab_size_ctc = tok.vocab_size + 1

    eval_cfg = EvalConfig(**cfg["suite"]["eval"]["config"])
    splits = list(cfg["suite"]["eval"]["splits"])
    snr_levels = list(cfg["suite"]["eval"]["snr_levels"])

    # Collect ASR checkpoints produced by suite.
    group_dir = runs_dir / group
    if not group_dir.exists():
        raise SystemExit(f"Missing runs group dir: {group_dir}")

    for run_dir in sorted([p for p in group_dir.iterdir() if p.is_dir()]):
        ckpt = run_dir / "checkpoints" / "last.pt"
        config_path = run_dir / "config.json"
        if not ckpt.exists() or not config_path.exists():
            continue

        eval_out = run_dir / "eval.json"
        if _maybe_skip(eval_out, resume=resume):
            continue

        run_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        kind = run_cfg.get("kind", "")

        # Only evaluate ASR models (supervised + finetuned)
        if kind not in {"supervised_conformer_ctc", "asr_wav2vec2_ctc_finetune"}:
            continue

        if kind == "supervised_conformer_ctc":
            model_cfg = ConformerCtcConfig(**run_cfg["model"])
            model = load_conformer_checkpoint(ckpt, model_cfg=model_cfg, vocab_size_ctc=vocab_size_ctc)
            sample_rate = int(run_cfg.get("sample_rate", cfg["project"].get("sample_rate", 16000)))
        else:
            model_cfg = W2v2Config(**run_cfg["model"])
            model = load_w2v2_ctc_checkpoint(ckpt, model_cfg=model_cfg, vocab_size_ctc=vocab_size_ctc)
            sample_rate = int(model_cfg.sample_rate)

        results: dict[str, Any] = {
            "kind": kind,
            "run": run_dir.name,
            "group": group,
            "clean": {},
            "robustness": {},
        }

        for split in splits:
            items = read_manifest(manifests_dir / f"{split}.jsonl")
            clean = evaluate_ctc_model(
                model=model,
                items=items,
                tokenizer=tok,
                sample_rate=sample_rate,
                cfg=eval_cfg,
                snr_db=None,
            )
            results["clean"][split] = clean

            rob = {}
            for snr in snr_levels:
                rob[str(snr)] = evaluate_ctc_model(
                    model=model,
                    items=items,
                    tokenizer=tok,
                    sample_rate=sample_rate,
                    cfg=eval_cfg,
                    snr_db=float(snr),
                )
            results["robustness"][split] = rob

        write_json(eval_out, results)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["train", "eval"], required=True)
    ap.add_argument("--resume", action="store_true", help="Skip runs that already produced outputs")
    args = ap.parse_args()

    cfg = _load_yaml(Path(args.config))

    # Ensure relative paths resolve from repo root.
    os.chdir(Path(__file__).resolve().parents[1])

    if args.stage == "train":
        train_stage(cfg, resume=args.resume)
    else:
        eval_stage(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
