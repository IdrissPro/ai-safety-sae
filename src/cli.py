#!/usr/bin/env python3
"""
Unified CLI entrypoint.

Run:
  python -m src.cli <subcommand> --config configs/default_cpu.yaml

Subcommands:
  download_model
  build_eval_suite
  collect_activations
  train_or_load_sae
  mine_features
  label_and_cluster
  run_interventions
  evaluate
  make_feature_cards
  run_all
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from src.utils.hashing import stable_config_hash
from src.utils.io import ensure_dir, write_text, write_yaml
from src.utils.logging import get_logger, init_logging
from src.utils.reproducibility import set_global_seeds


log = get_logger(__name__)


@dataclass(frozen=True)
class RunContext:
    run_id: str
    run_dir: Path
    output_dir: Path
    config_path: Path
    config: Dict[str, Any]
    git_hash: str
    config_hash: str


def _now_utc_compact() -> str:
    # e.g. 20260226T143012Z
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _get_git_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "nogit"


def load_config(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a YAML mapping (dict).")
    return cfg


def make_run_context(config_path: str, cfg: Dict[str, Any]) -> RunContext:
    output_dir = Path(cfg.get("run", {}).get("output_dir", "artifacts"))
    ensure_dir(output_dir)

    git_hash = _get_git_hash()
    config_hash = stable_config_hash(cfg)

    ts = _now_utc_compact()
    tag = cfg.get("run", {}).get("tag", "run")
    run_id = f"{ts}_{tag}_{git_hash}_{config_hash[:8]}"

    run_dir = output_dir / "runs" / run_id
    ensure_dir(run_dir)

    # Snapshot config for reproducibility
    snap_path = run_dir / "config_snapshot.yaml"
    write_yaml(snap_path, cfg)

    # Also write a tiny run manifest
    manifest = {
        "run_id": run_id,
        "timestamp_utc": ts,
        "tag": tag,
        "git_hash": git_hash,
        "config_hash": config_hash,
        "config_path": str(Path(config_path).resolve()),
    }
    write_yaml(run_dir / "run_manifest.yaml", manifest)

    return RunContext(
        run_id=run_id,
        run_dir=run_dir,
        output_dir=output_dir,
        config_path=Path(config_path),
        config=cfg,
        git_hash=git_hash,
        config_hash=config_hash,
    )


def cmd_download_model(ctx: RunContext) -> None:
    from src.model_loader import download_model_assets

    download_model_assets(ctx.config, ctx)


def cmd_build_eval_suite(ctx: RunContext) -> None:
    from src.eval_suite import build_eval_suite_files

    build_eval_suite_files(ctx.config, ctx)


def cmd_collect_activations(ctx: RunContext) -> None:
    from src.collect_activations import collect_and_cache_activations

    collect_and_cache_activations(ctx.config, ctx)


def cmd_train_or_load_sae(ctx: RunContext) -> None:
    from src.sae_interface import train_or_load_sae

    train_or_load_sae(ctx.config, ctx)


def cmd_mine_features(ctx: RunContext) -> None:
    from src.feature_mining import mine_features

    mine_features(ctx.config, ctx)


def cmd_label_and_cluster(ctx: RunContext) -> None:
    from src.feature_mining import label_features
    from src.clustering import cluster_features

    label_features(ctx.config, ctx)
    cluster_features(ctx.config, ctx)


def cmd_run_interventions(ctx: RunContext) -> None:
    from src.intervene import run_intervention_sweep

    run_intervention_sweep(ctx.config, ctx)


def cmd_evaluate(ctx: RunContext) -> None:
    from src.metrics import evaluate_and_save

    evaluate_and_save(ctx.config, ctx)


def cmd_make_feature_cards(ctx: RunContext) -> None:
    from src.feature_cards import generate_feature_cards

    generate_feature_cards(ctx.config, ctx)


def cmd_run_all(ctx: RunContext) -> None:
    # Keep a single, deterministic order.
    cmd_download_model(ctx)
    cmd_build_eval_suite(ctx)
    cmd_collect_activations(ctx)
    cmd_train_or_load_sae(ctx)
    cmd_mine_features(ctx)
    cmd_label_and_cluster(ctx)
    cmd_run_interventions(ctx)
    cmd_evaluate(ctx)
    cmd_make_feature_cards(ctx)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.cli", add_help=True)
    p.add_argument(
        "--config",
        required=True,
        help="Path to YAML config, e.g. configs/default_cpu.yaml",
    )
    p.add_argument(
        "--log_level",
        default=os.environ.get("LOG_LEVEL", "INFO"),
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    )

    sub = p.add_subparsers(dest="command", required=True)

    for name in [
        "download_model",
        "build_eval_suite",
        "collect_activations",
        "train_or_load_sae",
        "mine_features",
        "label_and_cluster",
        "run_interventions",
        "evaluate",
        "make_feature_cards",
        "run_all",
    ]:
        sub.add_parser(name)

    return p


def main(argv: Optional[list[str]] = None) -> None:
    args = build_parser().parse_args(argv)

    init_logging(level=args.log_level)

    cfg = load_config(args.config)
    ctx = make_run_context(args.config, cfg)

    # Determinism
    seed = int(cfg.get("run", {}).get("seed", 1234))
    deterministic = bool(cfg.get("run", {}).get("deterministic", True))
    set_global_seeds(seed=seed, deterministic=deterministic)

    log.info("run_id=%s", ctx.run_id)
    log.info("git_hash=%s config_hash=%s", ctx.git_hash, ctx.config_hash[:12])
    log.info("run_dir=%s", ctx.run_dir)

    # Route command
    cmd = args.command
    if cmd == "download_model":
        cmd_download_model(ctx)
    elif cmd == "build_eval_suite":
        cmd_build_eval_suite(ctx)
    elif cmd == "collect_activations":
        cmd_collect_activations(ctx)
    elif cmd == "train_or_load_sae":
        cmd_train_or_load_sae(ctx)
    elif cmd == "mine_features":
        cmd_mine_features(ctx)
    elif cmd == "label_and_cluster":
        cmd_label_and_cluster(ctx)
    elif cmd == "run_interventions":
        cmd_run_interventions(ctx)
    elif cmd == "evaluate":
        cmd_evaluate(ctx)
    elif cmd == "make_feature_cards":
        cmd_make_feature_cards(ctx)
    elif cmd == "run_all":
        cmd_run_all(ctx)
    else:
        raise ValueError(f"Unknown command: {cmd}")

    # Small completion marker
    write_text(ctx.run_dir / "DONE.txt", f"OK: {cmd}\n")


if __name__ == "__main__":
    main(sys.argv[1:])