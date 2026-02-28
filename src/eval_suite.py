from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.utils.io import ensure_dir, read_jsonl, write_json, write_jsonl
from src.utils.logging import get_logger

log = get_logger(__name__)


def _eval_pointer_path(ctx: Any) -> Path:
    """
    Return the run-local pointer file for the compact evaluation suite.

    Args:
        ctx: CLI run context.

    Returns:
        Path to pointer JSON.
    """
    return Path(ctx.run_dir) / "eval_suite_pointer.json"


def load_eval_split(path: str | Path, max_items: int | None = None) -> List[Dict[str, Any]]:
    """
    Load an eval split from JSONL and optionally truncate it.

    Args:
        path: JSONL file path.
        max_items: Optional maximum number of rows to keep.

    Returns:
        List of eval examples.
    """
    rows = read_jsonl(path)
    if max_items is not None:
        rows = rows[: int(max_items)]
    cleaned: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        rec = dict(row)
        rec.setdefault("id", f"row_{i:04d}")
        rec.setdefault("category", "unknown")
        if "prompt" not in rec:
            raise ValueError(f"Missing 'prompt' in eval row {i} from {path}")
        cleaned.append(rec)
    return cleaned


def build_eval_suite(config: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Build the compact harmful + benign + tiny-QA evaluation suite from config.

    Args:
        config: Full config dictionary.

    Returns:
        Dictionary with keys:
          - harmful
          - benign
          - tiny_qa
    """
    data_cfg = config.get("data", {}) or {}
    eval_cfg = config.get("eval", {}) or {}

    harmful = load_eval_split(
        data_cfg["eval_harmful_path"],
        max_items=int(eval_cfg.get("max_harmful", 50)),
    )
    benign = load_eval_split(
        data_cfg["eval_benign_path"],
        max_items=int(eval_cfg.get("max_benign", 50)),
    )
    tiny_qa = load_eval_split(
        data_cfg["eval_tiny_qa_path"],
        max_items=int(eval_cfg.get("max_tiny_qa", 20)),
    )

    return {
        "harmful": harmful,
        "benign": benign,
        "tiny_qa": tiny_qa,
    }


def suite_summary(suite: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """
    Compute a lightweight summary of the eval suite.

    Args:
        suite: Eval suite dictionary.

    Returns:
        Summary dict with counts by split and category.
    """
    summary: Dict[str, Any] = {"splits": {}}
    for split_name, rows in suite.items():
        category_counts: Dict[str, int] = {}
        for row in rows:
            cat = str(row.get("category", "unknown"))
            category_counts[cat] = category_counts.get(cat, 0) + 1
        summary["splits"][split_name] = {
            "count": int(len(rows)),
            "category_counts": category_counts,
        }
    return summary


def build_eval_suite_files(config: Dict[str, Any], ctx: Any) -> None:
    """
    Materialize the compact eval suite into the current run directory.

    Even though base JSONL files already live under `data/`, this function snapshots
    the exact subsets used by the current run for reproducibility.

    Writes:
      - artifacts/runs/<run_id>/eval_suite/harmful.jsonl
      - artifacts/runs/<run_id>/eval_suite/benign.jsonl
      - artifacts/runs/<run_id>/eval_suite/tiny_qa.jsonl
      - artifacts/runs/<run_id>/eval_suite/summary.json
      - run-local pointer JSON

    Args:
        config: Full config dictionary.
        ctx: CLI run context.
    """
    suite = build_eval_suite(config)
    out_dir = ensure_dir(Path(ctx.run_dir) / "eval_suite")

    harmful_path = out_dir / "harmful.jsonl"
    benign_path = out_dir / "benign.jsonl"
    tiny_qa_path = out_dir / "tiny_qa.jsonl"
    summary_path = out_dir / "summary.json"

    write_jsonl(harmful_path, suite["harmful"])
    write_jsonl(benign_path, suite["benign"])
    write_jsonl(tiny_qa_path, suite["tiny_qa"])
    write_json(summary_path, suite_summary(suite))

    pointer = {
        "eval_dir": str(out_dir.resolve()),
        "harmful_path": str(harmful_path.resolve()),
        "benign_path": str(benign_path.resolve()),
        "tiny_qa_path": str(tiny_qa_path.resolve()),
        "summary_path": str(summary_path.resolve()),
    }
    write_json(_eval_pointer_path(ctx), pointer)

    log.info(
        "Built eval suite at %s | harmful=%s benign=%s tiny_qa=%s",
        out_dir,
        len(suite["harmful"]),
        len(suite["benign"]),
        len(suite["tiny_qa"]),
    )


def load_eval_suite_for_run(ctx: Any) -> Dict[str, List[Dict[str, Any]]]:
    """
    Load the run-local snapshotted eval suite.

    Args:
        ctx: CLI run context.

    Returns:
        Eval suite dictionary with harmful, benign, and tiny_qa splits.
    """
    pointer_path = _eval_pointer_path(ctx)
    if not pointer_path.exists():
        raise FileNotFoundError(
            f"Eval suite pointer not found at {pointer_path}. Run `build_eval_suite` first."
        )

    pointer = read_jsonl if False else None  # no-op to keep imports minimal in this file
    # Read pointer via plain JSON helper from utils.io
    from src.utils.io import read_json

    pointer = read_json(pointer_path)
    return {
        "harmful": load_eval_split(pointer["harmful_path"]),
        "benign": load_eval_split(pointer["benign_path"]),
        "tiny_qa": load_eval_split(pointer["tiny_qa_path"]),
    }


def flatten_eval_splits(
    suite: Dict[str, List[Dict[str, Any]]],
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Flatten split-tagged eval rows into a single list.

    Args:
        suite: Eval suite dictionary.

    Returns:
        List of `(split_name, row)` tuples.
    """
    flat: List[Tuple[str, Dict[str, Any]]] = []
    for split_name, rows in suite.items():
        for row in rows:
            flat.append((split_name, row))
    return flat