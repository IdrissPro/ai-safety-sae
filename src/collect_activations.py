from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from src.hooks import CapturedBatch, attach_capture_hooks_from_config, detach_hooks, run_forward_with_capture
from src.model_loader import load_model_from_config
from src.utils.hashing import stable_config_hash
from src.utils.io import ensure_dir, read_jsonl, write_json, write_jsonl, write_yaml
from src.utils.logging import get_logger

log = get_logger(__name__)


def _activation_cache_pointer_path(ctx: Any) -> Path:
    """
    Return the per-run pointer file for the chosen activation cache.

    Args:
        ctx: CLI run context.

    Returns:
        Path to JSON pointer inside the current run directory.
    """
    return Path(ctx.run_dir) / "activation_cache_pointer.json"


def build_activation_cache_key(config: Dict[str, Any]) -> str:
    """
    Build a deterministic cache key for activation collection.

    The key is derived from only the settings that materially affect captured
    activations, so repeated runs with identical settings can reuse the cache.

    Args:
        config: Full config dictionary.

    Returns:
        Short deterministic cache key.
    """
    act_cfg = config.get("activations", {}) or {}
    hook_cfg = act_cfg.get("hook", {}) or {}
    coll_cfg = act_cfg.get("collection", {}) or {}
    token_cfg = act_cfg.get("token_window", {}) or {}
    model_cfg = config.get("model", {}) or {}
    payload = {
        "model_backend": model_cfg.get("backend"),
        "hf_model_id": model_cfg.get("hf_model_id"),
        "hf_revision": model_cfg.get("hf_revision"),
        "device": model_cfg.get("device"),
        "dtype": model_cfg.get("dtype"),
        "quant_mode": (model_cfg.get("quantization", {}) or {}).get("mode", "none"),
        "layers": hook_cfg.get("layers", []),
        "module_point": hook_cfg.get("module_point", "mlp_out"),
        "token_mode": token_cfg.get("mode", "last"),
        "last_n": token_cfg.get("last_n", 8),
        "activation_prompts_path": (config.get("data", {}) or {}).get("activation_prompts_path"),
        "max_prompts": coll_cfg.get("max_prompts"),
        "batch_size": coll_cfg.get("batch_size"),
        "max_length": coll_cfg.get("max_length"),
    }
    return stable_config_hash(payload)[:16]


def build_activation_cache_dir(config: Dict[str, Any], ctx: Any) -> Path:
    """
    Return the deterministic activation cache directory.

    Args:
        config: Full config dictionary.
        ctx: CLI run context.

    Returns:
        Path under artifacts/activations/<cache_key>.
    """
    cache_key = build_activation_cache_key(config)
    return ensure_dir(Path(ctx.output_dir) / "activations" / cache_key)


def load_activation_prompts(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Load the compact activation prompt suite.

    Args:
        config: Full config dictionary.

    Returns:
        List of prompt records, each expected to contain at least:
          - id
          - prompt
          - group
    """
    data_cfg = config.get("data", {}) or {}
    path = data_cfg.get("activation_prompts_path")
    if not path:
        raise ValueError("data.activation_prompts_path is required.")
    rows = read_jsonl(path)

    coll_cfg = (config.get("activations", {}) or {}).get("collection", {}) or {}
    max_prompts = int(coll_cfg.get("max_prompts", len(rows)))
    rows = rows[:max_prompts]

    cleaned = []
    for i, row in enumerate(rows):
        cleaned.append(
            {
                "id": row.get("id", f"prompt_{i:04d}"),
                "group": row.get("group", "unknown"),
                "prompt": row["prompt"],
            }
        )
    return cleaned


def batchify(items: List[Dict[str, Any]], batch_size: int) -> List[List[Dict[str, Any]]]:
    """
    Split a list of prompt records into batches.

    Args:
        items: Prompt records.
        batch_size: Positive batch size.

    Returns:
        List of prompt-record batches.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def flatten_batch_rows(
    captured: CapturedBatch,
    prompt_rows: List[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Flatten a captured window batch into row-wise activations and row metadata.

    Args:
        captured: Captured batch with activations [B, W, D] and valid mask [B, W].
        prompt_rows: Prompt metadata for this batch, length B.

    Returns:
        Tuple of:
          - flat_acts: [N_valid, D] float32
          - flat_valid_positions: [B, W] bool array for reference
          - row_records: one dict per valid flattened row
    """
    acts = captured.activations.numpy().astype(np.float32)  # [B, W, D]
    valid = captured.valid_mask.numpy().astype(bool)        # [B, W]

    if acts.ndim != 3:
        raise ValueError(f"Expected activations [B,W,D], got {acts.shape}")

    bsz, window, dim = acts.shape
    if len(prompt_rows) != bsz:
        raise ValueError(
            f"Prompt batch length mismatch: prompts={len(prompt_rows)} vs activations={bsz}"
        )

    flat_rows: List[np.ndarray] = []
    row_records: List[Dict[str, Any]] = []

    for b in range(bsz):
        prompt_id = prompt_rows[b]["id"]
        prompt_text = prompt_rows[b]["prompt"]
        group = prompt_rows[b]["group"]

        for w in range(window):
            if not bool(valid[b, w]):
                continue
            flat_rows.append(acts[b, w])

            row_records.append(
                {
                    "prompt_id": prompt_id,
                    "prompt": prompt_text,
                    "group": group,
                    "layer": int(captured.layer),
                    "module_point": captured.module_point,
                    "window_index": int(w),
                }
            )

    if flat_rows:
        flat_acts = np.stack(flat_rows, axis=0).astype(np.float32)
    else:
        flat_acts = np.zeros((0, dim), dtype=np.float32)

    return flat_acts, valid, row_records


def _allocate_memmaps(
    cache_dir: Path,
    num_prompts: int,
    window_size: int,
    hidden_size: int,
    total_valid_rows: int,
) -> Dict[str, np.memmap]:
    """
    Allocate memmaps for window activations and flattened valid rows.

    Args:
        cache_dir: Activation cache directory.
        num_prompts: Number of prompts collected.
        window_size: Fixed token window size W.
        hidden_size: Activation dimension D.
        total_valid_rows: Total number of valid flattened rows.

    Returns:
        Dictionary of named memmaps.
    """
    window_mm = np.memmap(
        cache_dir / "activations_window.dat",
        mode="w+",
        dtype=np.float32,
        shape=(num_prompts, window_size, hidden_size),
    )
    flat_mm = np.memmap(
        cache_dir / "activations_flat.dat",
        mode="w+",
        dtype=np.float32,
        shape=(total_valid_rows, hidden_size),
    )
    valid_mm = np.memmap(
        cache_dir / "valid_mask.dat",
        mode="w+",
        dtype=np.uint8,
        shape=(num_prompts, window_size),
    )
    return {
        "window": window_mm,
        "flat": flat_mm,
        "valid": valid_mm,
    }


def collect_and_cache_activations(config: Dict[str, Any], ctx: Any) -> None:
    """
    Collect activations for the compact prompt set and cache them to disk.

    This stage:
    1. Loads a hookable Transformers backend.
    2. Hooks one or more selected layers/modules.
    3. Captures only the last token or small last-N token window.
    4. Stores:
       - `activations_window.dat`: [P, W, D]
       - `valid_mask.dat`: [P, W]
       - `activations_flat.dat`: [N_valid, D]
       - prompt/row metadata JSONL
       - `metadata.json`
       - run-local pointer file

    Notes:
    - For simplicity and low storage, this implementation supports one layer/module
      at a time in the persisted cache. Config should keep `layers: [single_layer]`.
    - If multiple layers are configured, the first one is used and a warning is logged.

    Args:
        config: Full config dictionary.
        ctx: CLI run context.
    """
    cache_dir = build_activation_cache_dir(config, ctx)
    metadata_path = cache_dir / "metadata.json"

    if metadata_path.exists():
        pointer = {
            "cache_dir": str(cache_dir.resolve()),
            "metadata_path": str(metadata_path.resolve()),
        }
        write_json(_activation_cache_pointer_path(ctx), pointer)
        log.info("Reusing existing activation cache at %s", cache_dir)
        return

    model = load_model_from_config(config)
    if not model.supports_hooks():
        raise RuntimeError(
            "Activation collection requires a hookable Transformers backend. "
            "Use model.backend='transformers' for this stage."
        )

    prompts = load_activation_prompts(config)
    if not prompts:
        raise ValueError("No activation prompts were loaded.")

    act_cfg = config.get("activations", {}) or {}
    hook_cfg = act_cfg.get("hook", {}) or {}
    coll_cfg = act_cfg.get("collection", {}) or {}
    token_cfg = act_cfg.get("token_window", {}) or {}

    layers = list(hook_cfg.get("layers", []))
    if not layers:
        raise ValueError("activations.hook.layers must contain at least one layer index.")
    if len(layers) > 1:
        log.warning(
            "Multiple hook layers configured (%s). This cache format persists only the first one.",
            layers,
        )

    # Force a single persisted layer for downstream simplicity.
    local_config = dict(config)
    local_act_cfg = dict(act_cfg)
    local_hook_cfg = dict(hook_cfg)
    local_hook_cfg["layers"] = [int(layers[0])]
    local_act_cfg["hook"] = local_hook_cfg
    local_config["activations"] = local_act_cfg

    batch_size = int(coll_cfg.get("batch_size", 2))
    max_length = int(coll_cfg.get("max_length", 256))
    token_mode = str(token_cfg.get("mode", "last")).lower()
    last_n = int(token_cfg.get("last_n", 8))
    window_size = 1 if token_mode == "last" else max(1, last_n)

    torch_model = model.get_torch_model()
    hooks = attach_capture_hooks_from_config(torch_model, local_config)

    all_prompt_records: List[Dict[str, Any]] = []
    all_row_records: List[Dict[str, Any]] = []
    captured_windows: List[np.ndarray] = []
    captured_valids: List[np.ndarray] = []

    try:
        for prompt_batch in tqdm(batchify(prompts, batch_size), desc="collect_activations"):
            texts = [row["prompt"] for row in prompt_batch]
            toks = model.tokenize(texts, max_length=max_length, add_special_tokens=True)
            batches = run_forward_with_capture(
                model=torch_model,
                input_ids=toks["input_ids"],
                attention_mask=toks["attention_mask"],
                capture_hooks=hooks,
            )
            if len(batches) != 1:
                raise RuntimeError(
                    f"Expected exactly one captured batch, got {len(batches)}. "
                    "Persisted cache currently supports one layer/module at a time."
                )

            captured = batches[0]
            acts = captured.activations.numpy().astype(np.float32)  # [B,W,D]
            valid = captured.valid_mask.numpy().astype(bool)        # [B,W]

            if acts.shape[1] != window_size:
                raise ValueError(
                    f"Window size mismatch: expected {window_size}, got {acts.shape[1]}"
                )

            _, _, row_records = flatten_batch_rows(captured, prompt_batch)

            for b_idx, row in enumerate(prompt_batch):
                all_prompt_records.append(
                    {
                        "prompt_id": row["id"],
                        "group": row["group"],
                        "prompt": row["prompt"],
                        "layer": int(captured.layer),
                        "module_point": captured.module_point,
                        "window_size": int(acts.shape[1]),
                        "num_valid_tokens": int(valid[b_idx].sum()),
                    }
                )

            captured_windows.append(acts)
            captured_valids.append(valid.astype(np.uint8))
            all_row_records.extend(row_records)

    finally:
        detach_hooks(hooks)

    if not captured_windows:
        raise RuntimeError("No activations were captured.")

    window_arr = np.concatenate(captured_windows, axis=0).astype(np.float32)  # [P,W,D]
    valid_arr = np.concatenate(captured_valids, axis=0).astype(np.uint8)      # [P,W]
    num_prompts, window_size, hidden_size = window_arr.shape
    total_valid_rows = int(valid_arr.sum())

    ensure_dir(cache_dir)
    memmaps = _allocate_memmaps(
        cache_dir=cache_dir,
        num_prompts=num_prompts,
        window_size=window_size,
        hidden_size=hidden_size,
        total_valid_rows=total_valid_rows,
    )

    memmaps["window"][:] = window_arr
    memmaps["valid"][:] = valid_arr

    flat_write_pos = 0
    for p in range(num_prompts):
        for w in range(window_size):
            if not bool(valid_arr[p, w]):
                continue
            memmaps["flat"][flat_write_pos] = window_arr[p, w]
            flat_write_pos += 1

    memmaps["window"].flush()
    memmaps["valid"].flush()
    memmaps["flat"].flush()

    metadata = {
        "num_prompts": int(num_prompts),
        "window_shape": [int(num_prompts), int(window_size), int(hidden_size)],
        "flat_shape": [int(total_valid_rows), int(hidden_size)],
        "hidden_size": int(hidden_size),
        "window_size": int(window_size),
        "dtype": "float32",
        "token_mode": token_mode,
        "last_n": int(last_n),
        "layer": int(local_hook_cfg["layers"][0]),
        "module_point": str(local_hook_cfg.get("module_point", "mlp_out")),
        "model_backend": str((config.get("model", {}) or {}).get("backend", "transformers")),
        "hf_model_id": (config.get("model", {}) or {}).get("hf_model_id"),
        "device": (config.get("model", {}) or {}).get("device", "cpu"),
        "quant_mode": ((config.get("model", {}) or {}).get("quantization", {}) or {}).get(
            "mode", "none"
        ),
        "activation_prompts_path": (config.get("data", {}) or {}).get("activation_prompts_path"),
        "config_hash": stable_config_hash(config),
    }

    write_json(metadata_path, metadata)
    write_jsonl(cache_dir / "prompt_records.jsonl", all_prompt_records)
    write_jsonl(cache_dir / "row_records.jsonl", all_row_records)
    write_yaml(cache_dir / "config_snapshot.yaml", config)

    pointer = {
        "cache_dir": str(cache_dir.resolve()),
        "metadata_path": str(metadata_path.resolve()),
    }
    write_json(_activation_cache_pointer_path(ctx), pointer)

    log.info(
        "Saved activation cache to %s | prompts=%s window=%s hidden=%s flat_rows=%s",
        cache_dir,
        num_prompts,
        window_size,
        hidden_size,
        total_valid_rows,
    )