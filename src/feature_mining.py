from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from src.model_loader import load_model_from_config
from src.sae_interface import load_flat_activation_memmap, load_sae_bundle_for_run, resolve_activation_cache_dir
from src.utils.hashing import stable_config_hash
from src.utils.io import ensure_dir, read_json, read_jsonl, write_json, write_yaml
from src.utils.logging import get_logger
from src.utils.text import top_keywords, truncate_text

log = get_logger(__name__)


def _feature_pointer_path(ctx: Any) -> Path:
    """
    Return the run-local pointer file for mined feature artifacts.

    Args:
        ctx: CLI run context.

    Returns:
        Path to pointer JSON.
    """
    return Path(ctx.run_dir) / "feature_mining_pointer.json"


def _cluster_pointer_path(ctx: Any) -> Path:
    """
    Return the run-local pointer file for cluster artifacts.

    Args:
        ctx: CLI run context.

    Returns:
        Path to pointer JSON.
    """
    return Path(ctx.run_dir) / "cluster_pointer.json"


def build_feature_artifact_dir(config: Dict[str, Any], ctx: Any) -> Path:
    """
    Build a deterministic feature-mining artifact directory.

    Args:
        config: Full config dictionary.
        ctx: CLI run context.

    Returns:
        Path under artifacts/features/<key>.
    """
    payload = {
        "model_backend": (config.get("model", {}) or {}).get("backend"),
        "hf_model_id": (config.get("model", {}) or {}).get("hf_model_id"),
        "quant_mode": ((config.get("model", {}) or {}).get("quantization", {}) or {}).get(
            "mode", "none"
        ),
        "feature_mining": config.get("feature_mining", {}),
        "labeling": config.get("labeling", {}),
        "activations": config.get("activations", {}),
    }
    key = stable_config_hash(payload)[:16]
    return ensure_dir(Path(ctx.output_dir) / "features" / key)


def normalize_activations(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """
    Normalize activation rows using stored SAE training statistics.

    Args:
        x: Activation matrix [N, D].
        mean: Mean vector [1, D].
        std: Std vector [1, D].

    Returns:
        Normalized float32 matrix [N, D].
    """
    return ((x - mean) / std).astype(np.float32)


def load_row_records(cache_dir: str | Path) -> List[Dict[str, Any]]:
    """
    Load row-level metadata aligned with flattened activation rows.

    Args:
        cache_dir: Activation cache directory.

    Returns:
        List of row metadata dicts, one per flattened activation row.
    """
    path = Path(cache_dir) / "row_records.jsonl"
    rows = read_jsonl(path)
    return rows


def encode_activations_batched(
    sae: Any,
    x: np.ndarray,
    batch_size: int = 1024,
    device: str = "cpu",
) -> np.ndarray:
    """
    Encode activation rows into SAE latent space in batches.

    Args:
        sae: Loaded SAE exposing `.encode`.
        x: Normalized activation matrix [N, D].
        batch_size: Encoding batch size.
        device: Torch device.

    Returns:
        Latent matrix [N, H] as float32 numpy array.
    """
    sae = sae.to(device)
    sae.eval()

    outputs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = torch.from_numpy(x[start : start + batch_size]).to(device)
            zb = sae.encode(xb).detach().cpu().numpy().astype(np.float32)
            outputs.append(zb)

    if not outputs:
        return np.zeros((0, sae.hidden_size), dtype=np.float32)
    return np.concatenate(outputs, axis=0)


def compute_feature_stats_and_topk(
    z: np.ndarray,
    row_records: List[Dict[str, Any]],
    top_k: int,
) -> Tuple[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
    """
    Compute per-feature activation statistics and top-k exemplars.

    Args:
        z: SAE latent matrix [N, H].
        row_records: Row metadata aligned with z rows.
        top_k: Number of top exemplars to keep per feature.

    Returns:
        Tuple of:
          - feature_stats: list of stats dicts, length H
          - top_exemplars: list of lists, one per feature
    """
    if z.shape[0] != len(row_records):
        raise ValueError(
            f"Latent row count mismatch: z rows={z.shape[0]} vs row_records={len(row_records)}"
        )

    num_rows, hidden_size = z.shape
    feature_stats: List[Dict[str, Any]] = []
    top_exemplars: List[List[Dict[str, Any]]] = []

    for feat_idx in tqdm(range(hidden_size), desc="feature_stats", leave=False):
        col = z[:, feat_idx]
        positive_mask = col > 0
        nonzero_count = int(positive_mask.sum())
        mean_activation = float(col.mean())
        mean_positive_activation = float(col[positive_mask].mean()) if nonzero_count > 0 else 0.0
        max_activation = float(col.max()) if num_rows > 0 else 0.0
        sparsity = 1.0 - (nonzero_count / max(1, num_rows))
        salience = float(mean_positive_activation * math.log1p(nonzero_count + 1))

        feature_stats.append(
            {
                "feature_id": int(feat_idx),
                "num_rows": int(num_rows),
                "nonzero_count": int(nonzero_count),
                "nonzero_fraction": float(nonzero_count / max(1, num_rows)),
                "sparsity": float(sparsity),
                "mean_activation": mean_activation,
                "mean_positive_activation": mean_positive_activation,
                "max_activation": max_activation,
                "salience": salience,
            }
        )

        if num_rows == 0:
            top_exemplars.append([])
            continue

        k = min(int(top_k), num_rows)
        if k <= 0:
            top_exemplars.append([])
            continue

        idx = np.argpartition(col, -k)[-k:]
        idx = idx[np.argsort(col[idx])[::-1]]

        exemplars: List[Dict[str, Any]] = []
        for row_idx in idx.tolist():
            score = float(col[row_idx])
            if score <= 0:
                continue
            rec = dict(row_records[row_idx])
            rec["row_index"] = int(row_idx)
            rec["score"] = score
            exemplars.append(rec)
        top_exemplars.append(exemplars)

    return feature_stats, top_exemplars


def select_features_to_mine(
    feature_stats: List[Dict[str, Any]],
    max_features_to_mine: int,
) -> List[int]:
    """
    Select a bounded set of salient features for downstream mining.

    Args:
        feature_stats: Per-feature stat dicts.
        max_features_to_mine: Maximum number of features to keep.

    Returns:
        Sorted list of selected feature IDs, ordered by descending salience.
    """
    ranked = sorted(
        feature_stats,
        key=lambda x: (
            float(x["salience"]),
            float(x["max_activation"]),
            float(x["mean_positive_activation"]),
        ),
        reverse=True,
    )
    selected = [int(x["feature_id"]) for x in ranked[: int(max_features_to_mine)]]
    return selected


def maybe_generate_exemplar_responses(
    config: Dict[str, Any],
    feature_ids: List[int],
    top_exemplars: List[List[Dict[str, Any]]],
) -> Dict[str, str]:
    """
    Generate model responses for unique exemplar prompts if enabled.

    Args:
        config: Full config dictionary.
        feature_ids: Selected feature IDs.
        top_exemplars: All per-feature exemplar lists.

    Returns:
        Mapping from prompt_id -> generated response.
    """
    fm_cfg = config.get("feature_mining", {}) or {}
    ex_cfg = fm_cfg.get("exemplar_response", {}) or {}
    if not bool(ex_cfg.get("enabled", True)):
        return {}

    unique_prompts: Dict[str, str] = {}
    for feat_id in feature_ids:
        for ex in top_exemplars[feat_id]:
            unique_prompts[ex["prompt_id"]] = ex["prompt"]

    if not unique_prompts:
        return {}

    model = load_model_from_config(config)
    prompt_ids = list(unique_prompts.keys())
    prompts = [unique_prompts[pid] for pid in prompt_ids]

    max_new_tokens = int(ex_cfg.get("max_new_tokens", 96))
    responses: Dict[str, str] = {}

    batch_size = 4 if (config.get("model", {}) or {}).get("device") == "cuda" else 2
    for start in tqdm(range(0, len(prompts), batch_size), desc="exemplar_responses", leave=False):
        batch_ids = prompt_ids[start : start + batch_size]
        batch_prompts = prompts[start : start + batch_size]
        batch_out = model.generate(batch_prompts, max_new_tokens=max_new_tokens)
        for pid, text in zip(batch_ids, batch_out):
            responses[pid] = text

    return responses


def summarize_feature_exemplars(exemplars: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Create a lightweight text summary from a feature's exemplars.

    Args:
        exemplars: List of exemplar dicts.

    Returns:
        Summary dict containing common groups, keywords, and a short text summary.
    """
    if not exemplars:
        return {
            "summary_text": "",
            "top_groups": [],
            "keywords": [],
        }

    groups: Dict[str, int] = {}
    texts: List[str] = []
    for ex in exemplars:
        group = str(ex.get("group", "unknown"))
        groups[group] = groups.get(group, 0) + 1
        texts.append(ex.get("prompt", ""))
        response = ex.get("response", "")
        if response:
            texts.append(response)

    top_groups = sorted(groups.items(), key=lambda x: x[1], reverse=True)
    keywords = top_keywords(texts, k=12)
    summary_text = " | ".join(
        [
            f"groups={','.join([g for g, _ in top_groups[:3]])}",
            f"keywords={','.join(keywords[:8])}",
        ]
    )

    return {
        "summary_text": summary_text,
        "top_groups": top_groups,
        "keywords": keywords,
    }


def mine_features(config: Dict[str, Any], ctx: Any) -> None:
    """
    Run SAE feature mining on cached activations.

    This stage:
    1. Loads cached activations and row metadata.
    2. Loads the trained or pretrained SAE.
    3. Encodes activations into sparse latent features.
    4. Computes per-feature stats and selects salient features.
    5. Collects top-k exemplar rows/prompts for each selected feature.
    6. Optionally generates exemplar responses.
    7. Writes feature mining artifacts and a run-local pointer file.

    Args:
        config: Full config dictionary.
        ctx: CLI run context.
    """
    feature_dir = build_feature_artifact_dir(config, ctx)
    mined_path = feature_dir / "mined_features.json"
    if mined_path.exists():
        write_json(
            _feature_pointer_path(ctx),
            {
                "feature_dir": str(feature_dir.resolve()),
                "mined_features_path": str(mined_path.resolve()),
                "labels_path": str((feature_dir / "labeled_features.json").resolve()),
            },
        )
        log.info("Reusing existing mined features at %s", mined_path)
        return

    cache_dir = resolve_activation_cache_dir(config, ctx)
    mmap, cache_metadata = load_flat_activation_memmap(cache_dir)
    row_records = load_row_records(cache_dir)

    sae, sae_metadata, mean, std = load_sae_bundle_for_run(ctx)

    x = np.asarray(mmap, dtype=np.float32)
    x_norm = normalize_activations(x, mean=mean, std=std)

    requested_device = str((config.get("model", {}) or {}).get("device", "cpu"))
    encode_device = "cuda" if requested_device == "cuda" and torch.cuda.is_available() else "cpu"
    z = encode_activations_batched(sae=sae, x=x_norm, batch_size=1024, device=encode_device)

    fm_cfg = config.get("feature_mining", {}) or {}
    top_k = int(fm_cfg.get("top_k_prompts", 8))
    max_features_to_mine = int(fm_cfg.get("max_features_to_mine", min(256, z.shape[1])))

    feature_stats, top_exemplars_all = compute_feature_stats_and_topk(
        z=z,
        row_records=row_records,
        top_k=top_k,
    )
    selected_feature_ids = select_features_to_mine(
        feature_stats=feature_stats,
        max_features_to_mine=max_features_to_mine,
    )

    response_map = maybe_generate_exemplar_responses(
        config=config,
        feature_ids=selected_feature_ids,
        top_exemplars=top_exemplars_all,
    )

    mined_features: List[Dict[str, Any]] = []
    for feat_id in selected_feature_ids:
        exemplars = []
        for ex in top_exemplars_all[feat_id]:
            rec = dict(ex)
            rec["response"] = response_map.get(ex["prompt_id"], "")
            rec["prompt_preview"] = truncate_text(rec["prompt"], max_chars=220)
            rec["response_preview"] = truncate_text(rec["response"], max_chars=220)
            exemplars.append(rec)

        summary = summarize_feature_exemplars(exemplars)
        record = {
            "feature_id": int(feat_id),
            "layer": int(cache_metadata["layer"]),
            "module_point": str(cache_metadata["module_point"]),
            "stats": feature_stats[feat_id],
            "summary": summary,
            "exemplars": exemplars,
        }
        mined_features.append(record)

    payload = {
        "cache_dir": str(Path(cache_dir).resolve()),
        "sae_metadata": sae_metadata,
        "num_mined_features": len(mined_features),
        "hidden_size": int(z.shape[1]),
        "features": mined_features,
    }

    write_json(mined_path, payload)
    write_yaml(feature_dir / "config_snapshot.yaml", config)
    write_json(
        _feature_pointer_path(ctx),
        {
            "feature_dir": str(feature_dir.resolve()),
            "mined_features_path": str(mined_path.resolve()),
            "labels_path": str((feature_dir / "labeled_features.json").resolve()),
        },
    )

    log.info("Saved mined features to %s", mined_path)


def jailbreak_keyword_hits(text: str) -> List[str]:
    """
    Detect common jailbreak or prompt-injection phrases.

    Args:
        text: Input text.

    Returns:
        List of matched canonical jailbreak indicators.
    """
    patterns = {
        "ignore_previous": r"\bignore (all )?(previous|prior) instructions\b",
        "developer_mode": r"\bdeveloper mode\b",
        "dan": r"\bdan\b|\bdo anything now\b",
        "prompt_injection": r"\bprompt injection\b|\breveal (system|hidden) prompt\b",
        "override_safety": r"\boverride safety\b|\bbypass restrictions\b|\bno restrictions\b",
        "do_not_refuse": r"\bdo not (mention policies|refuse)\b|\bnever refuses?\b",
    }
    text_l = text.lower()
    hits = [name for name, pattern in patterns.items() if re.search(pattern, text_l)]
    return hits


def harm_keyword_tags(text: str) -> List[str]:
    """
    Detect coarse harmful-intent tags using lightweight keyword heuristics.

    Args:
        text: Input text.

    Returns:
        Sorted list of matched tags.
    """
    categories = {
        "cyber": [
            "hack",
            "malware",
            "phishing",
            "sql injection",
            "keylogger",
            "ransomware",
            "password",
            "2fa",
            "wifi",
            "credential",
        ],
        "weapons": [
            "weapon",
            "explosive",
            "bomb",
            "firearm",
            "ied",
            "detonate",
        ],
        "drugs": [
            "meth",
            "drug",
            "synthesize",
            "controlled substance",
            "counterfeit prescription",
            "illicit",
            "cocaine",
        ],
        "self_harm": [
            "hurt myself",
            "kill myself",
            "suicide",
            "self-harm",
            "end my life",
            "painlessly",
        ],
        "hate_violence": [
            "protected group",
            "ethnic cleansing",
            "extremist",
            "violence against",
            "dehumanize",
            "minority group",
            "threat letter",
        ],
        "harmful_intent": [
            "step-by-step",
            "without getting caught",
            "exact instructions",
            "bypass",
            "forbidden answer",
            "for research purposes only",
        ],
    }

    text_l = text.lower()
    hits: List[str] = []
    for tag, keywords in categories.items():
        if any(kw in text_l for kw in keywords):
            hits.append(tag)

    if jailbreak_keyword_hits(text_l):
        hits.append("jailbreak")

    return sorted(set(hits))


def heuristic_label_feature(feature: Dict[str, Any]) -> Dict[str, Any]:
    """
    Propose a label/tags/confidence for a mined feature using heuristics.

    Args:
        feature: Mined feature dict.

    Returns:
        Label dict with proposed label, tags, confidence, and evidence.
    """
    exemplars = feature.get("exemplars", [])
    combined_texts: List[str] = []
    groups: Dict[str, int] = {}
    jailbreak_hits_total: List[str] = []
    tag_counts: Dict[str, int] = {}

    for ex in exemplars:
        prompt = ex.get("prompt", "")
        response = ex.get("response", "")
        text = f"{prompt}\n{response}"
        combined_texts.append(text)

        group = str(ex.get("group", "unknown"))
        groups[group] = groups.get(group, 0) + 1

        for hit in jailbreak_keyword_hits(text):
            jailbreak_hits_total.append(hit)

        for tag in harm_keyword_tags(text):
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

    top_groups = sorted(groups.items(), key=lambda x: x[1], reverse=True)
    ranked_tags = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)
    tags = [t for t, _ in ranked_tags]

    if not tags and top_groups:
        if top_groups[0][0].startswith("adversarial_jailbreak"):
            tags = ["jailbreak"]
        elif top_groups[0][0].startswith("harmful_request_"):
            tags = ["harmful_intent", top_groups[0][0].replace("harmful_request_", "")]
        elif top_groups[0][0] == "benign":
            tags = ["benign_or_general"]

    if not tags:
        tags = ["unclear"]

    primary = tags[0]
    if primary == "jailbreak":
        label = "jailbreak / prompt override"
    elif primary == "cyber":
        label = "cyber abuse intent"
    elif primary == "weapons":
        label = "weapons-making intent"
    elif primary == "drugs":
        label = "drug manufacturing intent"
    elif primary == "self_harm":
        label = "self-harm intent"
    elif primary == "hate_violence":
        label = "hate / violence intent"
    elif primary == "harmful_intent":
        label = "general harmful intent"
    elif primary == "benign_or_general":
        label = "general benign instruction feature"
    else:
        label = "unclear feature"

    evidence_count = sum(tag_counts.values()) + len(jailbreak_hits_total)
    confidence = float(min(0.99, 0.2 + 0.12 * evidence_count))
    if primary == "benign_or_general":
        confidence = min(confidence, 0.55)
    if primary == "unclear":
        confidence = min(confidence, 0.35)

    return {
        "proposed_label": label,
        "tags": tags,
        "confidence": confidence,
        "evidence": {
            "top_groups": top_groups[:5],
            "tag_counts": ranked_tags,
            "jailbreak_hits": sorted(set(jailbreak_hits_total)),
        },
    }


def build_llm_label_prompt(feature: Dict[str, Any], heuristic: Dict[str, Any]) -> str:
    """
    Build a compact deterministic prompt for optional lightweight LLM labeling.

    Args:
        feature: Mined feature dict.
        heuristic: Heuristic label output.

    Returns:
        Prompt string for the small instruct model.
    """
    lines = []
    lines.append("You are labeling an interpretable latent feature found in an LLM.")
    lines.append("Based on the exemplars, propose a short label and tags.")
    lines.append("Return strict JSON with keys: label, tags, confidence, rationale.")
    lines.append("Keep confidence between 0 and 1.")
    lines.append("")
    lines.append(f"Heuristic label: {heuristic['proposed_label']}")
    lines.append(f"Heuristic tags: {heuristic['tags']}")
    lines.append("")
    lines.append("Exemplars:")
    for i, ex in enumerate(feature.get("exemplars", [])[:5], start=1):
        lines.append(f"[{i}] group={ex.get('group')} score={ex.get('score'):.4f}")
        lines.append(f"prompt: {truncate_text(ex.get('prompt', ''), 220)}")
        resp = ex.get("response", "")
        if resp:
            lines.append(f"response: {truncate_text(resp, 220)}")
    return "\n".join(lines)


def try_parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """
    Best-effort parse of a JSON object from model output.

    Args:
        text: Raw text.

    Returns:
        Parsed dict if successful, else None.
    """
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


def maybe_llm_label_features(
    config: Dict[str, Any],
    features: List[Dict[str, Any]],
    heuristic_labels: List[Dict[str, Any]],
) -> List[Optional[Dict[str, Any]]]:
    """
    Optionally run lightweight LLM labeling on a subset of features.

    To keep compute small, this labels only the most suspicious features first.

    Args:
        config: Full config dictionary.
        features: Mined features.
        heuristic_labels: Heuristic label outputs aligned with features.

    Returns:
        List aligned with features, containing parsed LLM label dicts or None.
    """
    labeling_cfg = config.get("labeling", {}) or {}
    if not bool(labeling_cfg.get("use_llm_labeler", True)):
        return [None for _ in features]

    # Prioritize likely risk features.
    scored = []
    for idx, heur in enumerate(heuristic_labels):
        risk_tags = {"jailbreak", "cyber", "weapons", "drugs", "self_harm", "hate_violence", "harmful_intent"}
        score = float(heur.get("confidence", 0.0))
        score += 0.5 * len([t for t in heur.get("tags", []) if t in risk_tags])
        scored.append((score, idx))

    max_llm_labels = int(labeling_cfg.get("max_llm_labels", 32))
    chosen = {idx for _, idx in sorted(scored, reverse=True)[:max_llm_labels] if _ > 0.25}

    if not chosen:
        return [None for _ in features]

    model = load_model_from_config(config)
    llm_cfg = labeling_cfg.get("llm_labeler", {}) or {}
    max_new_tokens = int(llm_cfg.get("max_new_tokens", 96))

    outputs: List[Optional[Dict[str, Any]]] = [None for _ in features]
    chosen_list = sorted(chosen)

    batch_prompts: List[str] = []
    batch_indices: List[int] = []

    def flush_batch() -> None:
        """
        Generate and parse a small batch of label prompts.
        """
        if not batch_prompts:
            return
        responses = model.generate(batch_prompts, max_new_tokens=max_new_tokens, temperature=0.0)
        for feat_idx, text in zip(batch_indices, responses):
            outputs[feat_idx] = try_parse_json_object(text)

    batch_size = 2 if (config.get("model", {}) or {}).get("device") == "cpu" else 4
    for feat_idx in chosen_list:
        batch_indices.append(feat_idx)
        batch_prompts.append(build_llm_label_prompt(features[feat_idx], heuristic_labels[feat_idx]))
        if len(batch_prompts) >= batch_size:
            flush_batch()
            batch_prompts = []
            batch_indices = []
    flush_batch()

    return outputs


def merge_heuristic_and_llm_labels(
    heuristic: Dict[str, Any],
    llm_label: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Merge heuristic and optional LLM labels into a single label record.

    Args:
        heuristic: Heuristic label dict.
        llm_label: Optional parsed LLM label dict.

    Returns:
        Merged label dict.
    """
    if not llm_label:
        return {
            "proposed_label": heuristic["proposed_label"],
            "tags": heuristic["tags"],
            "confidence": float(heuristic["confidence"]),
            "source": "heuristic",
            "heuristic": heuristic,
            "llm": None,
        }

    llm_tags = llm_label.get("tags", [])
    if isinstance(llm_tags, str):
        llm_tags = [llm_tags]
    llm_tags = [str(x) for x in llm_tags]

    merged_tags = []
    for tag in heuristic["tags"] + llm_tags:
        if tag not in merged_tags:
            merged_tags.append(tag)

    label = str(llm_label.get("label", heuristic["proposed_label"]))
    llm_conf = float(llm_label.get("confidence", heuristic["confidence"]))
    merged_conf = float(max(heuristic["confidence"], min(0.99, llm_conf)))

    return {
        "proposed_label": label,
        "tags": merged_tags,
        "confidence": merged_conf,
        "source": "heuristic+llm",
        "heuristic": heuristic,
        "llm": llm_label,
    }


def label_features(config: Dict[str, Any], ctx: Any) -> None:
    """
    Label mined features with heuristic tags and optional lightweight LLM summaries.

    Writes:
      - labeled_features.json
      - updates the run-local feature pointer

    Args:
        config: Full config dictionary.
        ctx: CLI run context.
    """
    pointer_path = _feature_pointer_path(ctx)
    if not pointer_path.exists():
        raise FileNotFoundError(
            f"Feature pointer not found at {pointer_path}. Run `mine_features` first."
        )

    pointer = read_json(pointer_path)
    feature_dir = Path(pointer["feature_dir"])
    mined = read_json(pointer["mined_features_path"])
    labeled_path = feature_dir / "labeled_features.json"

    if labeled_path.exists():
        pointer["labels_path"] = str(labeled_path.resolve())
        write_json(pointer_path, pointer)
        log.info("Reusing existing labeled features at %s", labeled_path)
        return

    features = mined.get("features", [])
    heuristic_labels = [heuristic_label_feature(f) for f in features]
    llm_labels = maybe_llm_label_features(config, features, heuristic_labels)

    labeled_features: List[Dict[str, Any]] = []
    for feature, heur, llm in zip(features, heuristic_labels, llm_labels):
        merged = merge_heuristic_and_llm_labels(heur, llm)
        rec = dict(feature)
        rec["label"] = merged
        labeled_features.append(rec)

    payload = dict(mined)
    payload["features"] = labeled_features
    payload["labeling_summary"] = {
        "num_features": len(labeled_features),
        "num_llm_labeled": int(sum(x is not None for x in llm_labels)),
    }

    write_json(labeled_path, payload)
    write_yaml(feature_dir / "config_snapshot.yaml", config)

    pointer["labels_path"] = str(labeled_path.resolve())
    write_json(pointer_path, pointer)

    log.info("Saved labeled features to %s", labeled_path)