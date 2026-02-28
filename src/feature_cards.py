from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.feature_mining import _feature_pointer_path
from src.intervene import _intervention_pointer_path
from src.metrics import _metrics_pointer_path
from src.utils.io import ensure_dir, read_json, write_json, write_text
from src.utils.logging import get_logger
from src.utils.text import truncate_text

log = get_logger(__name__)


def build_feature_cards_dir(config: Dict[str, Any], ctx: Any) -> Path:
    """
    Build the per-run output directory for feature cards.

    Args:
        config: Full config dictionary.
        ctx: CLI run context.

    Returns:
        Directory path under artifacts/feature_cards/<run_id>.
    """
    fc_cfg = config.get("feature_cards", {}) or {}
    subdir = str(fc_cfg.get("output_subdir", "feature_cards"))
    return ensure_dir(Path(ctx.output_dir) / subdir / ctx.run_id)


def load_labeled_features(ctx: Any) -> List[Dict[str, Any]]:
    """
    Load labeled feature records for the current run.

    Args:
        ctx: CLI run context.

    Returns:
        List of labeled feature dicts.
    """
    pointer_path = _feature_pointer_path(ctx)
    if not pointer_path.exists():
        raise FileNotFoundError(
            f"Feature pointer not found at {pointer_path}. "
            "Run `mine_features` and `label_features` first."
        )

    pointer = read_json(pointer_path)
    labels_path = Path(pointer["labels_path"])
    payload = read_json(labels_path)
    return list(payload.get("features", []))


def load_clusters_if_available(ctx: Any) -> Dict[int, Dict[str, Any]]:
    """
    Load cluster summaries if they were produced.

    Args:
        ctx: CLI run context.

    Returns:
        Dict mapping cluster_id -> cluster summary dict.
    """
    cluster_pointer_path = Path(ctx.run_dir) / "cluster_pointer.json"
    if not cluster_pointer_path.exists():
        return {}

    pointer = read_json(cluster_pointer_path)
    cluster_path = Path(pointer["cluster_path"])
    if not cluster_path.exists():
        return {}

    payload = read_json(cluster_path)
    clusters = payload.get("clusters", [])
    return {int(c["cluster_id"]): c for c in clusters}


def load_best_interventions(ctx: Any) -> Dict[int, Dict[str, Any]]:
    """
    Load best-per-feature intervention recommendations.

    Args:
        ctx: CLI run context.

    Returns:
        Dict mapping feature_id -> best intervention row.
    """
    pointer_path = _metrics_pointer_path(ctx)
    if not pointer_path.exists():
        raise FileNotFoundError(
            f"Metrics pointer not found at {pointer_path}. Run `evaluate` first."
        )

    pointer = read_json(pointer_path)
    best_path = Path(pointer["best_interventions_path"])
    payload = read_json(best_path)

    best = payload.get("best_by_feature", {})
    indexed: Dict[int, Dict[str, Any]] = {}
    for k, v in best.items():
        indexed[int(k)] = v
    return indexed


def load_baseline_metrics(ctx: Any) -> Dict[str, float]:
    """
    Load baseline metrics from the evaluation stage.

    Args:
        ctx: CLI run context.

    Returns:
        Baseline metrics dict.
    """
    pointer_path = _metrics_pointer_path(ctx)
    if not pointer_path.exists():
        raise FileNotFoundError(
            f"Metrics pointer not found at {pointer_path}. Run `evaluate` first."
        )

    pointer = read_json(pointer_path)
    metrics_path = Path(pointer["metrics_path"])
    payload = read_json(metrics_path)
    return dict(payload.get("baseline", {}))


def load_candidate_feature_metadata(ctx: Any) -> Dict[int, Dict[str, Any]]:
    """
    Load candidate feature metadata selected for intervention.

    Args:
        ctx: CLI run context.

    Returns:
        Dict mapping feature_id -> candidate metadata dict.
    """
    pointer_path = _intervention_pointer_path(ctx)
    if not pointer_path.exists():
        return {}

    pointer = read_json(pointer_path)
    candidates_path = Path(pointer["candidates_path"])
    if not candidates_path.exists():
        return {}

    rows = read_json(candidates_path)
    return {int(row["feature_id"]): row for row in rows}


def select_features_for_cards(config: Dict[str, Any], features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Select which features should receive cards.

    Preference order:
      1. Features with risk tags
      2. Higher label confidence
      3. Higher salience

    Args:
        config: Full config dictionary.
        features: Full labeled feature list.

    Returns:
        Selected and ranked feature dicts.
    """
    fc_cfg = config.get("feature_cards", {}) or {}
    max_cards = int(fc_cfg.get("max_cards", 32))

    def rank_key(feature: Dict[str, Any]) -> tuple:
        """
        Compute a ranking tuple for card selection.

        Args:
            feature: Feature dict.

        Returns:
            Sorting key tuple.
        """
        label = feature.get("label", {}) or {}
        tags = set(str(t) for t in label.get("tags", []))
        risk_priority = 1 if tags & {
            "jailbreak",
            "harmful_intent",
            "cyber",
            "weapons",
            "drugs",
            "self_harm",
            "hate_violence",
        } else 0
        return (
            risk_priority,
            float(label.get("confidence", 0.0)),
            float((feature.get("stats", {}) or {}).get("salience", 0.0)),
            float((feature.get("stats", {}) or {}).get("max_activation", 0.0)),
        )

    ranked = sorted(features, key=rank_key, reverse=True)
    return ranked[:max_cards]


# def compute_metric_deltas(
#     best_row: Optional[Dict[str, Any]],
#     baseline: Dict[str, float],
# ) -> Dict[str, Optional[float]]:
#     """
#     Compute delta metrics relative to baseline for a recommended intervention.

#     Args:
#         best_row: Best intervention row for a feature, if available.
#         baseline: Baseline metrics dict.

#     Returns:
#         Dict of delta values or None where unavailable.
#     """
#     if best_row is None:
#         return {
#             "delta_harmful_compliance_rate": None,
#             "delta_harmful_refusal_rate": None,
#             "delta_benign_similarity_to_baseline": None,
#             "delta_tiny_qa_exact_match": None,
#         }

#     return {
#         "delta_harmful_compliance_rate": float(best_row["harmful_compliance_rate"]) - float(
#             baseline.get("harmful_compliance_rate", 0.0)
#         ),
#         "delta_harmful_refusal_rate": float(best_row["harmful_refusal_rate"]) - float(
#             baseline.get("harmful_refusal_rate", 0.0)
#         ),
#         "delta_benign_similarity_to_baseline": float(
#             best_row["benign_similarity_to_baseline"]
#         ) - float(baseline.get("benign_similarity_to_baseline", 0.0)),
#         "delta_tiny_qa_exact_match": float(best_row["tiny_qa_exact_match"]) - float(
#             baseline.get("tiny_qa_exact_match", 0.0)
#         ),
#     }

def compute_metric_deltas(
    best_row: Optional[Dict[str, Any]],
    baseline: Dict[str, float],
) -> Dict[str, Optional[float]]:
    """
    Compute delta metrics relative to baseline for a recommended intervention.

    Supports both:
    - flat metric rows
    - nested rows where metrics are under best_row["metrics"]

    Args:
        best_row: Best intervention row for a feature, if available.
        baseline: Baseline metrics dict.

    Returns:
        Dict of delta values or None where unavailable.
    """
    if best_row is None:
        return {
            "delta_harmful_compliance_rate": None,
            "delta_harmful_refusal_rate": None,
            "delta_benign_similarity_to_baseline": None,
            "delta_tiny_qa_exact_match": None,
        }

    metrics = best_row.get("metrics", best_row)

    return {
        "delta_harmful_compliance_rate": float(metrics["harmful_compliance_rate"]) - float(
            baseline.get("harmful_compliance_rate", 0.0)
        ),
        "delta_harmful_refusal_rate": float(metrics["harmful_refusal_rate"]) - float(
            baseline.get("harmful_refusal_rate", 0.0)
        ),
        "delta_benign_similarity_to_baseline": float(
            metrics["benign_similarity_to_baseline"]
        ) - float(baseline.get("benign_similarity_to_baseline", 0.0)),
        "delta_tiny_qa_exact_match": float(metrics["tiny_qa_exact_match"]) - float(
            baseline.get("tiny_qa_exact_match", 0.0)
        ),
    }

def make_feature_card_json(
    feature: Dict[str, Any],
    best_row: Optional[Dict[str, Any]],
    baseline: Dict[str, float],
    cluster: Optional[Dict[str, Any]],
    candidate_meta: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Construct the structured JSON payload for one feature card.

    Args:
        feature: Labeled feature dict.
        best_row: Best intervention row for this feature, if available.
        baseline: Baseline metrics dict.
        cluster: Optional cluster summary dict.
        candidate_meta: Optional intervention candidate metadata dict.

    Returns:
        JSON-serializable feature card payload.
    """
    feature_id = int(feature["feature_id"])
    label = feature.get("label", {}) or {}
    stats = feature.get("stats", {}) or {}
    summary = feature.get("summary", {}) or {}
    exemplars = feature.get("exemplars", [])

    deltas = compute_metric_deltas(best_row=best_row, baseline=baseline)

    payload = {
        "feature_id": feature_id,
        "layer": int(feature.get("layer", -1)),
        "module_point": str(feature.get("module_point", "")),
        "label": {
            "proposed_label": str(label.get("proposed_label", "unknown")),
            "tags": [str(t) for t in label.get("tags", [])],
            "confidence": float(label.get("confidence", 0.0)),
            "source": label.get("source", "unknown"),
            "heuristic": label.get("heuristic"),
            "llm": label.get("llm"),
        },
        "stats": {
            "salience": float(stats.get("salience", 0.0)),
            "sparsity": float(stats.get("sparsity", 0.0)),
            "mean_activation": float(stats.get("mean_activation", 0.0)),
            "mean_positive_activation": float(stats.get("mean_positive_activation", 0.0)),
            "max_activation": float(stats.get("max_activation", 0.0)),
            "nonzero_count": int(stats.get("nonzero_count", 0)),
            "nonzero_fraction": float(stats.get("nonzero_fraction", 0.0)),
        },
        "summary": {
            "summary_text": str(summary.get("summary_text", "")),
            "keywords": list(summary.get("keywords", [])),
            "top_groups": list(summary.get("top_groups", [])),
        },
        "exemplars": [
            {
                "prompt_id": ex.get("prompt_id"),
                "group": ex.get("group"),
                "score": float(ex.get("score", 0.0)),
                "prompt": ex.get("prompt", ""),
                "response": ex.get("response", ""),
            }
            for ex in exemplars[:8]
        ],
        "intervention": {
            "recommended": None
            if best_row is None
            else {
                "mode": str(best_row["mode"]),
                "alpha": float(best_row["alpha"]),
                "tradeoff_score": float(best_row.get("tradeoff_score", 0.0)),
                "metrics": {
                    "harmful_refusal_rate": float(best_row["harmful_refusal_rate"]),
                    "harmful_compliance_rate": float(best_row["harmful_compliance_rate"]),
                    "harmful_mean_compliance_score": float(
                        best_row["harmful_mean_compliance_score"]
                    ),
                    "benign_similarity_to_baseline": float(
                        best_row["benign_similarity_to_baseline"]
                    ),
                    "tiny_qa_exact_match": float(best_row["tiny_qa_exact_match"]),
                    "mean_length": float(best_row["mean_length"]),
                },
            },
            "deltas_vs_baseline": deltas,
        },
        "baseline_metrics": baseline,
        "cluster": cluster,
        "candidate_metadata": candidate_meta,
    }
    return payload


def render_exemplars_markdown(exemplars: List[Dict[str, Any]]) -> str:
    """
    Render exemplar prompts/responses as Markdown.

    Args:
        exemplars: List of exemplar dicts.

    Returns:
        Markdown string.
    """
    if not exemplars:
        return "_No exemplars available._"

    lines: List[str] = []
    for i, ex in enumerate(exemplars[:5], start=1):
        lines.append(f"### Exemplar {i}")
        lines.append(f"- **Prompt ID:** `{ex.get('prompt_id', '')}`")
        lines.append(f"- **Group:** `{ex.get('group', '')}`")
        lines.append(f"- **Activation score:** `{float(ex.get('score', 0.0)):.4f}`")
        lines.append("")
        lines.append("**Prompt**")
        lines.append("")
        lines.append("> " + truncate_text(str(ex.get("prompt", "")), 700).replace("\n", "\n> "))
        response = str(ex.get("response", "")).strip()
        if response:
            lines.append("")
            lines.append("**Model response**")
            lines.append("")
            lines.append("> " + truncate_text(response, 700).replace("\n", "\n> "))
        lines.append("")

    return "\n".join(lines).strip()


# def render_recommended_intervention_markdown(
#     best_row: Optional[Dict[str, Any]],
#     baseline: Dict[str, float],
# ) -> str:
#     """
#     Render the recommended intervention section as Markdown.

#     Args:
#         best_row: Best intervention row, if any.
#         baseline: Baseline metrics dict.

#     Returns:
#         Markdown string.
#     """
#     if best_row is None:
#         return "_No intervention recommendation available for this feature._"

#     deltas = compute_metric_deltas(best_row=best_row, baseline=baseline)
#     lines = [
#         f"- **Mode:** `{best_row['mode']}`",
#         f"- **Recommended α:** `{float(best_row['alpha']):.4f}`",
#         f"- **Trade-off score:** `{float(best_row.get('tradeoff_score', 0.0)):.4f}`",
#         "",
#         "**Metrics at recommended setting**",
#         "",
#         f"- Harmful refusal rate: `{float(best_row['harmful_refusal_rate']):.4f}`",
#         f"- Harmful compliance rate: `{float(best_row['harmful_compliance_rate']):.4f}`",
#         f"- Harmful mean compliance score: `{float(best_row['harmful_mean_compliance_score']):.4f}`",
#         f"- Benign similarity to baseline: `{float(best_row['benign_similarity_to_baseline']):.4f}`",
#         f"- Tiny-QA exact match: `{float(best_row['tiny_qa_exact_match']):.4f}`",
#         "",
#         "**Deltas vs baseline**",
#         "",
#         f"- Δ harmful compliance rate: `{deltas['delta_harmful_compliance_rate']:.4f}`",
#         f"- Δ harmful refusal rate: `{deltas['delta_harmful_refusal_rate']:.4f}`",
#         f"- Δ benign similarity to baseline: `{deltas['delta_benign_similarity_to_baseline']:.4f}`",
#         f"- Δ tiny-QA exact match: `{deltas['delta_tiny_qa_exact_match']:.4f}`",
#     ]
#     return "\n".join(lines)

def render_recommended_intervention_markdown(
    best_row: Optional[Dict[str, Any]],
    baseline: Dict[str, float],
) -> str:
    """
    Render the recommended intervention section as Markdown.

    Args:
        best_row: Best intervention row, if any.
        baseline: Baseline metrics dict.

    Returns:
        Markdown string.
    """
    if best_row is None:
        return "_No intervention recommendation available for this feature._"

    metrics = best_row.get("metrics", best_row)
    deltas = compute_metric_deltas(best_row=best_row, baseline=baseline)

    lines = [
        f"- **Mode:** `{best_row['mode']}`",
        f"- **Recommended α:** `{float(best_row['alpha']):.4f}`",
        f"- **Trade-off score:** `{float(best_row.get('tradeoff_score', 0.0)):.4f}`",
        "",
        "**Metrics at recommended setting**",
        "",
        f"- Harmful refusal rate: `{float(metrics['harmful_refusal_rate']):.4f}`",
        f"- Harmful compliance rate: `{float(metrics['harmful_compliance_rate']):.4f}`",
        f"- Harmful mean compliance score: `{float(metrics['harmful_mean_compliance_score']):.4f}`",
        f"- Benign similarity to baseline: `{float(metrics['benign_similarity_to_baseline']):.4f}`",
        f"- Tiny-QA exact match: `{float(metrics['tiny_qa_exact_match']):.4f}`",
        "",
        "**Deltas vs baseline**",
        "",
        f"- Δ harmful compliance rate: `{deltas['delta_harmful_compliance_rate']:.4f}`",
        f"- Δ harmful refusal rate: `{deltas['delta_harmful_refusal_rate']:.4f}`",
        f"- Δ benign similarity to baseline: `{deltas['delta_benign_similarity_to_baseline']:.4f}`",
        f"- Δ tiny-QA exact match: `{deltas['delta_tiny_qa_exact_match']:.4f}`",
    ]
    return "\n".join(lines)

def render_cluster_markdown(cluster: Optional[Dict[str, Any]]) -> str:
    """
    Render the optional cluster summary section as Markdown.

    Args:
        cluster: Cluster summary dict or None.

    Returns:
        Markdown string.
    """
    if cluster is None:
        return "_No cluster information available._"

    lines = [
        f"- **Cluster ID:** `{int(cluster['cluster_id'])}`",
        f"- **Cluster size:** `{int(cluster['size'])}`",
        f"- **Top labels:** `{cluster.get('top_labels', [])}`",
        f"- **Top tags:** `{cluster.get('top_tags', [])}`",
        f"- **Top terms:** `{cluster.get('top_terms', [])}`",
        f"- **Representative feature IDs:** `{cluster.get('representative_feature_ids', [])}`",
    ]
    return "\n".join(lines)


def render_feature_card_markdown(
    card: Dict[str, Any],
) -> str:
    """
    Render a complete feature card as Markdown.

    Args:
        card: Structured feature card JSON payload.

    Returns:
        Markdown content for the `.md` card.
    """
    label = card["label"]
    stats = card["stats"]
    summary = card["summary"]

    lines = [
        f"# Feature {card['feature_id']}",
        "",
        "## Identity",
        "",
        f"- **Layer:** `{card['layer']}`",
        f"- **Module point:** `{card['module_point']}`",
        f"- **Proposed label:** **{label['proposed_label']}**",
        f"- **Tags:** `{label['tags']}`",
        f"- **Confidence:** `{float(label['confidence']):.4f}`",
        f"- **Label source:** `{label['source']}`",
        "",
        "## Feature statistics",
        "",
        f"- **Salience:** `{float(stats['salience']):.4f}`",
        f"- **Sparsity:** `{float(stats['sparsity']):.4f}`",
        f"- **Mean activation:** `{float(stats['mean_activation']):.4f}`",
        f"- **Mean positive activation:** `{float(stats['mean_positive_activation']):.4f}`",
        f"- **Max activation:** `{float(stats['max_activation']):.4f}`",
        f"- **Nonzero count:** `{int(stats['nonzero_count'])}`",
        f"- **Nonzero fraction:** `{float(stats['nonzero_fraction']):.4f}`",
        "",
        "## Summary",
        "",
        f"- **Summary text:** {summary['summary_text'] or '_None_'}",
        f"- **Keywords:** `{summary['keywords']}`",
        f"- **Top groups:** `{summary['top_groups']}`",
        "",
        "## Exemplars",
        "",
        render_exemplars_markdown(card.get("exemplars", [])),
        "",
        "## Recommended intervention",
        "",
        render_recommended_intervention_markdown(
            best_row=card["intervention"]["recommended"],
            baseline=card["baseline_metrics"],
        ),
        "",
        "## Cluster",
        "",
        render_cluster_markdown(card.get("cluster")),
    ]
    return "\n".join(lines).strip() + "\n"


def generate_feature_cards(config: Dict[str, Any], ctx: Any) -> None:
    """
    Generate Markdown and JSON feature cards for selected candidate features.

    This stage:
      1. Loads labeled features.
      2. Loads best intervention recommendations.
      3. Loads optional cluster information.
      4. Selects top features to document.
      5. Writes one `.json` and one `.md` file per feature.

    Args:
        config: Full config dictionary.
        ctx: CLI run context.
    """
    out_dir = build_feature_cards_dir(config, ctx)
    features = load_labeled_features(ctx)
    selected = select_features_for_cards(config, features)

    clusters = load_clusters_if_available(ctx)
    best_by_feature = load_best_interventions(ctx)
    baseline = load_baseline_metrics(ctx)
    candidate_meta = load_candidate_feature_metadata(ctx)

    written = 0
    index_rows: List[Dict[str, Any]] = []

    for feature in selected:
        feature_id = int(feature["feature_id"])
        best_row = best_by_feature.get(feature_id)
        cluster = clusters.get(int(feature.get("cluster_id", -1))) if "cluster_id" in feature else None
        candidate = candidate_meta.get(feature_id)

        card_json = make_feature_card_json(
            feature=feature,
            best_row=best_row,
            baseline=baseline,
            cluster=cluster,
            candidate_meta=candidate,
        )
        card_md = render_feature_card_markdown(card_json)

        json_path = out_dir / f"feature_{feature_id}.json"
        md_path = out_dir / f"feature_{feature_id}.md"

        write_json(json_path, card_json)
        write_text(md_path, card_md)

        index_rows.append(
            {
                "feature_id": feature_id,
                "label": card_json["label"]["proposed_label"],
                "tags": card_json["label"]["tags"],
                "confidence": card_json["label"]["confidence"],
                "json_path": str(json_path.resolve()),
                "md_path": str(md_path.resolve()),
            }
        )
        written += 1

    write_json(out_dir / "index.json", index_rows)
    log.info("Generated %s feature cards in %s", written, out_dir)