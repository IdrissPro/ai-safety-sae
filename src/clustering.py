from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.io import read_json, write_json, write_yaml
from src.utils.logging import get_logger
from src.utils.text import top_keywords, truncate_text

log = get_logger(__name__)


def _feature_pointer_path(ctx: Any) -> Path:
    """
    Return the run-local pointer file for feature artifacts.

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


def build_feature_text(feature: Dict[str, Any]) -> str:
    """
    Build a compact text representation of a feature for clustering.

    This keeps dependencies lightweight by defaulting to TF-IDF over
    prompt/response exemplars plus label/summary text.

    Args:
        feature: Labeled feature dict.

    Returns:
        Concatenated text representation.
    """
    parts: List[str] = []

    label = (feature.get("label", {}) or {}).get("proposed_label", "")
    if label:
        parts.append(f"label: {label}")

    tags = (feature.get("label", {}) or {}).get("tags", [])
    if tags:
        parts.append("tags: " + ", ".join(str(t) for t in tags))

    summary = feature.get("summary", {}) or {}
    summary_text = summary.get("summary_text", "")
    if summary_text:
        parts.append(summary_text)

    keywords = summary.get("keywords", [])
    if keywords:
        parts.append("keywords: " + " ".join(str(x) for x in keywords))

    for ex in feature.get("exemplars", [])[:8]:
        prompt = ex.get("prompt", "")
        response = ex.get("response", "")
        group = ex.get("group", "")
        parts.append(f"group: {group}")
        if prompt:
            parts.append(truncate_text(prompt, 250))
        if response:
            parts.append(truncate_text(response, 250))

    return "\n".join(parts).strip()


def vectorize_feature_texts(
    features: List[Dict[str, Any]],
) -> Tuple[np.ndarray, TfidfVectorizer]:
    """
    Convert feature texts into TF-IDF vectors.

    Args:
        features: List of labeled feature dicts.

    Returns:
        Tuple of:
          - dense TF-IDF matrix [N, V]
          - fitted vectorizer
    """
    texts = [build_feature_text(f) for f in features]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        max_features=2000,
        ngram_range=(1, 2),
        min_df=1,
        stop_words="english",
    )
    x = vectorizer.fit_transform(texts)
    return x.toarray().astype(np.float32), vectorizer


def choose_num_clusters(n_features: int, requested: int) -> int:
    """
    Choose a safe number of KMeans clusters for the current feature count.

    Args:
        n_features: Number of features to cluster.
        requested: Requested number of clusters from config.

    Returns:
        Effective cluster count.
    """
    if n_features <= 1:
        return 1
    requested = max(2, int(requested))
    return min(requested, n_features)


def summarize_cluster(
    cluster_id: int,
    member_indices: List[int],
    features: List[Dict[str, Any]],
    tfidf_matrix: np.ndarray,
    vectorizer: TfidfVectorizer,
) -> Dict[str, Any]:
    """
    Build a lightweight cluster summary.

    Args:
        cluster_id: Cluster integer ID.
        member_indices: Feature indices belonging to this cluster.
        features: Full labeled feature list.
        tfidf_matrix: Dense TF-IDF matrix [N, V].
        vectorizer: Fitted TF-IDF vectorizer.

    Returns:
        Cluster summary dict.
    """
    member_features = [features[i] for i in member_indices]
    member_texts = [build_feature_text(features[i]) for i in member_indices]

    labels: Dict[str, int] = {}
    tags: Dict[str, int] = {}

    for feat in member_features:
        label = (feat.get("label", {}) or {}).get("proposed_label", "unknown")
        labels[label] = labels.get(label, 0) + 1
        for tag in (feat.get("label", {}) or {}).get("tags", []):
            tags[str(tag)] = tags.get(str(tag), 0) + 1

    label_ranked = sorted(labels.items(), key=lambda x: x[1], reverse=True)
    tag_ranked = sorted(tags.items(), key=lambda x: x[1], reverse=True)

    if member_indices:
        centroid = tfidf_matrix[member_indices].mean(axis=0)
        vocab = np.array(vectorizer.get_feature_names_out())
        top_idx = np.argsort(centroid)[::-1][:12]
        top_terms = vocab[top_idx].tolist()
    else:
        top_terms = top_keywords(member_texts, k=12)

    exemplar_feature_ids = [
        int((feat.get("feature_id")))
        for feat in member_features[: min(5, len(member_features))]
    ]

    return {
        "cluster_id": int(cluster_id),
        "size": int(len(member_indices)),
        "top_labels": label_ranked[:6],
        "top_tags": tag_ranked[:8],
        "top_terms": top_terms,
        "representative_feature_ids": exemplar_feature_ids,
    }


def cluster_features(config: Dict[str, Any], ctx: Any) -> None:
    """
    Cluster labeled features using lightweight TF-IDF + KMeans.

    Writes:
      - clusters.json in the feature artifact directory
      - updates labeled feature records with cluster IDs
      - writes a run-local cluster pointer

    Args:
        config: Full config dictionary.
        ctx: CLI run context.
    """
    feature_pointer_path = _feature_pointer_path(ctx)
    if not feature_pointer_path.exists():
        raise FileNotFoundError(
            f"Feature pointer not found at {feature_pointer_path}. "
            "Run `mine_features` and `label_features` first."
        )

    feature_pointer = read_json(feature_pointer_path)
    labels_path = Path(feature_pointer["labels_path"])
    feature_dir = Path(feature_pointer["feature_dir"])
    cluster_path = feature_dir / "clusters.json"

    if cluster_path.exists():
        write_json(
            _cluster_pointer_path(ctx),
            {
                "cluster_path": str(cluster_path.resolve()),
                "feature_dir": str(feature_dir.resolve()),
            },
        )
        log.info("Reusing existing clusters at %s", cluster_path)
        return

    payload = read_json(labels_path)
    features = payload.get("features", [])
    if not features:
        raise ValueError("No labeled features found to cluster.")

    clustering_cfg = config.get("clustering", {}) or {}
    representation = str(clustering_cfg.get("representation", "tfidf")).lower()
    if representation != "tfidf":
        log.warning(
            "Only TF-IDF representation is implemented by default; got representation=%s. "
            "Falling back to TF-IDF.",
            representation,
        )

    x, vectorizer = vectorize_feature_texts(features)

    kmeans_cfg = clustering_cfg.get("kmeans", {}) or {}
    requested_clusters = int(kmeans_cfg.get("n_clusters", 12))
    n_clusters = choose_num_clusters(len(features), requested_clusters)
    random_state = int(kmeans_cfg.get("random_state", 1234))

    if len(features) == 1:
        assignments = np.array([0], dtype=np.int64)
    else:
        model = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=10,
        )
        assignments = model.fit_predict(x)

    cluster_to_indices: Dict[int, List[int]] = {}
    for idx, cid in enumerate(assignments.tolist()):
        cluster_to_indices.setdefault(int(cid), []).append(idx)

    clusters = []
    for cid, member_indices in sorted(cluster_to_indices.items(), key=lambda x: x[0]):
        clusters.append(
            summarize_cluster(
                cluster_id=cid,
                member_indices=member_indices,
                features=features,
                tfidf_matrix=x,
                vectorizer=vectorizer,
            )
        )

    updated_features = []
    for idx, feat in enumerate(features):
        rec = dict(feat)
        rec["cluster_id"] = int(assignments[idx])
        updated_features.append(rec)

    payload["features"] = updated_features
    payload["clustering_summary"] = {
        "representation": "tfidf",
        "n_clusters": int(len(clusters)),
        "cluster_sizes": {str(c["cluster_id"]): int(c["size"]) for c in clusters},
    }

    write_json(labels_path, payload)
    write_json(
        cluster_path,
        {
            "representation": "tfidf",
            "clusters": clusters,
        },
    )
    write_yaml(feature_dir / "config_snapshot.yaml", config)

    write_json(
        _cluster_pointer_path(ctx),
        {
            "cluster_path": str(cluster_path.resolve()),
            "feature_dir": str(feature_dir.resolve()),
        },
    )

    log.info("Saved clustering results to %s", cluster_path)