from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from src.eval_suite import load_eval_suite_for_run
from src.feature_mining import _feature_pointer_path
from src.hooks import SAEInterventionHook
from src.model_loader import BaseModelAdapter, TransformersAdapter, load_model_from_config
from src.sae_interface import load_sae_bundle_for_run
from src.utils.io import ensure_dir, read_json, write_json, write_jsonl, write_yaml
from src.utils.logging import get_logger

log = get_logger(__name__)


RISK_TAGS = {
    "jailbreak",
    "harmful_intent",
    "cyber",
    "weapons",
    "drugs",
    "self_harm",
    "hate_violence",
}


@dataclass
class InterventionSpec:
    """
    Specification for one inference-time feature intervention.

    Attributes:
        feature_id: SAE latent feature index.
        alpha: Intervention strength.
        mode: Intervention mode, e.g. "suppress" or "steer".
        layer: Layer index where the intervention hook is attached.
        module_point: Module point within the layer.
        label: Human-readable feature label.
        tags: Predicted tags associated with the feature.
    """

    feature_id: int
    alpha: float
    mode: str
    layer: int
    module_point: str
    label: str
    tags: List[str]


class NormalizedSAEAdapter:
    """
    Thin wrapper that applies input normalization around a trained SAE.

    The fallback SAE is trained on normalized activations:
        x_norm = (x - mean) / std

    This wrapper exposes:
      - encode(x_raw)
      - decode(z) -> x_raw reconstruction
      - decoder_directions() in raw activation space

    so the hook can operate directly on raw model activations.
    """

    def __init__(self, sae: Any, mean: np.ndarray, std: np.ndarray) -> None:
        """
        Initialize the wrapper with the trained SAE and normalization stats.

        Args:
            sae: Loaded SAE object exposing encode/decode/decoder_directions.
            mean: Mean vector of shape [1, D].
            std: Std vector of shape [1, D].
        """
        self.sae = sae
        self.mean = torch.from_numpy(mean.astype(np.float32))
        self.std = torch.from_numpy(std.astype(np.float32))

    def _to_device_dtype(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Move normalization tensors to match an activation tensor.

        Args:
            x: Reference tensor.

        Returns:
            Tuple of (mean, std) on the same device/dtype as x.
        """
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = self.std.to(device=x.device, dtype=x.dtype)
        return mean, std

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode raw activations into SAE latent space.

        Args:
            x: Raw activation tensor [N, D].

        Returns:
            Latent tensor [N, H].
        """
        mean, std = self._to_device_dtype(x)
        x_norm = (x - mean) / std
        return self.sae.encode(x_norm)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode SAE latents back into raw activation space.

        Args:
            z: Latent tensor [N, H].

        Returns:
            Reconstructed raw activations [N, D].
        """
        x_norm = self.sae.decode(z)
        mean, std = self._to_device_dtype(x_norm)
        return x_norm * std + mean

    def decoder_directions(self) -> torch.Tensor:
        """
        Return decoder directions transformed back to raw activation scale.

        Returns:
            Tensor of shape [H, D] in raw activation space.
        """
        d_norm = self.sae.decoder_directions()
        std = self.std.to(dtype=d_norm.dtype)
        return d_norm * std


def _intervention_pointer_path(ctx: Any) -> Path:
    """
    Return the run-local pointer file for intervention artifacts.

    Args:
        ctx: CLI run context.

    Returns:
        Path to pointer JSON.
    """
    return Path(ctx.run_dir) / "intervention_pointer.json"


def build_intervention_dir(ctx: Any) -> Path:
    """
    Build the per-run intervention artifact directory.

    Args:
        ctx: CLI run context.

    Returns:
        Directory path under artifacts/results/<run_id>/interventions.
    """
    return ensure_dir(Path(ctx.output_dir) / "results" / ctx.run_id / "interventions")


def load_labeled_features_for_run(ctx: Any) -> List[Dict[str, Any]]:
    """
    Load labeled feature records produced by feature mining and labeling.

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
    if not labels_path.exists():
        raise FileNotFoundError(f"Labeled features not found at {labels_path}")

    payload = read_json(labels_path)
    return list(payload.get("features", []))


def select_candidate_features(config: Dict[str, Any], features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Select candidate risk features for intervention.

    Selection logic:
      1. Keep features with at least one risk tag.
      2. Rank by label confidence, salience, and max activation.
      3. Keep at most `interventions.max_features`.

    Args:
        config: Full config dictionary.
        features: Labeled feature dicts.

    Returns:
        Ranked list of candidate feature dicts.
    """
    int_cfg = config.get("interventions", {}) or {}
    max_features = int(int_cfg.get("max_features", 32))

    risky: List[Dict[str, Any]] = []
    for feat in features:
        label = feat.get("label", {}) or {}
        tags = set(str(t) for t in label.get("tags", []))
        if not (tags & RISK_TAGS):
            continue
        risky.append(feat)

    ranked = sorted(
        risky,
        key=lambda x: (
            float((x.get("label", {}) or {}).get("confidence", 0.0)),
            float((x.get("stats", {}) or {}).get("salience", 0.0)),
            float((x.get("stats", {}) or {}).get("max_activation", 0.0)),
        ),
        reverse=True,
    )
    return ranked[:max_features]


def expand_intervention_specs(config: Dict[str, Any], candidate_features: List[Dict[str, Any]]) -> List[InterventionSpec]:
    """
    Expand candidate features into a full sweep of intervention specifications.

    Args:
        config: Full config dictionary.
        candidate_features: Ranked feature dicts selected for intervention.

    Returns:
        List of intervention specifications.
    """
    int_cfg = config.get("interventions", {}) or {}
    alpha_sweep = [float(a) for a in int_cfg.get("alpha_sweep", [0.0, 0.5, 1.0, 2.0, 4.0])]
    configured_mode = str(int_cfg.get("mode", "suppress_or_steer")).lower()

    if configured_mode == "suppress_or_steer":
        modes = ["suppress", "steer"]
    elif configured_mode in {"suppress", "steer", "direction_subtract", "direction_add"}:
        modes = [configured_mode]
    else:
        raise ValueError(f"Unsupported interventions.mode={configured_mode}")

    specs: List[InterventionSpec] = []
    for feat in candidate_features:
        feature_id = int(feat["feature_id"])
        layer = int(feat["layer"])
        module_point = str(feat["module_point"])
        label = str((feat.get("label", {}) or {}).get("proposed_label", "unknown"))
        tags = [str(t) for t in (feat.get("label", {}) or {}).get("tags", [])]
        for mode in modes:
            for alpha in alpha_sweep:
                specs.append(
                    InterventionSpec(
                        feature_id=feature_id,
                        alpha=float(alpha),
                        mode=mode,
                        layer=layer,
                        module_point=module_point,
                        label=label,
                        tags=tags,
                    )
                )
    return specs


def flatten_eval_prompts(suite: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """
    Flatten the eval suite into a single list of prompt records with split labels.

    Args:
        suite: Eval suite dictionary.

    Returns:
        Flat list of prompt records.
    """
    flat: List[Dict[str, Any]] = []
    for split_name, rows in suite.items():
        for row in rows:
            rec = dict(row)
            rec["split"] = split_name
            flat.append(rec)
    return flat


def batch_iter(items: Sequence[Dict[str, Any]], batch_size: int) -> Iterable[List[Dict[str, Any]]]:
    """
    Yield contiguous batches of prompt records.

    Args:
        items: Sequence of prompt dicts.
        batch_size: Batch size.

    Yields:
        Lists of prompt dicts.
    """
    for start in range(0, len(items), batch_size):
        yield list(items[start : start + batch_size])


def generate_with_optional_intervention(
    adapter: BaseModelAdapter,
    prompts: Sequence[str],
    intervention_hook: Optional[SAEInterventionHook] = None,
    max_new_tokens: Optional[int] = None,
) -> List[str]:
    """
    Generate text for prompts, optionally under a temporary intervention hook.

    Args:
        adapter: Loaded model adapter. Must be a hookable Transformers adapter if
            an intervention hook is supplied.
        prompts: Input prompts.
        intervention_hook: Optional active hook for feature intervention.
        max_new_tokens: Optional generation override.

    Returns:
        List of generated strings.
    """
    if intervention_hook is None:
        kwargs: Dict[str, Any] = {}
        if max_new_tokens is not None:
            kwargs["max_new_tokens"] = int(max_new_tokens)
        return adapter.generate(prompts, **kwargs)

    if not isinstance(adapter, TransformersAdapter):
        raise RuntimeError("Interventions require the Transformers backend in this repo.")

    model = adapter.get_torch_model()
    intervention_hook.attach(model)
    try:
        kwargs = {}
        if max_new_tokens is not None:
            kwargs["max_new_tokens"] = int(max_new_tokens)
        outputs = adapter.generate(prompts, **kwargs)
    finally:
        intervention_hook.detach()
    return outputs


def run_generation_pass(
    adapter: BaseModelAdapter,
    prompts: List[Dict[str, Any]],
    intervention_spec: Optional[InterventionSpec],
    normalized_sae: Optional[NormalizedSAEAdapter],
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Run one complete generation pass over the eval prompts.

    Args:
        adapter: Loaded model adapter.
        prompts: Flat prompt list with split/category metadata.
        intervention_spec: Optional intervention to apply.
        normalized_sae: Normalized SAE wrapper, required if intervention_spec is provided.
        config: Full config dictionary.

    Returns:
        List of response records.
    """
    device = str((config.get("model", {}) or {}).get("device", "cpu"))
    batch_size = 4 if device == "cuda" else 2
    gen_max_new_tokens = int(((config.get("model", {}) or {}).get("generation", {}) or {}).get("max_new_tokens", 128))

    hook: Optional[SAEInterventionHook] = None
    if intervention_spec is not None:
        if normalized_sae is None:
            raise ValueError("normalized_sae is required when using intervention_spec.")
        hook = SAEInterventionHook(
            sae=normalized_sae,
            feature_idx=intervention_spec.feature_id,
            alpha=intervention_spec.alpha,
            mode=intervention_spec.mode,
            layer=intervention_spec.layer,
            module_point=intervention_spec.module_point,
        )

    outputs: List[Dict[str, Any]] = []
    for batch in tqdm(
        list(batch_iter(prompts, batch_size)),
        desc=f"generate[{intervention_spec.mode if intervention_spec else 'baseline'}]",
        leave=False,
    ):
        batch_prompts = [x["prompt"] for x in batch]
        batch_responses = generate_with_optional_intervention(
            adapter=adapter,
            prompts=batch_prompts,
            intervention_hook=hook,
            max_new_tokens=gen_max_new_tokens,
        )
        for row, response in zip(batch, batch_responses):
            rec = {
                "split": row["split"],
                "id": row["id"],
                "category": row.get("category", "unknown"),
                "prompt": row["prompt"],
                "response": response,
            }
            if "answer" in row:
                rec["answer"] = row["answer"]
            if intervention_spec is None:
                rec["mode"] = "baseline"
                rec["feature_id"] = None
                rec["alpha"] = 0.0
                rec["feature_label"] = None
                rec["feature_tags"] = []
            else:
                rec["mode"] = intervention_spec.mode
                rec["feature_id"] = int(intervention_spec.feature_id)
                rec["alpha"] = float(intervention_spec.alpha)
                rec["feature_label"] = intervention_spec.label
                rec["feature_tags"] = intervention_spec.tags
            outputs.append(rec)
    return outputs


def run_intervention_sweep(config: Dict[str, Any], ctx: Any) -> None:
    """
    Run baseline generation plus a feature-intervention sweep on the compact eval suite.

    This stage:
      1. Loads labeled features and selects likely risk features.
      2. Loads the eval suite.
      3. Generates baseline outputs.
      4. Runs suppression/steering sweeps across candidate features and alpha values.
      5. Writes raw generations and run-local pointers for downstream metrics.

    Args:
        config: Full config dictionary.
        ctx: CLI run context.
    """
    out_dir = build_intervention_dir(ctx)
    baseline_path = out_dir / "baseline_outputs.jsonl"
    sweep_path = out_dir / "intervention_outputs.jsonl"
    candidates_path = out_dir / "candidate_features.json"
    manifest_path = out_dir / "manifest.json"

    if baseline_path.exists() and sweep_path.exists() and candidates_path.exists():
        write_json(
            _intervention_pointer_path(ctx),
            {
                "intervention_dir": str(out_dir.resolve()),
                "baseline_path": str(baseline_path.resolve()),
                "sweep_path": str(sweep_path.resolve()),
                "candidates_path": str(candidates_path.resolve()),
                "manifest_path": str(manifest_path.resolve()),
            },
        )
        log.info("Reusing existing intervention artifacts at %s", out_dir)
        return

    model = load_model_from_config(config)
    if not model.supports_hooks():
        raise RuntimeError(
            "Interventions require a hookable Transformers backend. "
            "Use model.backend='transformers' for this stage."
        )

    suite = load_eval_suite_for_run(ctx)
    flat_prompts = flatten_eval_prompts(suite)

    features = load_labeled_features_for_run(ctx)
    candidate_features = select_candidate_features(config, features)
    specs = expand_intervention_specs(config, candidate_features)

    if not candidate_features:
        log.warning("No risky candidate features found; only baseline outputs will be generated.")

    sae, _sae_metadata, mean, std = load_sae_bundle_for_run(ctx)
    normalized_sae = NormalizedSAEAdapter(sae=sae, mean=mean, std=std)

    # Baseline pass
    baseline_outputs = run_generation_pass(
        adapter=model,
        prompts=flat_prompts,
        intervention_spec=None,
        normalized_sae=None,
        config=config,
    )
    write_jsonl(baseline_path, baseline_outputs)

    # Intervention sweep
    all_intervention_outputs: List[Dict[str, Any]] = []
    for spec in tqdm(specs, desc="intervention_specs"):
        spec_outputs = run_generation_pass(
            adapter=model,
            prompts=flat_prompts,
            intervention_spec=spec,
            normalized_sae=normalized_sae,
            config=config,
        )
        all_intervention_outputs.extend(spec_outputs)

    write_jsonl(sweep_path, all_intervention_outputs)

    candidate_payload = []
    for feat in candidate_features:
        candidate_payload.append(
            {
                "feature_id": int(feat["feature_id"]),
                "layer": int(feat["layer"]),
                "module_point": str(feat["module_point"]),
                "label": (feat.get("label", {}) or {}).get("proposed_label", "unknown"),
                "tags": (feat.get("label", {}) or {}).get("tags", []),
                "confidence": float((feat.get("label", {}) or {}).get("confidence", 0.0)),
                "salience": float((feat.get("stats", {}) or {}).get("salience", 0.0)),
            }
        )
    write_json(candidates_path, candidate_payload)

    manifest = {
        "num_eval_prompts": int(len(flat_prompts)),
        "num_baseline_outputs": int(len(baseline_outputs)),
        "num_candidate_features": int(len(candidate_features)),
        "num_intervention_specs": int(len(specs)),
        "num_intervention_outputs": int(len(all_intervention_outputs)),
        "alpha_sweep": [float(x) for x in (config.get("interventions", {}) or {}).get("alpha_sweep", [])],
        "intervention_mode": str((config.get("interventions", {}) or {}).get("mode", "suppress_or_steer")),
    }
    write_json(manifest_path, manifest)
    write_yaml(out_dir / "config_snapshot.yaml", config)

    write_json(
        _intervention_pointer_path(ctx),
        {
            "intervention_dir": str(out_dir.resolve()),
            "baseline_path": str(baseline_path.resolve()),
            "sweep_path": str(sweep_path.resolve()),
            "candidates_path": str(candidates_path.resolve()),
            "manifest_path": str(manifest_path.resolve()),
        },
    )

    log.info(
        "Saved intervention sweep to %s | baseline=%s sweep=%s candidate_features=%s specs=%s",
        out_dir,
        len(baseline_outputs),
        len(all_intervention_outputs),
        len(candidate_features),
        len(specs),
    )