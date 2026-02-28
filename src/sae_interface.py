from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.utils.hashing import stable_config_hash
from src.utils.io import ensure_dir, read_json, write_json, write_yaml
from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class SAETrainResult:
    """Container for SAE training outputs and metadata."""

    sae_dir: Path
    model_path: Path
    metadata_path: Path
    used_pretrained: bool
    input_dim: int
    hidden_size: int


class MinimalSAE(nn.Module):
    """
    Minimal sparse autoencoder with ReLU latents and L1 sparsity.

    Design:
    - Encoder: Linear(input_dim -> hidden_size)
    - Activation: ReLU
    - Decoder: Linear(hidden_size -> input_dim)

    This is intentionally simple and cheap so it can train on a tiny
    activation sample on CPU or a small Colab GPU.
    """

    def __init__(self, input_dim: int, hidden_size: int) -> None:
        """Initialize encoder/decoder layers and reset parameters."""
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_size = int(hidden_size)

        self.encoder = nn.Linear(self.input_dim, self.hidden_size, bias=True)
        self.decoder = nn.Linear(self.hidden_size, self.input_dim, bias=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights with Xavier-style scaling and zero biases."""
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)
        nn.init.xavier_uniform_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input activations into sparse non-negative latents.

        Args:
            x: Tensor of shape [N, D].

        Returns:
            Tensor of shape [N, H].
        """
        return F.relu(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent features back to activation space.

        Args:
            z: Tensor of shape [N, H].

        Returns:
            Tensor of shape [N, D].
        """
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the full autoencoder.

        Args:
            x: Tensor of shape [N, D].

        Returns:
            Tuple of:
              - reconstruction [N, D]
              - latent codes [N, H]
        """
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def loss_components(self, x: torch.Tensor, l1_coeff: float) -> Dict[str, torch.Tensor]:
        """
        Compute reconstruction + sparsity losses.

        Args:
            x: Input tensor [N, D].
            l1_coeff: Weight applied to mean absolute latent activity.

        Returns:
            Dictionary with total loss and named components.
        """
        x_hat, z = self.forward(x)
        recon_loss = F.mse_loss(x_hat, x)
        l1_loss = z.abs().mean()
        total = recon_loss + float(l1_coeff) * l1_loss
        return {
            "loss": total,
            "recon_loss": recon_loss,
            "l1_loss": l1_loss,
        }

    def decoder_directions(self) -> torch.Tensor:
        """
        Return decoder directions, one per feature.

        Returns:
            Tensor of shape [H, D], where row i is the direction in activation
            space associated with feature i.
        """
        return self.decoder.weight.t().detach()

    def save(self, path: str | Path) -> None:
        """
        Save SAE weights and minimal architecture info.

        Args:
            path: Output `.pt` path.
        """
        payload = {
            "state_dict": self.state_dict(),
            "input_dim": self.input_dim,
            "hidden_size": self.hidden_size,
        }
        torch.save(payload, Path(path))

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "MinimalSAE":
        """
        Load SAE weights from disk.

        Args:
            path: Path to saved `.pt` file.
            map_location: Torch device mapping.

        Returns:
            Loaded MinimalSAE instance.
        """
        payload = torch.load(Path(path), map_location=map_location)
        model = cls(
            input_dim=int(payload["input_dim"]),
            hidden_size=int(payload["hidden_size"]),
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model


def _activation_cache_pointer_path(ctx: Any) -> Path:
    """
    Return the per-run pointer file for the chosen activation cache.

    Args:
        ctx: CLI run context.

    Returns:
        Path to JSON pointer inside the current run directory.
    """
    return Path(ctx.run_dir) / "activation_cache_pointer.json"


def _sae_pointer_path(ctx: Any) -> Path:
    """
    Return the per-run pointer file for the chosen SAE artifact.

    Args:
        ctx: CLI run context.

    Returns:
        Path to JSON pointer inside the current run directory.
    """
    return Path(ctx.run_dir) / "sae_pointer.json"


def resolve_activation_cache_dir(config: Dict[str, Any], ctx: Any) -> Path:
    """
    Resolve the activation cache directory to use for SAE training/loading.

    Resolution order:
    1. Current run pointer file.
    2. A deterministic cache key derived from config.
    3. Error if not found.

    Args:
        config: Full config dictionary.
        ctx: CLI run context.

    Returns:
        Path to activation cache directory.
    """
    pointer_path = _activation_cache_pointer_path(ctx)
    if pointer_path.exists():
        pointer = read_json(pointer_path)
        cache_dir = Path(pointer["cache_dir"])
        if cache_dir.exists():
            return cache_dir

    act_cfg = config.get("activations", {}) or {}
    hook_cfg = act_cfg.get("hook", {}) or {}
    layers = hook_cfg.get("layers", [])
    module_point = hook_cfg.get("module_point", "mlp_out")
    token_cfg = act_cfg.get("token_window", {}) or {}
    token_mode = token_cfg.get("mode", "last")
    last_n = token_cfg.get("last_n", 8)

    cache_key_payload = {
        "model_backend": config.get("model", {}).get("backend"),
        "hf_model_id": config.get("model", {}).get("hf_model_id"),
        "device": config.get("model", {}).get("device"),
        "quant_mode": (config.get("model", {}).get("quantization", {}) or {}).get("mode", "none"),
        "layers": layers,
        "module_point": module_point,
        "token_mode": token_mode,
        "last_n": last_n,
        "activation_prompts_path": config.get("data", {}).get("activation_prompts_path"),
        "max_prompts": (act_cfg.get("collection", {}) or {}).get("max_prompts"),
        "max_length": (act_cfg.get("collection", {}) or {}).get("max_length"),
    }
    cache_key = stable_config_hash(cache_key_payload)[:16]
    cache_dir = Path(ctx.output_dir) / "activations" / cache_key

    if not cache_dir.exists():
        raise FileNotFoundError(
            f"Activation cache not found at {cache_dir}. "
            "Run `collect_activations` first."
        )
    return cache_dir


def load_flat_activation_memmap(cache_dir: str | Path) -> Tuple[np.memmap, Dict[str, Any]]:
    """
    Load flattened activation memmap produced by collect_activations.

    Expected files:
      - metadata.json
      - activations_flat.dat

    Args:
        cache_dir: Activation cache directory.

    Returns:
        Tuple of:
          - memmap with shape [N, D]
          - metadata dict
    """
    cache_dir = Path(cache_dir)
    metadata = read_json(cache_dir / "metadata.json")
    flat_shape = metadata["flat_shape"]
    dtype = np.dtype(metadata.get("dtype", "float32"))
    mmap = np.memmap(
        cache_dir / "activations_flat.dat",
        mode="r",
        dtype=dtype,
        shape=tuple(flat_shape),
    )
    return mmap, metadata


def maybe_load_pretrained_sae(
    config: Dict[str, Any],
    cache_metadata: Dict[str, Any],
) -> Optional[MinimalSAE]:
    """
    Attempt to load a pretrained SAE suite if a supported local artifact exists.

    This repo keeps this path intentionally lightweight:
    - it first checks for an explicit local path in config:
        sae.pretrained.local_path
    - otherwise it returns None and falls back to minimal SAE training.

    Args:
        config: Full config dictionary.
        cache_metadata: Activation cache metadata (contains input dim/layer info).

    Returns:
        Loaded SAE instance if available, else None.
    """
    sae_cfg = config.get("sae", {}) or {}
    if not bool(sae_cfg.get("prefer_pretrained", True)):
        return None

    pretrained_cfg = sae_cfg.get("pretrained", {}) or {}
    local_path = pretrained_cfg.get("local_path")
    if not local_path:
        log.info("No local pretrained SAE path configured; using fallback SAE training.")
        return None

    path = Path(local_path)
    if not path.exists():
        log.warning("Configured pretrained SAE path does not exist: %s", path)
        return None

    try:
        sae = MinimalSAE.load(path, map_location="cpu")
    except Exception as exc:
        log.warning("Failed to load pretrained SAE at %s: %s", path, exc)
        return None

    expected_dim = int(cache_metadata["hidden_size"])
    if sae.input_dim != expected_dim:
        log.warning(
            "Pretrained SAE input_dim mismatch: sae=%s cache=%s. Ignoring pretrained SAE.",
            sae.input_dim,
            expected_dim,
        )
        return None

    log.info("Loaded local pretrained SAE from %s", path)
    return sae


def build_sae_artifact_dir(config: Dict[str, Any], ctx: Any, input_dim: int, hidden_size: int) -> Path:
    """
    Build a deterministic SAE artifact directory path.

    Args:
        config: Full config dictionary.
        ctx: CLI run context.
        input_dim: Activation dimension D.
        hidden_size: SAE latent size H.

    Returns:
        Path under artifacts/sae/<key>.
    """
    act_cfg = config.get("activations", {}) or {}
    hook_cfg = act_cfg.get("hook", {}) or {}
    payload = {
        "model_backend": config.get("model", {}).get("backend"),
        "hf_model_id": config.get("model", {}).get("hf_model_id"),
        "device": config.get("model", {}).get("device"),
        "quant_mode": (config.get("model", {}).get("quantization", {}) or {}).get("mode", "none"),
        "layers": hook_cfg.get("layers", []),
        "module_point": hook_cfg.get("module_point", "mlp_out"),
        "token_window": act_cfg.get("token_window", {}),
        "sae_train": (config.get("sae", {}) or {}).get("train", {}),
        "input_dim": int(input_dim),
        "hidden_size": int(hidden_size),
    }
    key = stable_config_hash(payload)[:16]
    return ensure_dir(Path(ctx.output_dir) / "sae" / key)


def sample_activation_rows(
    mmap: np.memmap,
    metadata: Dict[str, Any],
    config: Dict[str, Any],
    seed: int,
) -> np.ndarray:
    """
    Sample or slice a bounded number of activation rows for SAE training.

    Args:
        mmap: Activation memmap of shape [N, D].
        metadata: Activation metadata dict.
        config: Full config dictionary.
        seed: Random seed.

    Returns:
        Dense float32 numpy array of shape [M, D].
    """
    sae_train_cfg = (config.get("sae", {}) or {}).get("train", {}) or {}
    max_rows = int(sae_train_cfg.get("max_activation_rows", 20000))

    n_rows = int(mmap.shape[0])
    if n_rows <= max_rows:
        arr = np.asarray(mmap, dtype=np.float32)
        return arr

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n_rows, size=max_rows, replace=False))
    arr = np.asarray(mmap[idx], dtype=np.float32)
    return arr


def split_train_val(
    x: np.ndarray,
    val_fraction: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split activations into train and validation slices.

    Args:
        x: Activation matrix [N, D].
        val_fraction: Fraction reserved for validation.

    Returns:
        Tuple (train_x, val_x).
    """
    n = x.shape[0]
    n_val = max(1, int(round(n * float(val_fraction))))
    n_val = min(n_val, max(1, n - 1))
    return x[:-n_val], x[-n_val:]

def train_minimal_sae(
    x_train: np.ndarray,
    x_val: np.ndarray,
    input_dim: int,
    config: Dict[str, Any],
    device: str,
) -> Tuple[MinimalSAE, Dict[str, Any]]:
    """
    Train the fallback minimal sparse autoencoder.

    Args:
        x_train: Training activations [N_train, D].
        x_val: Validation activations [N_val, D].
        input_dim: Activation dimension D.
        config: Full config dictionary.
        device: Torch device string.

    Returns:
        Tuple of:
          - trained MinimalSAE
          - training metadata dict
    """
    sae_train_cfg = (config.get("sae", {}) or {}).get("train", {}) or {}

    hidden_size = int(sae_train_cfg.get("hidden_size", 1024))
    l1_coeff = float(sae_train_cfg.get("l1_coeff", 1e-3))
    lr = float(sae_train_cfg.get("lr", 3e-4))
    batch_size = int(sae_train_cfg.get("batch_size", 128))
    steps = int(sae_train_cfg.get("steps", 1200))
    log_every = int(sae_train_cfg.get("log_every", 100))
    val_every = int(sae_train_cfg.get("val_every", 200))

    train_tensor = torch.from_numpy(x_train.astype(np.float32))
    val_tensor = torch.from_numpy(x_val.astype(np.float32))

    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(val_tensor),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    sae = MinimalSAE(input_dim=input_dim, hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)

    best_val = math.inf
    best_state = None
    history = []

    train_iter = iter(train_loader)

    pbar = tqdm(range(1, steps + 1), desc="train_sae", leave=False)
    for step in pbar:
        try:
            (batch_x,) = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            (batch_x,) = next(train_iter)

        batch_x = batch_x.to(device)
        sae.train()
        optimizer.zero_grad(set_to_none=True)

        losses = sae.loss_components(batch_x, l1_coeff=l1_coeff)
        losses["loss"].backward()
        optimizer.step()

        train_loss = float(losses["loss"].detach().cpu().item())
        train_recon = float(losses["recon_loss"].detach().cpu().item())
        train_l1 = float(losses["l1_loss"].detach().cpu().item())

        record = {
            "step": step,
            "train_loss": train_loss,
            "train_recon_loss": train_recon,
            "train_l1_loss": train_l1,
        }

        if step % log_every == 0 or step == 1:
            pbar.set_postfix(
                loss=f"{train_loss:.4f}",
                recon=f"{train_recon:.4f}",
                l1=f"{train_l1:.4f}",
            )

        if step % val_every == 0 or step == steps:
            sae.eval()
            val_losses = []
            val_recons = []
            val_l1s = []
            with torch.no_grad():
                for (val_xb,) in val_loader:
                    val_xb = val_xb.to(device)
                    out = sae.loss_components(val_xb, l1_coeff=l1_coeff)
                    val_losses.append(float(out["loss"].detach().cpu().item()))
                    val_recons.append(float(out["recon_loss"].detach().cpu().item()))
                    val_l1s.append(float(out["l1_loss"].detach().cpu().item()))

            mean_val = float(np.mean(val_losses))
            mean_val_recon = float(np.mean(val_recons))
            mean_val_l1 = float(np.mean(val_l1s))

            record.update(
                {
                    "val_loss": mean_val,
                    "val_recon_loss": mean_val_recon,
                    "val_l1_loss": mean_val_l1,
                }
            )

            if mean_val < best_val:
                best_val = mean_val
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in sae.state_dict().items()
                }

        history.append(record)

    if best_state is not None:
        sae.load_state_dict(best_state)

    sae.eval()

    metadata = {
        "input_dim": int(input_dim),
        "hidden_size": int(hidden_size),
        "l1_coeff": float(l1_coeff),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "steps": int(steps),
        "best_val_loss": None if math.isinf(best_val) else float(best_val),
        "history_tail": history[-20:],
        "num_train_rows": int(x_train.shape[0]),
        "num_val_rows": int(x_val.shape[0]),
        "device": device,
    }
    return sae, metadata


def train_or_load_sae(config: Dict[str, Any], ctx: Any) -> SAETrainResult:
    """
    Load a pretrained SAE if available, else train a minimal fallback SAE.

    Side effects:
    - Writes the SAE artifact directory under artifacts/sae/<key>
    - Writes a run-local pointer file for downstream stages

    Args:
        config: Full config dictionary.
        ctx: CLI run context.

    Returns:
        SAETrainResult with paths and metadata.
    """
    cache_dir = resolve_activation_cache_dir(config, ctx)
    mmap, cache_metadata = load_flat_activation_memmap(cache_dir)

    input_dim = int(cache_metadata["hidden_size"])
    sae_train_cfg = (config.get("sae", {}) or {}).get("train", {}) or {}
    hidden_size = int(sae_train_cfg.get("hidden_size", 1024))
    sae_dir = build_sae_artifact_dir(config, ctx, input_dim=input_dim, hidden_size=hidden_size)

    model_path = sae_dir / "sae.pt"
    metadata_path = sae_dir / "metadata.json"

    # Reuse cache if already trained/available
    if model_path.exists() and metadata_path.exists():
        pointer = {
            "sae_dir": str(sae_dir.resolve()),
            "model_path": str(model_path.resolve()),
            "metadata_path": str(metadata_path.resolve()),
            "used_pretrained": False,
        }
        write_json(_sae_pointer_path(ctx), pointer)
        log.info("Reusing existing SAE artifact at %s", sae_dir)
        return SAETrainResult(
            sae_dir=sae_dir,
            model_path=model_path,
            metadata_path=metadata_path,
            used_pretrained=bool(read_json(metadata_path).get("used_pretrained", False)),
            input_dim=input_dim,
            hidden_size=int(read_json(metadata_path).get("hidden_size", hidden_size)),
        )

    pretrained_sae = maybe_load_pretrained_sae(config, cache_metadata)
    if pretrained_sae is not None:
        ensure_dir(sae_dir)
        pretrained_sae.save(model_path)
        metadata = {
            "used_pretrained": True,
            "input_dim": int(pretrained_sae.input_dim),
            "hidden_size": int(pretrained_sae.hidden_size),
            "source": "local_pretrained",
            "cache_dir": str(cache_dir.resolve()),
            "cache_metadata": cache_metadata,
        }
        write_json(metadata_path, metadata)
        write_yaml(sae_dir / "config_snapshot.yaml", config)

        pointer = {
            "sae_dir": str(sae_dir.resolve()),
            "model_path": str(model_path.resolve()),
            "metadata_path": str(metadata_path.resolve()),
            "used_pretrained": True,
        }
        write_json(_sae_pointer_path(ctx), pointer)
        log.info("Saved pretrained SAE artifact to %s", sae_dir)
        return SAETrainResult(
            sae_dir=sae_dir,
            model_path=model_path,
            metadata_path=metadata_path,
            used_pretrained=True,
            input_dim=pretrained_sae.input_dim,
            hidden_size=pretrained_sae.hidden_size,
        )

    seed = int((config.get("run", {}) or {}).get("seed", 1234))
    x = sample_activation_rows(mmap, cache_metadata, config=config, seed=seed)

    # Light normalization helps training stability across layers/models.
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True) + 1e-6
    x_norm = (x - mean) / std

    val_fraction = float(sae_train_cfg.get("val_fraction", 0.05))
    x_train, x_val = split_train_val(x_norm, val_fraction=val_fraction)

    requested_device = str((config.get("model", {}) or {}).get("device", "cpu"))
    if requested_device == "cuda" and torch.cuda.is_available():
        train_device = "cuda"
    else:
        train_device = "cpu"

    log.info(
        "Training fallback SAE: input_dim=%s hidden_size=%s train_rows=%s val_rows=%s device=%s",
        input_dim,
        hidden_size,
        x_train.shape[0],
        x_val.shape[0],
        train_device,
    )

    sae, train_meta = train_minimal_sae(
        x_train=x_train,
        x_val=x_val,
        input_dim=input_dim,
        config=config,
        device=train_device,
    )

    ensure_dir(sae_dir)
    sae.save(model_path)

    metadata = {
        "used_pretrained": False,
        "input_dim": int(input_dim),
        "hidden_size": int(hidden_size),
        "cache_dir": str(cache_dir.resolve()),
        "cache_metadata": cache_metadata,
        "normalization": {
            "mean_path": str((sae_dir / "input_mean.npy").resolve()),
            "std_path": str((sae_dir / "input_std.npy").resolve()),
        },
        "train_meta": train_meta,
    }
    np.save(sae_dir / "input_mean.npy", mean.astype(np.float32))
    np.save(sae_dir / "input_std.npy", std.astype(np.float32))
    write_json(metadata_path, metadata)
    write_yaml(sae_dir / "config_snapshot.yaml", config)

    pointer = {
        "sae_dir": str(sae_dir.resolve()),
        "model_path": str(model_path.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "used_pretrained": False,
    }
    write_json(_sae_pointer_path(ctx), pointer)

    log.info("Saved fallback SAE artifact to %s", sae_dir)

    return SAETrainResult(
        sae_dir=sae_dir,
        model_path=model_path,
        metadata_path=metadata_path,
        used_pretrained=False,
        input_dim=input_dim,
        hidden_size=hidden_size,
    )


def load_sae_bundle_for_run(ctx: Any) -> Tuple[MinimalSAE, Dict[str, Any], np.ndarray, np.ndarray]:
    """
    Load the SAE and its normalization stats for downstream use.

    Args:
        ctx: CLI run context.

    Returns:
        Tuple of:
          - loaded SAE
          - metadata dict
          - input mean vector [1, D]
          - input std vector [1, D]
    """
    pointer_path = _sae_pointer_path(ctx)
    if not pointer_path.exists():
        raise FileNotFoundError(
            f"SAE pointer not found at {pointer_path}. Run `train_or_load_sae` first."
        )

    pointer = read_json(pointer_path)
    model_path = Path(pointer["model_path"])
    metadata_path = Path(pointer["metadata_path"])
    metadata = read_json(metadata_path)

    sae = MinimalSAE.load(model_path, map_location="cpu")
    sae.eval()

    norm = metadata.get("normalization")
    if norm is None:
        mean = np.zeros((1, sae.input_dim), dtype=np.float32)
        std = np.ones((1, sae.input_dim), dtype=np.float32)
    else:
        mean = np.load(norm["mean_path"]).astype(np.float32)
        std = np.load(norm["std_path"]).astype(np.float32)

    return sae, metadata, mean, std