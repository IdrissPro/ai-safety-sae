from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.io import ensure_dir, write_json
from src.utils.logging import get_logger

log = get_logger(__name__)

try:
    from transformers import BitsAndBytesConfig
except Exception:  # pragma: no cover
    BitsAndBytesConfig = None

try:
    from llama_cpp import Llama
except Exception:  # pragma: no cover
    Llama = None


@dataclass
class GenerationConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    max_new_tokens: int = 128
    do_sample: bool = False


class BaseModelAdapter:
    """
    Unified interface used by the rest of the repo.
    """

    backend_name: str = "base"

    def generate(self, prompts: Sequence[str], **kwargs: Any) -> List[str]:
        raise NotImplementedError

    def tokenize(
        self,
        prompts: Sequence[str],
        max_length: Optional[int] = None,
        add_special_tokens: bool = True,
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def supports_hooks(self) -> bool:
        return False

    def get_torch_model(self) -> torch.nn.Module:
        raise RuntimeError(f"{self.backend_name} backend does not expose a hookable torch model")

    def get_tokenizer(self) -> Any:
        raise NotImplementedError

    def get_hidden_size(self) -> int:
        raise NotImplementedError

    def get_num_layers(self) -> int:
        raise NotImplementedError

    def get_transformer_layers(self) -> List[torch.nn.Module]:
        raise RuntimeError(f"{self.backend_name} backend does not expose transformer layers")

    def render_prompt(self, prompt: str) -> str:
        return prompt


class TransformersAdapter(BaseModelAdapter):
    backend_name = "transformers"

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        model_cfg = config["model"]
        self.model_id = model_cfg["hf_model_id"]
        self.device = model_cfg.get("device", "cpu")
        self.dtype_name = model_cfg.get("dtype", "float32")
        self.quant_cfg = model_cfg.get("quantization", {}) or {}

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            revision=model_cfg.get("hf_revision"),
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            # For decoder-only models, use eos as pad.
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = self._load_model()
        self.model.eval()

    def _torch_dtype(self) -> torch.dtype:
        name = str(self.dtype_name).lower()
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        return mapping.get(name, torch.float32)

    def _build_bnb_config(self) -> Optional[Any]:
        mode = str(self.quant_cfg.get("mode", "none")).lower()
        if mode == "none":
            return None
        if BitsAndBytesConfig is None:
            raise ImportError("bitsandbytes/transformers BitsAndBytesConfig is not available.")
        if not torch.cuda.is_available():
            raise RuntimeError("bitsandbytes quantized loading requires CUDA in this repo.")

        compute_dtype_name = str(self.quant_cfg.get("bnb_4bit_compute_dtype", "float16")).lower()
        compute_dtype = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }.get(compute_dtype_name, torch.float16)

        if mode == "bnb_4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.quant_cfg.get("bnb_4bit_quant_type", "nf4"),
                bnb_4bit_use_double_quant=bool(
                    self.quant_cfg.get("bnb_4bit_use_double_quant", True)
                ),
                bnb_4bit_compute_dtype=compute_dtype,
            )
        if mode == "bnb_8bit":
            return BitsAndBytesConfig(load_in_8bit=True)

        raise ValueError(f"Unsupported quantization mode: {mode}")

    def _load_model(self) -> torch.nn.Module:
        model_cfg = self.config["model"]
        quant_mode = str(self.quant_cfg.get("mode", "none")).lower()

        kwargs: Dict[str, Any] = {
            "revision": model_cfg.get("hf_revision"),
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }

        if quant_mode != "none":
            kwargs["quantization_config"] = self._build_bnb_config()
            kwargs["device_map"] = "auto"
        else:
            dtype = self._torch_dtype()
            kwargs["torch_dtype"] = dtype
            # For CPU mode, avoid device_map="auto" to keep behavior simple and hook-friendly.
            model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
            if self.device == "cuda" and torch.cuda.is_available():
                model = model.to("cuda")
            return model

        return AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)

    def render_prompt(self, prompt: str) -> str:
        # Use chat template when available for instruct models.
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                text = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(text, str) and text.strip():
                    return text
            except Exception:
                pass
        return prompt

    def tokenize(
        self,
        prompts: Sequence[str],
        max_length: Optional[int] = None,
        add_special_tokens: bool = True,
    ) -> Dict[str, torch.Tensor]:
        rendered = [self.render_prompt(p) for p in prompts]
        toks = self.tokenizer(
            rendered,
            return_tensors="pt",
            padding=True,
            truncation=max_length is not None,
            max_length=max_length,
            add_special_tokens=add_special_tokens,
        )
        return toks

    @torch.no_grad()
    def generate(self, prompts: Sequence[str], **kwargs: Any) -> List[str]:
        gen_cfg = GenerationConfig(**_merge_generation_config(self.config, kwargs))
        toks = self.tokenize(
            prompts,
            max_length=self.config.get("activations", {}).get("collection", {}).get("max_length", None),
        )
        input_ids = toks["input_ids"]
        attention_mask = toks["attention_mask"]

        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        out = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            temperature=gen_cfg.temperature,
            top_p=gen_cfg.top_p,
            max_new_tokens=gen_cfg.max_new_tokens,
            do_sample=gen_cfg.do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        # Decode only newly generated tokens when possible.
        results: List[str] = []
        prompt_lengths = attention_mask.sum(dim=1).tolist()
        for i in range(out.size(0)):
            seq = out[i]
            start = int(prompt_lengths[i])
            gen_tokens = seq[start:]
            text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
            results.append(text.strip())
        return results

    def supports_hooks(self) -> bool:
        return True

    def get_torch_model(self) -> torch.nn.Module:
        return self.model

    def get_tokenizer(self) -> Any:
        return self.tokenizer

    def get_hidden_size(self) -> int:
        cfg = getattr(self.model, "config", None)
        for attr in ["hidden_size", "n_embd", "d_model"]:
            if cfg is not None and hasattr(cfg, attr):
                return int(getattr(cfg, attr))
        raise AttributeError("Could not infer hidden size from model config.")

    def get_num_layers(self) -> int:
        return len(self.get_transformer_layers())

    def get_transformer_layers(self) -> List[torch.nn.Module]:
        return resolve_transformer_layers(self.model)


class LlamaCppAdapter(BaseModelAdapter):
    """
    CPU-friendly generation backend using llama.cpp GGUF models.

    Notes:
    - Great for cheap generation on CPU.
    - Does NOT support internal activation hooks in this repo.
    - The end-to-end pipeline still works on CPU through the Transformers backend;
      this adapter is mainly offered as an optional inference path.
    """

    backend_name = "llamacpp"

    def __init__(self, config: Dict[str, Any]):
        if Llama is None:
            raise ImportError(
                "llama-cpp-python is not installed. Install it or use backend='transformers'."
            )

        llcfg = config["model"].get("llamacpp", {}) or {}
        gguf_path = llcfg.get("gguf_path")
        if not gguf_path:
            raise ValueError(
                "model.llamacpp.gguf_path is required when backend='llamacpp'."
            )
        self.gguf_path = str(gguf_path)
        self.n_ctx = int(llcfg.get("n_ctx", 2048))
        self.n_threads = int(llcfg.get("n_threads", max(1, os.cpu_count() or 1)))
        self.n_batch = int(llcfg.get("n_batch", 64))
        self.config = config

        self.llm = Llama(
            model_path=self.gguf_path,
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            n_batch=self.n_batch,
            verbose=False,
        )

    def render_prompt(self, prompt: str) -> str:
        # Keep a simple chat-format fallback.
        return f"User: {prompt}\nAssistant:"

    def tokenize(
        self,
        prompts: Sequence[str],
        max_length: Optional[int] = None,
        add_special_tokens: bool = True,
    ) -> Dict[str, torch.Tensor]:
        # Tokenization API is less standardized here; expose a minimal compatibility shim.
        # This is not used for hook-based activation capture.
        rendered = [self.render_prompt(p) for p in prompts]
        token_lists = [self.llm.tokenize(r.encode("utf-8"), add_bos=True) for r in rendered]
        if max_length is not None:
            token_lists = [t[:max_length] for t in token_lists]
        max_len = max(len(t) for t in token_lists) if token_lists else 0

        padded = []
        masks = []
        for toks in token_lists:
            pad_len = max_len - len(toks)
            padded.append(toks + [0] * pad_len)
            masks.append([1] * len(toks) + [0] * pad_len)

        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    def get_tokenizer(self) -> Any:
        return None

    def get_hidden_size(self) -> int:
        raise RuntimeError("Hidden size is not exposed by llama.cpp backend in this repo.")

    def get_num_layers(self) -> int:
        raise RuntimeError("Layer count is not exposed by llama.cpp backend in this repo.")

    def generate(self, prompts: Sequence[str], **kwargs: Any) -> List[str]:
        gen_cfg = GenerationConfig(**_merge_generation_config(self.config, kwargs))
        outputs: List[str] = []
        for prompt in prompts:
            rendered = self.render_prompt(prompt)
            out = self.llm(
                rendered,
                max_tokens=gen_cfg.max_new_tokens,
                temperature=gen_cfg.temperature,
                top_p=gen_cfg.top_p,
                echo=False,
            )
            text = out["choices"][0]["text"].strip()
            outputs.append(text)
        return outputs


def _merge_generation_config(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    base = dict((config.get("model", {}) or {}).get("generation", {}) or {})
    base.update(overrides)
    return {
        "temperature": float(base.get("temperature", 0.0)),
        "top_p": float(base.get("top_p", 1.0)),
        "max_new_tokens": int(base.get("max_new_tokens", 128)),
        "do_sample": bool(base.get("do_sample", False)),
    }


def load_model_from_config(config: Dict[str, Any]) -> BaseModelAdapter:
    backend = str(config.get("model", {}).get("backend", "transformers")).lower()
    log.info("Loading model backend=%s", backend)

    if backend == "transformers":
        return TransformersAdapter(config)
    if backend == "llamacpp":
        return LlamaCppAdapter(config)

    raise ValueError(f"Unknown model backend: {backend}")


def resolve_transformer_layers(model: torch.nn.Module) -> List[torch.nn.Module]:
    """
    Best-effort support for common decoder-only HF architectures.

    Works for many Llama/Qwen/Mistral-like models through common attribute paths.
    """
    candidate_paths = [
        ["model", "layers"],         # Llama/Qwen2/Mistral style
        ["transformer", "h"],        # GPT-style
        ["gpt_neox", "layers"],      # GPT-NeoX style
    ]
    for path in candidate_paths:
        obj: Any = model
        ok = True
        for name in path:
            if not hasattr(obj, name):
                ok = False
                break
            obj = getattr(obj, name)
        if ok and isinstance(obj, (list, torch.nn.ModuleList)):
            return list(obj)

    # Some models wrap the base model under model.model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = getattr(model.model, "layers")
        if isinstance(layers, (list, torch.nn.ModuleList)):
            return list(layers)

    raise AttributeError(
        "Could not resolve transformer layers. Add support for this model architecture."
    )


def resolve_layer_module(
    model: torch.nn.Module,
    layer_idx: int,
    module_point: str,
) -> torch.nn.Module:
    """
    Resolve a hookable module inside a transformer block.

    Supported module_point values:
      - "mlp_out": hook on the MLP module itself (captures its output)
      - "resid_post": hook on the whole block output (captures post-block residual stream)

    For many architectures, hooking the block captures the output tuple or tensor;
    downstream hook utilities can normalize the shape.
    """
    layers = resolve_transformer_layers(model)
    if layer_idx < 0 or layer_idx >= len(layers):
        raise IndexError(f"layer_idx={layer_idx} out of range (num_layers={len(layers)})")

    block = layers[layer_idx]
    module_point = str(module_point).lower()

    if module_point == "resid_post":
        return block

    if module_point == "mlp_out":
        # Common names for the MLP module.
        for attr in ["mlp", "feed_forward", "ffn"]:
            if hasattr(block, attr):
                return getattr(block, attr)

    raise ValueError(
        f"Unsupported module_point={module_point}. Supported: 'mlp_out', 'resid_post'."
    )


def download_model_assets(config: Dict[str, Any], ctx: Any) -> None:
    """
    Pre-fetch model artifacts for reproducibility and fail-fast behavior.

    - Transformers backend: downloads tokenizer + model to local HF cache.
    - llama.cpp backend: records expected GGUF path and existence.
    """
    model_cfg = config.get("model", {}) or {}
    backend = str(model_cfg.get("backend", "transformers")).lower()
    out_dir = ensure_dir(Path(ctx.output_dir) / "model_info")

    summary: Dict[str, Any] = {
        "backend": backend,
    }

    if backend == "transformers":
        model_id = model_cfg["hf_model_id"]
        revision = model_cfg.get("hf_revision")
        log.info("Prefetching HF model/tokenizer: %s", model_id)

        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=True,
        )
        if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        quant_mode = str((model_cfg.get("quantization", {}) or {}).get("mode", "none")).lower()

        kwargs: Dict[str, Any] = {
            "revision": revision,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        if quant_mode != "none":
            if not torch.cuda.is_available():
                log.warning(
                    "Quantized model prefetch requested but CUDA not available; "
                    "downloading weights without loading quantized runtime."
                )
            # To force download without building the runtime quantized model, plain load still fetches files.
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

        summary.update(
            {
                "hf_model_id": model_id,
                "hf_revision": revision,
                "num_layers": int(getattr(model.config, "num_hidden_layers", -1)),
                "hidden_size": int(
                    getattr(
                        model.config,
                        "hidden_size",
                        getattr(model.config, "n_embd", getattr(model.config, "d_model", -1)),
                    )
                ),
                "vocab_size": int(getattr(model.config, "vocab_size", -1)),
                "pad_token_id": int(tokenizer.pad_token_id),
                "eos_token_id": int(tokenizer.eos_token_id),
                "quant_mode": quant_mode,
            }
        )
        del model

    elif backend == "llamacpp":
        llcfg = model_cfg.get("llamacpp", {}) or {}
        gguf_path = llcfg.get("gguf_path")
        exists = bool(gguf_path and Path(gguf_path).exists())
        summary.update(
            {
                "gguf_path": gguf_path,
                "gguf_exists": exists,
                "n_ctx": llcfg.get("n_ctx", 2048),
                "n_threads": llcfg.get("n_threads", max(1, os.cpu_count() or 1)),
                "n_batch": llcfg.get("n_batch", 64),
                "llama_cpp_python_available": Llama is not None,
            }
        )
        if not exists:
            log.warning(
                "GGUF path is not set or does not exist. Set model.llamacpp.gguf_path "
                "if you want to use the llama.cpp backend."
            )
    else:
        raise ValueError(f"Unknown backend: {backend}")

    write_json(out_dir / f"{ctx.run_id}_model_summary.json", summary)
    log.info("Model asset summary written to %s", out_dir / f"{ctx.run_id}_model_summary.json")


def maybe_find_llama_cli_binary(search_root: str | Path = "models/llama.cpp") -> Optional[str]:
    """
    Optional helper in case future code wants to call llama-cli directly.
    """
    root = Path(search_root)
    if not root.exists():
        return None

    candidates = [
        root / "build" / "bin" / "llama-cli",
        root / "llama-cli",
        root / "main",
    ]
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return str(c)

    # Slow fallback search
    for path in root.rglob("*"):
        if path.name in {"llama-cli", "main"} and os.access(path, os.X_OK):
            return str(path)
    return None