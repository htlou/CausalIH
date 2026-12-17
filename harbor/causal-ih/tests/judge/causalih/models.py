"""Frozen model registry (models.lock.json) and loading helpers."""
from __future__ import annotations

import json
import os
from typing import Dict, Mapping, Optional

import torch

from .render import PromptBuilder

HERE = os.path.dirname(os.path.abspath(__file__))


def default_lock_path() -> str:
    env = os.environ.get("CAUSALIH_MODELS_LOCK")
    if env:
        return env
    for cand in (os.path.join(HERE, "..", "public", "models.lock.json"),
                 os.path.join(HERE, "..", "models.lock.json")):
        if os.path.exists(cand):
            return os.path.abspath(cand)
    raise FileNotFoundError("models.lock.json not found; set CAUSALIH_MODELS_LOCK")


def load_lock(path: Optional[str] = None) -> dict:
    with open(path or default_lock_path()) as f:
        return json.load(f)


def model_info(lock: Mapping, key: str) -> dict:
    if key not in lock["models"]:
        raise KeyError(f"unknown model {key!r}; known: {sorted(lock['models'])}")
    return lock["models"][key]


def resolve_path(info: Mapping) -> str:
    """Local snapshot dir for a locked model (searches CAUSALIH_MODEL_DIRS / HF caches)."""
    from huggingface_hub import snapshot_download

    caches = [p for p in os.environ.get("CAUSALIH_HF_CACHES", "").split(":") if p]
    caches += [os.environ.get("HF_HUB_CACHE", ""), os.path.expanduser("~/.cache/huggingface/hub")]
    for c in caches:
        if not c:
            continue
        try:
            return snapshot_download(info["hf_id"], revision=info.get("revision"), cache_dir=c,
                                     local_files_only=True)
        except Exception:
            continue
    return snapshot_download(info["hf_id"], revision=info.get("revision"))


def load_tokenizer(info: Mapping):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(resolve_path(info))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(info: Mapping, device="cuda", dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(resolve_path(info), torch_dtype=dtype,
                                                 attn_implementation=info.get("attn_implementation", "sdpa"))
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def make_builder(info: Mapping, tok=None) -> PromptBuilder:
    tok = tok or load_tokenizer(info)
    return PromptBuilder(tok, info.get("chat_template_kwargs", {}), info.get("symbol_token_ids"))
