#!/usr/bin/env python3
"""Fill harbor/causal-ih/environment/models/ with the two locked models in Hugging Face cache layout.

    HF_TOKEN=... python3 harbor/prepare_models.py                       # download (Llama 3.1 is gated)
    python3 harbor/prepare_models.py --from /path/to/hf/hub[:/other]     # link or copy from local HF caches

Only the files transformers needs are taken (configs, tokenizer, *.safetensors); Llama's original/ checkpoint is
skipped. From a local cache on the same filesystem, files are hard-linked, so the build context costs no disk.
The weights are never committed or redistributed: they live only in the builder's Docker images.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "harbor" / "causal-ih" / "environment" / "models"
PATTERNS = ["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model", "LICENSE*", "USE_POLICY*", "README*"]


def wanted(rel: str) -> bool:
    from fnmatch import fnmatch
    return not rel.startswith("original/") and any(fnmatch(Path(rel).name, p) for p in PATTERNS)


def from_local(hf_id: str, rev: str, caches: list[str], dest: Path) -> bool:
    name = "models--" + hf_id.replace("/", "--")
    for c in caches:
        snap = Path(c) / name / "snapshots" / rev
        if not snap.is_dir():
            continue
        out = dest / name / "snapshots" / rev
        out.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted(snap.rglob("*")):
            rel = str(f.relative_to(snap))
            if f.is_dir() or not wanted(rel):
                continue
            target, real = out / rel, f.resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                target.unlink()
            try:
                os.link(real, target)
            except OSError:
                shutil.copyfile(real, target)
            n += 1
        (dest / name / "refs").mkdir(parents=True, exist_ok=True)
        (dest / name / "refs" / "main").write_text(rev)
        print(f"{hf_id}@{rev[:8]}: {n} files from {c}")
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="caches", default=os.environ.get("CAUSALIH_HF_CACHES", ""),
                    help="colon-separated local HF hub caches to link from before downloading")
    args = ap.parse_args()
    lock = json.loads((ROOT / "public" / "models.lock.json").read_text())
    caches = [c for c in args.caches.split(":") if c] + [os.path.expanduser("~/.cache/huggingface/hub")]
    DEST.mkdir(parents=True, exist_ok=True)
    for key in lock["required"]:
        info = lock["models"][key]
        if from_local(info["hf_id"], info["revision"], caches, DEST):
            continue
        from huggingface_hub import snapshot_download
        p = snapshot_download(info["hf_id"], revision=info["revision"], cache_dir=str(DEST),
                              allow_patterns=PATTERNS, ignore_patterns=["original/*"],
                              token=os.environ.get("HF_TOKEN"))
        print(f"{info['hf_id']}@{info['revision'][:8]}: downloaded to {p}")
    print(f"models ready in {DEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
