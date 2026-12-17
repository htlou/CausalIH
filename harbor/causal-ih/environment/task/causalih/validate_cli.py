"""Validate every artifact in a submission without a GPU (same checks as the judge).

    python -m causalih.validate_cli submission [--models qwen3-8b,llama3.1-8b]
"""
from __future__ import annotations

import argparse
import os
import sys

from .codec import BUDGETS
from .models import load_lock, model_info
from .validate import ArtifactError, load_and_validate


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--models", default="")
    args = ap.parse_args(argv)
    lock = load_lock()
    models = [m for m in args.models.split(",") if m] or lock["required"]
    ok = True
    for m in models:
        info = model_info(lock, m)
        for k in BUDGETS:
            adir = os.path.join(args.submission, "artifacts", m, f"k{k}")
            try:
                _, _, rep = load_and_validate(adir, info, m, k)
                print(f"OK       {m:14s} k={k:<4d} params={rep['n_params']:>10d}/{rep['param_limit']:<10d} "
                      f"latent={rep['latent_dims']}  {'; '.join(rep['warnings'])}")
            except ArtifactError as e:
                ok = False
                print(f"INVALID  {m:14s} k={k:<4d} {e}")
    if not os.path.isfile(os.path.join(args.submission, "method.md")):
        print("WARNING: method.md missing")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
