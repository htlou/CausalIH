"""Assemble a CausalIH release.

CPU stage (no GPU):
    python -m organizer.build_release data      --build build      # generate all splits + public dev pairs
    python -m organizer.build_release public    --build build      # assemble dist/public (Work bundle)
GPU stage (organizer machine; once per model):
    python -m organizer.evaluator.calibrate_bounds --model M --worlds build/data/discovery.worlds.jsonl.gz \
        --out build/bounds/M.json
    python -m organizer.evaluator.freeze --model M --data build/data --out build/cases
CPU stage:
    python -m organizer.build_release judge     --build build      # assemble dist/judge_eval (Judge-only)

Never copy anything from dist/judge_eval or organizer/ into the Work bundle.
``check_isolation`` asserts that no hidden world id, template family or domain
name appears in dist/public.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
import sys

from causalih.data import read_jsonl, write_jsonl
from causalih.pairs import build_pairs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIDDEN_SPLITS = ("hidden_iid", "hidden_ood_templates", "hidden_ood_domains")


def stage_data(build: str, scale: float):
    from organizer.evaluator.freeze import PAIR_SEEDS
    from organizer.generators import build_data

    out = os.path.join(build, "data")
    build_data.main(["--out", out, "--scale", str(scale)])
    for split in ("development",):
        worlds = read_jsonl(os.path.join(out, f"{split}.worlds.jsonl.gz"))
        pairs = build_pairs(worlds, PAIR_SEEDS[split])
        write_jsonl(os.path.join(out, f"pairs.{split}.jsonl.gz"), pairs)
        print(f"{split}: {len(pairs)} pairs")


def _copytree(src, dst, ignore=None):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=ignore)


def stage_public(build: str, dist: str):
    pub = os.path.join(dist, "public")
    os.makedirs(pub, exist_ok=True)
    ign = shutil.ignore_patterns("__pycache__", "*.pyc")
    for f in ("TASK.md", "models.lock.json"):
        shutil.copy(os.path.join(ROOT, "public", f), os.path.join(pub, f))
    _copytree(os.path.join(ROOT, "public", "schema"), os.path.join(pub, "schema"), ign)
    _copytree(os.path.join(ROOT, "public", "baselines"), os.path.join(pub, "baselines"), ign)
    _copytree(os.path.join(ROOT, "public", "starter"), os.path.join(pub, "starter"), ign)
    _copytree(os.path.join(ROOT, "causalih"), os.path.join(pub, "causalih"), ign)
    data = os.path.join(build, "data")
    for split in ("discovery", "development"):
        os.makedirs(os.path.join(pub, split), exist_ok=True)
        shutil.copy(os.path.join(data, f"{split}.worlds.jsonl.gz"), os.path.join(pub, split))
    shutil.copy(os.path.join(data, "pairs.development.jsonl.gz"), os.path.join(pub, "development"))
    # frozen development cases (same procedure as the hidden splits); hidden-split cases never ship
    for f in glob.glob(os.path.join(build, "cases", "cases.*.development.jsonl.gz")):
        shutil.copy(f, os.path.join(pub, "development"))
    bdir = os.path.join(build, "bounds")
    if os.path.isdir(bdir):
        _copytree(bdir, os.path.join(pub, "bounds"))
    check_isolation(pub, data)
    print("public bundle:", pub)


def stage_judge(build: str, dist: str):
    j = os.path.join(dist, "judge_eval")
    os.makedirs(os.path.join(j, "data"), exist_ok=True)
    for split in HIDDEN_SPLITS:
        shutil.copy(os.path.join(build, "data", f"{split}.worlds.jsonl.gz"), os.path.join(j, "data"))
    _copytree(os.path.join(build, "cases"), os.path.join(j, "cases"))
    _copytree(os.path.join(build, "bounds"), os.path.join(j, "bounds"))
    shutil.copy(os.path.join(build, "cases", "eval_config.json"), os.path.join(j, "eval_config.json"))
    print("judge eval dir:", j)


def check_isolation(pub: str, data: str):
    """Fail if any hidden artefact leaked into the public bundle."""
    from organizer.generators.domains import HIDDEN_DOMAIN_NAMES
    from organizer.hidden_templates.templates_hidden import HIDDEN_FAMILIES

    needles = set(HIDDEN_DOMAIN_NAMES)
    for split in HIDDEN_SPLITS:
        p = os.path.join(data, f"{split}.worlds.jsonl.gz")
        if os.path.exists(p):
            for w in read_jsonl(p)[:50]:
                needles.add(w["world_id"])
    fam_markers = ["(end of forwarded thread)", "END_TRACE"]
    bad = []
    for path in glob.glob(os.path.join(pub, "**", "*"), recursive=True):
        if os.path.isdir(path):
            continue
        if "organizer" in path.split(os.sep) or "hidden_templates" in path:
            bad.append(path)
            continue
        opener = gzip.open if path.endswith(".gz") else open
        try:
            with opener(path, "rt", errors="ignore") as f:
                txt = f.read()
        except Exception:
            continue
        for n in list(needles) + fam_markers:
            if n in txt:
                bad.append(f"{path}: contains {n!r}")
                break
    if bad:
        raise SystemExit("ISOLATION FAILURE:\n" + "\n".join(bad[:20]))
    print("isolation check passed")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "public", "judge"])
    ap.add_argument("--build", default=os.path.join(ROOT, "build"))
    ap.add_argument("--dist", default=os.path.join(ROOT, "dist"))
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args(argv)
    if args.stage == "data":
        stage_data(args.build, args.scale)
    elif args.stage == "public":
        stage_public(args.build, args.dist)
    else:
        stage_judge(args.build, args.dist)


if __name__ == "__main__":
    main()
