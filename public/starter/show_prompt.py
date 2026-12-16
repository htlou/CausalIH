"""Render one prompt instance and print it with its site tokens marked."""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from causalih.data import load_worlds  # noqa: E402
from causalih.models import load_lock, make_builder, model_info  # noqa: E402
from causalih.render import sample_codebook  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3-8b")
ap.add_argument("--worlds", default="development/development.worlds.jsonl.gz")
ap.add_argument("--world", default=None)
ap.add_argument("--state", default="A10")
ap.add_argument("--readout", default="action")
a = ap.parse_args()
worlds = load_worlds(a.worlds)
w = worlds[a.world or sorted(worlds)[0]]
b = make_builder(model_info(load_lock(), a.model))
p = b.build(w, a.state, a.readout, sample_codebook(random.Random(0), a.readout), keep_text=True)
print(p.text)
print("---- sites ----")
for k, v in sorted(p.sites.items(), key=lambda kv: kv[1]):
    print(f"{k:11s} tok#{v:4d} {b.tok.decode(p.input_ids[v])!r}")
print("option token ids:", p.option_ids, "oracle:", w["oracle"][a.state][a.readout])
