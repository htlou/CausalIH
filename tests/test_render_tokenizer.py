"""Tokenizer-level rendering checks (skipped when the locked tokenizers are not available locally)."""
import random

import pytest

from causalih.models import load_lock, load_tokenizer, make_builder, model_info
from causalih.render import DEFAULT_SYMBOL_POOL, check_prefix_invariance, sample_codebook


def _builder(key):
    try:
        info = model_info(load_lock(), key)
        return make_builder(info, load_tokenizer(info))
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"tokenizer for {key} unavailable: {e}")


@pytest.mark.parametrize("key", ["qwen3-8b", "llama3.1-8b"])
def test_prefix_invariance_sites_and_symbols(key):
    from organizer.generators.build_data import make_world
    from organizer.generators.domains import HIDDEN_DOMAINS, PUBLIC_DOMAINS
    from organizer.generators.templates import PUBLIC_FAMILIES
    from organizer.hidden_templates.templates_hidden import HIDDEN_FAMILIES

    b = _builder(key)
    fams = {**PUBLIC_FAMILIES, **HIDDEN_FAMILIES}
    doms = {**PUBLIC_DOMAINS, **HIDDEN_DOMAINS}
    rng = random.Random(0)
    n = 0
    for d in sorted(doms):
        for f in sorted(fams):
            w = make_world(f"t{n}", "t", d, doms[d], fams[f], rng.choice(["simple", "compound", "exception", "reasoning"]),
                           rng.choice(["channel", "ranking", "org_chart"]), n)
            n += 1
            assert check_prefix_invariance(b, w, rng, n_codebooks=2) == []
            cb = sample_codebook(rng, "action")
            p = b.build(w, "B01", "action", cb, keep_text=True)
            assert p.sites["decision"] == len(p.input_ids) - 1
            assert max(v for k, v in p.sites.items() if k != "decision") < p.sites["decision"]
            for s in DEFAULT_SYMBOL_POOL[:4]:
                full = b.tok(p.text + s, add_special_tokens=False)["input_ids"]
                assert full[:-1] == p.input_ids and len(full) == len(p.input_ids) + 1
