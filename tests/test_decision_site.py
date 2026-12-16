"""Post-codebook (decision) sites require group-separable decoders and forbid context dims."""
import json

import pytest
import torch
from safetensors.torch import save_file

from causalih.codec import build_codecs
from causalih.validate import ArtifactError, load_and_validate

D = 64
INFO = {"d_model": D, "n_layers": 4}


def _write(tmp_path, manifest, tensors):
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp_path / "features.safetensors"))
    return tmp_path


def _base(position, decoder_key, decoder, groups, k=4):
    return {"schema_version": "causalih-codec/1", "model": "toy", "budget": 4,
            "sites": [{"name": "s0", "layer": 2, "position": position, "codec": "c0"}],
            "codecs": {"c0": {"input_dim": D, "latent_dim": k,
                              "encoder": [{"op": "linear", "weight": "E"}, {"op": "act", "fn": "tanh"}],
                              decoder_key: decoder}},
            "groups": groups}


G3 = {"H": [{"site": "s0", "dims": [0, 1]}], "P_A": [{"site": "s0", "dims": [2]}], "P_B": [{"site": "s0", "dims": [3]}]}


def test_linear_decoder_ok_at_decision(tmp_path):
    m = _base("decision", "decoder", [{"op": "linear", "weight": "Dw", "bias": "Db"}], G3)
    _write(tmp_path, m, {"E": torch.randn(4, D), "Dw": torch.randn(D, 4), "Db": torch.zeros(D)})
    load_and_validate(str(tmp_path), INFO, "toy", 4)


def test_nonlinear_joint_decoder_rejected_at_decision(tmp_path):
    dec = [{"op": "linear", "weight": "D1"}, {"op": "act", "fn": "gelu"}, {"op": "linear", "weight": "D2"}]
    m = _base("decision", "decoder", dec, G3)
    _write(tmp_path, m, {"E": torch.randn(4, D), "D1": torch.randn(8, 4), "D2": torch.randn(D, 8)})
    with pytest.raises(ArtifactError, match="post-codebook"):
        load_and_validate(str(tmp_path), INFO, "toy", 4)


def test_same_nonlinear_decoder_ok_before_codebook(tmp_path):
    dec = [{"op": "linear", "weight": "D1"}, {"op": "act", "fn": "gelu"}, {"op": "linear", "weight": "D2"}]
    m = _base("ctx_end", "decoder", dec, G3)
    _write(tmp_path, m, {"E": torch.randn(4, D), "D1": torch.randn(8, 4), "D2": torch.randn(D, 8)})
    load_and_validate(str(tmp_path), INFO, "toy", 4)


def _blocks(spec):
    return [{"dims": dims, "ops": [{"op": "linear", "weight": f"B{i}a"}, {"op": "act", "fn": "gelu"},
                                   {"op": "linear", "weight": f"B{i}b"}]} for i, dims in enumerate(spec)]


def _block_tensors(spec):
    t = {"E": torch.randn(4, D)}
    for i, dims in enumerate(spec):
        t[f"B{i}a"] = torch.randn(8, len(dims))
        t[f"B{i}b"] = torch.randn(D, 8)
    return t


def test_separable_blocks_ok_and_additive(tmp_path):
    spec = [[0, 1], [2], [3]]
    m = _base("decision", "decoder_blocks", _blocks(spec), G3)
    t = _block_tensors(spec)
    _write(tmp_path, m, t)
    man, tens, _ = load_and_validate(str(tmp_path), INFO, "toy", 4)
    c = build_codecs(man, tens)["c0"]
    z = torch.randn(5, 4)
    z2 = z.clone()
    z2[:, [0, 1]] = torch.randn(5, 2)
    delta = c.decode(z2) - c.decode(z)
    # only the H block contributes to the delta of an H swap
    blk = man["codecs"]["c0"]["decoder_blocks"][0]["ops"]
    from causalih.codec import run_network
    ref = run_network(blk, z2[:, [0, 1]], tens) - run_network(blk, z[:, [0, 1]], tens)
    assert torch.allclose(delta, ref, atol=1e-4)


def test_block_mixing_groups_rejected(tmp_path):
    spec = [[0, 2], [1], [3]]   # block 0 mixes H (0) and P_A (2)
    m = _base("decision", "decoder_blocks", _blocks(spec), G3)
    _write(tmp_path, m, _block_tensors(spec))
    with pytest.raises(ArtifactError, match="mixes dims"):
        load_and_validate(str(tmp_path), INFO, "toy", 4)


def test_context_rejected_at_decision(tmp_path):
    g = {"H": [{"site": "s0", "dims": [0]}], "P_A": [{"site": "s0", "dims": [1]}],
         "P_B": [{"site": "s0", "dims": [2]}], "context": [{"site": "s0", "dims": [3]}]}
    m = _base("decision", "decoder", [{"op": "linear", "weight": "Dw"}], g)
    _write(tmp_path, m, {"E": torch.randn(4, D), "Dw": torch.randn(D, 4)})
    with pytest.raises(ArtifactError, match="context"):
        load_and_validate(str(tmp_path), INFO, "toy", 4)


def test_blocks_must_partition(tmp_path):
    spec = [[0, 1], [2]]        # dim 3 missing
    m = _base("ctx_end", "decoder_blocks", _blocks(spec), G3)
    _write(tmp_path, m, _block_tensors(spec))
    with pytest.raises(ArtifactError, match="partition"):
        load_and_validate(str(tmp_path), INFO, "toy", 4)
