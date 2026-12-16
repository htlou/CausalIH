import json
import pickle
import struct

import pytest
import torch
from safetensors.torch import save_file

from causalih.codec import MAX_NESTING, MAX_OPS_PER_NETWORK, MAX_WIDTH, SCHEMA_VERSION, build_codecs
from causalih.validate import MAX_HEADER_BYTES, MAX_MANIFEST_BYTES, ArtifactError, load_and_validate


D = 64
K = 4
MODEL_INFO = {"d_model": D, "n_layers": 4}
TENSOR_FILE = "features.safetensors"
MANIFEST_FILE = "manifest.json"


def linear(weight):
    return {"op": "linear", "weight": weight}


@pytest.fixture
def das():
    g = torch.Generator().manual_seed(11)
    q, _ = torch.linalg.qr(torch.randn(D, K, generator=g))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model": "toy",
        "budget": K,
        "sites": [{"name": "site", "layer": 1, "position": "ctx_end", "codec": "main"}],
        "codecs": {
            "main": {
                "input_dim": D,
                "latent_dim": K,
                "encoder": [linear("enc")],
                "decoder": [linear("dec")],
            },
        },
        "groups": {
            group: [{"site": "site", "dims": [dim]}]
            for dim, group in enumerate(("H", "P_A", "P_B", "context"))
        },
    }
    return manifest, {"enc": q.T.contiguous(), "dec": q.contiguous()}


def write_artifact(path, manifest, tensors):
    (path / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    save_file(tensors, path / TENSOR_FILE)


@pytest.fixture
def artifact(tmp_path, das):
    write_artifact(tmp_path, *das)
    return tmp_path


def validate(path):
    return load_and_validate(path, MODEL_INFO, expected_model="toy")


def test_valid_das_like_artifact(artifact):
    manifest, tensors, report = load_and_validate(
        artifact, MODEL_INFO, expected_model="toy", expected_budget=K
    )
    assert report == {"n_params": 512, "param_limit": 4640, "latent_dims": 4, "warnings": []}
    torch.testing.assert_close(tensors["enc"] @ tensors["enc"].T, torch.eye(K))
    codec = build_codecs(manifest, tensors)["main"]
    z = torch.eye(K)
    torch.testing.assert_close(codec.encode(codec.decode(z)), z)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_valid_nonlinear_glu_mlp_artifact(tmp_path, das, dtype):
    manifest, _ = das
    manifest["codecs"]["main"].update(
        encoder=[
            {"op": "glu", "gate": linear("gate"), "up": linear("up"), "fn": "silu"},
            linear("project"),
        ],
        decoder=[
            linear("expand"),
            {"op": "residual", "body": [{"op": "act", "fn": "gelu"}]},
            linear("out"),
        ],
    )
    g = torch.Generator().manual_seed(12)
    shapes = {"gate": (8, D), "up": (8, D), "project": (K, 8), "expand": (8, K), "out": (D, 8)}
    tensors = {name: (0.1 * torch.randn(*shape, generator=g)).to(dtype) for name, shape in shapes.items()}
    write_artifact(tmp_path, manifest, tensors)

    manifest, loaded, report = validate(tmp_path)
    assert set(loaded) == set(tensors)
    assert all(t.dtype == dtype for t in loaded.values())
    assert report["n_params"] == 1600
    assert report["latent_dims"] == K
    codec = build_codecs(manifest, loaded)["main"]
    h = torch.ones(1, D)
    assert not torch.allclose(codec.encode(2 * h), 2 * codec.encode(h))
    assert codec.decode(codec.encode(h)).shape == h.shape


def test_shared_codec_counts_parameters_once_and_latents_per_site(tmp_path, das):
    manifest, tensors = das
    manifest["budget"] = 16
    manifest["sites"].append(dict(manifest["sites"][0], name="second", layer=2))
    write_artifact(tmp_path, manifest, tensors)
    _, _, report = validate(tmp_path)
    assert report["n_params"] == 2 * D * K
    assert report["latent_dims"] == 2 * K


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("schema_version",), "unknown", "schema_version"),
        (("model",), "other", "model"),
        (("budget",), 8, "budget must"),
        (("budget",), 4.0, "budget must"),
        (("sites", 0, "layer"), True, "layer must be an int"),
        (("sites", 0, "layer"), 4, "layer must be an int"),
        (("sites", 0, "position"), "answer", "position must be"),
        (("sites", 0, "position"), "last", "position must be"),
        (("sites", 0, "codec"), "ghost", "unknown codec"),
        (("sites", 0, "codec"), [], "unknown codec"),
        (("sites", 0, "name"), "site\n", "bad or duplicate site name"),
        (("codecs", "main", "input_dim"), 64.0, "input_dim"),
        (("codecs", "main", "latent_dim"), True, "latent_dim must be an int"),
        (("codecs", "main", "latent_dim"), 3, "encoder outputs 4"),
        (("codecs", "main", "encoder", 0, "op"), "unknown", "op .* not allowed"),
        (("codecs", "main", "encoder", 0, "extra"), 0, "unknown fields"),
        (("codecs", "main", "encoder", 0, "weight"), "ghost", "unknown tensor"),
        (("groups", "unknown"), [], "group names"),
        (("groups", "P_A", 0, "dims"), [0], "in both H and P_A"),
        (("groups", "H", 0, "dims"), [0, 0], "duplicate dims"),
        (("groups", "H", 0, "dims"), [K], "out of range"),
        (("groups", "H", 0, "dims"), [-1], "out of range"),
        (("groups", "H", 0, "dims"), [True], "non-empty int list"),
        (("groups", "H", 0, "site"), {}, "unknown site"),
        (("extra",), {}, "unknown top-level keys"),
    ],
)
def test_invalid_manifest_field(tmp_path, das, path, value, message):
    manifest, tensors = das
    item = manifest
    for part in path[:-1]:
        item = item[part]
    item[path[-1]] = value
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match=message):
        validate(tmp_path)


@pytest.mark.parametrize(
    "op, message",
    [
        ({"op": "act", "fn": "softmax"}, "activation .* not allowed"),
        ({"op": "topk", "k": True}, "topk k must be an int"),
        ({"op": "topk", "k": K + 1}, "topk k must be an int"),
        ({"op": "topk", "k": 0}, "topk k must be an int"),
        ({"op": "layernorm", "eps": True}, "eps out of range"),
        (
            {"op": "glu", "fn": "silu", "gate": {"op": "act", "fn": "silu"}, "up": linear("dec")},
            "must be a linear op",
        ),
    ],
)
def test_invalid_op(tmp_path, das, op, message):
    manifest, tensors = das
    manifest["codecs"]["main"]["encoder"].append(op)
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match=message):
        validate(tmp_path)


def test_network_op_limit_counts_nested_ops(tmp_path, das):
    manifest, tensors = das
    identity = {"op": "act", "fn": "identity"}
    # The projection and residual wrapper bring the total to the limit.
    body = [identity] * (MAX_OPS_PER_NETWORK - 2)
    manifest["codecs"]["main"]["encoder"].append({"op": "residual", "body": body})
    write_artifact(tmp_path, manifest, tensors)
    validate(tmp_path)

    body.append(identity)
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match="ops >"):
        validate(tmp_path)


def test_network_op_limit_rejects_oversized_flat_list(tmp_path, das):
    manifest, tensors = das
    manifest["codecs"]["main"]["encoder"].extend([{"op": "act", "fn": "identity"}] * MAX_OPS_PER_NETWORK)
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match="ops >"):
        validate(tmp_path)


def test_network_nesting_limit(tmp_path, das):
    manifest, tensors = das
    op = {"op": "act", "fn": "identity"}
    for _ in range(MAX_NESTING + 1):
        op = {"op": "residual", "body": [op]}
    manifest["codecs"]["main"]["encoder"].append(op)
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match="nesting deeper"):
        validate(tmp_path)


def test_network_width_limit(tmp_path, das):
    manifest, tensors = das
    manifest["codecs"]["main"]["encoder"].append(linear("wide"))
    tensors["wide"] = torch.zeros(MAX_WIDTH + 1, K)
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match="width .* outside"):
        validate(tmp_path)


def test_decoder_output_width_must_match_model(tmp_path, das):
    manifest, tensors = das
    tensors["dec"] = tensors["dec"][:-1].contiguous()
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match="decoder outputs 63"):
        validate(tmp_path)


def test_parameter_limit(tmp_path, das):
    manifest, tensors = das
    manifest["codecs"]["main"]["encoder"] = [linear("enc_hidden"), linear("enc_project")]
    del tensors["enc"]
    tensors["enc_hidden"] = torch.zeros(72, D)
    tensors["enc_project"] = torch.zeros(K, 72)
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match="parameters > limit .*8 x DAS"):
        validate(tmp_path)


@pytest.mark.parametrize(
    "additional_sites, layer, message",
    [
        (4, 2, "sites must be a list of 1..4"),
        (1, 1, "duplicate \\(layer, position\\)"),
        (1, 2, "total latent dims over all sites 8 > budget 4"),
    ],
)
def test_site_limits(tmp_path, das, additional_sites, layer, message):
    manifest, tensors = das
    manifest["sites"].extend(
        dict(manifest["sites"][0], name=f"site{i}", layer=layer) for i in range(additional_sites)
    )
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match=message):
        validate(tmp_path)


def test_unreferenced_tensors(tmp_path, das):
    manifest, tensors = das
    tensors["unused"] = torch.zeros(1)
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match="unreferenced tensors"):
        validate(tmp_path)


def test_unreferenced_codecs(tmp_path, das):
    manifest, tensors = das
    manifest["codecs"]["unused"] = manifest["codecs"]["main"]
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match="unreferenced codecs"):
        validate(tmp_path)


@pytest.mark.parametrize(
    "tensor, message",
    [
        (torch.zeros(K, D, dtype=torch.int32), "dtype .* not allowed"),
        (torch.zeros(K, D, 1), "bad shape"),
        (torch.tensor(1.0), "bad shape"),
        (torch.full((K, D), float("nan")), "non-finite values"),
        (torch.full((K, D), float("inf")), "non-finite values"),
    ],
    ids=["integer", "rank-three", "scalar", "nan", "inf"],
)
def test_invalid_tensor(tmp_path, das, tensor, message):
    manifest, tensors = das
    tensors["enc"] = tensor
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match=message):
        validate(tmp_path)


def test_smoke_test_rejects_nonfinite_network_output(tmp_path, das):
    manifest, tensors = das
    tensors["enc"].fill_(torch.finfo(torch.float32).max)
    write_artifact(tmp_path, manifest, tensors)
    with pytest.raises(ArtifactError, match="encoder smoke test failed"):
        validate(tmp_path)


def test_smoke_test_rejects_nonfinite_interchange_delta(tmp_path, das):
    manifest, tensors = das
    manifest["groups"] = {"H": manifest["groups"]["H"]}
    manifest["codecs"]["main"]["decoder"].insert(0, {"op": "act", "fn": "tanh"})
    tensors["enc"].zero_()
    tensors["enc"][0, 0] = 1
    tensors["dec"].zero_()
    tensors["dec"][0, 0] = torch.finfo(torch.float32).max * 0.75
    write_artifact(tmp_path, manifest, tensors)

    with pytest.raises(ArtifactError, match="interchange smoke test failed"):
        validate(tmp_path)


@pytest.mark.parametrize(
    "contents",
    [pickle.dumps({"data": [1, 2]}), struct.pack("<Q", MAX_HEADER_BYTES + 1), bytes(7)],
    ids=["renamed-pickle", "huge-header", "truncated-prefix"],
)
def test_invalid_tensor_file_prefix(artifact, contents):
    (artifact / TENSOR_FILE).write_bytes(contents)
    with pytest.raises(ArtifactError):
        validate(artifact)


@pytest.mark.parametrize("trailing", [True, False], ids=["trailing-byte", "missing-byte"])
def test_header_and_data_length_must_match(artifact, trailing):
    path = artifact / TENSOR_FILE
    data = path.read_bytes()
    path.write_bytes(data + b"\x00" if trailing else data[:-1])
    with pytest.raises(ArtifactError, match="trailing or missing bytes"):
        validate(artifact)


def read_tensor_parts(path):
    data = path.read_bytes()
    (size,) = struct.unpack_from("<Q", data)
    return json.loads(data[8:8 + size]), data[8 + size:]


def write_tensor_parts(path, header, data):
    raw_header = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + data)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("dtype", [], "dtype .* not allowed"),
        ("shape", [True, D], "bad shape"),
        ("data_offsets", [0], "bad .*offsets"),
        ("data_offsets", [0, "1024"], "bad .*offsets"),
        ("data_offsets", [0.0, 1024], "bad .*offsets"),
        ("data_offsets", [False, 1024], "bad .*offsets"),
        ("data_offsets", [-1, 1023], "bad .*offsets"),
        ("data_offsets", [0, 1023], "data size mismatch"),
    ],
)
def test_invalid_tensor_header_field(artifact, field, value, message):
    path = artifact / TENSOR_FILE
    header, data = read_tensor_parts(path)
    first_tensor = min(header, key=lambda name: header[name]["data_offsets"][0])
    header[first_tensor][field] = value
    write_tensor_parts(path, header, data)
    with pytest.raises(ArtifactError, match=message):
        validate(artifact)


def test_header_rejects_overlapping_tensor_ranges(artifact):
    path = artifact / TENSOR_FILE
    header, data = read_tensor_parts(path)
    header["enc"]["data_offsets"] = header["dec"]["data_offsets"]
    write_tensor_parts(path, header, data)
    with pytest.raises(ArtifactError, match="contiguous"):
        validate(artifact)


def test_header_allows_entries_out_of_offset_order(artifact):
    path = artifact / TENSOR_FILE
    header, data = read_tensor_parts(path)
    reversed_header = dict(sorted(header.items(), key=lambda item: -item[1]["data_offsets"][0]))
    write_tensor_parts(path, reversed_header, data)
    validate(artifact)


def test_header_rejects_invalid_metadata(artifact):
    path = artifact / TENSOR_FILE
    header, data = read_tensor_parts(path)
    header["__metadata__"] = {"format": 42}
    write_tensor_parts(path, header, data)
    with pytest.raises(ArtifactError, match="metadata"):
        validate(artifact)


def test_safetensors_loader_rejection_is_an_artifact_error(artifact):
    path = artifact / TENSOR_FILE
    header, data = read_tensor_parts(path)
    header["__metadata__"] = {"format": "\ud800"}
    write_tensor_parts(path, header, data)
    with pytest.raises(ArtifactError, match="could not load safetensors"):
        validate(artifact)


@pytest.mark.parametrize("filename", [MANIFEST_FILE, TENSOR_FILE])
def test_symlinked_artifact_files_are_rejected(artifact, filename):
    path = artifact / filename
    target = path.rename(artifact / "target")
    path.symlink_to(target)
    with pytest.raises(ArtifactError, match="missing or non-regular file"):
        validate(artifact)


def test_manifest_byte_limit(artifact):
    path = artifact / MANIFEST_FILE
    path.write_bytes(path.read_bytes().ljust(MAX_MANIFEST_BYTES, b" "))
    validate(artifact)
    with path.open("ab") as f:
        f.write(b" ")
    with pytest.raises(ArtifactError, match="manifest too large"):
        validate(artifact)


@pytest.mark.parametrize(
    "contents, message",
    [
        (b'{"budget": NaN}', "non-finite JSON constant"),
        (b'{"budget": Infinity}', "non-finite JSON constant"),
        (b'{"notes": 1e400}', "non-finite JSON number"),
        (b'{"notes":"\xff"}', "not valid JSON"),
        (b'{"notes":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}", "not valid JSON"),
        (b'{"budget":' + b"9" * 5000 + b"}", "not valid JSON"),
    ],
    ids=["nan", "infinity", "float-overflow", "non-utf8", "deep-json", "huge-integer"],
)
def test_invalid_manifest_json(artifact, contents, message):
    (artifact / MANIFEST_FILE).write_bytes(contents)
    with pytest.raises(ArtifactError, match=message):
        validate(artifact)


def test_duplicate_manifest_fields_are_rejected(artifact):
    path = artifact / MANIFEST_FILE
    path.write_bytes(path.read_bytes().replace(b'"layer": 1', b'"layer": 1, "layer": 1'))
    with pytest.raises(ArtifactError, match="duplicate JSON key"):
        validate(artifact)
