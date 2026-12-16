"""Strict validation of a submitted feature artifact (manifest.json + features.safetensors).

The judge calls :func:`load_and_validate` and never imports or executes any
submitted code.  ``safetensors`` alone does not make an artifact safe, so this
module also checks file sizes, header size, dtypes, shapes, finiteness, the
op graph, latent / parameter / site budgets, and runs a bounded smoke test.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import time
from itertools import combinations
from typing import Dict, Mapping, Optional, Tuple

import torch

from .codec import (BUDGETS, GROUP_NAMES, MAX_SITES, SCHEMA_VERSION, VARIABLE_GROUPS, CodecError,
                    analyse_decoder, analyse_network, build_codecs, decoder_is_separable, param_limit,
                    total_latent_dims)
from .render import POST_CODEBOOK_SITES, SITE_POSITIONS

MAX_MANIFEST_BYTES = 1 << 20          # 1 MiB
MAX_TENSOR_FILE_BYTES = 1 << 30       # 1 GiB
MAX_HEADER_BYTES = 1 << 20
ALLOWED_DTYPES = {"F32", "F16", "BF16"}
NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
TOP_KEYS = {"schema_version", "model", "budget", "sites", "codecs", "groups", "notes"}
SMOKE_TIMEOUT_S = 20.0


class ArtifactError(ValueError):
    pass


def _strict_json(raw: bytes) -> dict:
    def bad_const(x):
        raise ArtifactError(f"non-finite JSON constant {x}")

    def finite_float(x):
        value = float(x)
        if not math.isfinite(value):
            raise ArtifactError("non-finite JSON number")
        return value

    def bounded_int(x):
        if len(x.lstrip("-")) > 20:
            raise ValueError("JSON integer exceeds 20 digits")
        return int(x)

    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ArtifactError(f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    try:
        obj = json.loads(raw.decode("utf-8"), parse_constant=bad_const, parse_float=finite_float,
                         parse_int=bounded_int, object_pairs_hook=unique_keys)
    except ArtifactError:
        raise
    except (ValueError, RecursionError) as e:
        raise ArtifactError(f"artifact is not valid JSON: {e}") from None
    if not isinstance(obj, dict):
        raise ArtifactError("artifact JSON must be an object")
    return obj


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def read_safetensors_header(path: str) -> Dict[str, dict]:
    size = os.path.getsize(path)
    if size > MAX_TENSOR_FILE_BYTES:
        raise ArtifactError(f"tensor file {size} bytes > {MAX_TENSOR_FILE_BYTES}")
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ArtifactError("tensor file truncated")
        (n,) = struct.unpack("<Q", head)
        if n > MAX_HEADER_BYTES or n + 8 > size:
            raise ArtifactError("safetensors header too large or truncated")
        hdr = _strict_json(f.read(n))
    metadata = hdr.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise ArtifactError("safetensors metadata must be an object with string values")
    ranges = []
    for name, info in hdr.items():
        if not NAME_RE.fullmatch(name):
            raise ArtifactError(f"bad tensor name {name!r}")
        if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
            raise ArtifactError(f"bad header entry for {name}")
        dtype = info["dtype"]
        if not isinstance(dtype, str) or dtype not in ALLOWED_DTYPES:
            raise ArtifactError(f"tensor {name}: dtype {dtype!r} not allowed")
        shp = info["shape"]
        if not isinstance(shp, list) or not (1 <= len(shp) <= 2) or not all(_is_int(s) and s > 0 for s in shp):
            raise ArtifactError(f"tensor {name}: bad shape {shp}")
        offsets = info["data_offsets"]
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(_is_int(x) and x >= 0 for x in offsets):
            raise ArtifactError(f"tensor {name}: bad data offsets")
        a, b = offsets
        item = 4 if dtype == "F32" else 2
        if b - a != math.prod(shp) * item:
            raise ArtifactError(f"tensor {name}: data size mismatch")
        ranges.append((a, b))
    end = 0
    for a, b in sorted(ranges):
        if a != end:
            raise ArtifactError("safetensors data offsets must be contiguous and non-overlapping")
        end = b
    if end + n + 8 != size:
        raise ArtifactError("tensor file has trailing or missing bytes")
    return hdr


def validate_manifest(m: Mapping, model_info: Mapping, shapes: Mapping[str, Tuple[int, ...]],
                      expected_model: Optional[str] = None, expected_budget: Optional[int] = None) -> dict:
    extra = set(m) - TOP_KEYS
    if extra:
        raise ArtifactError(f"unknown top-level keys {sorted(extra)}")
    if m.get("schema_version") != SCHEMA_VERSION:
        raise ArtifactError(f"schema_version must be {SCHEMA_VERSION}")
    if not isinstance(m.get("model"), str):
        raise ArtifactError("model must be a string")
    if expected_model is not None and m["model"] != expected_model:
        raise ArtifactError(f"model {m.get('model')!r} != {expected_model!r}")
    budget = m.get("budget")
    if not _is_int(budget) or budget not in BUDGETS:
        raise ArtifactError(f"budget must be one of {BUDGETS}")
    if expected_budget is not None and budget != expected_budget:
        raise ArtifactError(f"budget {budget} != {expected_budget}")
    notes = m.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 4096:
        raise ArtifactError("notes must be a string <= 4096 chars")

    d = int(model_info["d_model"])
    n_layers = int(model_info["n_layers"])

    sites = m.get("sites")
    if not isinstance(sites, list) or not (1 <= len(sites) <= MAX_SITES):
        raise ArtifactError(f"sites must be a list of 1..{MAX_SITES}")
    codecs = m.get("codecs")
    if not isinstance(codecs, dict) or not codecs:
        raise ArtifactError("codecs must be a non-empty object")
    site_names = set()
    locs = set()
    site_latent: Dict[str, int] = {}
    for s in sites:
        if not isinstance(s, dict) or set(s) != {"name", "layer", "position", "codec"}:
            raise ArtifactError("each site needs exactly name, layer, position, codec")
        if not isinstance(s["name"], str) or not NAME_RE.fullmatch(s["name"]) or s["name"] in site_names:
            raise ArtifactError(f"bad or duplicate site name {s['name']!r}")
        site_names.add(s["name"])
        if not _is_int(s["layer"]) or not (0 <= s["layer"] < n_layers):
            raise ArtifactError(f"site {s['name']}: layer must be an int in [0, {n_layers})")
        if s["position"] not in SITE_POSITIONS:
            raise ArtifactError(f"site {s['name']}: position must be one of {SITE_POSITIONS}")
        loc = (s["layer"], s["position"])
        if loc in locs:
            raise ArtifactError(f"duplicate (layer, position) {loc}")
        locs.add(loc)
        if not isinstance(s["codec"], str) or s["codec"] not in codecs:
            raise ArtifactError(f"site {s['name']}: unknown codec {s['codec']!r}")
    referenced = {s["codec"] for s in sites}
    if set(codecs) - referenced:
        raise ArtifactError(f"unreferenced codecs {sorted(set(codecs) - referenced)}")

    used = set()
    for cname, spec in codecs.items():
        if not NAME_RE.fullmatch(cname):
            raise ArtifactError(f"bad codec name {cname!r}")
        if not isinstance(spec, dict) or set(spec) not in ({"input_dim", "latent_dim", "encoder", "decoder"},
                                                            {"input_dim", "latent_dim", "encoder", "decoder_blocks"}):
            raise ArtifactError(f"codec {cname}: needs exactly input_dim, latent_dim, encoder and one of "
                                "decoder / decoder_blocks")
        if not _is_int(spec["input_dim"]) or spec["input_dim"] != d:
            raise ArtifactError(f"codec {cname}: input_dim must be {d}")
        k = spec["latent_dim"]
        if not _is_int(k) or not (1 <= k <= budget):
            raise ArtifactError(f"codec {cname}: latent_dim must be an int in [1, {budget}]")
        try:
            w, _ = analyse_network(spec["encoder"], d, shapes, used, where=f"{cname}.encoder")
            if w != k:
                raise ArtifactError(f"codec {cname}: encoder outputs {w}, latent_dim is {k}")
            w = analyse_decoder(spec, d, shapes, used, where=f"{cname}.decoder")
            if w != d:
                raise ArtifactError(f"codec {cname}: decoder outputs {w}, model width is {d}")
        except CodecError as e:
            raise ArtifactError(str(e)) from None
    for s in sites:
        site_latent[s["name"]] = codecs[s["codec"]]["latent_dim"]

    unused = set(shapes) - used
    if unused:
        raise ArtifactError(f"tensor file contains unreferenced tensors {sorted(unused)[:5]}")

    lat = total_latent_dims(m)
    if lat > budget:
        raise ArtifactError(f"total latent dims over all sites {lat} > budget {budget}")
    n_params = sum(math.prod(shapes[name]) for name in used)
    lim = param_limit(d, budget)
    if n_params > lim:
        raise ArtifactError(f"{n_params} parameters > limit {lim} (= 8 x DAS at k={budget})")

    groups = m.get("groups")
    if not isinstance(groups, dict):
        raise ArtifactError("groups must be an object")
    if set(groups) - set(GROUP_NAMES):
        raise ArtifactError(f"group names must be among {GROUP_NAMES}")
    owner: Dict[Tuple[str, int], str] = {}
    warnings = []
    for g, entries in groups.items():
        if not isinstance(entries, list):
            raise ArtifactError(f"group {g}: must be a list")
        seen_sites = set()
        for e in entries:
            if not isinstance(e, dict) or set(e) != {"site", "dims"}:
                raise ArtifactError(f"group {g}: entries need exactly site, dims")
            if not isinstance(e["site"], str) or e["site"] not in site_latent:
                raise ArtifactError(f"group {g}: unknown site {e['site']!r}")
            if e["site"] in seen_sites:
                raise ArtifactError(f"group {g}: site {e['site']} listed twice")
            seen_sites.add(e["site"])
            dims = e["dims"]
            if not isinstance(dims, list) or not dims or not all(_is_int(x) for x in dims):
                raise ArtifactError(f"group {g}: dims must be a non-empty int list")
            if len(set(dims)) != len(dims):
                raise ArtifactError(f"group {g}: duplicate dims")
            for x in dims:
                if not (0 <= x < site_latent[e["site"]]):
                    raise ArtifactError(f"group {g}: dim {x} out of range for site {e['site']}")
                key = (e["site"], x)
                if key in owner:
                    raise ArtifactError(f"dim {x} of site {e['site']} in both {owner[key]} and {g}")
                owner[key] = g
    for v in VARIABLE_GROUPS:
        if not groups.get(v):
            warnings.append(f"variable {v} has no latent group; its interventions are no-ops")

    # Post-codebook sites (the decision position) can see the readout question and the response
    # codebook.  There the decoder must be group-separable and no context dims are allowed, so the
    # intervention delta for a swapped group is f(z_donor) - f(z_recipient) of that group alone: the
    # codec cannot itself combine the donor's variable with the recipient's codebook / other
    # variables to write an answer (any composition must happen inside the model).
    for s in sites:
        if s["position"] not in POST_CODEBOOK_SITES:
            continue
        spec = codecs[s["codec"]]
        if not decoder_is_separable(spec):
            raise ArtifactError(f"site {s['name']} is post-codebook: its decoder must be a single linear op "
                                "or decoder_blocks")
        if any(e["site"] == s["name"] for e in groups.get("context", [])):
            raise ArtifactError(f"site {s['name']} is post-codebook: context dims are not allowed there")
        if "decoder_blocks" in spec:
            for blk in spec["decoder_blocks"]:
                owners = {owner.get((s["name"], x)) for x in blk["dims"]}
                if len(owners) != 1:
                    raise ArtifactError(f"site {s['name']}: a decoder block mixes dims of several groups "
                                        f"({sorted(map(str, owners))})")
    return {"n_params": n_params, "param_limit": lim, "latent_dims": lat, "warnings": warnings}


def load_and_validate(artifact_dir: str, model_info: Mapping, expected_model: Optional[str] = None,
                      expected_budget: Optional[int] = None, smoke: bool = True,
                      device: str = "cpu") -> Tuple[dict, Dict[str, torch.Tensor], dict]:
    """Returns (manifest, tensors, report). Raises ArtifactError on any problem."""
    mpath = os.path.join(artifact_dir, "manifest.json")
    tpath = os.path.join(artifact_dir, "features.safetensors")
    for p in (mpath, tpath):
        if not os.path.isfile(p) or os.path.islink(p):
            raise ArtifactError(f"missing or non-regular file {os.path.basename(p)}")
    try:
        with open(mpath, "rb") as f:
            raw = f.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ArtifactError("manifest too large")
        manifest = _strict_json(raw)
        hdr = read_safetensors_header(tpath)
    except OSError as e:
        raise ArtifactError(f"could not read artifact: {e}") from None
    shapes = {k: tuple(v["shape"]) for k, v in hdr.items()}
    report = validate_manifest(manifest, model_info, shapes, expected_model, expected_budget)

    from safetensors import SafetensorError
    from safetensors.torch import load_file

    try:
        tensors = load_file(tpath, device="cpu")
    except (SafetensorError, OSError) as e:
        raise ArtifactError(f"could not load safetensors: {e}") from None
    for k, t in tensors.items():
        if not torch.is_floating_point(t):
            raise ArtifactError(f"tensor {k} not floating point")
        if not torch.isfinite(t).all():
            raise ArtifactError(f"tensor {k} has non-finite values")

    if smoke:
        t0 = time.monotonic()
        codecs = build_codecs(manifest, tensors, device=device)
        g = torch.Generator().manual_seed(0)
        h = torch.randn(8, int(model_info["d_model"]), generator=g).to(device) * float(model_info.get("resid_scale", 10.0))
        with torch.no_grad():
            clean = {}
            for name, c in codecs.items():
                z = c.encode(h)
                if z.shape != (8, c.latent_dim) or not torch.isfinite(z).all():
                    raise ArtifactError(f"codec {name}: encoder smoke test failed")
                out = c.decode(z)
                if out.shape != h.shape or not torch.isfinite(out).all():
                    raise ArtifactError(f"codec {name}: decoder smoke test failed")
                clean[name] = z, out
            for site in manifest["sites"]:
                groups = [e["dims"] for g in VARIABLE_GROUPS for e in manifest["groups"].get(g, [])
                          if e["site"] == site["name"]]
                if not groups:
                    continue
                swaps = groups + [a + b for a, b in combinations(groups, 2)]
                z, out = clean[site["codec"]]
                swapped = z.clone()
                for i in range(len(z)):
                    dims = swaps[i % len(swaps)]
                    swapped[i, dims] = z[(i + 1) % len(z), dims]
                delta = codecs[site["codec"]].decode(swapped) - out
                if not torch.isfinite(delta).all():
                    raise ArtifactError(f"site {site['name']}: interchange smoke test failed")
        if time.monotonic() - t0 > SMOKE_TIMEOUT_S:
            raise ArtifactError("codec smoke test too slow")
    return manifest, tensors, report
