"""World / pair / case file I/O."""
from __future__ import annotations

import gzip
import json
import os
from typing import Dict, Iterable, Iterator, List, Mapping


def _open(path: str, mode: str = "rt"):
    return gzip.open(path, mode) if path.endswith(".gz") else open(path, mode)


def read_jsonl(path: str) -> List[dict]:
    with _open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: Iterable[Mapping]) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with _open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_worlds(path: str) -> Dict[str, dict]:
    return {w["world_id"]: w for w in read_jsonl(path)}
