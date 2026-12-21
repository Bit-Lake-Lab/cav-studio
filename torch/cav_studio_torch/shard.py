"""The shard file: a member's part of the data, tokenized by the engine.

docs/ARCHITECTURE.md § "Shard file". A safetensors file with

| Tensor | Type | Shape | Meaning |
|---|---|---|---|
| `tokens` | I32 | `[T]` | token ids of every record, concatenated (pairs: the `a` sides) |
| `offsets` | I64 | `[R + 1]` | record `r` is `tokens[offsets[r]..offsets[r+1]]` |
| `b_tokens`, `b_offsets` | I32, I64 | | pairs: the `b` sides |
| `labels` | I64 | `[R]` | labeled data: label index |
| `counts` | I64 | `[V]` | SGNS: token counts (negatives, subsampling) |

and the metadata entry `cav-studio/shard` = JSON `{"task", "vocab_size",
"pad_id", "eos_id", "seq_len", "num_labels", "records", "max_tokens"}`.
`write` makes the same file, for tests and tools.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .errors import InvalidInput

META_KEY = "cav-studio/shard"

IntSeqs = Sequence[Any]


@dataclass(frozen=True)
class Meta:
    task: str
    vocab_size: int
    pad_id: int | None = None
    eos_id: int | None = None
    seq_len: int | None = None
    num_labels: int | None = None
    records: int = 0
    max_tokens: int = 256
    #: The `<unk>` id that SGNS leaves out (0 for the word tokenizer).
    unk_id: int | None = 0


@dataclass(frozen=True)
class Shard:
    meta: Meta
    #: One int64 array per record (pairs: the `a` side).
    records: list[np.ndarray]
    #: Pairs: the `b` side of each record.
    b_records: list[np.ndarray] | None
    labels: np.ndarray | None
    counts: np.ndarray | None


def _opt_int(meta: dict[str, Any], key: str) -> int | None:
    v = meta.get(key)
    if v is None:
        return None
    if not isinstance(v, int) or isinstance(v, bool):
        raise InvalidInput(f"shard metadata: {key} must be an integer")
    return v


def _split(tokens: np.ndarray, offsets: np.ndarray, what: str) -> list[np.ndarray]:
    if offsets.ndim != 1 or offsets.size == 0 or offsets[0] != 0 or offsets[-1] != tokens.size:
        raise InvalidInput(f"shard: the {what} offsets do not cover the tokens")
    if np.any(np.diff(offsets) < 0):
        raise InvalidInput(f"shard: the {what} offsets go backwards")
    t = tokens.astype(np.int64)
    return [t[offsets[r] : offsets[r + 1]] for r in range(offsets.size - 1)]


def read(path: str | Path) -> Shard:
    try:
        with safe_open(str(path), framework="np") as f:
            raw_meta = (f.metadata() or {}).get(META_KEY)
            arrays = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118 - not a dict
    except FileNotFoundError:
        raise InvalidInput(f"no shard file at {path}") from None
    except Exception as e:  # safetensors raises its own error types
        raise InvalidInput(f"the shard file cannot be read: {e}") from None
    if raw_meta is None:
        raise InvalidInput(f"the shard file lacks its {META_KEY} metadata")
    try:
        m = json.loads(raw_meta)
    except json.JSONDecodeError as e:
        raise InvalidInput(f"the shard metadata is not JSON: {e}") from None
    if not isinstance(m, dict):
        raise InvalidInput("the shard metadata is not an object")
    vocab = _opt_int(m, "vocab_size")
    records = _opt_int(m, "records")
    if vocab is None or records is None or not isinstance(m.get("task"), str):
        raise InvalidInput("the shard metadata needs task, vocab_size and records")
    meta = Meta(
        task=m["task"],
        vocab_size=vocab,
        pad_id=_opt_int(m, "pad_id"),
        eos_id=_opt_int(m, "eos_id"),
        seq_len=_opt_int(m, "seq_len"),
        num_labels=_opt_int(m, "num_labels"),
        records=records,
        max_tokens=_opt_int(m, "max_tokens") or 256,
        unk_id=_opt_int(m, "unk_id") if "unk_id" in m else 0,
    )
    for name, dtype in (
        ("tokens", np.int32),
        ("offsets", np.int64),
        ("b_tokens", np.int32),
        ("b_offsets", np.int64),
        ("labels", np.int64),
        ("counts", np.int64),
    ):
        if name in arrays and arrays[name].dtype != dtype:
            raise InvalidInput(f"shard: {name} must be {np.dtype(dtype).name}, not {arrays[name].dtype}")
    if "tokens" not in arrays or "offsets" not in arrays:
        raise InvalidInput("shard: tokens and offsets are required")
    recs = _split(arrays["tokens"], arrays["offsets"], "record")
    if len(recs) != meta.records:
        raise InvalidInput(f"shard: {len(recs)} records, the metadata says {meta.records}")
    b_recs = None
    if "b_tokens" in arrays or "b_offsets" in arrays:
        if "b_tokens" not in arrays or "b_offsets" not in arrays:
            raise InvalidInput("shard: b_tokens and b_offsets go together")
        b_recs = _split(arrays["b_tokens"], arrays["b_offsets"], "b")
        if len(b_recs) != len(recs):
            raise InvalidInput("shard: the a and b sides have different record counts")
    labels = arrays.get("labels")
    if labels is not None and labels.shape != (len(recs),):
        raise InvalidInput("shard: one label per record")
    counts = arrays.get("counts")
    if counts is not None and counts.shape != (meta.vocab_size,):
        raise InvalidInput("shard: counts must have vocab_size entries")
    for name in ("tokens", "b_tokens"):
        t = arrays.get(name)
        if t is not None and t.size and (int(t.min()) < 0 or int(t.max()) >= meta.vocab_size):
            raise InvalidInput(f"shard: a token id is outside the vocabulary of {meta.vocab_size}")
    return Shard(meta=meta, records=recs, b_records=b_recs, labels=labels, counts=counts)


def _concat(seqs: IntSeqs) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    for i, s in enumerate(seqs):
        offsets[i + 1] = offsets[i] + len(s)
    parts = [np.asarray(s, dtype=np.int32) for s in seqs]
    flat = np.concatenate(parts) if parts else np.zeros(0, np.int32)
    return flat.astype(np.int32), offsets


def write(
    path: str | Path,
    meta: Meta,
    records: IntSeqs,
    b_records: IntSeqs | None = None,
    labels: Sequence[int] | np.ndarray | None = None,
    counts: Sequence[int] | np.ndarray | None = None,
) -> None:
    """Writes a shard file in the contract's format (`meta.records` is ignored)."""
    tokens, offsets = _concat(records)
    tensors = {"tokens": tokens, "offsets": offsets}
    if b_records is not None:
        tensors["b_tokens"], tensors["b_offsets"] = _concat(b_records)
    if labels is not None:
        tensors["labels"] = np.asarray(labels, dtype=np.int64)
    if counts is not None:
        tensors["counts"] = np.asarray(counts, dtype=np.int64)
    m: dict[str, Any] = {
        "task": meta.task,
        "vocab_size": meta.vocab_size,
        "pad_id": meta.pad_id,
        "eos_id": meta.eos_id,
        "seq_len": meta.seq_len,
        "num_labels": meta.num_labels,
        "records": len(records),
        "max_tokens": meta.max_tokens,
    }
    if meta.unk_id != 0:
        m["unk_id"] = meta.unk_id
    save_file(tensors, str(path), metadata={META_KEY: json.dumps(m)})
