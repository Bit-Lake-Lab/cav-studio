"""The shard file and the examples drawn from it."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from cav_studio_torch import data as D
from cav_studio_torch import shard as SH
from cav_studio_torch.errors import InvalidInput


def lm_meta(**kw: int | None) -> SH.Meta:
    base: dict = {"task": "causal_lm", "vocab_size": 20, "pad_id": 0, "eos_id": 1, "seq_len": 4}
    base.update(kw)
    return SH.Meta(**base)


def test_shard_round_trip(tmp_path: Path) -> None:
    p = tmp_path / "s.safetensors"
    SH.write(p, SH.Meta("classifier", 9, num_labels=3, max_tokens=7), [[1, 2], [], [3]], labels=[2, 0, 1])
    s = SH.read(p)
    assert s.meta.records == 3 and s.meta.max_tokens == 7 and s.meta.num_labels == 3
    assert [r.tolist() for r in s.records] == [[1, 2], [], [3]]
    assert s.labels is not None and s.labels.tolist() == [2, 0, 1]
    assert s.b_records is None and s.counts is None


@pytest.mark.parametrize(
    ("tensors", "meta", "msg"),
    [
        ({"tokens": np.array([1], np.int32), "offsets": np.array([0, 1], np.int64)}, None, "metadata"),
        ({"tokens": np.array([1], np.int64), "offsets": np.array([0, 1], np.int64)}, {}, "int32"),
        ({"tokens": np.array([1, 2], np.int32), "offsets": np.array([0, 1], np.int64)}, {}, "cover"),
        ({"tokens": np.array([1, 99], np.int32), "offsets": np.array([0, 2], np.int64)}, {}, "outside"),
        ({"tokens": np.array([1, 2], np.int32), "offsets": np.array([0, 2], np.int64)}, {"records": 2}, "says 2"),
    ],
)
def test_bad_shards_are_refused(tmp_path: Path, tensors: dict, meta: dict | None, msg: str) -> None:
    p = tmp_path / "s.safetensors"
    md = None
    if meta is not None:
        m = {"task": "causal_lm", "vocab_size": 10, "records": 1, **meta}
        md = {SH.META_KEY: json.dumps(m)}
    save_file(tensors, str(p), metadata=md)
    with pytest.raises(InvalidInput, match=msg):
        SH.read(p)


def shard_of(tmp: Path, meta: SH.Meta, records: list, **kw: object) -> SH.Shard:
    p = tmp / "s.safetensors"
    SH.write(p, meta, records, **kw)  # type: ignore[arg-type]
    return SH.read(p)


def test_text_stream_and_canonical_windows(tmp_path: Path) -> None:
    s = shard_of(tmp_path, lm_meta(seq_len=3), [[5, 6, 7], [8, 9]])
    t = D.LmText(s, 3)
    assert t.stream.tolist() == [5, 6, 7, 1, 8, 9, 1]  # each document followed by eos
    b = t.canonical(10)
    # Windows at 0 and 3 (7 tokens: floor(6 / 3) = 2 windows of 4).
    assert b.inputs.ids.tolist() == [[5, 6, 7], [1, 8, 9]]
    assert b.targets.tolist() == [[6, 7, 1], [8, 9, 1]]
    assert b.inputs.mask is None
    r = t.sample(50, np.random.default_rng(0))
    assert r.inputs.ids.shape == (50, 3)
    for ids, tgt in zip(r.inputs.ids.tolist(), r.targets.tolist(), strict=True):
        s0 = next(i for i in range(4) if t.stream[i : i + 3].tolist() == ids)
        assert tgt == t.stream[s0 + 1 : s0 + 4].tolist()


def test_canonical_text_keeps_a_short_last_window(tmp_path: Path) -> None:
    # As the engine: windows at k·seq_len while a token follows the start.
    s = shard_of(tmp_path, lm_meta(seq_len=3), [[5, 6, 7], [8, 9, 10]])
    t = D.LmText(s, 3)
    assert t.stream.tolist() == [5, 6, 7, 1, 8, 9, 10, 1]
    b = t.canonical(10)
    assert b.inputs.ids.tolist() == [[5, 6, 7], [1, 8, 9], [10, 0, 0]]
    assert b.targets.tolist() == [[6, 7, 1], [8, 9, 10], [1, D.IGNORE, D.IGNORE]]
    assert b.inputs.mask is not None and b.inputs.mask[2].tolist() == [True, False, False]
    assert t.canonical(2).inputs.ids.shape == (2, 3)


def test_short_stream_is_padded_and_masked(tmp_path: Path) -> None:
    s = shard_of(tmp_path, lm_meta(seq_len=6), [[5, 6]])
    b = D.LmText(s, 6).sample(2, np.random.default_rng(0))
    # The last token is only a target: inputs 5 6, targets 6 eos.
    assert b.inputs.ids[0].tolist() == [5, 6, 0, 0, 0, 0]
    assert b.targets[0].tolist() == [6, 1, D.IGNORE, D.IGNORE, D.IGNORE, D.IGNORE]
    assert b.inputs.mask is not None and b.inputs.mask[0].tolist() == [True, True, False, False, False, False]


def test_pairs_predict_only_the_answer_and_its_eos(tmp_path: Path) -> None:
    s = shard_of(tmp_path, lm_meta(seq_len=6), [[5, 6], [7, 7, 7, 7, 7]], b_records=[[8], [9, 9, 9]])
    p = D.LmPairs(s, 6)
    b = p.canonical(4)
    # a + eos + b + eos = 5 6 1 8 1 (+ pad to 7); the last eos is only a target.
    assert b.inputs.ids[0].tolist() == [5, 6, 1, 8, 0, 0]
    assert b.targets[0].tolist() == [D.IGNORE, D.IGNORE, 8, 1, D.IGNORE, D.IGNORE]
    # 7 7 7 7 7 1 9 | 9 9 1 cut at 7 tokens: only the first answer token is predicted.
    assert b.inputs.ids[1].tolist() == [7, 7, 7, 7, 7, 1]
    assert b.targets[1].tolist() == [D.IGNORE] * 5 + [9]
    assert b.inputs.mask is not None
    assert b.inputs.mask.tolist() == [[True] * 4 + [False] * 2, [True] * 6]


def test_contrastive_and_labeled_batches(tmp_path: Path) -> None:
    long = list(range(1, 11))
    meta = SH.Meta("embedding_contrastive", 20, max_tokens=4)
    s = shard_of(tmp_path, meta, [[1, 2], long, [3]], b_records=[[4], [5, 6], []])
    c = D.ContrastivePairs(s, None)
    a, b = c.canonical(8)
    assert a.ids.tolist() == [[1, 2, 0, 0], [1, 2, 3, 4], [3, 0, 0, 0]]
    assert a.mask is not None and a.mask.sum(1).tolist() == [2, 4, 1]
    assert b.ids.shape == (3, 2) and b.mask is not None and b.mask.sum(1).tolist() == [1, 2, 0]
    # A positional embedding shorter than max_tokens bounds the texts.
    a2, _ = D.ContrastivePairs(s, 3).canonical(8)
    assert a2.ids.shape == (3, 3)
    seen = set()
    rng = np.random.default_rng(0)
    for _ in range(3):
        x, _ = c.sample(1, rng)
        seen.add(tuple(x.ids[0].tolist()))
    assert len(seen) == 3  # no repeat within a pass
    ls = shard_of(tmp_path, SH.Meta("classifier", 20, num_labels=2), [[1], [2]], labels=[1, 0])
    x, y = D.Labeled(ls, None, 2).canonical(2)
    assert y.tolist() == [1, 0] and x.mask is None
    with pytest.raises(InvalidInput, match="outside"):
        D.Labeled(ls, None, 1)


def sgns_shard(tmp: Path) -> SH.Shard:
    recs = [[1, 2, 0, 3], [4], [5, 6]]  # 0 = <unk>, left out
    counts = [100, 10, 10, 10, 10, 10, 1000]
    return shard_of(tmp, SH.Meta("embedding_sgns", 7), recs, counts=counts)


def test_sgns_canonical_pairs_match_v1(tmp_path: Path) -> None:
    s = D.Sgns(sgns_shard(tmp_path), 1, 2, 0.0)
    b = s.canonical(100)
    assert b.centers.tolist() == [1, 2, 2, 3, 5, 6]
    assert b.contexts.tolist() == [2, 1, 3, 2, 6, 5]
    # Fixed negatives, as the engine: the i-th of the flattened [B, k] is 1 + i mod (V − 1).
    assert b.negatives is not None
    assert b.negatives.tolist() == [[1, 2], [3, 4], [5, 6], [1, 2], [3, 4], [5, 6]]


def test_sgns_samples_stay_in_windows_and_avoid_positives(tmp_path: Path) -> None:
    s = D.Sgns(sgns_shard(tmp_path), 1, 3, 0.0)
    b = s.sample(400, np.random.default_rng(1))
    ok = {(1, 2), (2, 1), (2, 3), (3, 2), (5, 6), (6, 5)}
    assert all((c, x) in ok for c, x in zip(b.centers.tolist(), b.contexts.tolist(), strict=True))
    assert b.negatives is not None and b.negatives.shape == (400, 3)
    assert (b.negatives != 0).all()  # <unk> is never a negative
    # Redrawn up to 4 times (as v1): only the dominant word can still collide.
    rare = b.contexts != 6
    same = (b.negatives[rare] == b.contexts[rare][:, None]).float().mean().item()
    assert same < 0.001
    # ¾ power: id 6 (count 1000) against id 1 (count 10) is 100^0.75 ≈ 31.6.
    neg = b.negatives.flatten()
    ratio = (neg == 6).sum().item() / max((neg == 1).sum().item(), 1)
    assert 15 < ratio < 60


def test_sgns_subsampling_keeps_rare_words(tmp_path: Path) -> None:
    s = D.Sgns(sgns_shard(tmp_path), 2, 0, 1e-3)
    f = 10 / 1050
    want = min((np.sqrt(f / 1e-3) + 1) * 1e-3 / f, 1.0)
    assert abs(s.keep[1] - want) < 1e-12 and s.keep[0] == 1.0
    b = s.sample(64, np.random.default_rng(0))
    assert b.centers.shape == (64,) and torch.is_tensor(b.negatives)
