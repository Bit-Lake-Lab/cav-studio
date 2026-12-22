"""Examples of each task, drawn from a shard.

docs/ARCHITECTURE.md § "Data for language models" and § Engine (Training):

- `causal_lm`, text: the token stream is the shard's documents in order, each
  followed by `eos`; an example is a window of `seq_len + 1` tokens at a
  uniformly drawn start (input = first `seq_len`, target = last `seq_len`).
- `causal_lm`, pairs: `a + eos + b + eos`, truncated or padded with `pad` to
  `seq_len + 1`; the loss is on `b`'s tokens and its `eos`.
- `embedding_contrastive` and `classifier`: shuffled passes over the records
  (no repeat within a pass), at most `max_tokens` tokens per text.
- `embedding_sgns`: a token drawn uniformly (rejected with word2vec's discard
  probability), a window `1..=window`, one kept word in it; negatives from the
  unigram distribution to the ¾ power, avoiding the positive.

Each task also has its *canonical* first batch (`first_batch_loss`, the
parity check): non-overlapping windows from position 0 for text, records in
order otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .errors import InvalidInput
from .shard import Shard

IGNORE = -100


class Epochs:
    """Endless shuffled passes over `0..n`."""

    def __init__(self, n: int, rng: np.random.Generator) -> None:
        self.order = rng.permutation(n)
        self.pos = 0

    def take(self, k: int, rng: np.random.Generator) -> np.ndarray:
        out = np.empty(k, dtype=np.int64)
        for i in range(k):
            if self.pos == len(self.order):
                self.order = rng.permutation(len(self.order))
                self.pos = 0
            out[i] = self.order[self.pos]
            self.pos += 1
        return out


@dataclass
class Tokens:
    """Padded ids `[B, L]` and the real-token mask (None when nothing is padding)."""

    ids: Tensor
    mask: Tensor | None

    def to(self, device: torch.device) -> Tokens:
        return Tokens(
            self.ids.to(device, non_blocking=True),
            None if self.mask is None else self.mask.to(device, non_blocking=True),
        )


def pad_batch(seqs: list[np.ndarray], limit: int, pad: int) -> Tokens:
    """Each sequence cut to `limit` tokens and padded to the longest (at least 1)."""
    lens = [min(len(s), limit) for s in seqs]
    width = max(max(lens, default=0), 1)
    ids = np.full((len(seqs), width), pad, dtype=np.int64)
    mask = np.zeros((len(seqs), width), dtype=bool)
    for i, (s, n) in enumerate(zip(seqs, lens, strict=True)):
        ids[i, :n] = s[:n]
        mask[i, :n] = True
    return Tokens(torch.from_numpy(ids), None if mask.all() else torch.from_numpy(mask))


@dataclass
class LmBatch:
    inputs: Tokens
    #: `[B, L]`, `IGNORE` where no token is predicted.
    targets: Tensor

    def to(self, device: torch.device) -> LmBatch:
        return LmBatch(self.inputs.to(device), self.targets.to(device, non_blocking=True))


class LmText:
    def __init__(self, shard: Shard, seq_len: int) -> None:
        eos, pad = shard.meta.eos_id, shard.meta.pad_id
        if eos is None:
            raise InvalidInput("a causal_lm shard needs an eos_id")
        self.seq_len = seq_len
        self.pad = pad if pad is not None else eos
        parts: list[np.ndarray] = []
        for r in shard.records:
            parts.append(r)
            parts.append(np.array([eos], dtype=np.int64))
        self.stream = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        if self.stream.size < 2:
            raise InvalidInput("the shard has no text to learn from")

    def _window(self, start: int) -> tuple[np.ndarray, np.ndarray, int]:
        """Inputs `w[:-1]` and targets `w[1:]` of the window `w` at `start`,
        padded to `seq_len`, and how many positions are real."""
        w = self.stream[start : start + self.seq_len + 1]
        n = len(w) - 1
        ids = np.full(self.seq_len, self.pad, dtype=np.int64)
        tgt = np.full(self.seq_len, IGNORE, dtype=np.int64)
        ids[:n] = w[:n]
        tgt[:n] = w[1:]
        return ids, tgt, n

    def _batch(self, starts: list[int]) -> LmBatch:
        rows = [self._window(s) for s in starts]
        ids = np.stack([r[0] for r in rows])
        tgt = np.stack([r[1] for r in rows])
        mask = None
        if any(r[2] < self.seq_len for r in rows):
            m = np.zeros_like(ids, dtype=bool)
            for i, r in enumerate(rows):
                m[i, : r[2]] = True
            mask = torch.from_numpy(m)
        return LmBatch(Tokens(torch.from_numpy(ids), mask), torch.from_numpy(tgt))

    def sample(self, batch: int, rng: np.random.Generator) -> LmBatch:
        hi = self.stream.size - self.seq_len  # starts 0..T − seq_len − 1
        if hi <= 0:
            return self._batch([0] * batch)
        return self._batch([int(s) for s in rng.integers(0, hi, size=batch)])

    def canonical(self, batch: int) -> LmBatch:
        """Windows at `0, seq_len, 2·seq_len…` while one token follows the start
        (the last may be shorter: its missing targets are not predicted)."""
        starts = [k * self.seq_len for k in range(batch) if k * self.seq_len + 1 < self.stream.size]
        return self._batch(starts)


class LmPairs:
    def __init__(self, shard: Shard, seq_len: int) -> None:
        eos, pad = shard.meta.eos_id, shard.meta.pad_id
        if eos is None or pad is None:
            raise InvalidInput("a causal_lm shard of pairs needs eos_id and pad_id")
        if shard.b_records is None:
            raise InvalidInput("a causal_lm shard of pairs needs the b sides (b_tokens, b_offsets)")
        if not shard.records:
            raise InvalidInput("the shard has no records")
        self.a, self.b = shard.records, shard.b_records
        self.eos, self.pad, self.seq_len = eos, pad, seq_len
        self.epochs: Epochs | None = None

    def example(self, r: int) -> tuple[np.ndarray, np.ndarray, int]:
        a, b, eos = self.a[r], self.b[r], self.eos
        full = np.concatenate([a, [eos], b, [eos]]).astype(np.int64)[: self.seq_len + 1]
        real = len(full)
        seq = np.full(self.seq_len + 1, self.pad, dtype=np.int64)
        seq[:real] = full
        ids, tgt = seq[:-1].copy(), seq[1:].copy()
        ids[real - 1 :] = self.pad  # the last token is only a target
        # Full-sequence positions of b and its eos: [len(a) + 1, len(a) + len(b) + 2).
        lo, hi = len(a) + 1, len(a) + len(b) + 2
        keep = np.zeros(self.seq_len, dtype=bool)
        keep[max(lo - 1, 0) : min(hi - 1, self.seq_len)] = True
        tgt[~keep] = IGNORE
        return ids, tgt, real - 1

    def _batch(self, rows: np.ndarray) -> LmBatch:
        ex = [self.example(int(r)) for r in rows]
        ids = np.stack([e[0] for e in ex])
        tgt = np.stack([e[1] for e in ex])
        m = np.zeros_like(ids, dtype=bool)
        for i, e in enumerate(ex):
            m[i, : e[2]] = True
        mask = None if m.all() else torch.from_numpy(m)
        return LmBatch(Tokens(torch.from_numpy(ids), mask), torch.from_numpy(tgt))

    def sample(self, batch: int, rng: np.random.Generator) -> LmBatch:
        if self.epochs is None:
            self.epochs = Epochs(len(self.a), rng)
        return self._batch(self.epochs.take(batch, rng))

    def canonical(self, batch: int) -> LmBatch:
        return self._batch(np.arange(min(batch, len(self.a))))


def _pad_id(shard: Shard) -> int:
    p = shard.meta.pad_id
    return p if p is not None and 0 <= p < shard.meta.vocab_size else 0


def _limit(shard: Shard, positions: int | None) -> int:
    limit = shard.meta.max_tokens
    return min(limit, positions) if positions is not None else limit


class ContrastivePairs:
    def __init__(self, shard: Shard, positions: int | None) -> None:
        if shard.b_records is None:
            raise InvalidInput("a sentence encoder trains on pairs: the shard lacks b_tokens")
        if not shard.records:
            raise InvalidInput("the shard has no records")
        self.a, self.b = shard.records, shard.b_records
        self.pad, self.limit = _pad_id(shard), _limit(shard, positions)
        self.epochs: Epochs | None = None

    def _batch(self, rows: np.ndarray) -> tuple[Tokens, Tokens]:
        return (
            pad_batch([self.a[int(r)] for r in rows], self.limit, self.pad),
            pad_batch([self.b[int(r)] for r in rows], self.limit, self.pad),
        )

    def sample(self, batch: int, rng: np.random.Generator) -> tuple[Tokens, Tokens]:
        if self.epochs is None:
            self.epochs = Epochs(len(self.a), rng)
        return self._batch(self.epochs.take(batch, rng))

    def canonical(self, batch: int) -> tuple[Tokens, Tokens]:
        return self._batch(np.arange(min(batch, len(self.a))))


class Labeled:
    def __init__(self, shard: Shard, positions: int | None, num_labels: int) -> None:
        if shard.labels is None:
            raise InvalidInput("a classifier trains on labeled data: the shard lacks labels")
        if not shard.records:
            raise InvalidInput("the shard has no records")
        if shard.labels.size and (shard.labels.min() < 0 or shard.labels.max() >= num_labels):
            raise InvalidInput(f"a label index is outside the classifier's {num_labels} outputs")
        self.x, self.y = shard.records, shard.labels.astype(np.int64)
        self.pad, self.limit = _pad_id(shard), _limit(shard, positions)
        self.epochs: Epochs | None = None

    def _batch(self, rows: np.ndarray) -> tuple[Tokens, Tensor]:
        return (
            pad_batch([self.x[int(r)] for r in rows], self.limit, self.pad),
            torch.from_numpy(self.y[rows]),
        )

    def sample(self, batch: int, rng: np.random.Generator) -> tuple[Tokens, Tensor]:
        if self.epochs is None:
            self.epochs = Epochs(len(self.x), rng)
        return self._batch(self.epochs.take(batch, rng))

    def canonical(self, batch: int) -> tuple[Tokens, Tensor]:
        return self._batch(np.arange(min(batch, len(self.x))))


@dataclass
class SgnsBatch:
    centers: Tensor
    contexts: Tensor
    #: `[B, k]`; None when the recipe asks for no negatives.
    negatives: Tensor | None

    def to(self, device: torch.device) -> SgnsBatch:
        return SgnsBatch(
            self.centers.to(device),
            self.contexts.to(device),
            None if self.negatives is None else self.negatives.to(device),
        )


class Sgns:
    """Skip-gram pairs with dynamic windows, subsampling and ¾-power negatives."""

    def __init__(self, shard: Shard, window: int, negatives: int, subsample_t: float) -> None:
        if shard.counts is None:
            raise InvalidInput("an SGNS shard needs the token counts")
        unk = shard.meta.unk_id
        flat: list[np.ndarray] = []
        start: list[np.ndarray] = []
        end: list[np.ndarray] = []
        pos = 0
        for r in shard.records:
            s = r if unk is None else r[r != unk]
            if s.size == 0:
                continue
            flat.append(s)
            start.append(np.full(s.size, pos, dtype=np.int64))
            end.append(np.full(s.size, pos + s.size, dtype=np.int64))
            pos += s.size
        self.flat = np.concatenate(flat) if flat else np.zeros(0, np.int64)
        self.start = np.concatenate(start) if start else np.zeros(0, np.int64)
        self.end = np.concatenate(end) if end else np.zeros(0, np.int64)
        self.usable = np.nonzero(self.end - self.start >= 2)[0]
        if self.usable.size == 0:
            raise InvalidInput("no training sentence has two known words: nothing to learn from")
        self.window, self.k = window, negatives
        self.vocab_size = shard.meta.vocab_size
        counts = shard.counts.astype(np.float64)
        skip = np.zeros(counts.size, dtype=bool)
        if unk is not None and 0 <= unk < counts.size:
            skip[unk] = True
        counted = np.where(skip, 0.0, counts)
        total = counted.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            f = counted / total if total > 0 else np.zeros_like(counted)
            keep = np.where(
                (subsample_t > 0) & (counted > 0),
                np.minimum((np.sqrt(f / subsample_t) + 1.0) * subsample_t / f, 1.0),
                1.0,
            )
        self.keep = keep
        weights = np.power(counted, 0.75)
        if weights.sum() <= 0:
            raise InvalidInput("the vocabulary has no counted word to draw negatives from")
        self.neg_cum = np.cumsum(weights)

    def _draw_negatives(self, contexts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        total = self.neg_cum[-1]
        shape = (contexts.size, self.k)

        def draw(n: int) -> np.ndarray:
            idx = np.searchsorted(self.neg_cum, rng.random(n) * total, side="right")
            out: np.ndarray = np.minimum(idx, self.neg_cum.size - 1)
            return out

        neg = draw(contexts.size * self.k).reshape(shape)
        for _ in range(4):
            same = neg == contexts[:, None]
            if not same.any():
                break
            neg[same] = draw(int(same.sum()))
        return neg

    def sample(self, batch: int, rng: np.random.Generator) -> SgnsBatch:
        centers = np.empty(0, dtype=np.int64)
        contexts = np.empty(0, dtype=np.int64)
        attempts = 0
        while centers.size < batch:
            need = (batch - centers.size) * 2 + 8
            subsample = attempts < 64
            attempts += 1
            i = self.usable[rng.integers(0, self.usable.size, size=need)]
            w = self.flat[i]
            if subsample:
                ok = rng.random(need) < self.keep[w]
                i, w = i[ok], w[ok]
            b = rng.integers(1, self.window + 1, size=i.size)
            lo = np.maximum(i - b, self.start[i])
            hi = np.minimum(i + b + 1, self.end[i])
            # A position in [lo, hi) other than i, uniformly.
            j = lo + rng.integers(0, np.maximum(hi - lo - 1, 1))
            j = np.where(j >= i, j + 1, j)
            valid = (hi - lo >= 2) & (j < hi)
            i, w, j = i[valid], w[valid], j[valid]
            c = self.flat[j]
            if subsample:
                ok = rng.random(c.size) < self.keep[c]
                w, c = w[ok], c[ok]
            centers = np.concatenate([centers, w])
            contexts = np.concatenate([contexts, c])
        centers, contexts = centers[:batch], contexts[:batch]
        neg = self._draw_negatives(contexts, rng) if self.k > 0 else np.zeros((batch, 0), np.int64)
        return SgnsBatch(torch.from_numpy(centers), torch.from_numpy(contexts), torch.from_numpy(neg))

    def canonical(self, batch: int) -> SgnsBatch:
        """The first `batch` (center, context) pairs within `window`, sentence by
        sentence, with fixed negatives: the `i`-th of the flattened `[B, k]` is
        `1 + i mod (V − 1)` (as the engine)."""
        centers: list[int] = []
        contexts: list[int] = []
        starts = np.unique(self.start)
        done = False
        for s in starts:
            e = int(self.end[s])
            for i in range(int(s), e):
                for j in range(max(i - self.window, int(s)), min(i + self.window + 1, e)):
                    if j != i:
                        centers.append(int(self.flat[i]))
                        contexts.append(int(self.flat[j]))
                        done = len(centers) == batch
                    if done:
                        break
                if done:
                    break
            if done:
                break
        n = len(centers)
        neg = 1 + np.arange(n * self.k, dtype=np.int64) % max(self.vocab_size - 1, 1)
        return SgnsBatch(
            torch.tensor(centers, dtype=torch.long),
            torch.tensor(contexts, dtype=torch.long),
            torch.from_numpy(neg.reshape(n, self.k)) if self.k > 0 else None,
        )
