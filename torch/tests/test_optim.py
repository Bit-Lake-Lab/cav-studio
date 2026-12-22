"""The inner optimizer: AdamW decay groups, clipping, zero gradients, state."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from conftest import build, emb

from cav_studio_torch import train as T
from cav_studio_torch import weights as W


def classifier() -> dict:
    return {
        "schema": 1,
        "name": "c",
        "task": "classifier",
        "layers": [emb(3), {"type": "mean_pool"}, {"type": "layer_norm"}, {"type": "linear", "out": 2}],
    }


def test_weight_decay_only_on_matrices() -> None:
    m = build(classifier(), 5)
    before = {n: t.detach().clone() for n, t in m.tensors.items()}
    lr, wd = 0.1, 0.5
    opt = T.make_optimizer(m, lr, wd)
    params = [m.tensors[n] for n in sorted(m.tensors)]
    grads = {n: torch.full_like(t, 0.3) for n, t in m.tensors.items()}
    for n, t in m.tensors.items():
        t.grad = grads[n].clone()
    T.optimizer_step(opt, params, clip=0.0)
    for n, t in m.tensors.items():
        # First step: m̂ = g, v̂ = g², so the update is lr · g / (|g| + ε).
        step = lr * 0.3 / (0.3 + 1e-8)
        decay = 1 - lr * wd if before[n].ndim >= 2 else 1.0
        want = before[n] * decay - step
        assert torch.allclose(t.detach(), want, atol=1e-6), n
    decayed = {n for n, t in m.tensors.items() if t.ndim >= 2}
    assert decayed == {"embedding.weight", "layers.3.weight"}


def test_global_norm_clip_and_tensors_without_gradient() -> None:
    m = build(classifier(), 5)
    opt = T.make_optimizer(m, 0.0, 0.0)
    params = [m.tensors[n] for n in sorted(m.tensors)]
    m.tensors["layers.3.weight"].grad = torch.full((2, 3), 3.0)  # norm 3·√6
    T.optimizer_step(opt, params, clip=1.0)
    g = m.tensors["layers.3.weight"].grad
    assert g is not None and abs(g.norm().item() - 1.0) < 1e-5
    # Tensors with no gradient got zeros and an optimizer state, like the native engine.
    assert m.tensors["layers.2.bias"].grad is not None
    assert int(opt.state[m.tensors["layers.2.bias"]]["step"]) == 1


def test_state_round_trip_continues_the_moments(tmp_path: Path) -> None:
    m = build(classifier(), 5)
    opt = T.make_optimizer(m, 0.01, 0.0)
    params = [m.tensors[n] for n in sorted(m.tensors)]
    for _ in range(2):
        for t in params:
            t.grad = torch.ones_like(t)
        T.optimizer_step(opt, params, clip=0.0)
    names = sorted(m.tensors)
    W.save_state(
        tmp_path / "s.pt",
        2,
        {n: opt.state[m.tensors[n]]["exp_avg"] for n in names},
        {n: opt.state[m.tensors[n]]["exp_avg_sq"] for n in names},
    )
    state = W.load_state(tmp_path / "s.pt", m)
    assert state is not None and state["step"] == 2
    m_t = state["m"]["layers.3.weight"]
    assert torch.allclose(m_t, torch.full_like(m_t, 1 - 0.9**2))
    opt2 = T.make_optimizer(m, 0.01, 0.0)
    assert T.restore_state(opt2, m, state) == 2
    # A state of other shapes is ignored (start fresh).
    other = build({**classifier(), "layers": [emb(4), {"type": "mean_pool"}, {"type": "linear", "out": 2}]}, 5)
    assert W.load_state(tmp_path / "s.pt", other) is None
    assert W.load_state(tmp_path / "missing.pt", m) is None
    (tmp_path / "junk.pt").write_bytes(b"not a state")
    assert W.load_state(tmp_path / "junk.pt", m) is None


def test_bias_correction_continues_from_the_saved_step() -> None:
    m = build(classifier(), 5)
    opt = T.make_optimizer(m, 0.1, 0.0)
    t = m.tensors["layers.3.bias"]
    zeros = {n: torch.zeros_like(x) for n, x in m.tensors.items()}
    m_state = {**zeros, "layers.3.bias": torch.full((2,), 0.5)}
    v_state = {**zeros, "layers.3.bias": torch.full((2,), 0.25)}
    T.restore_state(opt, m, {"step": 9, "m": m_state, "v": v_state})
    before = t.detach().clone()
    for p in m.tensors.values():
        p.grad = torch.zeros_like(p)
    t.grad = torch.full((2,), 1.0)
    opt.step()
    mm = 0.9 * 0.5 + 0.1 * 1.0
    vv = 0.999 * 0.25 + 0.001 * 1.0
    mh, vh = mm / (1 - 0.9**10), vv / (1 - 0.999**10)
    want = before - 0.1 * mh / (math.sqrt(vh) + 1e-8)
    assert torch.allclose(t.detach(), want, atol=1e-6)
