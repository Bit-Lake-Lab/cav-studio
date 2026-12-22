"""Tensor names and shapes per layer, against the table of docs/ARCHITECTURE.md."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from conftest import attn, emb, encoder, llama, mlp, res

from cav_studio_torch import model as M
from cav_studio_torch import spec as S
from cav_studio_torch.errors import InvalidInput


def shapes(spec: dict[str, Any], vocab: int = 50, labels: int | None = None) -> dict[str, tuple[int, ...]]:
    return M.build(S.parse_spec(spec), vocab, labels, torch.device("cpu")).shapes()


def lm(*layers: dict[str, Any], dim: int = 16) -> dict[str, Any]:
    return {"schema": 2, "name": "t", "task": "causal_lm", "layers": [emb(dim), *layers, {"type": "lm_head"}]}


def test_sgns_has_the_v1_tables() -> None:
    s = shapes({"schema": 1, "name": "w", "task": "embedding_sgns", "layers": [{"type": "embedding", "dim": 8}]})
    assert s == {"embedding.weight": (50, 8), "context.weight": (50, 8)}


def test_v1_pooled_names() -> None:
    spec = {
        "schema": 1,
        "name": "c",
        "task": "classifier",
        "layers": [
            emb(8),
            {"type": "mean_pool"},
            {"type": "linear", "out": 6},
            {"type": "layer_norm"},
            {"type": "activation", "function": "gelu"},
            {"type": "dropout", "p": 0.1},
            {"type": "linear", "out": 0, "bias": False},
        ],
    }
    assert shapes(spec, labels=3) == {
        "embedding.weight": (50, 8),
        "layers.2.weight": (6, 8),
        "layers.2.bias": (6,),
        "layers.3.weight": (6,),
        "layers.3.bias": (6,),
        "layers.6.weight": (3, 6),
    }


def test_decoder_paths_through_repeat_and_residual() -> None:
    s = shapes(llama(dim=32, blocks=2, heads=4, kv=2, tied=True))
    # Repeat at 1, repetition r, Residual j, inner layer k: layers.1.r.j.k
    assert s["layers.1.0.0.0.weight"] == (32,)  # RMSNorm
    assert s["layers.1.1.0.1.q.weight"] == (32, 32)
    assert s["layers.1.1.0.1.k.weight"] == (16, 32)  # 2 kv heads of 8
    assert s["layers.1.0.0.1.v.weight"] == (16, 32)
    assert s["layers.1.0.0.1.o.weight"] == (32, 32)
    assert s["layers.1.0.1.1.gate.weight"] == (96, 32)
    assert s["layers.1.0.1.1.up.weight"] == (96, 32)
    assert s["layers.1.1.1.1.down.weight"] == (32, 96)
    assert s["layers.2.weight"] == (32,)
    assert "layers.3.weight" not in s  # tied head
    assert len(s) == 1 + 2 * (1 + 4 + 1 + 3) + 1


def test_untied_head_and_positions() -> None:
    s = shapes(lm({"type": "positional_embedding", "max_len": 12}, {"type": "layer_norm"}))
    assert s["layers.1.weight"] == (12, 16)
    assert s["layers.2.weight"] == (16,) and s["layers.2.bias"] == (16,)
    assert s["layers.3.weight"] == (50, 16)


def test_attention_options() -> None:
    s = shapes(lm(attn(4, 1, head_dim=6, bias=True, qk_norm=True, rope={"theta": 1e4})))
    p = "layers.1"
    assert s[f"{p}.q.weight"] == (24, 16) and s[f"{p}.q.bias"] == (24,)
    assert s[f"{p}.k.weight"] == (6, 16) and s[f"{p}.k.bias"] == (6,)
    assert s[f"{p}.v.weight"] == (6, 16) and s[f"{p}.v.bias"] == (6,)
    assert s[f"{p}.o.weight"] == (16, 24) and s[f"{p}.o.bias"] == (16,)
    assert s[f"{p}.q_norm.weight"] == (6,) and s[f"{p}.k_norm.weight"] == (6,)


@pytest.mark.parametrize("act", ["gelu", "relu", "silu", "swiglu", "geglu"])
def test_mlp_names(act: str) -> None:
    s = shapes(lm(mlp(40, act, bias=True)))
    gated = act in ("swiglu", "geglu")
    assert s["layers.1.up.weight"] == (40, 16) and s["layers.1.up.bias"] == (40,)
    assert s["layers.1.down.weight"] == (16, 40) and s["layers.1.down.bias"] == (16,)
    assert ("layers.1.gate.weight" in s) == gated and ("layers.1.gate.bias" in s) == gated


def test_moe_names() -> None:
    s = shapes(lm({"type": "moe", "experts": 4, "top_k": 2, "hidden": 24, "activation": "swiglu", "shared_experts": 1}))
    assert s["layers.1.router.weight"] == (4, 16)
    for e in range(4):
        assert s[f"layers.1.experts.{e}.gate.weight"] == (24, 16)
        assert s[f"layers.1.experts.{e}.up.weight"] == (24, 16)
        assert s[f"layers.1.experts.{e}.down.weight"] == (16, 24)
    assert s["layers.1.shared.0.down.weight"] == (16, 24)
    assert not any(n.endswith(".bias") for n in s)
    s2 = shapes(lm({"type": "moe", "experts": 2, "top_k": 1, "hidden": 8, "activation": "gelu"}))
    assert "layers.1.experts.0.gate.weight" not in s2


def test_ssm_names() -> None:
    d = 40
    s = shapes(lm({"type": "ssm", "state": 16, "conv": 4, "expand": 2}, dim=d))
    big, r = 2 * d, math.ceil(d / 16)
    assert s == {
        "embedding.weight": (50, d),
        "layers.1.in_proj.weight": (2 * big, d),
        "layers.1.conv.weight": (big, 1, 4),
        "layers.1.conv.bias": (big,),
        "layers.1.x_proj.weight": (r + 32, big),
        "layers.1.dt_proj.weight": (big, r),
        "layers.1.dt_proj.bias": (big,),
        "layers.1.A_log": (big, 16),
        "layers.1.D": (big,),
        "layers.1.out_proj.weight": (d, big),
        "layers.2.weight": (50, d),
    }


@pytest.mark.parametrize(("cell", "gates"), [("lstm", 4), ("gru", 3)])
def test_recurrent_names(cell: str, gates: int) -> None:
    spec = lm({"type": "recurrent", "cell": cell, "hidden": 12})
    s = shapes(spec)
    assert s["layers.1.weight_ih"] == (gates * 12, 16)
    assert s["layers.1.weight_hh"] == (gates * 12, 12)
    assert s["layers.1.bias_ih"] == (gates * 12,) and s["layers.1.bias_hh"] == (gates * 12,)
    assert s["layers.2.weight"] == (50, 12)  # the head reads the recurrent width


def test_encoder_names() -> None:
    s = shapes(encoder("classifier"), labels=4)
    assert s["layers.1.weight"] == (64, 16)
    assert s["layers.2.0.weight"] == (16,) and s["layers.2.0.bias"] == (16,)
    assert s["layers.2.1.q.weight"] == (16, 16)
    assert s["layers.3.1.up.bias"] == (32,)
    assert s["layers.5.weight"] == (4, 16)


@pytest.mark.parametrize(
    ("spec", "msg"),
    [
        (lm(res({"type": "linear", "out": 8})), "give back width"),
        (lm(attn(3, 1)), "multiple of 3 heads"),
        (lm(attn(4, 3)), "multiple of kv_heads"),
        (lm(attn(2, 2, causal=False)), "must be causal"),
        (
            lm({"type": "recurrent", "cell": "gru", "hidden": 8}, dim=16)
            | {
                "layers": [
                    emb(16),
                    {"type": "recurrent", "cell": "gru", "hidden": 8},
                    {"type": "lm_head", "tie_embeddings": True},
                ]
            },
            "tied LmHead",
        ),
        (
            {
                "schema": 2,
                "name": "x",
                "task": "causal_lm",
                "layers": [emb(8), {"type": "conv2d", "out": 3, "kernel": 3}],
            },
            "design-only",
        ),
        ({"schema": 2, "name": "x", "task": "image_classifier", "layers": [emb(8)]}, "design-only"),
        (
            {"schema": 2, "name": "x", "task": "classifier", "layers": [emb(8), {"type": "linear", "out": 3}]},
            "MeanPool",
        ),
    ],
)
def test_bad_specs_are_refused(spec: dict[str, Any], msg: str) -> None:
    with pytest.raises(InvalidInput, match=msg):
        shapes(spec, labels=3)
