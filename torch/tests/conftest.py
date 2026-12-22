"""Helpers for the tests: specs as the control sends them, weights, shards and jobs."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from cav_studio_torch import model as M
from cav_studio_torch import shard as SH
from cav_studio_torch import spec as S

ROOT = Path(__file__).resolve().parents[1]


def emb(dim: int, scale: bool = False) -> dict[str, Any]:
    return {"type": "embedding", "dim": dim, "scale_by_sqrt_dim": scale}


def rms(eps: float = 1e-5) -> dict[str, Any]:
    return {"type": "norm", "kind": "rms", "eps": eps}


def attn(heads: int, kv: int, **kw: Any) -> dict[str, Any]:
    return {"type": "attention", "heads": heads, "kv_heads": kv, **kw}


def mlp(hidden: int, act: str, bias: bool = False) -> dict[str, Any]:
    return {"type": "mlp", "hidden": hidden, "activation": act, "bias": bias}


def res(*layers: dict[str, Any]) -> dict[str, Any]:
    return {"type": "residual", "layers": list(layers)}


def llama(dim: int = 32, blocks: int = 2, heads: int = 4, kv: int = 2, tied: bool = True, **attn_kw: Any) -> dict:
    a = {"rope": {"theta": 10000.0}, **attn_kw}
    return {
        "schema": 2,
        "name": "tiny llama",
        "task": "causal_lm",
        "input": {"type": "tokens", "max_len": 256},
        "layers": [
            emb(dim),
            {
                "type": "repeat",
                "count": blocks,
                "layers": [res(rms(), attn(heads, kv, **a)), res(rms(), mlp(dim * 3, "swiglu"))],
            },
            rms(),
            {"type": "lm_head", "tie_embeddings": tied},
        ],
    }


def encoder(task: str = "embedding_contrastive", dim: int = 16, out: int = 16) -> dict:
    layers: list[dict[str, Any]] = [
        emb(dim),
        {"type": "positional_embedding", "max_len": 64},
        res({"type": "layer_norm"}, attn(2, 2, causal=False)),
        res({"type": "layer_norm"}, mlp(dim * 2, "gelu", bias=True)),
        {"type": "mean_pool"},
        {"type": "linear", "out": out},
    ]
    if task == "embedding_contrastive":
        layers.append({"type": "l2_normalize"})
    else:
        layers[-1] = {"type": "linear", "out": 0}
    return {"schema": 2, "name": "enc", "task": task, "layers": layers}


def recipe(**kw: Any) -> dict[str, Any]:
    r: dict[str, Any] = {"seed": 1, "weight_decay": 0.0, "grad_clip": 1.0, "precision": "fp32"}
    r.update(kw)
    return r


def init_weights(m: M.Model, seed: int = 0, std: float = 0.1) -> dict[str, torch.Tensor]:
    """Test weights: small normal matrices, norm gains 1, biases 0, Mamba's own init."""
    g = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for name, shape in m.shapes().items():
        last = name.rsplit(".", 1)[-1]
        if last == "A_log":
            t = torch.log(torch.arange(1, shape[1] + 1, dtype=torch.float32)).repeat(shape[0], 1)
        elif last == "D":
            t = torch.ones(shape)
        elif name.endswith("dt_proj.bias"):
            t = torch.full(shape, math.log(math.expm1(0.01)))
        elif len(shape) >= 2:
            t = torch.randn(shape, generator=g) * std
        elif last in ("bias", "bias_ih", "bias_hh"):
            t = torch.randn(shape, generator=g) * 0.01
        else:
            t = 1.0 + torch.randn(shape, generator=g) * 0.05
        out[name] = t.float().contiguous()
    return out


def build(spec: dict[str, Any], vocab: int, num_labels: int | None = None, seed: int = 0) -> M.Model:
    m = M.build(S.parse_spec(spec), vocab, num_labels, torch.device("cpu"))
    with torch.no_grad():
        for n, t in init_weights(m, seed).items():
            m.tensors[n].copy_(t)
    return m


def save_weights(m: M.Model, path: Path) -> Path:
    save_file({n: p.detach().contiguous() for n, p in m.tensors.items()}, str(path))
    return path


def text_shard(path: Path, vocab: int = 40, docs: int = 30, seq_len: int = 16, seed: int = 0) -> Path:
    """Documents of a repeating pattern a model can learn (ids 2.. ; 0 = pad, 1 = eos)."""
    rng = np.random.default_rng(seed)
    recs = []
    for _ in range(docs):
        start = int(rng.integers(2, vocab))
        n = int(rng.integers(8, 40))
        recs.append([2 + (start + k) % (vocab - 2) for k in range(n)])
    SH.write(path, SH.Meta("causal_lm", vocab, pad_id=0, eos_id=1, seq_len=seq_len), recs)
    return path


def job(tmp: Path, spec: dict, shard: Path, weights: Path, **kw: Any) -> Path:
    j: dict[str, Any] = {
        "spec": spec,
        "recipe": recipe(),
        "steps": 3,
        "batch": 4,
        "lr": 0.01,
        "seed": 7,
        "device": "cpu",
        "num_labels": None,
        "shard": str(shard),
        "weights_in": str(weights),
        "state_in": None,
        "weights_out": str(tmp / "out.safetensors"),
        "state_out": str(tmp / "state.pt"),
        "threads": 2,
    }
    j.update(kw)
    p = tmp / "job.json"
    p.write_text(json.dumps(j))
    return p


def run_worker(*args: str, timeout: float = 120) -> tuple[int, list[dict[str, Any]], str]:
    proc = subprocess.run(
        [sys.executable, "-m", "cav_studio_torch", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=ROOT,
    )
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    return proc.returncode, lines, proc.stderr


mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")
