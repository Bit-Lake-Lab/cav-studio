"""Weights in and out (f32 safetensors, the contract's names) and the optimizer state."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .errors import InvalidInput
from .model import Model

#: Format tag of the worker's optimizer state file.
STATE_FORMAT = "cav-studio-torch/adamw-1"


def load_into(model: Model, path: str | Path) -> None:
    """Copies the tensors of `path` into the model. Refuses missing, extra,
    mis-shaped or non-f32 tensors (the worker never initializes)."""
    try:
        with safe_open(str(path), framework="pt") as f:
            names = set(f.keys())
            expected = model.shapes()
            missing = sorted(set(expected) - names)
            if missing:
                raise InvalidInput(f"the weights lack tensor {missing[0]}")
            extra = sorted(names - set(expected))
            if extra:
                raise InvalidInput(f"the weights have a tensor the architecture lacks: {extra[0]}")
            for name, shape in expected.items():
                t = f.get_tensor(name)
                if t.dtype != torch.float32:
                    raise InvalidInput(f"tensor {name} is {t.dtype}, not f32")
                if tuple(t.shape) != shape:
                    raise InvalidInput(f"tensor {name} has shape {list(t.shape)}; the architecture needs {list(shape)}")
                with torch.no_grad():
                    model.tensors[name].copy_(t)
    except InvalidInput:
        raise
    except FileNotFoundError:
        raise InvalidInput(f"no weights file at {path}") from None
    except Exception as e:  # safetensors raises its own error types
        raise InvalidInput(f"the weights file cannot be read: {e}") from None


def _replace(tmp: Path, path: Path) -> None:
    os.replace(tmp, path)


def save(model: Model, path: str | Path) -> None:
    """Writes every tensor as f32 on the CPU, atomically (temp file + rename)."""
    path = Path(path)
    tensors = {n: p.detach().to("cpu", torch.float32).contiguous() for n, p in model.tensors.items()}
    tmp = path.with_name(path.name + ".tmp")
    save_file(tensors, str(tmp))
    _replace(tmp, path)


def all_finite(model: Model) -> bool:
    return all(bool(torch.isfinite(p).all()) for p in model.tensors.values())


def load_state(path: str | Path | None, model: Model) -> dict[str, Any] | None:
    """The saved AdamW state if it fits the model's tensors, else None (start fresh)."""
    if path is None or not Path(path).exists():
        return None
    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        return None
    if not isinstance(state, dict) or state.get("format") != STATE_FORMAT:
        return None
    m, v, step = state.get("m"), state.get("v"), state.get("step")
    if not isinstance(m, dict) or not isinstance(v, dict) or not isinstance(step, int):
        return None
    shapes = model.shapes()
    for moments in (m, v):
        if set(moments) != set(shapes):
            return None
        if any(tuple(moments[n].shape) != s for n, s in shapes.items()):
            return None
    return state


def save_state(path: str | Path, step: int, m: dict[str, torch.Tensor], v: dict[str, torch.Tensor]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "format": STATE_FORMAT,
            "step": step,
            "m": {n: t.detach().to("cpu", torch.float32) for n, t in m.items()},
            "v": {n: t.detach().to("cpu", torch.float32) for n, t in v.items()},
        },
        str(tmp),
    )
    _replace(tmp, path)
