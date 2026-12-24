"""The parts of the contract the worker reads: `ArchitectureSpec` and `Recipe`.

Mirrors `rust/crates/cav-studio-proto/src/lib.rs` (serde, `snake_case`, layers
tagged by `type`). Only what training needs is kept; unknown fields are
ignored like serde does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .errors import InvalidInput

TOKEN_TASKS = ("embedding_sgns", "embedding_contrastive", "classifier", "causal_lm")
ACTIVATIONS = ("relu", "gelu", "tanh", "silu", "sigmoid")
MLP_ACTIVATIONS = ("gelu", "relu", "silu", "swiglu", "geglu", "geglu_exact")
#: Layers that exist in the contract for design and analysis only.
DESIGN_ONLY = (
    "patch_embed",
    "conv2d",
    "conv1d",
    "norm2d",
    "pool2d",
    "global_pool",
    "flatten",
    "upsample",
    "u_net",
)


@dataclass(frozen=True)
class Embedding:
    dim: int
    scale_by_sqrt_dim: bool = False


@dataclass(frozen=True)
class PositionalEmbedding:
    max_len: int


@dataclass(frozen=True)
class MeanPool:
    pass


@dataclass(frozen=True)
class ClsPool:
    pass


@dataclass(frozen=True)
class Linear:
    out: int
    bias: bool = True


@dataclass(frozen=True)
class Activation:
    function: str


@dataclass(frozen=True)
class Norm:
    """`LayerNorm` (kind `layer`, eps 1e-5) and `Norm`."""

    kind: str
    eps: float = 1e-5


@dataclass(frozen=True)
class Dropout:
    p: float


@dataclass(frozen=True)
class L2Normalize:
    pass


@dataclass(frozen=True)
class Attention:
    heads: int
    kv_heads: int
    head_dim: int | None = None
    causal: bool = True
    rope_theta: float | None = None
    qk_norm: bool = False
    bias: bool = False
    window: int | None = None
    window_ahead: int | None = None


@dataclass(frozen=True)
class Mlp:
    hidden: int
    activation: str
    bias: bool = False


@dataclass(frozen=True)
class Moe:
    experts: int
    top_k: int
    hidden: int
    activation: str
    shared_experts: int = 0


@dataclass(frozen=True)
class Recurrent:
    cell: str
    hidden: int


@dataclass(frozen=True)
class Ssm:
    state: int
    conv: int
    expand: int


@dataclass(frozen=True)
class Residual:
    layers: tuple[Layer, ...]


@dataclass(frozen=True)
class Repeat:
    count: int
    layers: tuple[Layer, ...]


@dataclass(frozen=True)
class LmHead:
    tie_embeddings: bool = False


Layer = (
    Embedding
    | PositionalEmbedding
    | MeanPool
    | ClsPool
    | Linear
    | Activation
    | Norm
    | Dropout
    | L2Normalize
    | Attention
    | Mlp
    | Moe
    | Recurrent
    | Ssm
    | Residual
    | Repeat
    | LmHead
)


@dataclass(frozen=True)
class Spec:
    name: str
    task: str
    layers: tuple[Layer, ...]
    max_len: int | None = None


@dataclass(frozen=True)
class SgnsParams:
    window: int = 5
    negatives: int = 5
    subsample_t: float = 1e-4


@dataclass(frozen=True)
class Recipe:
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    precision: str = "fp32"
    sgns: SgnsParams = field(default_factory=SgnsParams)
    temperature: float = 0.05
    seq_len: int | None = None


def _get(d: dict[str, Any], key: str, kind: type, where: str, default: Any = ...) -> Any:
    if key not in d or d[key] is None:
        if default is ...:
            raise InvalidInput(f"{where}: missing {key}")
        return default
    v = d[key]
    if kind is float and isinstance(v, int) and not isinstance(v, bool):
        v = float(v)
    if kind is int and isinstance(v, bool):
        raise InvalidInput(f"{where}: {key} must be an integer")
    if not isinstance(v, kind):
        raise InvalidInput(f"{where}: {key} must be {kind.__name__}")
    return v


def _positive(v: int, what: str) -> int:
    if v <= 0:
        raise InvalidInput(f"{what} must be at least 1")
    return v


def parse_layer(d: Any, path: str) -> Layer:
    if not isinstance(d, dict) or not isinstance(d.get("type"), str):
        raise InvalidInput(f"layer {path}: not a layer object")
    t = d["type"]
    w = f"layer {path} ({t})"
    if t == "embedding":
        return Embedding(
            _positive(_get(d, "dim", int, w), f"{w} dim"),
            _get(d, "scale_by_sqrt_dim", bool, w, False),
        )
    if t == "positional_embedding":
        return PositionalEmbedding(_positive(_get(d, "max_len", int, w), f"{w} max_len"))
    if t == "mean_pool":
        return MeanPool()
    if t == "cls_pool":
        return ClsPool()
    if t == "linear":
        out = _get(d, "out", int, w)
        if out < 0:
            raise InvalidInput(f"{w}: out must be ≥ 0")
        return Linear(out, _get(d, "bias", bool, w, True))
    if t == "activation":
        f = _get(d, "function", str, w)
        if f not in ACTIVATIONS:
            raise InvalidInput(f"{w}: unknown activation {f!r}")
        return Activation(f)
    if t == "layer_norm":
        return Norm("layer", 1e-5)
    if t == "norm":
        kind = _get(d, "kind", str, w)
        if kind not in ("layer", "rms"):
            raise InvalidInput(f"{w}: unknown norm kind {kind!r}")
        eps = _get(d, "eps", float, w, 1e-5)
        if not eps > 0:
            raise InvalidInput(f"{w}: eps must be > 0")
        return Norm(kind, eps)
    if t == "dropout":
        p = _get(d, "p", float, w)
        if not 0.0 <= p < 1.0:
            raise InvalidInput(f"{w}: p must be in [0, 1)")
        return Dropout(p)
    if t == "l2_normalize":
        return L2Normalize()
    if t == "attention":
        rope = d.get("rope")
        theta = None
        if rope is not None:
            if not isinstance(rope, dict):
                raise InvalidInput(f"{w}: rope must be an object")
            theta = _get(rope, "theta", float, w)
            if not theta > 0:
                raise InvalidInput(f"{w}: rope theta must be > 0")
        head_dim = d.get("head_dim")
        window = d.get("window")
        ahead = None if d.get("window_ahead") is None else _get(d, "window_ahead", int, w)
        if ahead is not None and (ahead < 0 or _get(d, "causal", bool, w, True)):
            raise InvalidInput(f"{w}: window_ahead must be ≥ 0 and needs non-causal attention")
        return Attention(
            heads=_positive(_get(d, "heads", int, w), f"{w} heads"),
            kv_heads=_positive(_get(d, "kv_heads", int, w), f"{w} kv_heads"),
            head_dim=None if head_dim is None else _positive(_get(d, "head_dim", int, w), f"{w} head_dim"),
            causal=_get(d, "causal", bool, w, True),
            rope_theta=theta,
            qk_norm=_get(d, "qk_norm", bool, w, False),
            bias=_get(d, "bias", bool, w, False),
            window=None if window is None else _positive(_get(d, "window", int, w), f"{w} window"),
            window_ahead=ahead,
        )
    if t == "mlp":
        act = _get(d, "activation", str, w)
        if act not in MLP_ACTIVATIONS:
            raise InvalidInput(f"{w}: unknown activation {act!r}")
        return Mlp(_positive(_get(d, "hidden", int, w), f"{w} hidden"), act, _get(d, "bias", bool, w, False))
    if t == "moe":
        act = _get(d, "activation", str, w)
        if act not in MLP_ACTIVATIONS:
            raise InvalidInput(f"{w}: unknown activation {act!r}")
        experts = _positive(_get(d, "experts", int, w), f"{w} experts")
        top_k = _positive(_get(d, "top_k", int, w), f"{w} top_k")
        if top_k > experts:
            raise InvalidInput(f"{w}: top_k must be at most experts")
        shared = _get(d, "shared_experts", int, w, 0)
        if shared < 0:
            raise InvalidInput(f"{w}: shared_experts must be ≥ 0")
        return Moe(experts, top_k, _positive(_get(d, "hidden", int, w), f"{w} hidden"), act, shared)
    if t == "recurrent":
        cell = _get(d, "cell", str, w)
        if cell not in ("lstm", "gru"):
            raise InvalidInput(f"{w}: unknown cell {cell!r}")
        return Recurrent(cell, _positive(_get(d, "hidden", int, w), f"{w} hidden"))
    if t == "ssm":
        return Ssm(
            _positive(_get(d, "state", int, w), f"{w} state"),
            _positive(_get(d, "conv", int, w), f"{w} conv"),
            _positive(_get(d, "expand", int, w), f"{w} expand"),
        )
    if t in ("residual", "repeat"):
        inner = d.get("layers")
        if not isinstance(inner, list) or not inner:
            raise InvalidInput(f"{w}: needs a non-empty list of layers")
        children = tuple(parse_layer(x, f"{path}.{j}") for j, x in enumerate(inner))
        if t == "residual":
            return Residual(children)
        return Repeat(_positive(_get(d, "count", int, w), f"{w} count"), children)
    if t == "lm_head":
        return LmHead(_get(d, "tie_embeddings", bool, w, False))
    if t in DESIGN_ONLY:
        raise InvalidInput(f"{w}: image and audio layers are design-only; no engine trains them yet")
    raise InvalidInput(f"{w}: unknown layer type")


def parse_spec(d: Any) -> Spec:
    if not isinstance(d, dict):
        raise InvalidInput("spec: not an object")
    task = _get(d, "task", str, "spec")
    if task not in TOKEN_TASKS:
        raise InvalidInput(f"spec: the task {task!r} is design-only; no engine trains it yet")
    layers = d.get("layers")
    if not isinstance(layers, list) or not layers:
        raise InvalidInput("spec: the architecture has no layers")
    max_len = None
    inp = d.get("input")
    if isinstance(inp, dict):
        if inp.get("type") != "tokens":
            raise InvalidInput("spec: only token inputs can be trained")
        max_len = _get(inp, "max_len", int, "spec input", None)
    return Spec(
        name=str(d.get("name", "")),
        task=task,
        layers=tuple(parse_layer(x, str(i)) for i, x in enumerate(layers)),
        max_len=max_len,
    )


def parse_recipe(d: Any) -> Recipe:
    if not isinstance(d, dict):
        raise InvalidInput("recipe: not an object")
    w = "recipe"
    precision = _get(d, "precision", str, w, "fp32")
    if precision not in ("fp32", "bf16", "fp16"):
        raise InvalidInput(f"recipe: unknown precision {precision!r}")
    clip = _get(d, "grad_clip", float, w, 1.0)
    if not clip >= 0:
        raise InvalidInput("recipe: grad_clip must be ≥ 0")
    wd = _get(d, "weight_decay", float, w, 0.0)
    if not wd >= 0:
        raise InvalidInput("recipe: weight_decay must be ≥ 0")
    sgns = SgnsParams()
    if isinstance(d.get("sgns"), dict):
        s = d["sgns"]
        sgns = SgnsParams(
            window=_get(s, "window", int, "recipe.sgns", 5),
            negatives=_get(s, "negatives", int, "recipe.sgns", 5),
            subsample_t=_get(s, "subsample_t", float, "recipe.sgns", 1e-4),
        )
        if sgns.window < 1:
            raise InvalidInput("sgns.window must be at least 1")
        if sgns.negatives < 0:
            raise InvalidInput("sgns.negatives must be ≥ 0")
    temperature = 0.05
    if isinstance(d.get("contrastive"), dict):
        temperature = _get(d["contrastive"], "temperature", float, "recipe.contrastive", 0.05)
        if not temperature > 0:
            raise InvalidInput("contrastive.temperature must be > 0")
    seq_len = None
    if isinstance(d.get("lm"), dict):
        seq_len = _positive(_get(d["lm"], "seq_len", int, "recipe.lm"), "lm.seq_len")
    return Recipe(
        weight_decay=wd,
        grad_clip=clip,
        precision=precision,
        sgns=sgns,
        temperature=temperature,
        seq_len=seq_len,
    )
