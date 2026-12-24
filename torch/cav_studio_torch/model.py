"""Models built from an `ArchitectureSpec`, with the contract's tensor names and math.

docs/ARCHITECTURE.md § "Tensor names and math" is the reference: the native
engine (candle) builds the same tensors with the same names and computes the
same functions, so members on both engines average into one model. The worker
never initializes weights: every tensor is created empty and then loaded
(`weights.load_into`).

A layer's *prefix* is its path: `layers.{i}` at the top level,
`layers.{i}.{j}` inside the `Residual` at `i`, `layers.{i}.{r}.{j}` for layer
`j` of repetition `r` of the `Repeat` at `i`, and so on when nesting.
`embedding.weight` (and `context.weight` for SGNS) keep their v1 names.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import spec as S
from .errors import InvalidInput

EMBEDDING = "embedding.weight"
CONTEXT = "context.weight"
#: Weight of the Switch load-balancing loss added to the training objective.
MOE_AUX_WEIGHT = 0.01


@dataclass
class Ctx:
    """What a forward pass carries besides the activations."""

    #: `[B, L]`, True on real tokens; None when every position is real.
    mask: Tensor | None
    #: Switch load-balancing losses of the Moe layers (training objective only).
    aux: list[Tensor] = field(default_factory=list)


class Registry:
    """Contract name → parameter, in creation order."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.tensors: dict[str, nn.Parameter] = {}

    def new(self, name: str, *shape: int) -> nn.Parameter:
        p = nn.Parameter(torch.empty(*shape, device=self.device, dtype=torch.float32))
        self.adopt(name, p)
        return p

    def adopt(self, name: str, p: nn.Parameter) -> None:
        if name in self.tensors:
            raise InvalidInput(f"two layers would own tensor {name}")
        self.tensors[name] = p


# ───────────────────────────── layers ─────────────────────────────


class Block(nn.Module):
    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def __call__(self, x: Tensor, ctx: Ctx) -> Tensor:
        return super().__call__(x, ctx)  # type: ignore[no-any-return]


class PositionalBlock(Block):
    def __init__(self, reg: Registry, prefix: str, max_len: int, dim: int) -> None:
        super().__init__()
        self.weight = reg.new(f"{prefix}.weight", max_len, dim)
        self.max_len = max_len

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        n = x.shape[1]
        if n > self.max_len:
            raise InvalidInput(f"a sequence of {n} tokens is longer than the positional embedding ({self.max_len})")
        return x + self.weight[:n].unsqueeze(0)


class MeanPoolBlock(Block):
    """Mean over the real (non-padding) tokens; a text with none gives zeros."""

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        if ctx.mask is None:
            out = x.mean(1)
        else:
            m = ctx.mask.to(x.dtype).unsqueeze(-1)
            out = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
        ctx.mask = None
        return out


class ClsPoolBlock(Block):
    """The vector of the first token; a text with none gives zeros."""

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        out = x[:, 0]
        if ctx.mask is not None:
            out = out * ctx.mask[:, :1].to(x.dtype)
        ctx.mask = None
        return out


class LinearBlock(Block):
    def __init__(self, reg: Registry, prefix: str, inp: int, out: int, bias: bool) -> None:
        super().__init__()
        self.weight = reg.new(f"{prefix}.weight", out, inp)
        self.bias = reg.new(f"{prefix}.bias", out) if bias else None

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        return F.linear(x, self.weight, self.bias)


def activation(name: str, x: Tensor) -> Tensor:
    if name == "gelu":
        return F.gelu(x)
    if name == "relu":
        return F.relu(x)
    if name == "silu":
        return F.silu(x)
    if name == "tanh":
        return torch.tanh(x)
    if name == "sigmoid":
        return torch.sigmoid(x)
    raise InvalidInput(f"unknown activation {name!r}")


class ActivationBlock(Block):
    def __init__(self, function: str) -> None:
        super().__init__()
        self.function = function

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        return activation(self.function, x)


def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """`x / √(mean(x²) + eps) · w`, computed in f32."""
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight


class NormBlock(Block):
    def __init__(self, reg: Registry, prefix: str, dim: int, kind: str, eps: float) -> None:
        super().__init__()
        self.kind, self.eps, self.dim = kind, eps, dim
        self.weight = reg.new(f"{prefix}.weight", dim)
        self.bias = reg.new(f"{prefix}.bias", dim) if kind == "layer" else None

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        if self.kind == "rms":
            return rms_norm(x, self.weight, self.eps)
        return F.layer_norm(x.float(), (self.dim,), self.weight, self.bias, self.eps)


class DropoutBlock(Block):
    def __init__(self, p: float) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        return F.dropout(x, self.p, self.training) if self.p > 0 else x


class L2Block(Block):
    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        return F.normalize(x, dim=-1, eps=1e-12)


def rope_tables(n: int, head_dim: int, theta: float, device: torch.device) -> tuple[Tensor, Tensor]:
    """cos and sin `[n, head_dim]` for non-interleaved halves (Hugging Face `rotate_half`).

    `inv_freq_i = theta^(−2i/hd)` for `i < hd/2`; the angle of position `t`
    is `t · inv_freq_i`. Computed in f64, returned in f32.
    """
    half = head_dim // 2
    inv = theta ** (-2.0 * torch.arange(half, dtype=torch.float64) / head_dim)
    ang = torch.arange(n, dtype=torch.float64)[:, None] * inv[None, :]
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1).to(torch.float32)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1).to(torch.float32)
    return cos.to(device), sin.to(device)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """`(x₁, x₂) ↦ (x₁ cos − x₂ sin, x₂ cos + x₁ sin)` over the halves of the last dim."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


def attention_mask(
    n: int,
    causal: bool,
    window: int | None,
    keys: Tensor | None,
    device: torch.device,
    ahead: int | None = None,
) -> Tensor | None:
    """Boolean `[B|1, 1, n, n]`, True where a query may read a key; None when nothing is masked.

    Masked: future keys when `causal`; keys more than `window − 1` positions
    back with `window`; keys more than `ahead` positions ahead; padding keys. A query row left with no key at all (a
    text with no tokens) reads every key: its output is never used, and it
    keeps the softmax finite.
    """
    if not causal and window is None and ahead is None and keys is None:
        return None
    i = torch.arange(n, device=device)[:, None]
    j = torch.arange(n, device=device)[None, :]
    allowed = torch.ones(n, n, dtype=torch.bool, device=device)
    if causal:
        allowed = allowed & (j <= i)
    if window is not None:
        allowed = allowed & ((i - j) <= window - 1)
    if ahead is not None:
        allowed = allowed & ((j - i) <= ahead)
    full = allowed[None, None]
    if keys is not None:
        full = full & keys[:, None, None, :]
        full = full | ~full.any(-1, keepdim=True)
    return full


class AttentionBlock(Block):
    def __init__(self, reg: Registry, prefix: str, dim: int, a: S.Attention) -> None:
        super().__init__()
        hd = a.head_dim
        if hd is None:
            if dim % a.heads != 0:
                raise InvalidInput(f"{prefix}: dim {dim} is not a multiple of {a.heads} heads")
            hd = dim // a.heads
        if a.heads % a.kv_heads != 0:
            raise InvalidInput(f"{prefix}: heads ({a.heads}) must be a multiple of kv_heads ({a.kv_heads})")
        if a.rope_theta is not None and hd % 2 != 0:
            raise InvalidInput(f"{prefix}: RoPE needs an even head_dim, not {hd}")
        self.h, self.kv, self.hd = a.heads, a.kv_heads, hd
        self.causal, self.window, self.theta = a.causal, a.window, a.rope_theta
        self.ahead = a.window_ahead
        q_out, kv_out = a.heads * hd, a.kv_heads * hd
        self.q = reg.new(f"{prefix}.q.weight", q_out, dim)
        self.k = reg.new(f"{prefix}.k.weight", kv_out, dim)
        self.v = reg.new(f"{prefix}.v.weight", kv_out, dim)
        self.o = reg.new(f"{prefix}.o.weight", dim, q_out)
        self.qb = reg.new(f"{prefix}.q.bias", q_out) if a.bias else None
        self.kb = reg.new(f"{prefix}.k.bias", kv_out) if a.bias else None
        self.vb = reg.new(f"{prefix}.v.bias", kv_out) if a.bias else None
        self.ob = reg.new(f"{prefix}.o.bias", dim) if a.bias else None
        self.q_norm = reg.new(f"{prefix}.q_norm.weight", hd) if a.qk_norm else None
        self.k_norm = reg.new(f"{prefix}.k_norm.weight", hd) if a.qk_norm else None

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        b, n, _ = x.shape
        q = F.linear(x, self.q, self.qb).view(b, n, self.h, self.hd).transpose(1, 2)
        k = F.linear(x, self.k, self.kb).view(b, n, self.kv, self.hd).transpose(1, 2)
        v = F.linear(x, self.v, self.vb).view(b, n, self.kv, self.hd).transpose(1, 2)
        if self.q_norm is not None and self.k_norm is not None:
            q = rms_norm(q, self.q_norm, 1e-6)
            k = rms_norm(k, self.k_norm, 1e-6)
        if self.theta is not None:
            cos, sin = rope_tables(n, self.hd, self.theta, x.device)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        if self.kv != self.h:
            rep = self.h // self.kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        # Norms and RoPE compute in f32; under autocast v is in low precision.
        q, k = q.to(v.dtype), k.to(v.dtype)
        mask = attention_mask(n, self.causal, self.window, ctx.mask, x.device, self.ahead)
        if mask is None and self.causal:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(b, n, self.h * self.hd)
        return F.linear(out, self.o, self.ob)


GATED = ("swiglu", "geglu", "geglu_exact")


class MlpBlock(Block):
    """`down(act(up x))`; gated: `down(act(gate x) ⊙ up x)` (SiLU for swiglu, tanh-GELU for
    geglu, exact GELU for geglu_exact)."""

    def __init__(self, reg: Registry, prefix: str, dim: int, hidden: int, act: str, bias: bool) -> None:
        super().__init__()
        self.act = act
        self.up = reg.new(f"{prefix}.up.weight", hidden, dim)
        self.down = reg.new(f"{prefix}.down.weight", dim, hidden)
        self.gate = reg.new(f"{prefix}.gate.weight", hidden, dim) if act in GATED else None
        self.up_b = reg.new(f"{prefix}.up.bias", hidden) if bias else None
        self.down_b = reg.new(f"{prefix}.down.bias", dim) if bias else None
        self.gate_b = reg.new(f"{prefix}.gate.bias", hidden) if bias and act in GATED else None

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        up = F.linear(x, self.up, self.up_b)
        if self.gate is not None:
            g = F.linear(x, self.gate, self.gate_b)
            g = F.silu(g) if self.act == "swiglu" else F.gelu(g, approximate="tanh" if self.act == "geglu" else "none")
            h = g * up
        else:
            h = activation(self.act, up)
        return F.linear(h, self.down, self.down_b)


def top_k_lowest_index(p: Tensor, k: int) -> Tensor:
    """Indices `[N, k]` of the `k` largest values per row; ties go to the lower index.

    Repeated `argmax`, which returns the first maximal index.
    """
    work = p.clone()
    picks = []
    for _ in range(k):
        idx = work.argmax(dim=-1)
        picks.append(idx)
        work.scatter_(1, idx[:, None], float("-inf"))
    return torch.stack(picks, dim=1)


class MoeBlock(Block):
    def __init__(self, reg: Registry, prefix: str, dim: int, m: S.Moe) -> None:
        super().__init__()
        self.e, self.k = m.experts, m.top_k
        self.router = reg.new(f"{prefix}.router.weight", m.experts, dim)
        self.experts = nn.ModuleList(
            MlpBlock(reg, f"{prefix}.experts.{e}", dim, m.hidden, m.activation, False) for e in range(m.experts)
        )
        self.shared = nn.ModuleList(
            MlpBlock(reg, f"{prefix}.shared.{s}", dim, m.hidden, m.activation, False) for s in range(m.shared_experts)
        )

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        n = flat.shape[0]
        probs = torch.softmax(F.linear(flat, self.router).float(), dim=-1)
        top = top_k_lowest_index(probs.detach(), self.k)
        top_p = probs.gather(1, top)
        gates = top_p / top_p.sum(-1, keepdim=True)
        y = torch.zeros(n, shape[-1], device=x.device, dtype=torch.float32)
        for e, expert in enumerate(self.experts):
            hit = top == e
            rows = hit.any(-1).nonzero().squeeze(1)
            if rows.numel() == 0:
                continue
            w = (gates * hit).sum(-1)[rows]
            y = y.index_add(0, rows, expert(flat[rows], ctx).float() * w[:, None])
        for s in self.shared:
            y = y + s(flat, ctx).float()
        if self.training:
            counts = torch.zeros(self.e, device=x.device, dtype=torch.float32)
            counts.index_add_(0, top.reshape(-1), torch.ones(n * self.k, device=x.device))
            f = counts / float(n * self.k)
            p_mean = probs.mean(0)
            ctx.aux.append(MOE_AUX_WEIGHT * self.e * (f * p_mean).sum())
        return y.reshape(shape)


class SsmBlock(Block):
    """Mamba-1 selective state space mixer with a sequential scan."""

    def __init__(self, reg: Registry, prefix: str, dim: int, s: S.Ssm) -> None:
        super().__init__()
        d_in = s.expand * dim
        r = math.ceil(dim / 16)
        self.d_in, self.r, self.n, self.k = d_in, r, s.state, s.conv
        self.in_proj = reg.new(f"{prefix}.in_proj.weight", 2 * d_in, dim)
        self.conv_w = reg.new(f"{prefix}.conv.weight", d_in, 1, s.conv)
        self.conv_b = reg.new(f"{prefix}.conv.bias", d_in)
        self.x_proj = reg.new(f"{prefix}.x_proj.weight", r + 2 * s.state, d_in)
        self.dt_w = reg.new(f"{prefix}.dt_proj.weight", d_in, r)
        self.dt_b = reg.new(f"{prefix}.dt_proj.bias", d_in)
        self.a_log = reg.new(f"{prefix}.A_log", d_in, s.state)
        self.d = reg.new(f"{prefix}.D", d_in)
        self.out_proj = reg.new(f"{prefix}.out_proj.weight", dim, d_in)

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        b, n, _ = x.shape
        xz = F.linear(x, self.in_proj)
        u, z = xz[..., : self.d_in], xz[..., self.d_in :]
        # Causal depthwise conv: k − 1 zeros on the left, then the first n outputs.
        u = F.conv1d(u.transpose(1, 2), self.conv_w, self.conv_b, padding=self.k - 1, groups=self.d_in)
        u = F.silu(u[..., :n].transpose(1, 2))
        dbc = F.linear(u, self.x_proj)
        dt_raw, bm, cm = torch.split(dbc, [self.r, self.n, self.n], dim=-1)
        delta = F.softplus(F.linear(dt_raw, self.dt_w, self.dt_b)).float()
        a = -torch.exp(self.a_log)
        uf, bm, cm = u.float(), bm.float(), cm.float()
        decay = torch.exp(delta.unsqueeze(-1) * a)  # [B, n, D, N]
        drive = (delta * uf).unsqueeze(-1) * bm.unsqueeze(2)  # [B, n, D, N]
        h = torch.zeros(b, self.d_in, self.n, device=x.device, dtype=torch.float32)
        ys = []
        for t in range(n):
            h = decay[:, t] * h + drive[:, t]
            ys.append((h * cm[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, dim=1) + uf * self.d
        y = y * F.silu(z.float())
        return F.linear(y, self.out_proj)


class RecurrentBlock(Block):
    """One-layer LSTM or GRU (PyTorch's own cells), zero initial state."""

    def __init__(self, reg: Registry, prefix: str, inp: int, r: S.Recurrent) -> None:
        super().__init__()
        cls = nn.LSTM if r.cell == "lstm" else nn.GRU
        self.rnn = cls(inp, r.hidden, num_layers=1, batch_first=True, device=reg.device)
        for ours, theirs in (
            ("weight_ih", "weight_ih_l0"),
            ("weight_hh", "weight_hh_l0"),
            ("bias_ih", "bias_ih_l0"),
            ("bias_hh", "bias_hh_l0"),
        ):
            reg.adopt(f"{prefix}.{ours}", getattr(self.rnn, theirs))

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        out, _ = self.rnn(x)
        return out  # type: ignore[no-any-return]


class ResidualBlock(Block):
    def __init__(self, inner: list[Block]) -> None:
        super().__init__()
        self.inner = nn.ModuleList(inner)

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        h = x
        for m in self.inner:
            h = m(h, ctx)
        return x + h


class SequenceBlock(Block):
    def __init__(self, inner: list[Block]) -> None:
        super().__init__()
        self.inner = nn.ModuleList(inner)

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        for m in self.inner:
            x = m(x, ctx)
        return x


class LmHeadBlock(Block):
    def __init__(self, weight: nn.Parameter) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, x: Tensor, ctx: Ctx) -> Tensor:
        return F.linear(x, self.weight)


# ───────────────────────────── the model ─────────────────────────────


class Model(nn.Module):
    """A token model: `forward(ids, mask) → (output, aux losses)`.

    `output` is `[B, L, V]` logits for `causal_lm`, `[B, out]` for the pooled
    tasks. SGNS models have no forward: the loss reads the two tables.
    """

    def __init__(
        self,
        task: str,
        tensors: dict[str, nn.Parameter],
        embed_scale: float | None,
        blocks: list[Block],
    ) -> None:
        super().__init__()
        self.task = task
        self.tensors = tensors
        self.embed_scale = embed_scale
        self.blocks = nn.ModuleList(blocks)
        # Every tensor is a registered parameter, also those held only here.
        self._all = nn.ParameterList(tensors[n] for n in sorted(tensors))

    def embed(self, ids: Tensor) -> Tensor:
        x = F.embedding(ids, self.tensors[EMBEDDING])
        if self.embed_scale is not None:
            x = x * self.embed_scale
        return x

    def forward(self, ids: Tensor, mask: Tensor | None = None) -> tuple[Tensor, list[Tensor]]:
        ctx = Ctx(mask=mask)
        x = self.embed(ids)
        for m in self.blocks:
            x = m(x, ctx)
        return x, ctx.aux

    def shapes(self) -> dict[str, tuple[int, ...]]:
        return {n: tuple(p.shape) for n, p in self.tensors.items()}


@dataclass
class _Walk:
    reg: Registry
    task: str
    vocab: int
    embed_dim: int
    num_labels: int | None
    pooled: bool = False
    seen_pool: bool = False


TOKEN_MIXERS = (S.PositionalEmbedding, S.Attention, S.Mlp, S.Moe, S.Ssm, S.Recurrent, S.Residual, S.Repeat)
POOLED_OK = (S.Linear, S.Activation, S.Norm, S.Dropout, S.L2Normalize)


def _build(
    layers: tuple[S.Layer, ...], prefixes: list[str], width: int, w: _Walk, top: bool
) -> tuple[list[Block], int]:
    blocks: list[Block] = []
    last = len(layers) - 1
    for i, layer in enumerate(layers):
        p = prefixes[i]
        where = f"layer {p.removeprefix('layers.')}"
        if isinstance(layer, S.Embedding):
            raise InvalidInput(f"{where}: Embedding is only allowed as the first layer")
        if w.pooled and not isinstance(layer, POOLED_OK):
            raise InvalidInput(f"{where}: {type(layer).__name__} cannot follow the pooling layer")
        if isinstance(layer, S.PositionalEmbedding):
            if width != w.embed_dim:
                raise InvalidInput(f"{where}: PositionalEmbedding needs width {w.embed_dim}, gets {width}")
            blocks.append(PositionalBlock(w.reg, p, layer.max_len, width))
        elif isinstance(layer, S.MeanPool | S.ClsPool):
            if w.task not in ("embedding_contrastive", "classifier") or not top or w.seen_pool:
                raise InvalidInput(
                    f"{where}: {type(layer).__name__} is only allowed once, at the top level of an encoder"
                )
            w.pooled = w.seen_pool = True
            blocks.append(MeanPoolBlock() if isinstance(layer, S.MeanPool) else ClsPoolBlock())
        elif isinstance(layer, S.Linear):
            out = layer.out
            if out == 0:
                if not (w.task == "classifier" and top and i == last):
                    raise InvalidInput(f"{where}: Linear out = 0 is only allowed in the last layer of a classifier")
                if w.num_labels is None or w.num_labels < 2:
                    raise InvalidInput("a classifier needs num_labels ≥ 2 for its last Linear (out = 0)")
                out = w.num_labels
            blocks.append(LinearBlock(w.reg, p, width, out, layer.bias))
            width = out
        elif isinstance(layer, S.Activation):
            blocks.append(ActivationBlock(layer.function))
        elif isinstance(layer, S.Norm):
            blocks.append(NormBlock(w.reg, p, width, layer.kind, layer.eps))
        elif isinstance(layer, S.Dropout):
            blocks.append(DropoutBlock(layer.p))
        elif isinstance(layer, S.L2Normalize):
            blocks.append(L2Block())
        elif isinstance(layer, S.Attention):
            if w.task == "causal_lm" and not layer.causal:
                raise InvalidInput(f"{where}: attention in a causal_lm must be causal")
            blocks.append(AttentionBlock(w.reg, p, width, layer))
        elif isinstance(layer, S.Mlp):
            blocks.append(MlpBlock(w.reg, p, width, layer.hidden, layer.activation, layer.bias))
        elif isinstance(layer, S.Moe):
            blocks.append(MoeBlock(w.reg, p, width, layer))
        elif isinstance(layer, S.Ssm):
            blocks.append(SsmBlock(w.reg, p, width, layer))
        elif isinstance(layer, S.Recurrent):
            blocks.append(RecurrentBlock(w.reg, p, width, layer))
            width = layer.hidden
        elif isinstance(layer, S.Residual):
            inner, out = _build(layer.layers, [f"{p}.{j}" for j in range(len(layer.layers))], width, w, False)
            if out != width:
                raise InvalidInput(f"{where}: the layers of a Residual must give back width {width}, not {out}")
            blocks.append(ResidualBlock(inner))
        elif isinstance(layer, S.Repeat):
            reps: list[Block] = []
            for r in range(layer.count):
                inner, width = _build(layer.layers, [f"{p}.{r}.{j}" for j in range(len(layer.layers))], width, w, False)
                reps.extend(inner)
            blocks.append(SequenceBlock(reps))
        elif isinstance(layer, S.LmHead):
            if w.task != "causal_lm" or not top or i != last:
                raise InvalidInput(f"{where}: LmHead is only allowed as the last layer of a causal_lm")
            if layer.tie_embeddings:
                if width != w.embed_dim:
                    raise InvalidInput(
                        f"{where}: a tied LmHead needs width {w.embed_dim} (the embedding's), gets {width}"
                    )
                blocks.append(LmHeadBlock(w.reg.tensors[EMBEDDING]))
            else:
                blocks.append(LmHeadBlock(w.reg.new(f"{p}.weight", w.vocab, width)))
            width = w.vocab
        else:  # pragma: no cover - parse_layer only builds the types above
            raise InvalidInput(f"{where}: unsupported layer")
    return blocks, width


def build(spec: S.Spec, vocab_size: int, num_labels: int | None, device: torch.device) -> Model:
    """The model of `spec` with empty (uninitialized) tensors on `device`."""
    if vocab_size < 2:
        raise InvalidInput("the vocabulary has fewer than 2 tokens")
    first = spec.layers[0]
    if not isinstance(first, S.Embedding):
        raise InvalidInput("layer 0 must be Embedding")
    reg = Registry(device)
    reg.new(EMBEDDING, vocab_size, first.dim)
    if spec.task == "embedding_sgns":
        if len(spec.layers) != 1:
            raise InvalidInput("embedding_sgns takes exactly one Embedding layer (its context table is implicit)")
        reg.new(CONTEXT, vocab_size, first.dim)
        return Model(spec.task, reg.tensors, None, [])
    w = _Walk(reg=reg, task=spec.task, vocab=vocab_size, embed_dim=first.dim, num_labels=num_labels)
    rest = spec.layers[1:]
    blocks, _ = _build(rest, [f"layers.{i + 1}" for i in range(len(rest))], first.dim, w, True)
    if spec.task in ("embedding_contrastive", "classifier") and not w.seen_pool:
        raise InvalidInput(f"a {spec.task} model needs a MeanPool or ClsPool layer")
    if spec.task == "classifier" and not isinstance(spec.layers[-1], S.Linear):
        raise InvalidInput("a classifier ends in a Linear layer")
    if spec.task == "causal_lm" and not isinstance(spec.layers[-1], S.LmHead):
        raise InvalidInput("a causal_lm ends in an LmHead layer")
    scale = math.sqrt(first.dim) if first.scale_by_sqrt_dim else None
    return Model(spec.task, reg.tensors, scale, blocks)
