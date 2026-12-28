"""The math of each layer against small hand computations."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from conftest import attn, build, emb, mlp

from cav_studio_torch import model as M


def lm(*layers: dict, dim: int = 4) -> dict:
    return {"schema": 2, "name": "t", "task": "causal_lm", "layers": [emb(dim), *layers, {"type": "lm_head"}]}


def enc(*layers: dict, dim: int = 4) -> dict:
    layers_ = [emb(dim), *layers, {"type": "mean_pool"}]
    return {"schema": 2, "name": "e", "task": "embedding_contrastive", "layers": layers_}


def ctx(mask: torch.Tensor | None = None) -> M.Ctx:
    return M.Ctx(mask=mask)


def test_rope_rotates_halves() -> None:
    x = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]] * 2])  # [1, 1, 2 positions, hd 4] after view
    x = x.reshape(1, 1, 2, 4)
    cos, sin = M.rope_tables(2, 4, 10000.0, torch.device("cpu"))
    out = M.apply_rope(x, cos, sin)
    assert torch.allclose(out[0, 0, 0], x[0, 0, 0])  # position 0: no rotation
    f = [1.0, 10000.0**-0.5]
    want = [
        1 * math.cos(f[0]) - 3 * math.sin(f[0]),
        2 * math.cos(f[1]) - 4 * math.sin(f[1]),
        3 * math.cos(f[0]) + 1 * math.sin(f[0]),
        4 * math.cos(f[1]) + 2 * math.sin(f[1]),
    ]
    assert torch.allclose(out[0, 0, 1], torch.tensor(want), atol=1e-6)


def test_rms_norm() -> None:
    y = M.rms_norm(torch.tensor([3.0, 4.0]), torch.tensor([1.0, 2.0]), 0.0)
    r = math.sqrt(12.5)
    assert torch.allclose(y, torch.tensor([3 / r, 8 / r]))
    y = M.rms_norm(torch.tensor([3.0, 4.0]), torch.tensor([1.0, 1.0]), 1.0)
    assert torch.allclose(y, torch.tensor([3 / math.sqrt(13.5), 4 / math.sqrt(13.5)]))


def test_layer_norm_and_embedding_scale() -> None:
    m = build(
        {
            "schema": 2,
            "name": "t",
            "task": "causal_lm",
            "layers": [emb(4, scale=True), {"type": "norm", "kind": "layer", "eps": 1e-5}, {"type": "lm_head"}],
        },
        9,
    )
    ids = torch.tensor([[3, 5]])
    x = m.tensors["embedding.weight"][ids] * 2.0  # √4
    assert torch.allclose(m.embed(ids), x)
    w, b = m.tensors["layers.1.weight"], m.tensors["layers.1.bias"]
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    want = (x - mu) / torch.sqrt(var + 1e-5) * w + b
    assert torch.allclose(m.blocks[0](x, ctx()), want, atol=1e-6)


def naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, allowed: np.ndarray) -> torch.Tensor:
    """Per head, per query: softmax over the allowed keys of q·k/√hd, then · v."""
    h, n, hd = q.shape
    out = torch.zeros_like(q)
    for head in range(h):
        for i in range(n):
            s = [(q[head, i] @ k[head, j]).item() / math.sqrt(hd) for j in range(n)]
            s = [x if allowed[i, j] else -math.inf for j, x in enumerate(s)]
            mx = max(s)
            e = [math.exp(x - mx) for x in s]
            z = sum(e)
            out[head, i] = sum((e[j] / z) * v[head, j] for j in range(n))
    return out


@pytest.mark.parametrize(
    ("causal", "window", "ahead"),
    [(True, None, None), (True, 2, None), (False, None, None), (False, 2, None), (False, 2, 1), (False, None, 0)],
)
def test_gqa_heads_masks_and_windows(causal: bool, window: int | None, ahead: int | None) -> None:
    d, heads, kv, hd, n = 8, 4, 2, 2, 5
    layer = attn(heads, kv, causal=causal, window=window, window_ahead=ahead)
    m = build(lm(layer, dim=d) if causal else enc(layer, dim=d), 11, seed=3)
    block = m.blocks[0]
    assert isinstance(block, M.AttentionBlock)
    x = torch.randn(1, n, d, generator=torch.Generator().manual_seed(1))
    got = block(x, ctx())[0]
    q = (x[0] @ block.q.T).view(n, heads, hd).transpose(0, 1)
    k = (x[0] @ block.k.T).view(n, kv, hd).transpose(0, 1)
    v = (x[0] @ block.v.T).view(n, kv, hd).transpose(0, 1)
    # Query head h reads key/value head h // (heads / kv).
    kk = torch.stack([k[h // 2] for h in range(heads)])
    vv = torch.stack([v[h // 2] for h in range(heads)])
    allowed = np.ones((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if causal and j > i:
                allowed[i, j] = False
            if window is not None and i - j > window - 1:
                allowed[i, j] = False
            if ahead is not None and j - i > ahead:
                allowed[i, j] = False
    heads_out = naive_attention(q, kk, vv, allowed)
    want = heads_out.transpose(0, 1).reshape(n, heads * hd) @ block.o.T
    assert torch.allclose(got, want, atol=1e-5)


def test_padding_keys_are_masked_and_empty_rows_stay_finite() -> None:
    d = 4
    m = build(enc(attn(1, 1, causal=False), dim=d), 7, seed=2)
    block = m.blocks[0]
    x = torch.randn(2, 3, d, generator=torch.Generator().manual_seed(0))
    mask = torch.tensor([[True, True, False], [False, False, False]])
    got = block(x, ctx(mask))
    alone = block(x[:1, :2], ctx())
    assert torch.allclose(got[0, :2], alone[0], atol=1e-6)
    assert torch.isfinite(got).all()


def test_qk_norm_applies_before_rope() -> None:
    d = 4
    m = build(lm(attn(1, 1, qk_norm=True, rope={"theta": 100.0}), dim=d), 7, seed=5)
    block = m.blocks[0]
    x = torch.randn(1, 3, d, generator=torch.Generator().manual_seed(4))
    q = M.rms_norm(x @ block.q.T, block.q_norm, 1e-6)
    k = M.rms_norm(x @ block.k.T, block.k_norm, 1e-6)
    cos, sin = M.rope_tables(3, 4, 100.0, torch.device("cpu"))
    q, k = M.apply_rope(q, cos, sin), M.apply_rope(k, cos, sin)
    v = x @ block.v.T
    allowed = np.tril(np.ones((3, 3), dtype=bool))
    want = naive_attention(q, k, v, allowed)[0] @ block.o.T
    assert torch.allclose(block(x, ctx())[0], want, atol=1e-5)


@pytest.mark.parametrize("act", ["gelu", "relu", "silu", "swiglu", "geglu"])
def test_mlp_activations(act: str) -> None:
    m = build(lm(mlp(6, act, bias=True)), 5)
    b = m.blocks[0]
    x = torch.randn(2, 3, 4)
    up = x @ b.up.T + b.up_b
    if act == "swiglu":
        g = x @ b.gate.T + b.gate_b
        h = g * torch.sigmoid(g) * up
    elif act == "geglu":
        g = x @ b.gate.T + b.gate_b
        h = 0.5 * g * (1 + torch.tanh(math.sqrt(2 / math.pi) * (g + 0.044715 * g**3))) * up
    elif act == "gelu":
        h = 0.5 * up * (1 + torch.erf(up / math.sqrt(2)))
    elif act == "relu":
        h = up.clamp(min=0)
    else:
        h = up * torch.sigmoid(up)
    assert torch.allclose(b(x, ctx()), h @ b.down.T + b.down_b, atol=1e-5)


def test_top_k_ties_go_to_the_lower_index() -> None:
    p = torch.tensor([[0.2, 0.3, 0.3, 0.2], [0.25, 0.25, 0.25, 0.25], [0.1, 0.2, 0.3, 0.4]])
    assert M.top_k_lowest_index(p, 2).tolist() == [[1, 2], [0, 1], [3, 2]]


def test_moe_routing_renormalization_shared_and_aux() -> None:
    d = 4
    spec = lm({"type": "moe", "experts": 3, "top_k": 2, "hidden": 5, "activation": "relu", "shared_experts": 1}, dim=d)
    m = build(spec, 7, seed=9)
    b = m.blocks[0]
    assert isinstance(b, M.MoeBlock)
    x = torch.randn(1, 4, d, generator=torch.Generator().manual_seed(2))
    c = ctx()
    b.train()
    got = b(x, c)[0]
    want = torch.zeros(4, d)
    counts = [0, 0, 0]
    probs = torch.softmax(x[0] @ b.router.T, -1)
    for t in range(4):
        p = probs[t].tolist()
        order = sorted(range(3), key=lambda e: (-p[e], e))[:2]
        z = sum(p[e] for e in order)
        for e in order:
            counts[e] += 1
            want[t] += (p[e] / z) * b.experts[e](x[0, t : t + 1], ctx())[0]
        want[t] += b.shared[0](x[0, t : t + 1], ctx())[0]
    assert torch.allclose(got, want, atol=1e-5)
    f = torch.tensor(counts, dtype=torch.float32) / 8
    aux = 0.01 * 3 * (f * probs.mean(0)).sum()
    assert len(c.aux) == 1 and torch.allclose(c.aux[0], aux, atol=1e-7)
    b.eval()
    c2 = ctx()
    b(x, c2)
    assert c2.aux == []  # only training adds the load-balancing loss


def test_mamba_against_a_hand_scan() -> None:
    d, n_state, k = 2, 2, 3
    m = build(lm({"type": "ssm", "state": n_state, "conv": k, "expand": 1}, dim=d), 5, seed=4)
    b = m.blocks[0]
    assert isinstance(b, M.SsmBlock)
    x = torch.randn(1, 4, d, generator=torch.Generator().manual_seed(3))
    got = b(x, ctx())[0].detach().numpy().astype(np.float64)

    X = x[0].numpy().astype(np.float64)
    P = {n: t.detach().numpy().astype(np.float64) for n, t in m.tensors.items()}
    D_in, R = d, 1
    xz = X @ P["layers.1.in_proj.weight"].T
    u, z = xz[:, :D_in], xz[:, D_in:]
    w, cb = P["layers.1.conv.weight"], P["layers.1.conv.bias"]
    conv = np.zeros_like(u)
    for t in range(4):
        for c in range(D_in):
            acc = cb[c]
            for j in range(k):  # k − 1 zeros on the left: tap j reads u[t + j − (k − 1)]
                s = t + j - (k - 1)
                if s >= 0:
                    acc += w[c, 0, j] * u[s, c]
            conv[t, c] = acc
    u = conv / (1 + np.exp(-conv))
    dbc = u @ P["layers.1.x_proj.weight"].T
    dt_raw, B, C = dbc[:, :R], dbc[:, R : R + n_state], dbc[:, R + n_state :]
    delta = np.log1p(np.exp(dt_raw @ P["layers.1.dt_proj.weight"].T + P["layers.1.dt_proj.bias"]))
    A = -np.exp(P["layers.1.A_log"])
    h = np.zeros((D_in, n_state))
    y = np.zeros((4, D_in))
    for t in range(4):
        for c in range(D_in):
            h[c] = np.exp(delta[t, c] * A[c]) * h[c] + delta[t, c] * u[t, c] * B[t]
            y[t, c] = h[c] @ C[t] + P["layers.1.D"][c] * u[t, c]
    y = y * (z / (1 + np.exp(-z)))
    want = y @ P["layers.1.out_proj.weight"].T
    assert np.allclose(got, want, atol=1e-5)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_recurrent_follows_pytorch_gate_order(cell: str) -> None:
    m = build(lm({"type": "recurrent", "cell": cell, "hidden": 3}, dim=2), 5, seed=1)
    b = m.blocks[0]
    x = torch.randn(1, 2, 2, generator=torch.Generator().manual_seed(0))
    got = b(x, ctx())[0]
    P = {n.removeprefix("layers.1."): t.detach() for n, t in m.tensors.items() if n.startswith("layers.1.")}
    h = torch.zeros(3)
    c = torch.zeros(3)
    outs = []
    for t in range(2):
        gi = P["weight_ih"] @ x[0, t] + P["bias_ih"]
        gh = P["weight_hh"] @ h + P["bias_hh"]
        if cell == "lstm":
            i, f, g, o = (gi + gh).chunk(4)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
        else:
            r = torch.sigmoid(gi[:3] + gh[:3])
            zz = torch.sigmoid(gi[3:6] + gh[3:6])
            nn_ = torch.tanh(gi[6:] + r * gh[6:])
            h = (1 - zz) * nn_ + zz * h
        outs.append(h)
    assert torch.allclose(got, torch.stack(outs), atol=1e-6)


def test_mean_pool_skips_padding_and_l2() -> None:
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]], [[5.0, 6.0], [0.0, 0.0], [0.0, 0.0]]])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    c = ctx(mask)
    out = M.MeanPoolBlock()(x, c)
    assert torch.allclose(out, torch.tensor([[2.0, 3.0], [0.0, 0.0]]))
    assert c.mask is None
    y = M.L2Block()(torch.tensor([[3.0, 4.0], [0.0, 0.0]]), c)
    assert torch.allclose(y, torch.tensor([[0.6, 0.8], [0.0, 0.0]]))


def test_cls_pool_takes_the_first_token() -> None:
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [0.0, 0.0]]])
    c = ctx(torch.tensor([[True, True], [False, False]]))
    assert torch.equal(M.ClsPoolBlock()(x, c), torch.tensor([[1.0, 2.0], [0.0, 0.0]]))
    assert c.mask is None
    assert torch.equal(M.ClsPoolBlock()(x, ctx()), x[:, 0])


def test_geglu_exact_gates_with_the_exact_gelu() -> None:
    m = build(enc(mlp(3, "geglu_exact"), dim=4), 7, seed=4)
    b = m.blocks[0]
    x = torch.randn(1, 2, 4, generator=torch.Generator().manual_seed(2))
    want = (F.gelu(x @ b.gate.T) * (x @ b.up.T)) @ b.down.T
    assert torch.allclose(b(x, ctx()), want, atol=1e-6)


def test_dropout_is_inverted_and_only_in_training() -> None:
    b = M.DropoutBlock(0.5)
    x = torch.ones(1000)
    b.train()
    y = b(x, ctx())
    assert set(y.unique().tolist()) <= {0.0, 2.0}
    b.eval()
    assert torch.equal(b(x, ctx()), x)


def test_sgns_loss_formula() -> None:
    from cav_studio_torch import data as D
    from cav_studio_torch import train as T

    m = build({"schema": 1, "name": "w", "task": "embedding_sgns", "layers": [emb(3)]}, 6, seed=1)
    b = D.SgnsBatch(torch.tensor([1, 2]), torch.tensor([3, 4]), torch.tensor([[5, 1], [3, 3]]))
    E, C = m.tensors["embedding.weight"], m.tensors["context.weight"]
    want = 0.0
    for i in range(2):
        e = E[b.centers[i]]
        want += F.softplus(-(e @ C[b.contexts[i]])).item()
        for nidx in b.negatives[i]:
            want += F.softplus(e @ C[nidx]).item()
    assert abs(T._sgns_loss(m, b).item() - want / 2) < 1e-6
