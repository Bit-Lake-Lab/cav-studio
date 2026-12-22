"""The inner steps of a work unit (`train`) and the parity loss (`loss`).

The inner optimizer is the native engine's: AdamW (β 0.9 / 0.999, ε 1e-8,
decoupled weight decay on tensors of two or more dimensions only, never on
biases, norm weights or other 1-D tensors), global gradient-norm clipping at
`recipe.grad_clip` (0 = off) and the job's constant learning rate. A tensor
that gets no gradient in a step (an expert no token was routed to) is updated
with a zero gradient, as the native engine does. `final_loss` is the mean
loss of the last tenth of the steps.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from . import data as D
from . import model as M
from . import shard as SH
from . import spec as S
from . import weights as W
from .errors import Cancelled, InvalidInput

Emit = Callable[[dict[str, Any]], None]
#: Asked between steps; True stops the job with `Cancelled` (`serve`).
ShouldStop = Callable[[], bool]


@dataclass(frozen=True)
class Job:
    spec: S.Spec
    recipe: S.Recipe
    steps: int
    batch: int
    lr: float
    seed: int
    device: str
    num_labels: int | None
    shard: Path
    weights_in: Path
    state_in: Path | None
    weights_out: Path | None
    state_out: Path | None
    threads: int | None


def _int(d: dict[str, Any], key: str, default: int | None = None) -> int:
    v = d.get(key, default)
    if not isinstance(v, int) or isinstance(v, bool):
        raise InvalidInput(f"job: {key} must be an integer")
    return v


def _path(d: dict[str, Any], key: str, required: bool) -> Path | None:
    v = d.get(key)
    if v is None:
        if required:
            raise InvalidInput(f"job: missing {key}")
        return None
    if not isinstance(v, str) or not v:
        raise InvalidInput(f"job: {key} must be a path")
    return Path(v)


def parse_job(d: Any) -> Job:
    if not isinstance(d, dict):
        raise InvalidInput("job: not an object")
    lr = d.get("lr", 0.0)
    if isinstance(lr, bool) or not isinstance(lr, int | float) or not math.isfinite(lr) or lr < 0:
        raise InvalidInput("the inner learning rate must be ≥ 0")
    steps = _int(d, "steps", 0)
    batch = _int(d, "batch", 0)
    if steps < 0:
        raise InvalidInput("steps must be ≥ 0")
    if batch < 1:
        raise InvalidInput("batch must be at least 1")
    seed = _int(d, "seed", 0)
    if not 0 <= seed < 2**64:
        raise InvalidInput("job: seed must be an unsigned 64-bit integer")
    num_labels = d.get("num_labels")
    if num_labels is not None and (not isinstance(num_labels, int) or isinstance(num_labels, bool)):
        raise InvalidInput("job: num_labels must be an integer")
    threads = d.get("threads")
    if threads is not None and (not isinstance(threads, int) or isinstance(threads, bool) or threads < 1):
        raise InvalidInput("job: threads must be a positive integer")
    device = d.get("device") or "cpu"
    if not isinstance(device, str):
        raise InvalidInput("job: device must be a string")
    shard_path = _path(d, "shard", True)
    weights_in = _path(d, "weights_in", True)
    assert shard_path is not None and weights_in is not None
    return Job(
        spec=S.parse_spec(d.get("spec")),
        recipe=S.parse_recipe(d.get("recipe")),
        steps=steps,
        batch=batch,
        lr=float(lr),
        seed=seed,
        device=device,
        num_labels=num_labels,
        shard=shard_path,
        weights_in=weights_in,
        state_in=_path(d, "state_in", False),
        weights_out=_path(d, "weights_out", False),
        state_out=_path(d, "state_out", False),
        threads=threads,
    )


def read_job(path: str | Path) -> Job:
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError:
        raise InvalidInput(f"no job file at {path}") from None
    except json.JSONDecodeError as e:
        raise InvalidInput(f"the job file is not JSON: {e}") from None
    return parse_job(raw)


# ───────────────────────────── device and precision ─────────────────────────────


def resolve_device(name: str) -> torch.device:
    try:
        dev = torch.device(name)
    except RuntimeError:
        raise InvalidInput(f"unknown device {name!r}") from None
    ok = True
    if dev.type == "cuda":
        ok = torch.cuda.is_available() and (dev.index or 0) < torch.cuda.device_count()
    elif dev.type == "mps":
        ok = torch.backends.mps.is_available()
    elif dev.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        ok = xpu is not None and xpu.is_available() and (dev.index or 0) < xpu.device_count()
    elif dev.type != "cpu":
        ok = False
    if not ok:
        raise InvalidInput(f"this machine's PyTorch cannot use device {name}")
    return dev


def _bf16_works(dev: torch.device) -> bool:
    if dev.type == "cuda":
        return bool(torch.cuda.is_bf16_supported())
    if dev.type in ("mps", "xpu"):
        try:
            a = torch.ones(8, 8, device=dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                b = a @ a
            return bool(b.dtype == torch.bfloat16 and torch.isfinite(b.float()).all())
        except Exception:
            return False
    return False


@dataclass(frozen=True)
class Precision:
    name: str
    #: The autocast dtype; None for f32.
    dtype: torch.dtype | None
    scaler: bool
    note: str | None = None


def resolve_precision(requested: str, dev: torch.device) -> Precision:
    """bf16 on CUDA with bf16, MPS and XPU when they support it; fp16 (with loss
    scaling) on CUDA/ROCm; f32 otherwise, with a note saying so."""
    if requested == "bf16":
        if _bf16_works(dev):
            return Precision("bf16", torch.bfloat16, False)
        return Precision("fp32", None, False, f"bf16 is not available on {dev}; training in fp32")
    if requested == "fp16":
        if dev.type == "cuda":
            return Precision("fp16", torch.float16, True)
        return Precision("fp32", None, False, f"fp16 trains only on CUDA/ROCm, not on {dev}; training in fp32")
    return Precision("fp32", None, False)


def autocast(dev: torch.device, p: Precision) -> contextlib.AbstractContextManager[Any]:
    if p.dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=dev.type, dtype=p.dtype)


def synchronize(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "xpu":
        torch.xpu.synchronize(dev)


# ───────────────────────────── tasks ─────────────────────────────


@dataclass
class Prepared:
    job: Job
    shard: SH.Shard
    model: M.Model
    task: Any
    seq_len: int | None
    device: torch.device


def prepare(job: Job, dev: torch.device) -> Prepared:
    shard = SH.read(job.shard)
    spec, meta = job.spec, shard.meta
    if meta.task != spec.task:
        raise InvalidInput(f"the shard is for {meta.task}, the architecture for {spec.task}")
    num_labels = job.num_labels if job.num_labels is not None else meta.num_labels
    model = M.build(spec, meta.vocab_size, num_labels, dev)
    W.load_into(model, job.weights_in)
    positions = _positions(spec)
    seq_len = None
    task: Any
    if spec.task == "causal_lm":
        seq_len = meta.seq_len or job.recipe.seq_len
        if seq_len is None:
            raise InvalidInput("a causal_lm needs recipe.lm.seq_len")
        if positions is not None and seq_len > positions:
            raise InvalidInput(f"seq_len {seq_len} is longer than the positional embedding ({positions})")
        task = D.LmPairs(shard, seq_len) if shard.b_records is not None else D.LmText(shard, seq_len)
    elif spec.task == "embedding_contrastive":
        if job.batch < 2:
            raise InvalidInput("in-batch InfoNCE needs a batch of at least 2")
        task = D.ContrastivePairs(shard, positions)
    elif spec.task == "classifier":
        out = model.blocks[-1]
        assert isinstance(out, M.LinearBlock)
        task = D.Labeled(shard, positions, int(out.weight.shape[0]))
    else:
        p = job.recipe.sgns
        task = D.Sgns(shard, p.window, p.negatives, p.subsample_t)
    return Prepared(job, shard, model, task, seq_len, dev)


def _positions(spec: S.Spec) -> int | None:
    """The longest sequence the spec's PositionalEmbedding layers accept."""

    def walk(layers: tuple[S.Layer, ...]) -> Iterator[int]:
        for layer in layers:
            if isinstance(layer, S.PositionalEmbedding):
                yield layer.max_len
            elif isinstance(layer, S.Residual | S.Repeat):
                yield from walk(layer.layers)

    found = list(walk(spec.layers))
    return min(found) if found else None


def _sgns_loss(model: M.Model, b: D.SgnsBatch) -> Tensor:
    emb, ctx = model.tensors[M.EMBEDDING], model.tensors[M.CONTEXT]
    e = emb[b.centers]
    pos = (e * ctx[b.contexts]).sum(-1)
    total = F.softplus(-pos).sum()
    if b.negatives is not None and b.negatives.shape[1] > 0:
        neg = (ctx[b.negatives] * e.unsqueeze(1)).sum(-1)
        total = total + F.softplus(neg).sum()
    return total / b.centers.shape[0]


def _lm_loss(model: M.Model, b: D.LmBatch) -> tuple[Tensor, list[Tensor]]:
    logits, aux = model(b.inputs.ids, b.inputs.mask)
    flat = logits.float().reshape(-1, logits.shape[-1])
    tgt = b.targets.reshape(-1)
    count = int((tgt != D.IGNORE).sum())
    total = F.cross_entropy(flat, tgt, ignore_index=D.IGNORE, reduction="sum")
    return total / max(count, 1), aux


def task_loss(p: Prepared, batch: Any, temperature: float) -> tuple[Tensor, Tensor]:
    """(objective to minimize, task loss to report)."""
    model, task = p.model, p.job.spec.task
    if task == "embedding_sgns":
        loss = _sgns_loss(model, batch.to(p.device))
        return loss, loss
    if task == "causal_lm":
        loss, aux = _lm_loss(model, batch.to(p.device))
        objective = loss + torch.stack(aux).sum() if aux else loss
        return objective, loss
    if task == "embedding_contrastive":
        a, bb = batch
        a, bb = a.to(p.device), bb.to(p.device)
        za, _ = model(a.ids, a.mask)
        zb, _ = model(bb.ids, bb.mask)
        logits = za.float() @ zb.float().t() / temperature
        target = torch.arange(logits.shape[0], device=p.device)
        loss = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))
        return loss, loss
    x, y = batch
    x = x.to(p.device)
    out, _ = model(x.ids, x.mask)
    loss = F.cross_entropy(out.float(), y.to(p.device))
    return loss, loss


def first_batch_loss(job: Job) -> tuple[float, int]:
    """Mean task loss of the first `batch` examples in the canonical order, no
    dropout, no training, f32: the parity check with the native engine."""
    dev = resolve_device(job.device)
    p = prepare(job, dev)
    p.model.eval()
    batch = p.task.canonical(job.batch)
    if isinstance(batch, D.SgnsBatch):
        n = int(batch.centers.shape[0])
    elif isinstance(batch, D.LmBatch):
        n = int(batch.targets.shape[0])
    else:  # (a, b) of contrastive pairs or (x, labels): token batches first
        n = int(batch[0].ids.shape[0])
    with torch.no_grad():
        _, loss = task_loss(p, batch, job.recipe.temperature)
    return float(loss.item()), n


# ───────────────────────────── training ─────────────────────────────


def make_optimizer(model: M.Model, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW with decoupled weight decay on tensors of two or more dimensions only."""
    params = [model.tensors[n] for n in sorted(model.tensors)]
    decay = [t for t in params if t.ndim >= 2]
    rest = [t for t in params if t.ndim < 2]
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if rest:
        groups.append({"params": rest, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)


def restore_state(opt: torch.optim.AdamW, model: M.Model, state: dict[str, Any]) -> int:
    """Puts saved moments into the optimizer; returns the step count."""
    step = int(state["step"])
    for n, t in model.tensors.items():
        opt.state[t] = {
            "step": torch.tensor(float(step), dtype=torch.float32),
            "exp_avg": state["m"][n].to(t.device),
            "exp_avg_sq": state["v"][n].to(t.device),
        }
    return step


def optimizer_step(
    opt: torch.optim.AdamW, params: list[torch.nn.Parameter], clip: float, scaler: Any | None = None
) -> None:
    """Zero gradients for tensors that got none, global-norm clip, AdamW step."""
    for t in params:
        if t.grad is None:
            t.grad = torch.zeros_like(t)
    if clip > 0:
        torch.nn.utils.clip_grad_norm_(params, clip)
    if scaler is not None:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()


def now_ms() -> int:
    return int(time.time() * 1000)


def train(job: Job, emit: Emit, should_stop: ShouldStop | None = None) -> dict[str, Any]:
    """Runs the job's inner steps, writes `weights_out` (and `state_out`) and
    returns the `done` line. `should_stop` is asked before each step and
    before the outputs are written; when it says so the job ends with
    `Cancelled` and writes nothing."""

    def check() -> None:
        if should_stop is not None and should_stop():
            raise Cancelled()

    if job.weights_out is None:
        raise InvalidInput("job: missing weights_out")
    if job.threads:
        torch.set_num_threads(job.threads)
    dev = resolve_device(job.device)
    prec = resolve_precision(job.recipe.precision, dev)
    p = prepare(job, dev)
    emit({"type": "start", "device": str(dev), "precision": prec.name, "torch": torch.__version__})
    if prec.note:
        emit({"type": "warning", "message": prec.note})
    model = p.model
    names = sorted(model.tensors)
    params = [model.tensors[n] for n in names]
    opt = make_optimizer(model, job.lr, job.recipe.weight_decay)
    state = W.load_state(job.state_in, model)
    step0 = restore_state(opt, model, state) if state is not None else 0
    torch.manual_seed(job.seed)
    rng = np.random.default_rng(job.seed)
    scaler = torch.amp.GradScaler(dev.type) if prec.scaler else None
    model.train()
    losses: list[float] = []
    seq_len = p.seq_len or 0
    for step in range(1, job.steps + 1):
        check()
        t0 = time.perf_counter()
        batch = p.task.sample(job.batch, rng)
        with autocast(dev, prec):
            objective, reported = task_loss(p, batch, job.recipe.temperature)
        value = float(reported.item())
        if not math.isfinite(value):
            raise InvalidInput(f"the loss diverged (not finite) at step {step}; lower the learning rate")
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(objective).backward()
            scaler.unscale_(opt)
        else:
            objective.backward()
        optimizer_step(opt, params, job.recipe.grad_clip, scaler)
        synchronize(dev)
        secs = max(time.perf_counter() - t0, 1e-9)
        losses.append(value)
        emit(
            {
                "type": "step",
                "step": step,
                "loss": value,
                "lr": job.lr,
                "examples_per_sec": job.batch / secs,
                "tokens_per_sec": job.batch * seq_len / secs if seq_len else None,
                "t": now_ms(),
            }
        )
    check()
    if not W.all_finite(model):
        raise InvalidInput("the weights became non-finite; lower the learning rate")
    W.save(model, job.weights_out)
    if job.state_out is not None:
        m = {n: opt.state[model.tensors[n]].get("exp_avg", torch.zeros_like(model.tensors[n])) for n in names}
        v = {n: opt.state[model.tensors[n]].get("exp_avg_sq", torch.zeros_like(model.tensors[n])) for n in names}
        W.save_state(job.state_out, step0 + job.steps, m, v)
    tail = max(math.ceil(len(losses) / 10), 1)
    final = sum(losses[-tail:]) / tail if losses else 0.0
    examples = job.steps * job.batch
    return {
        "type": "done",
        "examples": examples,
        "steps": job.steps,
        "final_loss": final,
        "tokens": examples * seq_len if seq_len else None,
        "device": str(dev),
        "precision": prec.name,
    }
