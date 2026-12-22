"""The worker as the agent runs it: commands, JSON lines, exit codes, outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import build, encoder, job, llama, mps, recipe, run_worker, save_weights, text_shard
from safetensors.torch import load_file, save_file

from cav_studio_torch import shard as SH


def test_probe_reports_an_engine() -> None:
    code, lines, _ = run_worker("probe", "--budget-ms", "20")
    assert code == 0 and len(lines) == 1
    info = lines[0]
    assert info["kind"] == "pytorch" and info["version"].startswith("torch ")
    ids = [d["id"] for d in info["devices"]]
    assert ids[-1] == "cpu"
    for d in info["devices"]:
        assert d["kind"] in ("cuda", "rocm", "mps", "xpu", "cpu")
        assert d["tflops"] is None or d["tflops"] > 0


def lm_setup(tmp_path: Path, **spec_kw: Any) -> tuple[dict, Path, Path]:
    spec = llama(dim=32, blocks=2, **spec_kw)
    m = build(spec, 40, seed=1)
    return spec, text_shard(tmp_path / "shard.safetensors"), save_weights(m, tmp_path / "w.safetensors")


def test_train_prints_steps_and_done_and_writes_f32_weights(tmp_path: Path) -> None:
    spec, shard, w = lm_setup(tmp_path)
    code, lines, err = run_worker("train", "--job", str(job(tmp_path, spec, shard, w, steps=4, batch=3)))
    assert code == 0, err
    types = [x["type"] for x in lines]
    assert types == ["start", "step", "step", "step", "step", "done"]
    assert lines[0]["device"] == "cpu" and lines[0]["precision"] == "fp32"
    steps = lines[1:5]
    assert [s["step"] for s in steps] == [1, 2, 3, 4]
    for s in steps:
        assert s["lr"] == 0.01 and s["examples_per_sec"] > 0 and s["tokens_per_sec"] > 0 and s["t"] > 0
    done = lines[-1]
    assert done["examples"] == 12 and done["steps"] == 4 and done["tokens"] == 12 * 16
    assert done["final_loss"] == pytest.approx(steps[-1]["loss"])
    out = load_file(str(tmp_path / "out.safetensors"))
    before = load_file(str(w))
    assert set(out) == set(before)
    assert all(t.dtype == torch.float32 and t.shape == before[n].shape for n, t in out.items())
    assert any(not torch.equal(out[n], before[n]) for n in out)
    state = torch.load(str(tmp_path / "state.pt"), weights_only=True)
    assert state["step"] == 4 and set(state["m"]) == set(out)


def test_state_carries_over_between_units(tmp_path: Path) -> None:
    spec, shard, w = lm_setup(tmp_path)
    assert run_worker("train", "--job", str(job(tmp_path, spec, shard, w, steps=2)))[0] == 0
    (tmp_path / "state.pt").rename(tmp_path / "prev.pt")
    j = job(tmp_path, spec, shard, tmp_path / "out.safetensors", steps=1, state_in=str(tmp_path / "prev.pt"))
    assert run_worker("train", "--job", str(j))[0] == 0
    assert torch.load(str(tmp_path / "state.pt"), weights_only=True)["step"] == 3


def test_zero_steps_return_the_weights(tmp_path: Path) -> None:
    spec, shard, w = lm_setup(tmp_path)
    code, lines, _ = run_worker("train", "--job", str(job(tmp_path, spec, shard, w, steps=0)))
    assert code == 0 and lines[-1]["examples"] == 0
    out, before = load_file(str(tmp_path / "out.safetensors")), load_file(str(w))
    assert all(torch.equal(out[n], before[n]) for n in out)


def tamper(w: Path, how: str) -> None:
    t = load_file(str(w))
    if how == "missing":
        t.pop(sorted(t)[0])
    elif how == "extra":
        t["layers.99.weight"] = torch.zeros(2)
    elif how == "shape":
        t["embedding.weight"] = torch.zeros(41, 32)
    else:
        t["embedding.weight"] = t["embedding.weight"].half()
    save_file(t, str(w))


@pytest.mark.parametrize(
    ("how", "msg"),
    [
        ("missing", "lack tensor"),
        ("extra", "architecture lacks: layers.99.weight"),
        ("shape", "has shape [41, 32]"),
        ("dtype", "not f32"),
    ],
)
def test_bad_weights_exit_2(tmp_path: Path, how: str, msg: str) -> None:
    spec, shard, w = lm_setup(tmp_path)
    tamper(w, how)
    code, lines, _ = run_worker("train", "--job", str(job(tmp_path, spec, shard, w)))
    assert code == 2
    assert lines[-1]["type"] == "error" and msg in lines[-1]["message"]
    assert not (tmp_path / "out.safetensors").exists()


@pytest.mark.parametrize(
    ("change", "msg"),
    [
        ({"batch": 0}, "batch must be at least 1"),
        ({"lr": -1}, "learning rate"),
        ({"device": "cuda:7"}, "cannot use device cuda:7"),
        ({"shard": "/nonexistent/shard.safetensors"}, "no shard file"),
        ({"spec": {"schema": 2, "name": "x", "task": "causal_lm", "layers": []}}, "no layers"),
    ],
)
def test_bad_jobs_exit_2(tmp_path: Path, change: dict, msg: str) -> None:
    spec, shard, w = lm_setup(tmp_path)
    kw = dict(change)
    sh = Path(kw.pop("shard")) if "shard" in kw else shard
    sp = kw.pop("spec", spec)
    code, lines, _ = run_worker("train", "--job", str(job(tmp_path, sp, sh, w, **kw)))
    assert code == 2 and msg in lines[-1]["message"], lines


def test_divergence_is_a_user_error(tmp_path: Path) -> None:
    spec, shard, w = lm_setup(tmp_path)
    t = load_file(str(w))
    t["embedding.weight"][0, 0] = float("nan")
    save_file(t, str(w))
    code, lines, _ = run_worker("train", "--job", str(job(tmp_path, spec, shard, w)))
    assert code == 2 and "diverged" in lines[-1]["message"]


def test_a_crash_exits_1(tmp_path: Path) -> None:
    code, lines, _ = run_worker("train", "--job", str(tmp_path))  # a directory, not a file
    assert code == 1 and lines[-1]["type"] == "error"


def test_loss_command(tmp_path: Path) -> None:
    spec, shard, w = lm_setup(tmp_path)
    code, lines, _ = run_worker("loss", "--job", str(job(tmp_path, spec, shard, w, batch=2)))
    assert code == 0 and lines[0]["type"] == "loss" and lines[0]["examples"] == 2
    # Uniform logits would give ln(40); small random weights stay close to it.
    assert abs(lines[0]["value"] - 3.689) < 0.5


@pytest.mark.parametrize("task", ["embedding_contrastive", "classifier", "embedding_sgns"])
def test_loss_command_for_the_other_tasks(tmp_path: Path, task: str) -> None:
    shard = tmp_path / "s.safetensors"
    if task == "embedding_sgns":
        spec: dict = {"schema": 1, "name": "w", "task": task, "layers": [{"type": "embedding", "dim": 8}]}
        m = build(spec, 12)
        SH.write(shard, SH.Meta(task, 12), [[1, 2, 3, 4]] * 5, counts=[0] + [5] * 11)
        want = 3  # pairs within the default window of 5, capped at the batch
    else:
        spec = encoder(task)
        m = build(spec, 30, num_labels=2 if task == "classifier" else None)
        recs = [[2, 3], [4, 5, 6], [7]]
        extra: dict[str, Any] = {"b_records": [[3], [5], [8, 9]]} if task != "classifier" else {"labels": [0, 1, 0]}
        SH.write(shard, SH.Meta(task, 30, num_labels=2 if task == "classifier" else None), recs, **extra)
        want = 3
    w = save_weights(m, tmp_path / "w.safetensors")
    code, lines, err = run_worker("loss", "--job", str(job(tmp_path, spec, shard, w, batch=3)))
    assert code == 0, (lines, err)
    assert lines[0]["type"] == "loss" and lines[0]["examples"] == want and lines[0]["value"] > 0


def train_curve(tmp_path: Path, spec: dict, shard: Path, w: Path, **kw: Any) -> list[float]:
    code, lines, err = run_worker("train", "--job", str(job(tmp_path, spec, shard, w, **kw)))
    assert code == 0, (lines, err)
    return [x["loss"] for x in lines if x["type"] == "step"]


def test_a_decoder_learns(tmp_path: Path) -> None:
    spec, shard, w = lm_setup(tmp_path)
    losses = train_curve(tmp_path, spec, shard, w, steps=40, batch=8, lr=0.01)
    assert sum(losses[-5:]) / 5 < 0.6 * sum(losses[:5]) / 5, losses


@pytest.mark.parametrize("kind", ["moe", "ssm", "lstm"])
def test_other_mixers_learn(tmp_path: Path, kind: str) -> None:
    mixer = {
        "moe": {"type": "moe", "experts": 4, "top_k": 2, "hidden": 32, "activation": "swiglu", "shared_experts": 1},
        "ssm": {"type": "ssm", "state": 8, "conv": 4, "expand": 2},
        "lstm": {"type": "recurrent", "cell": "lstm", "hidden": 32},
    }[kind]
    spec = {
        "schema": 2,
        "name": kind,
        "task": "causal_lm",
        "layers": [
            {"type": "embedding", "dim": 32},
            {"type": "residual", "layers": [{"type": "norm", "kind": "rms", "eps": 1e-5}, mixer]},
            {"type": "norm", "kind": "rms", "eps": 1e-5},
            {"type": "lm_head", "tie_embeddings": True},
        ],
    }
    m = build(spec, 40, seed=2)
    w = save_weights(m, tmp_path / "w.safetensors")
    shard = text_shard(tmp_path / "shard.safetensors")
    losses = train_curve(tmp_path, spec, shard, w, steps=30, batch=8, lr=0.02)
    assert sum(losses[-5:]) / 5 < 0.75 * sum(losses[:5]) / 5, losses


def test_a_classifier_learns(tmp_path: Path) -> None:
    spec = encoder("classifier")
    m = build(spec, 30, num_labels=2, seed=3)
    w = save_weights(m, tmp_path / "w.safetensors")
    recs = [[2 + (i % 5), 10 + (i % 3)] if i % 2 else [20 + (i % 5), 25 + (i % 3)] for i in range(60)]
    shard = tmp_path / "s.safetensors"
    SH.write(shard, SH.Meta("classifier", 30, num_labels=2), recs, labels=[i % 2 for i in range(60)])
    losses = train_curve(tmp_path, spec, shard, w, steps=25, batch=16, lr=0.01, num_labels=2)
    assert losses[-1] < 0.3 and losses[0] > 0.5, losses


def test_a_sentence_encoder_and_sgns_learn(tmp_path: Path) -> None:
    spec = encoder("embedding_contrastive")
    m = build(spec, 30, seed=4)
    w = save_weights(m, tmp_path / "w.safetensors")
    a = [[2 + i % 20, 3 + i % 20] for i in range(40)]
    b = [[3 + i % 20, 2 + i % 20, 5] for i in range(40)]
    shard = tmp_path / "s.safetensors"
    SH.write(shard, SH.Meta("embedding_contrastive", 30), a, b_records=b)
    losses = train_curve(
        tmp_path, spec, shard, w, steps=30, batch=8, lr=0.01, recipe=recipe(contrastive={"temperature": 0.1})
    )
    assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5, losses

    sg = {"schema": 1, "name": "w", "task": "embedding_sgns", "layers": [{"type": "embedding", "dim": 8}]}
    m = build(sg, 12, seed=5)
    w = save_weights(m, tmp_path / "w2.safetensors")
    recs = [[1 + (i % 5), 1 + ((i + 1) % 5), 1 + ((i + 2) % 5)] for i in range(30)]
    recs += [[6 + (i % 5), 6 + ((i + 1) % 5), 6 + ((i + 2) % 5)] for i in range(30)]
    counts = [0] + [18] * 10 + [0]
    SH.write(tmp_path / "s2.safetensors", SH.Meta("embedding_sgns", 12), recs, counts=counts)
    losses = train_curve(
        tmp_path,
        sg,
        tmp_path / "s2.safetensors",
        w,
        steps=40,
        batch=64,
        lr=0.05,
        recipe=recipe(sgns={"window": 2, "negatives": 3, "subsample_t": 0.0}),
    )
    assert sum(losses[-5:]) / 5 < 0.8 * sum(losses[:5]) / 5, losses


def test_pairs_sft_trains(tmp_path: Path) -> None:
    spec = llama(dim=32, blocks=1)
    m = build(spec, 40, seed=6)
    w = save_weights(m, tmp_path / "w.safetensors")
    a = [[2 + i % 10, 3] for i in range(30)]
    b = [[12 + i % 10, 30] for i in range(30)]
    shard = tmp_path / "s.safetensors"
    SH.write(shard, SH.Meta("causal_lm", 40, pad_id=0, eos_id=1, seq_len=8), a, b_records=b)
    losses = train_curve(tmp_path, spec, shard, w, steps=40, batch=8, lr=0.02)
    assert sum(losses[-5:]) / 5 < 0.6 * sum(losses[:5]) / 5, losses


def test_bf16_on_cpu_falls_back_and_says_so(tmp_path: Path) -> None:
    spec, shard, w = lm_setup(tmp_path)
    j = job(tmp_path, spec, shard, w, steps=1, recipe=recipe(precision="bf16"))
    code, lines, _ = run_worker("train", "--job", str(j))
    assert code == 0
    assert lines[0]["precision"] == "fp32"
    assert lines[1]["type"] == "warning" and "bf16" in lines[1]["message"]


@mps
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_trains_on_mps(tmp_path: Path, precision: str) -> None:
    spec, shard, w = lm_setup(tmp_path)
    j = job(tmp_path, spec, shard, w, steps=20, batch=8, device="mps", recipe=recipe(precision=precision))
    code, lines, err = run_worker("train", "--job", str(j))
    assert code == 0, (lines, err)
    assert lines[0]["device"] == "mps" and lines[0]["precision"] == precision
    losses = [x["loss"] for x in lines if x["type"] == "step"]
    assert losses[-1] < losses[0]
    out = load_file(str(tmp_path / "out.safetensors"))
    assert all(t.dtype == torch.float32 for t in out.values())


@mps
def test_mps_and_cpu_agree_on_the_loss(tmp_path: Path) -> None:
    spec, shard, w = lm_setup(tmp_path, qk_norm=True, window=5)
    cpu = run_worker("loss", "--job", str(job(tmp_path, spec, shard, w, batch=4)))[1][0]["value"]
    gpu = run_worker("loss", "--job", str(job(tmp_path, spec, shard, w, batch=4, device="mps")))[1][0]["value"]
    assert abs(cpu - gpu) / cpu < 1e-4


def test_job_paths_are_plain_json(tmp_path: Path) -> None:
    spec, shard, w = lm_setup(tmp_path)
    j = json.loads(job(tmp_path, spec, shard, w).read_text())
    assert set(j) == {
        "spec",
        "recipe",
        "steps",
        "batch",
        "lr",
        "seed",
        "device",
        "num_labels",
        "shard",
        "weights_in",
        "state_in",
        "weights_out",
        "state_out",
        "threads",
    }
