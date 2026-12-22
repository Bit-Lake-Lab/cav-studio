"""`serve`: the worker the agent keeps between units. A unit sent to it must
give what `train` gives in a fresh process, and the process must survive
cancels and bad input."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import ROOT, build, encoder, job, llama, mps, run_worker, save_weights, text_shard
from safetensors.torch import load_file

from cav_studio_torch import shard as SH


class Serve:
    """A `serve` process; its stdout is read on a thread."""

    def __init__(self, *args: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "cav_studio_torch", "serve", *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=ROOT,
        )
        self.lines: queue.Queue[dict[str, Any] | None] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            if line.strip():
                self.lines.put(json.loads(line))
        self.lines.put(None)

    def send(self, msg: dict[str, Any] | str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((msg if isinstance(msg, str) else json.dumps(msg)) + "\n")
        self.proc.stdin.flush()

    def next(self, timeout: float = 120) -> dict[str, Any] | None:
        return self.lines.get(timeout=timeout)

    def unit(self, timeout: float = 120) -> list[dict[str, Any]]:
        """The lines of one unit, its `end` last."""
        out: list[dict[str, Any]] = []
        while True:
            line = self.next(timeout)
            assert line is not None, f"the worker ended: {out}"
            if line["type"] == "ready":
                continue
            out.append(line)
            if line["type"] == "end":
                return out

    def train(self, job_path: Path, job_id: str) -> list[dict[str, Any]]:
        self.send({"type": "train", "id": job_id, "job": str(job_path)})
        return self.unit()

    def close(self) -> int:
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            self.proc.stdin.close()
        return self.proc.wait(timeout=60)


@pytest.fixture
def serve() -> Iterator[Serve]:
    s = Serve()
    yield s
    if s.proc.poll() is None:
        s.proc.kill()
        s.proc.wait()


def lm(tmp_path: Path, blocks: int = 2) -> tuple[dict, Path, Path]:
    spec = llama(dim=32, blocks=blocks)
    w = save_weights(build(spec, 40, seed=1), tmp_path / "w.safetensors")
    return spec, w, text_shard(tmp_path / "shard.safetensors")


def units(tmp_path: Path, run: str) -> list[tuple[Path, Path]]:
    """Three units, each in its own directory under `run` (job, its dir):
    two rounds of a decoder (the second continues from the first's weights
    and optimizer state, on another shard, with another batch and seed), then
    a classifier with dropout, as another run would send."""
    base = tmp_path / "inputs"
    base.mkdir(exist_ok=True)
    spec, w, sh1 = lm(base)
    sh2 = text_shard(base / "shard2.safetensors", seed=3)
    enc = encoder("classifier")
    enc["layers"].insert(4, {"type": "dropout", "p": 0.2})
    ew = save_weights(build(enc, 30, num_labels=2, seed=4), base / "enc.safetensors")
    recs = [[2 + (i % 5), 10 + (i % 3)] if i % 2 else [20 + (i % 5), 25 + (i % 3)] for i in range(40)]
    sh3 = base / "labeled.safetensors"
    SH.write(sh3, SH.Meta("classifier", 30, num_labels=2), recs, labels=[i % 2 for i in range(40)])

    dirs = [tmp_path / run / name for name in ("a", "b", "c")]
    for d in dirs:
        d.mkdir(parents=True)
    a, b, c = dirs
    return [
        (job(a, spec, sh1, w, steps=6, batch=4, seed=7, lr=0.01), a),
        (
            job(
                b,
                spec,
                sh2,
                a / "out.safetensors",
                steps=5,
                batch=3,
                seed=8,
                lr=0.02,
                state_in=str(a / "state.pt"),
            ),
            b,
        ),
        (job(c, enc, sh3, ew, steps=6, batch=8, seed=9, num_labels=2, threads=None), c),
    ]


def outputs(d: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    return load_file(str(d / "out.safetensors")), torch.load(str(d / "state.pt"), weights_only=True)


def same_tensors(x: dict[str, torch.Tensor], y: dict[str, torch.Tensor], exact: bool = True) -> bool:
    if set(x) != set(y):
        return False
    if exact:
        return all(torch.equal(x[n], y[n]) for n in x)
    return all(torch.allclose(x[n], y[n], rtol=1e-4, atol=1e-6) for n in x)


def check_units_match(tmp_path: Path, device: str) -> None:
    """On the CPU the served units must be bit for bit the fresh ones. MPS
    does not repeat itself bit for bit even between two fresh processes (its
    backward kernels add in no fixed order): there, float noise is allowed."""
    exact = device == "cpu"
    fresh = units(tmp_path, "fresh")
    served = units(tmp_path, "served")
    for jobs in (fresh, served):
        for path, _ in jobs:
            j = json.loads(path.read_text())
            j["device"] = device
            path.write_text(json.dumps(j))

    fresh_losses = []
    for path, _ in fresh:
        code, lines, err = run_worker("train", "--job", str(path))
        assert code == 0, (lines, err)
        fresh_losses.append([x["loss"] for x in lines if x["type"] == "step"])

    s = Serve()
    try:
        served_losses = []
        for i, (path, _) in enumerate(served):
            lines = s.train(path, f"w_{i}")
            assert lines[-1] == {"type": "end", "id": f"w_{i}", "status": "done", "code": 0}, lines
            assert [x["type"] for x in lines][-2] == "done"
            served_losses.append([x["loss"] for x in lines if x["type"] == "step"])
        assert s.close() == 0
    finally:
        if s.proc.poll() is None:
            s.proc.kill()

    if exact:
        assert served_losses == fresh_losses
    else:
        assert [len(x) for x in served_losses] == [len(x) for x in fresh_losses]
        for a, b in zip(served_losses, fresh_losses, strict=True):
            assert a == pytest.approx(b, rel=1e-5), (a, b)
    for (_, fd), (_, sd) in zip(fresh, served, strict=True):
        fw, fs = outputs(fd)
        sw, ss = outputs(sd)
        assert same_tensors(fw, sw, exact), fd.name
        assert fs["step"] == ss["step"]
        assert same_tensors(fs["m"], ss["m"], exact) and same_tensors(fs["v"], ss["v"], exact), fd.name


def test_units_in_one_process_give_what_fresh_processes_give(tmp_path: Path) -> None:
    check_units_match(tmp_path, "cpu")


@mps
def test_units_in_one_process_give_what_fresh_processes_give_on_mps(tmp_path: Path) -> None:
    check_units_match(tmp_path, "mps")


def test_ready_then_one_unit(serve: Serve, tmp_path: Path) -> None:
    ready = serve.next()
    assert ready is not None and ready["type"] == "ready" and ready["torch"] == torch.__version__
    spec, w, shard = lm(tmp_path)
    lines = serve.train(job(tmp_path, spec, shard, w, steps=3, batch=2), "w_1")
    assert [x["type"] for x in lines] == ["start", "step", "step", "step", "done", "end"]
    assert lines[-2]["examples"] == 6 and lines[-2]["tokens"] == 6 * 16
    assert (tmp_path / "out.safetensors").exists()


def test_a_job_may_come_inline(serve: Serve, tmp_path: Path) -> None:
    spec, w, shard = lm(tmp_path)
    j = json.loads(job(tmp_path, spec, shard, w, steps=2).read_text())
    serve.send({"type": "train", "id": "w_inline", "job": j})
    assert serve.unit()[-1] == {"type": "end", "id": "w_inline", "status": "done", "code": 0}


def test_a_cancel_stops_the_unit_between_steps_and_the_worker_goes_on(serve: Serve, tmp_path: Path) -> None:
    spec, w, shard = lm(tmp_path)
    serve.send({"type": "train", "id": "w_long", "job": str(job(tmp_path, spec, shard, w, steps=100_000))})
    while (line := serve.next()) is not None and line["type"] != "step":
        pass
    serve.send({"type": "cancel", "id": "w_other"})  # another unit's cancel changes nothing
    serve.send({"type": "cancel", "id": "w_long"})
    started = time.monotonic()
    lines = serve.unit(timeout=30)
    assert time.monotonic() - started < 10
    assert lines[-1] == {"type": "end", "id": "w_long", "status": "cancelled", "code": 130}
    assert not any(x["type"] in ("done", "error") for x in lines)
    assert not (tmp_path / "out.safetensors").exists(), "a cancelled unit writes nothing"
    lines = serve.train(job(tmp_path, spec, shard, w, steps=2), "w_next")
    assert lines[-1] == {"type": "end", "id": "w_next", "status": "done", "code": 0}


def test_a_cancel_sent_before_the_unit_starts_counts(serve: Serve, tmp_path: Path) -> None:
    spec, w, shard = lm(tmp_path)
    serve.send({"type": "train", "id": "w_1", "job": str(job(tmp_path, spec, shard, w, steps=100_000))})
    serve.send({"type": "cancel", "id": "w_1"})
    assert serve.unit(timeout=60)[-1]["status"] == "cancelled"


def test_bad_input_ends_the_unit_and_the_worker_goes_on(serve: Serve, tmp_path: Path) -> None:
    spec, w, shard = lm(tmp_path)
    lines = serve.train(job(tmp_path, spec, shard, w, batch=0), "w_bad")
    assert lines[-2] == {"type": "error", "message": "batch must be at least 1"}
    assert lines[-1] == {"type": "end", "id": "w_bad", "status": "error", "code": 2}
    serve.send({"type": "train", "id": "w_nojob"})
    assert serve.unit()[-1]["code"] == 2
    serve.send({"type": "dance", "id": "w_x"})
    lines = serve.unit()
    assert "unknown message type 'dance'" in lines[-2]["message"] and lines[-1]["code"] == 2
    serve.send("not json")
    assert serve.unit()[-1] == {"type": "end", "id": None, "status": "error", "code": 2}
    lines = serve.train(job(tmp_path, spec, shard, w, steps=1), "w_good")
    assert lines[-1]["status"] == "done"


def test_an_unexpected_failure_ends_the_worker(serve: Serve, tmp_path: Path) -> None:
    lines = serve.train(tmp_path, "w_dir")  # a directory, not a job file
    assert lines[-2]["type"] == "error"
    assert lines[-1] == {"type": "end", "id": "w_dir", "status": "error", "code": 1}
    assert serve.proc.wait(timeout=30) == 1


def test_the_worker_exits_when_stdin_closes_or_after_idling(tmp_path: Path) -> None:
    s = Serve()
    assert s.close() == 0
    s = Serve("--idle-exit-secs", "0.5")
    assert s.proc.wait(timeout=60) == 0
    assert s.next() == {"type": "ready", "torch": torch.__version__, "pid": s.proc.pid}


def test_stdin_closing_cancels_the_running_unit(tmp_path: Path) -> None:
    spec, w, shard = lm(tmp_path)
    s = Serve()
    s.send({"type": "train", "id": "w_1", "job": str(job(tmp_path, spec, shard, w, steps=100_000))})
    while (line := s.next()) is not None and line["type"] != "step":
        pass
    assert s.close() == 0
    assert not (tmp_path / "out.safetensors").exists()
