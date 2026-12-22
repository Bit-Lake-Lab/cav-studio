"""The long-lived worker the agent reuses across units: `serve`.

    python -m cav_studio_torch serve [--idle-exit-secs N]

Starting a worker costs seconds (importing torch, starting the device, the
first kernels); `serve` pays that once. It reads one JSON object per line on
stdin:

    {"type": "train", "id": "<work id>", "job": "<path of job.json>" | {job}}
    {"type": "cancel", "id": "<work id>"}

and writes JSON lines on stdout: `ready` once its modules are loaded, then for
each job the lines `train` writes (`start`, `warning`, `step`…, then `done` or
`error`) followed by

    {"type": "end", "id": "<work id>", "status": "done" | "error" | "cancelled", "code": 0 | 2 | 1 | 130}

where `code` is the exit code `train` would have had (130: cancelled). Jobs
run one at a time, in order. A cancel is checked between steps; a cancelled
job writes no outputs. After input it cannot use (code 2) the worker takes the
next job; after any other failure (code 1) it exits, so the next unit gets a
fresh process. It also exits when stdin closes (the agent is gone; a running
job is cancelled first) and after `--idle-exit-secs` without a job.

Nothing outlives a job but the imported modules, the device and its memory
pool: each job builds its model, reads its shard and seeds its generators as
`train` does, so a job gives the same weights here as in a fresh process.
"""

from __future__ import annotations

import gc
import json
import os
import queue
import sys
import threading
import traceback
from typing import Any, TextIO

import torch

from . import train as T
from .cli import emit, error_message
from .errors import EXIT_FAILED, EXIT_INVALID, EXIT_STOPPED, Cancelled, InvalidInput


class Inbox:
    """Reads stdin on a thread: jobs go to a queue, cancels to a set the
    running job checks between steps. Stdin closing cancels everything."""

    def __init__(self, stream: TextIO) -> None:
        self.jobs: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.closed = threading.Event()
        self._cancelled: set[str] = set()
        self._lock = threading.Lock()
        threading.Thread(target=self._read, args=(stream,), name="cav-studio-stdin", daemon=True).start()

    def _read(self, stream: TextIO) -> None:
        try:
            for raw in stream:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    msg = {"type": "unreadable", "line": line[:200]}
                if not isinstance(msg, dict):
                    msg = {"type": "unreadable", "line": line[:200]}
                if msg.get("type") == "cancel":
                    with self._lock:
                        self._cancelled.add(str(msg.get("id")))
                    continue
                self.jobs.put(msg)
        finally:
            self.closed.set()
            self.jobs.put(None)

    def cancelled(self, job_id: str) -> bool:
        if self.closed.is_set():
            return True
        with self._lock:
            return job_id in self._cancelled

    def forget(self, job_id: str) -> None:
        with self._lock:
            self._cancelled.discard(job_id)


def _job(msg: dict[str, Any]) -> T.Job:
    if msg.get("type") != "train":
        raise InvalidInput(f"serve: unknown message type {msg.get('type')!r}")
    raw = msg.get("job")
    if isinstance(raw, dict):
        return T.parse_job(raw)
    if isinstance(raw, str) and raw:
        return T.read_job(raw)
    raise InvalidInput("serve: a train message needs a job (an object or the path of a job file)")


def run_job(msg: dict[str, Any], inbox: Inbox, threads: int) -> int:
    """Runs one message to its `end` line; returns its code."""
    job_id = msg.get("id")
    key = str(job_id)

    def end(status: str, code: int) -> int:
        emit({"type": "end", "id": job_id, "status": status, "code": code})
        return code

    try:
        job = _job(msg)
        # A job without `threads` gets the default, whatever the last one set.
        torch.set_num_threads(job.threads or threads)
        done = T.train(job, emit, should_stop=lambda: inbox.cancelled(key))
        emit(done)
        return end("done", 0)
    except Cancelled:
        return end("cancelled", EXIT_STOPPED)
    except InvalidInput as e:
        emit({"type": "error", "message": str(e)})
        return end("error", EXIT_INVALID)
    except Exception as e:  # a failure of the worker or the device: exit after it
        traceback.print_exc(file=sys.stderr)
        emit({"type": "error", "message": error_message(e)})
        return end("error", EXIT_FAILED)
    finally:
        inbox.forget(key)
        # What the job held (the model, its optimizer, the batch) goes now;
        # the device's memory pool stays for the next job.
        gc.collect()


def serve(stream: TextIO, idle_exit_secs: float = 0.0) -> int:
    """Runs jobs from `stream` until it closes, the worker idles too long, or
    a job fails unexpectedly; returns the exit code."""
    threads = torch.get_num_threads()
    inbox = Inbox(stream)
    emit({"type": "ready", "torch": torch.__version__, "pid": os.getpid()})
    while True:
        try:
            msg = inbox.jobs.get(timeout=idle_exit_secs if idle_exit_secs > 0 else None)
        except queue.Empty:
            return 0
        if msg is None:
            return 0
        code = run_job(msg, inbox, threads)
        if code == EXIT_FAILED:
            return code
