"""The worker's command line and its JSON-lines protocol.

    python -m cav_studio_torch probe
    python -m cav_studio_torch train --job job.json
    python -m cav_studio_torch loss --job job.json

Every line on stdout is one JSON object with a `type`: `probe` prints one
`EngineInfo`; `train` prints `start`, maybe `warning`, one `step` per step and
`done`; `loss` prints `loss`. On failure the last line is
`{"type": "error", "message"}` and the exit code is 2 for input the worker
cannot use (the message is for a user) or 1 for anything else. Diagnostics go
to stderr. The agent stops a unit by terminating the process; outputs are
written with a rename, so a stopped worker leaves no partial file.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from typing import Any

from .errors import EXIT_FAILED, EXIT_INVALID, InvalidInput


def _clean(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def emit(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps({k: _clean(v) for k, v in obj.items()}, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m cav_studio_torch", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe", help="print this PyTorch's engine and devices as one JSON line")
    probe.add_argument("--budget-ms", type=int, default=250, help="matmul time per device and precision")
    probe.add_argument("--threads", type=int, default=0, help="CPU threads (0: PyTorch's default)")
    for name, what in (("train", "train a work unit"), ("loss", "first-batch loss of the weights (parity)")):
        c = sub.add_parser(name, help=what)
        c.add_argument("--job", required=True, help="the job JSON file")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "probe":
            import torch

            from .probe import probe

            if args.threads > 0:
                torch.set_num_threads(args.threads)
            emit(probe(max(args.budget_ms, 1) / 1000.0))
        elif args.command == "train":
            from .train import read_job, train

            emit(train(read_job(args.job), emit))
        else:
            from .train import first_batch_loss, read_job

            value, examples = first_batch_loss(read_job(args.job))
            emit({"type": "loss", "value": value, "examples": examples})
        return 0
    except InvalidInput as e:
        emit({"type": "error", "message": str(e)})
        return EXIT_INVALID
    except KeyboardInterrupt:
        emit({"type": "error", "message": "interrupted"})
        return 130
    except Exception as e:  # anything else is a failure of the worker or the device
        traceback.print_exc(file=sys.stderr)
        msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        if "out of memory" in str(e).lower():
            msg = f"out of memory: {msg}; lower the batch or the model size"
        emit({"type": "error", "message": f"{type(e).__name__}: {msg}"})
        return EXIT_FAILED
