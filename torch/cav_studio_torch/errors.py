"""Errors of the worker and their exit codes (docs/ARCHITECTURE.md § PyTorch worker)."""

from __future__ import annotations

#: Exit code for input the worker cannot use (spec, weights, shard, job). The
#: message of the `error` line is meant for a user.
EXIT_INVALID = 2
#: Exit code for anything else (a bug, the device failing, out of memory).
EXIT_FAILED = 1


class InvalidInput(Exception):
    """The job cannot run as given. The message is shown to the user."""
