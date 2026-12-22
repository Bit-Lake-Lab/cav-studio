# cav_studio_torch — CavStudio's PyTorch worker

The node agent (`cav-studio-agent`) runs this package to train a work unit with
PyTorch on CUDA, ROCm, Apple MPS, Intel XPU or the CPU. It builds the model of
an `ArchitectureSpec` with exactly the tensor names and math of the native
engine (docs/ARCHITECTURE.md § "Tensor names and math"), so members on both
engines average into one model every round.

```text
python -m cav_studio_torch probe                 # one JSON line: EngineInfo with measured devices
python -m cav_studio_torch train --job job.json  # JSON lines: start, [warning], step…, done | error
python -m cav_studio_torch loss  --job job.json  # {"type":"loss","value"}: first-batch loss (parity)
python -m cav_studio_torch serve                 # units from stdin, one JSON line each, in one process
```

Exit codes: 0 done, 2 input the worker cannot use (the `error` message is for
a user), 1 anything else. The agent keeps one `serve` process and sends it
every unit (`{"type":"train","id","job"}`, `{"type":"cancel","id"}`); each
unit ends with an `end` line carrying the code `train` would have exited
with. `train` runs the same unit in a fresh process, for tests and debugging:
the agent's `job.json` (kept with `CAV_STUDIO_KEEP_TORCH_WORK=1`) can be run
again with it. The protocol, the job file and the shard file are specified
in docs/ARCHITECTURE.md § "PyTorch worker" and § "Shard file".

## Where it runs

- **The agent** embeds this package in its binary and writes it to
  `<data-dir>/torch-worker/` (on `PYTHONPATH` when it starts the worker), so the
  worker always matches the agent. It looks for Python in `CAV_STUDIO_PYTHON`,
  then `<data-dir>/torch-venv/bin/python`, then `python3`.
- `cav-studio-agent setup-torch [--cuda|--rocm|--cpu]` makes that venv with the
  right PyTorch wheels.
- The Docker images `docker/agent-torch.Dockerfile` (CPU) and
  `docker/agent-cuda.Dockerfile` (NVIDIA) ship Python and PyTorch.

## Development

```sh
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install torch -e ".[dev]"        # CPU-only: --index-url https://download.pytorch.org/whl/cpu
ruff check . && ruff format --check . && mypy && pytest -q
```

Tests that need an Apple GPU run only where MPS is available.
