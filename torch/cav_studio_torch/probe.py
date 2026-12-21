"""`probe`: what this PyTorch can train on, as an `EngineInfo`.

Every device gets a short dense matmul measurement. `tflops` is the f32
figure (the default training precision); `tflops_fp32` and, where the device
trains in bf16, `tflops_bf16` are extra fields for people reading the line.
"""

from __future__ import annotations

import os
import platform
import subprocess
import time
from typing import Any

import torch

from .train import synchronize


def matmul_tflops(dev: torch.device, dtype: torch.dtype, budget_s: float) -> float | None:
    """Sustained `n × n` matmul throughput for about `budget_s`; None if it fails."""
    n = 1024 if dev.type == "cpu" else 2048
    try:
        a = torch.full((n, n), 0.5, device=dev, dtype=dtype)
        b = torch.full((n, n), 0.25, device=dev, dtype=dtype)
        (a @ b).sum().item()  # warm-up: kernels, allocator, thread pool
        synchronize(dev)
        iters = 0
        start = time.perf_counter()
        while True:
            c = a @ b
            iters += 1
            if iters % 4 == 0:
                synchronize(dev)
                if time.perf_counter() - start >= budget_s:
                    break
        del c
        synchronize(dev)
        secs = max(time.perf_counter() - start, 1e-9)
        return 2.0 * n**3 * iters / secs / 1e12
    except Exception:
        return None


def _cpu_name() -> str:
    if platform.system() == "Darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=2
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "CPU"


def _ram_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return None


def _device(
    kind: str, dev_id: str, name: str, mem: int | None, dev: torch.device, bf16: bool, budget_s: float
) -> dict[str, Any]:
    fp32 = matmul_tflops(dev, torch.float32, budget_s)
    d: dict[str, Any] = {
        "kind": kind,
        "id": dev_id,
        "name": name,
        "mem_bytes": mem,
        "tflops": None if fp32 is None else round(fp32, 4),
        "tflops_fp32": None if fp32 is None else round(fp32, 4),
    }
    if bf16:
        b = matmul_tflops(dev, torch.bfloat16, budget_s)
        d["tflops_bf16"] = None if b is None else round(b, 4)
    return d


def probe(budget_s: float = 0.25) -> dict[str, Any]:
    devices: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        kind = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            dev = torch.device(f"cuda:{i}")
            bf16 = torch.cuda.is_bf16_supported()
            devices.append(_device(kind, f"cuda:{i}", props.name, int(props.total_memory), dev, bf16, budget_s))
    if torch.backends.mps.is_available():
        mem: int | None = None
        try:
            mem = int(torch.mps.recommended_max_memory())
        except Exception:
            mem = _ram_bytes()
        name = _cpu_name()
        name = f"{name} GPU" if name.startswith("Apple") else "Apple GPU"
        devices.append(_device("mps", "mps", name, mem, torch.device("mps"), True, budget_s))
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        for i in range(xpu.device_count()):
            props = xpu.get_device_properties(i)
            dev = torch.device(f"xpu:{i}")
            total = getattr(props, "total_memory", None)
            devices.append(
                _device("xpu", f"xpu:{i}", str(props.name), None if total is None else int(total), dev, True, budget_s)
            )
    devices.append(_device("cpu", "cpu", _cpu_name(), _ram_bytes(), torch.device("cpu"), False, budget_s))
    return {"kind": "pytorch", "version": f"torch {torch.__version__}", "devices": devices}
