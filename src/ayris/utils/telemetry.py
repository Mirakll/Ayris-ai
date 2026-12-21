"""System and application telemetry gathering (CPU, RAM, GPU)."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import sys
from dataclasses import dataclass
from typing import Any, ClassVar

import psutil

_log = logging.getLogger(__name__)

# Prime CPU counter so first measurement returns valid reading
with contextlib.suppress(Exception):
    psutil.cpu_percent(None)

_nvml_initialized: bool = False
_nvml_handle: tuple[Any, Any] | None = None


class _NVMLUtilization(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, type[ctypes.c_uint]]]] = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


def _get_nvml_handle() -> tuple[Any, Any] | None:
    global _nvml_initialized, _nvml_handle
    if _nvml_initialized:
        return _nvml_handle
    _nvml_initialized = True
    if sys.platform != "win32":
        return None
    try:
        nvml = ctypes.CDLL("nvml.dll")
        if nvml.nvmlInit_v2() == 0:
            h = ctypes.c_void_p()
            if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) == 0:
                _nvml_handle = (nvml, h)
    except Exception:
        _log.debug("NVML not available or initialization failed", exc_info=True)
    return _nvml_handle


def get_gpu_percent() -> int:
    """Return current GPU utilization percentage (0-100) via NVML or 0."""
    info = _get_nvml_handle()
    if not info:
        return 0
    try:
        nvml, handle = info
        util = _NVMLUtilization()
        if nvml.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) == 0:
            return int(util.gpu)
    except Exception:
        pass
    return 0


@dataclass(frozen=True)
class TelemetrySnapshot:
    app_cpu: float
    app_ram_mb: int
    gpu: int
    sys_cpu: int
    sys_ram: int
    sys_ram_used_gb: float
    sys_ram_total_gb: float


def collect_telemetry() -> TelemetrySnapshot:
    """Collect real app-level and system-level telemetry."""
    import psutil

    # 1. Ayris process tree metrics (main process + all children like QtWebEngineProcess)
    app_cpu = 0.0
    app_ram_mb = 0
    try:
        main_p = psutil.Process(os.getpid())
        procs = [main_p]
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            procs.extend(main_p.children(recursive=True))

        total_cpu = 0.0
        total_rss = 0
        for proc in procs:
            try:
                total_cpu += proc.cpu_percent(None)
                total_rss += proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        cores = psutil.cpu_count() or 1
        app_cpu = round(min(100.0, total_cpu / cores), 1)
        app_ram_mb = int(total_rss / (1024 * 1024))
    except Exception:
        pass

    # 2. Total system CPU & RAM
    sys_cpu = 0
    sys_ram = 0
    sys_ram_used_gb = 0.0
    sys_ram_total_gb = 0.0
    try:
        sys_cpu = int(psutil.cpu_percent(None))
        vm = psutil.virtual_memory()
        sys_ram = int(vm.percent)
        sys_ram_used_gb = round(vm.used / (1024**3), 1)
        sys_ram_total_gb = round(vm.total / (1024**3), 1)
    except Exception:
        pass

    # 3. GPU via NVML
    gpu = get_gpu_percent()

    return TelemetrySnapshot(
        app_cpu=app_cpu,
        app_ram_mb=app_ram_mb,
        gpu=gpu,
        sys_cpu=sys_cpu,
        sys_ram=sys_ram,
        sys_ram_used_gb=sys_ram_used_gb,
        sys_ram_total_gb=sys_ram_total_gb,
    )
