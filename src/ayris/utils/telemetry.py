"""System and application telemetry gathering (CPU, RAM, GPU)."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import sys
import threading
from dataclasses import dataclass
from typing import Any, ClassVar

import psutil

_log = logging.getLogger(__name__)

# Prime CPU counter so first measurement returns valid reading
with contextlib.suppress(Exception):
    psutil.cpu_percent(None)

_nvml_initialized: bool = False
_nvml_handle: tuple[Any, Any] | None = None
_proc_cache_lock = threading.Lock()
_proc_cache: dict[int, tuple[psutil.Process, float]] = {}


def _get_cached_process(pid: int) -> psutil.Process:
    entry = _proc_cache.get(pid)
    if entry is not None:
        proc, created = entry
        try:
            if proc.create_time() == created:
                return proc
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            _proc_cache.pop(pid, None)
    proc = psutil.Process(pid)
    _proc_cache[pid] = (proc, proc.create_time())
    return proc


def sample_process(pid: int | None) -> tuple[int, float]:
    """Sample ``(rss_mb, cpu_pct_normalized)`` using cached ``psutil.Process`` handles."""
    if not pid:
        return 0, 0.0
    cores = max(1, psutil.cpu_count() or 1)
    with _proc_cache_lock:
        try:
            proc = _get_cached_process(pid)
            rss_mb = int(proc.memory_info().rss / (1024 * 1024))
            cpu_pct = round(min(100.0, float(proc.cpu_percent(None)) / cores), 1)
            return rss_mb, cpu_pct
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            _proc_cache.pop(pid, None)
            return 0, 0.0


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


def collect_telemetry_with_tree() -> (
    tuple[TelemetrySnapshot, int, int, float, dict[int, tuple[int, float]]]
):
    """Collect app/system telemetry and per-PID metrics in a single ``psutil`` pass."""
    main_pid = os.getpid()
    app_cpu = 0.0
    app_ram_mb = 0
    main_ram_mb = 0
    main_cpu = 0.0
    child_metrics: dict[int, tuple[int, float]] = {}
    seen_pids: set[int] = set()
    try:
        cores = max(1, psutil.cpu_count() or 1)
        with _proc_cache_lock:
            main_p = _get_cached_process(main_pid)
            procs: list[psutil.Process] = [main_p]
            try:
                children = main_p.children(recursive=True)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                children = []
            for child in children:
                with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    procs.append(_get_cached_process(child.pid))

            total_cpu = 0.0
            total_rss = 0
            for proc in procs:
                seen_pids.add(proc.pid)
                try:
                    p_cpu = float(proc.cpu_percent(None))
                    p_rss = int(proc.memory_info().rss)
                    total_cpu += p_cpu
                    total_rss += p_rss
                    p_mb = int(p_rss / (1024 * 1024))
                    p_cpu_norm = round(min(100.0, p_cpu / cores), 1)
                    if proc.pid == main_pid:
                        main_ram_mb = p_mb
                        main_cpu = p_cpu_norm
                    else:
                        child_metrics[proc.pid] = (p_mb, p_cpu_norm)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    _proc_cache.pop(proc.pid, None)
            # Prune stale handles only when tree shrinks significantly
            if len(_proc_cache) > len(seen_pids) + 16:
                for stale in [k for k in _proc_cache if k not in seen_pids]:
                    with contextlib.suppress(psutil.NoSuchProcess):
                        if not _proc_cache[stale][0].is_running():
                            _proc_cache.pop(stale, None)
        app_cpu = round(min(100.0, total_cpu / cores), 1)
        app_ram_mb = int(total_rss / (1024 * 1024))
    except Exception:
        pass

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

    gpu = get_gpu_percent()

    snap = TelemetrySnapshot(
        app_cpu=app_cpu,
        app_ram_mb=app_ram_mb,
        gpu=gpu,
        sys_cpu=sys_cpu,
        sys_ram=sys_ram,
        sys_ram_used_gb=sys_ram_used_gb,
        sys_ram_total_gb=sys_ram_total_gb,
    )
    return snap, main_pid, main_ram_mb, main_cpu, child_metrics


def collect_telemetry() -> TelemetrySnapshot:
    """Collect real app-level and system-level telemetry."""
    return collect_telemetry_with_tree()[0]
