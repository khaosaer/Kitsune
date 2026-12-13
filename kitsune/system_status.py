"""Linux system vitals reader, ported from Rhodes.Core/SystemControl/SystemStatusReader.cs.

Reads CPU %, CPU package temperature, RAM, Disk, Battery, Uptime, and NVIDIA GPUs
via /proc, /sys, shutil.disk_usage, and nvidia-smi with a 2-second TTL cache.
"""
from __future__ import annotations

import asyncio
import platform
import shutil
import socket
import time
from pathlib import Path
from typing import Any


def _first_line(path: Path) -> str | None:
    try:
        if not path.is_file():
            return None
        with path.open("r", encoding="utf-8", errors="replace") as f:
            line = f.readline()
            return line.strip() if line else None
    except OSError:
        return None


def _read_cpu_ticks() -> tuple[int, int] | None:
    line = _first_line(Path("/proc/stat"))
    if not line or not line.startswith("cpu "):
        return None
    parts = [int(x) for x in line[4:].split() if x.isdigit()]
    if len(parts) < 5:
        return None
    return sum(parts), parts[3] + parts[4]


def _read_cpu_temp() -> float | None:
    hwmon = Path("/sys/class/hwmon")
    if not hwmon.is_dir():
        return None
    try:
        for sensor in hwmon.iterdir():
            name = _first_line(sensor / "name")
            if name not in ("k10temp", "coretemp", "zenpower", "acpitz"):
                continue
            val = _first_line(sensor / "temp1_input")
            if val and val.lstrip("-").isdigit():
                return round(int(val) / 1000.0, 1)
    except OSError:
        return None
    return None


def _read_memory() -> tuple[int | None, int | None]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None, None
    total_kb = avail_kb = None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    total_kb = int(parts[1])
            elif line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    avail_kb = int(parts[1])
    except OSError:
        return None, None
    if total_kb is not None and avail_kb is not None:
        return (total_kb - avail_kb) * 1024, total_kb * 1024
    return None, (total_kb * 1024 if total_kb is not None else None)


def _read_uptime() -> float | None:
    line = _first_line(Path("/proc/uptime"))
    if not line:
        return None
    try:
        return float(line.split()[0])
    except (ValueError, IndexError):
        return None


def _read_battery() -> dict[str, Any] | None:
    ps = Path("/sys/class/power_supply")
    if not ps.is_dir():
        return None
    try:
        for entry in ps.iterdir():
            if _first_line(entry / "type") != "Battery":
                continue
            cap = _first_line(entry / "capacity")
            if cap:
                try:
                    return {
                        "percent": float(cap),
                        "state": _first_line(entry / "status") or "Unknown",
                    }
                except ValueError:
                    continue
    except OSError:
        return None
    return None


def _read_disk(disk_path: Path) -> tuple[int | None, int | None]:
    try:
        usage = shutil.disk_usage(disk_path)
        return usage.free, usage.total
    except OSError:
        return None, None


async def _read_gpus() -> list[dict[str, Any]]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        proc = await asyncio.create_subprocess_exec(
            smi,
            "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=3.0)
        if proc.returncode != 0:
            return []
    except (OSError, asyncio.TimeoutError):
        return []

    gpus: list[dict[str, Any]] = []
    for raw_line in out.decode(errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cols = [c.strip() for c in line.split(",")]
        if not cols:
            continue

        def _f(idx: int) -> float | None:
            if idx >= len(cols):
                return None
            try:
                return float(cols[idx])
            except ValueError:
                return None

        gpus.append({
            "name": cols[0],
            "temperature_c": _f(1),
            "utilization_pct": _f(2),
            "memory_used_mb": _f(3),
            "memory_total_mb": _f(4),
            "power_watts": _f(5),
        })
    return gpus


class SystemStatusReader:
    CACHE_TTL = 2.0

    def __init__(self, disk_path: Path):
        self.disk_path = Path(disk_path)
        self._lock = asyncio.Lock()
        self._cached: dict[str, Any] | None = None
        self._cached_at = 0.0

    async def read(self) -> dict[str, Any]:
        async with self._lock:
            now = time.time()
            if self._cached is not None and (now - self._cached_at) < self.CACHE_TTL:
                return self._cached

            t1 = _read_cpu_ticks()
            gpu_task = asyncio.create_task(_read_gpus())
            if t1 is not None:
                await asyncio.sleep(0.2)
                t2 = _read_cpu_ticks()
            else:
                t2 = None

            cpu_pct: float | None = None
            if t1 and t2:
                dt = t2[0] - t1[0]
                di = t2[1] - t1[1]
                if dt > 0:
                    cpu_pct = round(100.0 * (dt - di) / dt, 1)

            mem_used, mem_total = _read_memory()
            disk_free, disk_total = _read_disk(self.disk_path)
            gpus = await gpu_task

            data = {
                "hostname": socket.gethostname(),
                "os": f"{platform.system()} {platform.release()}",
                "uptime_s": _read_uptime(),
                "cpu_pct": cpu_pct,
                "cpu_temp_c": _read_cpu_temp(),
                "mem_used_bytes": mem_used,
                "mem_total_bytes": mem_total,
                "disk_free_bytes": disk_free,
                "disk_total_bytes": disk_total,
                "battery": _read_battery(),
                "gpus": gpus,
                "checked_at": time.time(),
            }
            self._cached = data
            self._cached_at = time.time()
            return data
