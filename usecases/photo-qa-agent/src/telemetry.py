# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Host, vLLM and pod telemetry, and the machine description.

Host numbers come from /proc and sysfs, which inside a container still describe
the node the pod runs on. Pod and node numbers need kubectl, which the
container image does not ship — they appear when the app runs on a deploy node.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import socket
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

import config

logger = logging.getLogger(__name__)

try:  # optional: process table and CPU frequency in `metrics`
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - /proc covers the rest
    psutil = None


def kubectl_enabled() -> bool:
    if config.KUBECTL_TELEMETRY in ("0", "false", "no", "off"):
        return False
    if config.KUBECTL_TELEMETRY in ("1", "true", "yes", "on"):
        return True
    return shutil.which("kubectl") is not None


async def _run(cmd: List[str], timeout: float = 10) -> Tuple[int, str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
        )
    except Exception as exc:  # noqa: BLE001 - e.g. kubectl not installed
        return 1, f"{type(exc).__name__}: {exc}"
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
        return proc.returncode or 0, out.decode(errors="replace").strip()
    except Exception as exc:  # noqa: BLE001
        return 1, f"{type(exc).__name__}: {exc}"
    finally:
        # Still running after a timeout, an error or a cancellation: kill and reap it,
        # so hung kubectl calls do not pile up.
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()


# ------------------------------------------------------------------- /proc


def proc_stat() -> Dict[str, Tuple[int, int]]:
    """{'cpu': (busy, total), 'cpu0': …} jiffies since boot."""
    out: Dict[str, Tuple[int, int]] = {}
    try:
        with open("/proc/stat", encoding="utf-8") as fh:
            for line in fh:
                if not line.startswith("cpu"):
                    break
                name, *vals = line.split()
                nums = [int(v) for v in vals[:8]]
                idle = nums[3] + (nums[4] if len(nums) > 4 else 0)  # idle + iowait
                total = sum(nums)
                out[name] = (total - idle, total)
    except OSError:
        pass
    return out


def _cpu_util(a: Dict[str, Tuple[int, int]], b: Dict[str, Tuple[int, int]]) -> Dict[str, float]:
    util = {}
    for name, (busy1, total1) in b.items():
        busy0, total0 = a.get(name, (0, 0))
        dt = total1 - total0
        if dt > 0:
            util[name] = 100.0 * (busy1 - busy0) / dt
    return util


def _meminfo() -> Dict[str, int]:
    """/proc/meminfo in kB."""
    out: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                out[key] = int(rest.split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return out


def _numa_nodes() -> Dict[str, List[int]]:
    """{'node0': [0, 1, …]} from sysfs."""
    root = "/sys/devices/system/node"
    nodes: Dict[str, List[int]] = {}
    try:
        names = sorted((n for n in os.listdir(root) if re.fullmatch(r"node\d+", n)),
                       key=lambda n: int(n[4:]))
    except OSError:
        return nodes
    for name in names:
        try:
            with open(os.path.join(root, name, "cpulist"), encoding="utf-8") as fh:
                spec = fh.read().strip()
        except OSError:
            continue
        cpus: List[int] = []
        for part in filter(None, spec.split(",")):
            lo, _, hi = part.partition("-")
            cpus.extend(range(int(lo), int(hi or lo) + 1))
        nodes[name] = cpus
    return nodes


def _bar(pct: float, width: int = 20) -> str:
    filled = max(0, min(width, round(pct / 100 * width)))
    return "█" * filled + "░" * (width - filled)


def _gib(kb: int) -> str:
    return f"{kb / 1024 / 1024:.1f} GiB"


def _hostname() -> str:
    return socket.gethostname().split(".")[0]


def turn_telemetry(before: Dict[str, Tuple[int, int]]) -> str:
    """Footer line: this host's CPU and memory over one turn."""
    util = _cpu_util(before, proc_stat())
    if "cpu" not in util:
        return ""
    cores = [v for k, v in util.items() if k != "cpu"]
    busy = sum(1 for v in cores if v >= 50)
    bits = [f"host CPU {util['cpu']:.0f}% avg over the turn", f"{busy}/{len(cores)} cores ≥50%"]
    mem = _meminfo()
    total, avail = mem.get("MemTotal", 0), mem.get("MemAvailable", 0)
    if total:
        used = total - avail
        bits.append(f"mem {_gib(used)} / {_gib(total)} ({100 * used / total:.0f}%)")
    return f"\n>\n> 🖥 `{_hostname()}` · " + " · ".join(bits)


def _top_processes(n: int = 8) -> List[Dict[str, Any]]:
    if psutil is None:
        return []
    procs = list(psutil.process_iter(["pid", "name", "cmdline", "memory_info", "num_threads"]))
    for p in procs:
        try:
            p.cpu_percent(None)
        except psutil.Error:
            pass
    time.sleep(0.5)
    rows = []
    for p in procs:
        try:
            cpu = p.cpu_percent(None)
        except psutil.Error:
            continue
        info = p.info
        rows.append({
            "pid": info["pid"], "cpu": cpu, "threads": info.get("num_threads") or 0,
            "rss": (info["memory_info"].rss if info.get("memory_info") else 0) / 2**30,
            "cmd": " ".join(info.get("cmdline") or []) or info.get("name") or "?",
        })
    rows.sort(key=lambda r: r["cpu"], reverse=True)
    return rows[:n]


def _host_telemetry_sync() -> str:
    """Blocking (~1 s of sampling) — run in a thread."""
    before = proc_stat()
    t0 = time.perf_counter()
    top = _top_processes()  # samples for 0.5 s itself when psutil is present
    if psutil is None:
        time.sleep(0.5)
    util = _cpu_util(before, proc_stat())
    window = time.perf_counter() - t0

    lines = [f"### 🖥 Host `{_hostname()}` — sampled over {window:.1f}s", ""]
    if not util:
        return "\n".join(lines + ["*/proc/stat unavailable on this host.*"])

    cores = {int(k[3:]): v for k, v in util.items() if k != "cpu"}
    rows: List[Tuple[str, str]] = [
        ("CPU (all)", f"`{_bar(util['cpu'])}` **{util['cpu']:.1f}%** of {len(cores)} logical CPUs"),
    ]
    for node, cpus in _numa_nodes().items():
        vals = [cores[c] for c in cpus if c in cores]
        if vals:
            avg = sum(vals) / len(vals)
            rows.append((f"NUMA {node[4:]}", f"`{_bar(avg)}` {avg:.1f}% · {len(vals)} CPUs"))
    hot = sorted(cores.items(), key=lambda kv: kv[1], reverse=True)
    busy = sum(1 for _, v in hot if v >= 50)
    rows.append(("Busy cores", f"{busy} ≥50% · {sum(1 for _, v in hot if v >= 90)} ≥90% · "
                 "hottest " + ", ".join(f"cpu{c} {v:.0f}%" for c, v in hot[:6])))
    try:
        with open("/proc/loadavg", encoding="utf-8") as fh:
            la = fh.read().split()
        rows.append(("Load avg (1/5/15 min)", f"{la[0]} / {la[1]} / {la[2]} · {la[3]} runnable"))
    except OSError:
        pass
    if psutil is not None:
        try:
            freq = psutil.cpu_freq()
            if freq and freq.current:
                rows.append(("CPU frequency", f"{freq.current:.0f} MHz"
                             + (f" (max {freq.max:.0f})" if freq.max else "")))
        except Exception:  # noqa: BLE001 - not exposed in every VM/container
            logger.debug("CPU frequency unavailable", exc_info=True)
    mem = _meminfo()
    if mem.get("MemTotal"):
        total, avail = mem["MemTotal"], mem.get("MemAvailable", 0)
        pct = 100 * (total - avail) / total
        rows.append(("Memory", f"`{_bar(pct)}` {_gib(total - avail)} used / {_gib(total)} "
                     f"({pct:.0f}%) · {_gib(avail)} available"))
        if mem.get("SwapTotal"):
            rows.append(("Swap", f"{_gib(mem['SwapTotal'] - mem.get('SwapFree', 0))} used / "
                         f"{_gib(mem['SwapTotal'])}"))
    lines += ["| | |", "| --- | --- |"] + [f"| {k} | {v} |" for k, v in rows]

    if top:
        lines += ["", "| PID | CPU % | Threads | RSS | Command |", "| ---: | ---: | ---: | ---: | --- |"]
        for r in top:
            cmd = r["cmd"].replace("|", "\\|")
            cmd = cmd if len(cmd) <= 90 else cmd[:87] + "…"
            tag = " 🟦" if "vllm" in cmd.lower() else ""
            lines.append(f"| {r['pid']} | {r['cpu']:.0f} | {r['threads']} | {r['rss']:.1f} GiB | "
                         f"`{cmd}`{tag} |")
        lines.append("\n*CPU % is per process, 100 = one core fully busy. 🟦 = vLLM. "
                     "In a container only the container's own processes are listed.*")
    elif psutil is None:
        lines.append("\n*Install `psutil` for the per-process table.*")
    return "\n".join(lines)


async def host_telemetry() -> str:
    return await asyncio.to_thread(_host_telemetry_sync)


# -------------------------------------------------------------------- vLLM

_PROM_RE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")


def _prom_sum(text: str) -> Dict[str, float]:
    """Metric name -> value summed over its label sets (e.g. across models)."""
    out: Dict[str, float] = {}
    for line in text.splitlines():
        m = _PROM_RE.match(line)
        if m:
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
            except ValueError:
                pass
    return out


def _first(m: Dict[str, float], *names: str) -> Optional[float]:
    for n in names:
        if n in m:
            return m[n]
    return None


def _mean(m: Dict[str, float], stem: str) -> Optional[float]:
    s, c = m.get(stem + "_sum"), m.get(stem + "_count")
    return s / c if s is not None and c else None


async def vllm_telemetry() -> str:
    if not config.VLLM_METRICS_URLS:
        return (
            "### 📈 vLLM servers\n\n*None configured — set `VLLM_METRICS_URLS` to "
            "`name=http://host:port/metrics,…`, e.g. the in-cluster service of each "
            "vLLM deployment.*"
        )

    async def scrape(name: str, url: str) -> Tuple[str, Optional[Dict[str, float]], str]:
        try:
            async with httpx.AsyncClient(verify=config.VERIFY_SSL, timeout=5) as c:
                r = await c.get(url)
                r.raise_for_status()
                return name, _prom_sum(r.text), ""
        except Exception as exc:  # noqa: BLE001 - shown in the table
            return name, None, f"{type(exc).__name__}: {exc}"

    results = await asyncio.gather(*(scrape(n, u) for n, u in config.VLLM_METRICS_URLS))
    lines = [
        "### 📈 vLLM servers", "",
        "| Server | Running | Waiting | KV cache | Prompt tok | Gen tok | Mean TTFT | Mean e2e |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def fmt(v: Optional[float], spec: str = ".0f", unit: str = "") -> str:
        return "—" if v is None else f"{v:{spec}}{unit}"

    for name, m, err in results:
        if m is None:
            lines.append(f"| 🔴 `{name}` | {err[:80]} | | | | | | |")
            continue
        kv = _first(m, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "vllm:cpu_cache_usage_perc")
        lines.append(
            f"| 🟢 `{name}` | {fmt(_first(m, 'vllm:num_requests_running'))} | "
            f"{fmt(_first(m, 'vllm:num_requests_waiting'))} | "
            f"{fmt(kv * 100 if kv is not None else None, '.1f', '%')} | "
            f"{fmt(_first(m, 'vllm:prompt_tokens_total'))} | "
            f"{fmt(_first(m, 'vllm:generation_tokens_total'))} | "
            f"{fmt(_mean(m, 'vllm:time_to_first_token_seconds'), '.2f', 's')} | "
            f"{fmt(_mean(m, 'vllm:e2e_request_latency_seconds'), '.2f', 's')} |"
        )
    lines.append("\n*Token counts and means are since each server started.*")
    return "\n".join(lines)


# --------------------------------------------------------------------- pods


async def pod_telemetry() -> str:
    if not kubectl_enabled():
        return ""
    targets = [["-n", ns] for ns in config.METRICS_NAMESPACES] or [["-A"]]
    blocks = []
    for t in targets:
        code, out = await _run(["kubectl", "top", "pods", *t, "--no-headers"])
        scope = t[1] if len(t) > 1 else "all namespaces"
        if code != 0:
            first = out.splitlines()[0] if out else "no output"
            blocks.append(f"*`kubectl top pods` ({scope}) unavailable: {first[:160]}*")
            continue
        rows = []
        for line in out.splitlines():
            cols = line.split()
            if len(cols) >= 4 and len(t) == 1:      # -A: NAMESPACE NAME CPU MEM
                rows.append(cols[:4])
            elif len(cols) >= 3:
                rows.append([t[1]] + cols[:3])
        rows.sort(key=lambda r: int(re.sub(r"\D", "", r[2]) or 0), reverse=True)
        if rows:
            blocks.append("| Namespace | Pod | CPU | Memory |\n| --- | --- | ---: | ---: |\n"
                          + "\n".join(f"| {a} | `{b}` | {c} | {d} |" for a, b, c, d in rows[:12]))
    return "### ☸️ Pods\n\n" + "\n\n".join(blocks) if blocks else ""


# ----------------------------------------------------------------- machine

_SPECS_CACHE: Optional[str] = None

# Xeon ISA features that matter for CPU inference.
_ISA_FLAGS = [
    ("amx_bf16", "AMX-BF16"),
    ("amx_int8", "AMX-INT8"),
    ("avx512_bf16", "AVX-512-BF16"),
    ("avx512_vnni", "AVX-512-VNNI"),
    ("avx512f", "AVX-512F"),
]


def _local_cpu() -> Dict[str, str]:
    """CPU/memory of the host this app runs on, from /proc."""
    info: Dict[str, str] = {}
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return info
    model = re.search(r"^model name\s*:\s*(.+)$", text, re.M)
    if model:
        info["model"] = model.group(1).strip()
    threads = len(re.findall(r"^processor\s*:", text, re.M))
    sockets = len(set(re.findall(r"^physical id\s*:\s*(\d+)", text, re.M))) or 1
    cores = re.search(r"^cpu cores\s*:\s*(\d+)", text, re.M)
    if threads:
        layout = f"{sockets} socket{'s' if sockets > 1 else ''}"
        if cores:
            layout += f" × {cores.group(1)} cores"
        info["layout"] = f"{layout} ({threads} threads)"
    isa = [label for flag, label in _ISA_FLAGS if re.search(rf"\b{flag}\b", text)]
    if isa:
        info["isa"] = ", ".join(isa)
    mem = _meminfo().get("MemTotal")
    if mem:
        info["memory"] = f"{mem / 1024 / 1024:.0f} GiB"
    return info


async def _cluster_nodes() -> List[Dict[str, str]]:
    """Node inventory from the cluster — where the models actually run."""
    if not kubectl_enabled():
        return []
    code, out = await _run(["kubectl", "get", "nodes", "-o", "json"])
    if code != 0:
        return []
    try:
        items = json.loads(out).get("items", [])
    except ValueError:
        return []
    nodes: List[Dict[str, str]] = []
    for item in items:
        cap = item.get("status", {}).get("capacity", {})
        node_info = item.get("status", {}).get("nodeInfo", {})
        mem_kib = re.match(r"(\d+)Ki", str(cap.get("memory", "")))
        nodes.append({
            "name": item.get("metadata", {}).get("name", "?"),
            "cpu": str(cap.get("cpu", "?")),
            "memory": f"{int(mem_kib.group(1)) / 1024 / 1024:.0f} GiB" if mem_kib else "?",
            "os": node_info.get("osImage", "?"),
            "kernel": node_info.get("kernelVersion", "?"),
            "kubelet": node_info.get("kubeletVersion", "?"),
        })
    return nodes


async def machine_specs() -> str:
    """The hardware the demo runs on, as a small markdown table (cached)."""
    global _SPECS_CACHE
    if _SPECS_CACHE is not None:
        return _SPECS_CACHE
    if config.MACHINE_SPECS:
        _SPECS_CACHE = config.MACHINE_SPECS
        return _SPECS_CACHE

    cpu = _local_cpu()
    nodes = await _cluster_nodes()
    host = _hostname()
    on_node = any(n["name"].split(".")[0] == host for n in nodes)

    rows: List[Tuple[str, str]] = []
    if nodes:
        who = "serving node" if on_node and len(nodes) == 1 else "cluster"
        label = ", ".join(f"`{n['name']}`" for n in nodes[:4])
        if len(nodes) > 4:
            label += f" +{len(nodes) - 4} more"
        rows.append((who.capitalize(), f"{label} · {len(nodes)} node(s)"))
        rows.append(("Allocatable", " · ".join(f"{n['cpu']} vCPU / {n['memory']}" for n in nodes[:4])))
        rows.append(("OS / kernel", f"{nodes[0]['os']} · `{nodes[0]['kernel']}`"))
        rows.append(("Kubernetes", f"`{nodes[0]['kubelet']}`"))
    if cpu.get("model"):
        scope = "serving node" if on_node or not nodes else "this host"
        rows.append((f"CPU ({scope})", f"{cpu['model']} · {cpu.get('layout', '')}".strip(" ·")))
    if cpu.get("isa"):
        rows.append(("Vector / matrix ISA", cpu["isa"]))
    if cpu.get("memory") and not nodes:
        rows.append(("Memory", cpu["memory"]))
    rows.append(("Accelerators", "none — classifiers and VLMs run on CPU"))

    table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    note = ""
    if nodes and not on_node:
        note = ("\n\n*This app runs off the serving node, so the CPU row describes the app's "
                "host; the node rows describe where inference happens.*")
    _SPECS_CACHE = f"| Machine | |\n| --- | --- |\n{table}{note}"
    return _SPECS_CACHE
